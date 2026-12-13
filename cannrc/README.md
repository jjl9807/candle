# cannrc

`cannrc` is a standalone Rust wrapper for the CANN runtime and operators on Ascend devices. Candle's optional `ascend` backend uses it for device management, memory transfers and computation.

## Run on an Ascend device

The examples below were tested on an Ascend 910B2 with CANN 9.2.0. Install the CANN toolkit, matching operator package and driver. Use an account with access to a device. The build script looks for libraries under `$ASCEND_HOME_PATH/lib64`. The native linker needs `libascendcl`, `libnnopbase` and `libopapi`.

### Candle tensors

From the repository root, enable the `ascend` feature of `candle-core`. Adjust the installation path and visible device ordinal as needed.

```sh
source /usr/local/Ascend/cann/set_env.sh
CANDLE_CANN_DEVICE=0 cargo run -p candle-core --features ascend --example ascend_basics
CANDLE_CANN_DEVICE=0 cargo test -p candle-core --features ascend --test ascend_tests -- --ignored
```

On AArch64 hosts with FP16 arithmetic, the `gemm-f16` dependency may require `RUSTFLAGS="-C target-feature=+fp16"` to compile. The Ascend backend currently accepts `F32` tensors only.

The [example](../candle-core/examples/ascend_basics.rs) adds two matrices, broadcasts a bias across their rows and checks the final result against the CPU. Both additions run on the device. The expected output is `[[11.5, 23.0, 32.0], [15.0, 25.0, 35.5]]`.

```rust
use candle_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let npu = Device::new_ascend(0)?;
    let cpu = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
    let input = cpu.to_device(&npu)?;
    let bias = Tensor::new(&[0.5f32, -1.], &npu)?;
    let output = input.add(&input)?.broadcast_add(&bias)?;
    assert_eq!(output.to_vec2::<f32>()?, [[2.5, 3.], [6.5, 7.]]);
    Ok(())
}
```

`Tensor::add` requires identical shapes. Use `broadcast_add` for compatible shapes such as `[B, N]` and `[N]`. The backend passes slice offsets, transposed strides and zero-stride broadcast views to `aclnnAdd`. Each nonempty sum has its own contiguous output buffer.

Uploads, reads, `Tensor::zeros`, contiguous `zero_set` and device-to-device `copy` are supported. Transfers and copies preserve offsets and strides by copying the entire backing allocation. The default build requires no CANN installation.

### Two-layer MLP

The [MLP example](../candle-nn/examples/ascend_mlp.rs) runs the same `Linear → ReLU → Linear` forward pass on CPU and Ascend. With no arguments it builds deterministic inputs and weights without downloading a dataset or model. Enable the `ascend` feature of `candle-nn` from the repository root.

```sh
source /usr/local/Ascend/cann/set_env.sh
CANDLE_CANN_DEVICE=0 cargo run -p candle-nn --features ascend --example ascend_mlp
CANDLE_CANN_DEVICE=0 cargo test -p candle-nn --features ascend --example ascend_mlp -- --include-ignored
```

The small example produces `[[6, 5], [2, -1]]`. The larger example uses two rows of 784 inputs, 100 hidden units and 10 outputs. Integer-valued inputs and weights require exact agreement. For fractional values each result must satisfy `abs(npu - cpu) <= 1e-5 + 1e-4 * abs(cpu)`. The example reports the maximum absolute error and the maximum relative error over nonzero CPU outputs.

`Tensor::matmul` uses `aclnnMm` with `cubeMathType = 0` for two `F32` matrices shaped `[M, K]` and `[K, N]`. It accepts the transposed weight view produced by `Linear`. Bias addition uses the existing broadcast path. `Tensor::relu` uses `aclnnRelu` followed by `aclnnInplaceNanToNum` on the new output buffer. This extra device operation maps NaN to zero to match Candle's CPU behavior and preserves positive infinity. Intermediate results stay on the device until the example reads the final output.

The backend supports single-device `F32` inference with these operations. Batched matrix multiplication, general strided copies, nonzero fills, random generation, quantization and training are outside this scope. Unsupported operations return errors without silently moving tensors to the CPU.

### Full MNIST evaluation

Use the original MNIST IDX files listed in the [TensorFlow Datasets checksum manifest](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/mnist.txt). Verify the compressed files and unpack them into `data/mnist`. Run these commands from the repository root.

```sh
cargo run --release -p candle-nn --example ascend_mlp -- train data/mnist data/mlp.safetensors
source /usr/local/Ascend/cann/set_env.sh
CANDLE_CANN_DEVICE=0 cargo run -p candle-nn --features ascend --example ascend_mlp -- eval data/mnist data/mlp.safetensors --save-logits data/scores
```

`train` runs on CPU without CANN. It reads only the two `train-*` files and fits the 784 → 100 → 10 network on all 60,000 images for 12 epochs with AdamW. Both splits use pixel values divided by 255. If training and evaluation run on different hosts, copy the weights and the two uncompressed `t10k-*` files to the Ascend host.

`eval` runs all 10,000 test images in one forward pass per device with the saved weights. It reads the final scores back to the CPU for classification, reports both accuracies and checks that every prediction matches and all 100,000 scores meet the tolerance above. The optional `--save-logits` directory receives `cpu.f32` and `ascend.f32`, each a row-major `[10000, 10]` array of little-endian `f32` values in test set order.

### Standalone vector addition

Run the following from the `cannrc` directory.

```sh
source /usr/local/Ascend/cann/set_env.sh
cargo run --example vector_add -- 0
CANDLE_CANN_DEVICE=0 cargo test --test vector_add -- --ignored
CANDLE_CANN_DEVICE=0 cargo test --test shared_device -- --ignored
```

The example prints the visible device count and selected ordinal, uploads two vectors and verifies the result `[5.0, -2.0, 2.0, -3.0, 0.0]`. The vector test exercises invalid ordinals, zero-length vectors, unequal lengths and repeated additions on 257 elements. The shared device test keeps a buffer alive until process exit to exercise runtime teardown.

## Resource ownership

Choose one runtime owner per process. Candle uses `SharedDevice` and `SharedBuffer` to serialize CANN calls on a dedicated thread. Handles for the same ordinal share one context and stream. Each buffer keeps its device alive. Dropping the last handle waits for the device to reset. A later open can select another device. The thread finalizes CANN at normal process exit.

The standalone API lets the caller initialize a `Runtime` and open one `Device` at a time on that thread. Buffers borrow the device, and addition waits for stream completion before returning a new buffer. Empty vectors skip allocation and execution.

Drop all buffers before closing the device, then close the runtime. Explicit `close()` calls report teardown errors. Dropping the owners also attempts cleanup. If synchronization fails, stop using the session and exit the process. The wrapper retains potentially in-flight resources to prevent premature reuse.

## Host checks

This crate is excluded from the default Candle workspace build. Type checking and unit tests can run without a CANN installation.

```sh
cargo check --all-targets
cargo test --lib
cargo clippy --all-targets -- -D warnings
```
