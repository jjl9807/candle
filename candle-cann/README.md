# candle-cann

This crate wraps CANN for Candle's optional Ascend backend. It also provides a standalone example that adds two contiguous, equal-length `f32` vectors with `aclnnAdd`.

## Run on an Ascend device

Install the CANN toolkit, matching operator package and driver. Use an account with access to a device. The build script looks for libraries under `$ASCEND_HOME_PATH/lib64`. The native linker needs `libascendcl`, `libnnopbase` and `libopapi`.

### Candle tensors

From the repository root, enable the `ascend` feature of `candle-core` and run the device test explicitly. Adjust the installation path and visible device ordinal as needed.

```sh
source /usr/local/Ascend/cann/set_env.sh
CANDLE_CANN_DEVICE=0 cargo test -p candle-core --features ascend --test ascend_tests -- --ignored
```

On AArch64 hosts with FP16 arithmetic, the `gemm-f16` dependency may require `RUSTFLAGS="-C target-feature=+fp16"` to compile. The Ascend storage backend currently accepts `F32` tensors only.

```rust
use candle_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let npu = Device::new_ascend(0)?;
    let cpu = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
    let input = cpu.to_device(&npu)?;
    let copy = input.copy()?;
    copy.get(1)?.zero_set()?;
    assert_eq!(copy.to_device(&Device::Cpu)?.to_vec2::<f32>()?, [[1., 2.], [0., 0.]]);
    assert_eq!(input.to_vec2::<f32>()?, [[1., 2.], [3., 4.]]);
    Ok(())
}
```

Uploads, reads, `Tensor::zeros`, contiguous `zero_set` and device-to-device `copy` are supported. Transfers and copies preserve offsets and strides by copying the entire backing allocation. Arithmetic including `Tensor::add`, general strided copies, nonzero fills, random generation and quantization return errors. The default build requires no CANN installation.

### Standalone vector addition

Run the following from the `candle-cann` directory.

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
