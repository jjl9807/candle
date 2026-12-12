# candle-cann

This standalone Rust crate runs synchronous vector addition through CANN. It accepts equal-length, contiguous `f32` vectors on a single device. The example uses AscendCL for device operations and `aclnnAdd` for computation. Candle's `Tensor` API does not yet expose this backend.

## Run on an Ascend device

Install the CANN toolkit, matching operator package and driver. Use an account with access to a device. The build script looks for libraries under `$ASCEND_HOME_PATH/lib64`. The native linker needs `libascendcl`, `libnnopbase` and `libopapi`.

Run the following from this directory, adjusting the CANN installation path and visible device ordinal as needed.

```sh
source /usr/local/Ascend/cann/set_env.sh
cargo run --example vector_add -- 0
CANDLE_CANN_DEVICE=0 cargo test --test vector_add -- --ignored
```

The example prints the visible device count and selected ordinal, uploads two vectors and verifies the result `[5.0, -2.0, 2.0, -3.0, 0.0]`. The integration test also exercises invalid ordinals, zero-length vectors, unequal lengths and repeated additions on 257 elements.

## Resource ownership

Initialize one `Runtime` per process. Open one `Device` at a time on that thread. Each device owns an explicit context and stream. Buffers borrow the device, and addition waits for stream completion before returning a new buffer. Empty vectors skip allocation and execution.

Drop all buffers before closing the device, then close the runtime. Explicit `close()` calls report teardown errors. Dropping the owners also attempts cleanup. If synchronization fails, stop using the session and exit the process. The wrapper retains potentially in-flight resources to prevent premature reuse.

## Host checks

This crate is excluded from the default Candle workspace build. Type checking and unit tests can run without a CANN installation.

```sh
cargo check --all-targets
cargo test --lib
cargo clippy --all-targets -- -D warnings
```
