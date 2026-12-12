//! Synchronous, single-threaded CANN execution for contiguous f32 vectors.

mod device;
mod error;
mod ffi;
mod memory;
mod ops;

pub use device::{Device, Runtime};
pub use error::{Error, Result};
pub use memory::Buffer;
