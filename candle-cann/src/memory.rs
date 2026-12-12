use crate::error::{check, non_null};
use crate::{ffi, Device, Error, Result};
use std::{mem, ptr};

/// Owns a device allocation. Empty buffers and zero-byte workspaces carry a null pointer.
pub(crate) struct Allocation<'a> {
    pub(crate) device: &'a Device<'a>,
    pub(crate) ptr: ffi::Handle,
}

impl<'a> Allocation<'a> {
    pub(crate) fn new(device: &'a Device<'a>, bytes: usize) -> Result<Self> {
        device.bind()?;
        let mut ptr = ptr::null_mut();
        if bytes != 0 {
            check("aclrtMalloc", unsafe {
                ffi::aclrtMalloc(&mut ptr, bytes, ffi::ACL_MEM_MALLOC_NORMAL_ONLY)
            })?;
            non_null("aclrtMalloc", ptr)?;
        }
        Ok(Self { device, ptr })
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.device
                .cleanup("aclrtFree", || unsafe { ffi::aclrtFree(self.ptr) });
        }
    }
}

/// A contiguous, one-dimensional f32 vector in device memory.
pub struct Buffer<'a> {
    pub(crate) allocation: Allocation<'a>,
    pub(crate) len: usize,
}

fn byte_count(len: usize) -> Result<usize> {
    len.checked_mul(mem::size_of::<f32>())
        .ok_or(Error::SizeOverflow)
}

impl Device<'_> {
    /// Copy a slice to device memory before returning.
    pub fn upload(&self, values: &[f32]) -> Result<Buffer<'_>> {
        let buffer = Buffer::allocate(self, values.len())?;
        if !values.is_empty() {
            let size = mem::size_of_val(values);
            // The allocation matches the slice byte length and aclrtMemcpy is synchronous.
            check("aclrtMemcpy(H2D)", unsafe {
                ffi::aclrtMemcpy(
                    buffer.allocation.ptr,
                    size,
                    values.as_ptr().cast(),
                    size,
                    ffi::ACL_MEMCPY_HOST_TO_DEVICE,
                )
            })?;
        }
        Ok(buffer)
    }
}

impl<'a> Buffer<'a> {
    pub(crate) fn allocate(device: &'a Device<'a>, len: usize) -> Result<Self> {
        let allocation = Allocation::new(device, byte_count(len)?)?;
        Ok(Self { allocation, len })
    }

    /// Read the entire vector into host memory.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.allocation.device.bind()?;
        let mut values = vec![0f32; self.len];
        if self.len != 0 {
            let size = byte_count(self.len)?;
            // Each public producer initializes all elements and synchronizes before returning.
            check("aclrtMemcpy(D2H)", unsafe {
                ffi::aclrtMemcpy(
                    values.as_mut_ptr().cast(),
                    size,
                    self.allocation.ptr,
                    size,
                    ffi::ACL_MEMCPY_DEVICE_TO_HOST,
                )
            })?;
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_vector_size() {
        assert_eq!(byte_count(0), Ok(0));
        assert_eq!(byte_count(257), Ok(1028));
        assert_eq!(byte_count(usize::MAX / 4 + 1), Err(Error::SizeOverflow));
    }
}
