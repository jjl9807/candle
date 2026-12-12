use crate::error::{check, non_null};
use crate::memory::Allocation;
use crate::{ffi, Buffer, Device, Error, Result};
use std::ptr;

struct Descriptor<'a> {
    device: &'a Device<'a>,
    ptr: ffi::Handle,
    kind: Kind,
}

enum Kind {
    Tensor,
    Scalar,
    Executor,
}

impl Drop for Descriptor<'_> {
    fn drop(&mut self) {
        match self.kind {
            Kind::Tensor => self.device.cleanup("aclDestroyTensor", || unsafe {
                ffi::aclDestroyTensor(self.ptr)
            }),
            Kind::Scalar => self.device.cleanup("aclDestroyScalar", || unsafe {
                ffi::aclDestroyScalar(self.ptr)
            }),
            Kind::Executor => self.device.cleanup("aclDestroyAclOpExecutor", || unsafe {
                ffi::aclDestroyAclOpExecutor(self.ptr)
            }),
        }
    }
}

impl<'a> Buffer<'a> {
    fn tensor(&self, dims: &[i64; 1]) -> Result<Descriptor<'_>> {
        const STRIDE: [i64; 1] = [1];
        // Both shapes describe the same contiguous allocation. The metadata stays live through synchronization.
        let tensor = unsafe {
            ffi::aclCreateTensor(
                dims.as_ptr(),
                1,
                ffi::ACL_FLOAT,
                STRIDE.as_ptr(),
                0,
                ffi::ACL_FORMAT_ND,
                dims.as_ptr(),
                1,
                self.allocation.ptr,
            )
        };
        Ok(Descriptor {
            device: self.allocation.device,
            ptr: non_null("aclCreateTensor", tensor)?,
            kind: Kind::Tensor,
        })
    }

    /// Add equal-length vectors on one device and wait for the result.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        let device = self.allocation.device;
        if !ptr::eq(device, rhs.allocation.device) {
            return Err(Error::DeviceMismatch);
        }
        if self.len != rhs.len {
            return Err(Error::LengthMismatch {
                lhs: self.len,
                rhs: rhs.len,
            });
        }
        let dims = [i64::try_from(self.len).map_err(|_| Error::SizeOverflow)?];
        let output = Self::allocate(device, self.len)?;
        if self.len == 0 {
            return Ok(output);
        }

        {
            let lhs = self.tensor(&dims)?;
            let rhs = rhs.tensor(&dims)?;
            let out = output.tensor(&dims)?;
            let mut value = 1.0f32;
            let alpha = Descriptor {
                device,
                ptr: non_null("aclCreateScalar", unsafe {
                    ffi::aclCreateScalar(ptr::from_mut(&mut value).cast(), ffi::ACL_FLOAT)
                })?,
                kind: Kind::Scalar,
            };

            let mut bytes = 0;
            let mut executor = ptr::null_mut();
            // The three descriptors have identical lengths. The output has its own allocation.
            check("aclnnAddGetWorkspaceSize", unsafe {
                ffi::aclnnAddGetWorkspaceSize(
                    lhs.ptr,
                    rhs.ptr,
                    alpha.ptr,
                    out.ptr,
                    &mut bytes,
                    &mut executor,
                )
            })?;
            non_null("aclnnAddGetWorkspaceSize", executor)?;
            // Take explicit ownership before workspace allocation, which can fail before the second call.
            check("aclSetAclOpExecutorRepeatable", unsafe {
                ffi::aclSetAclOpExecutorRepeatable(executor)
            })?;
            let executor = Descriptor {
                device,
                ptr: executor,
                kind: Kind::Executor,
            };
            let workspace = Allocation::new(
                device,
                usize::try_from(bytes).map_err(|_| Error::SizeOverflow)?,
            )?;
            // Even a failed submission can have queued work. Synchronize before any guard goes out of scope.
            let submission = check("aclnnAdd", unsafe {
                ffi::aclnnAdd(workspace.ptr, bytes, executor.ptr, device.stream)
            });
            let completion = device.synchronize();
            submission?;
            completion?;
        }
        Ok(output)
    }
}
