use crate::error::{check, non_null};
use crate::memory::Allocation;
use crate::{ffi, Buffer, Device, Error, Result, TensorLayout};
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
    fn tensor<'b>(
        &'b self,
        layout: &'b TensorLayout,
        storage_dims: &'b [i64; 1],
    ) -> Result<Descriptor<'b>> {
        // Represent scalars as one-element vectors for the elementwise kernel.
        let (dims, strides): (&[i64], &[i64]) = if layout.dims.is_empty() {
            (&[1], &[1])
        } else {
            (&layout.dims, &layout.strides)
        };
        // The validated offset is relative to the allocation base. The descriptor borrows the buffer and its metadata through synchronization.
        let tensor = unsafe {
            ffi::aclCreateTensor(
                dims.as_ptr(),
                dims.len() as u64,
                ffi::ACL_FLOAT,
                strides.as_ptr(),
                layout.offset,
                ffi::ACL_FORMAT_ND,
                storage_dims.as_ptr(),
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
        if self.len != rhs.len {
            return Err(Error::LengthMismatch {
                lhs: self.len,
                rhs: rhs.len,
            });
        }
        let layout = TensorLayout::new(&[self.len], &[1], 0)?;
        self.add_views(rhs, &layout, &layout)
    }

    pub(crate) fn add_views(
        &self,
        rhs: &Self,
        lhs_layout: &TensorLayout,
        rhs_layout: &TensorLayout,
    ) -> Result<Self> {
        let device = self.allocation.device;
        if !ptr::eq(device, rhs.allocation.device) {
            return Err(Error::DeviceMismatch);
        }
        if lhs_layout.dims != rhs_layout.dims {
            return Err(Error::InvalidLayout("add expects equal view shapes"));
        }
        let lhs_storage = lhs_layout.storage_dims(self.len)?;
        let rhs_storage = rhs_layout.storage_dims(rhs.len)?;
        let (out_layout, len) = lhs_layout.contiguous()?;
        let output = Self::allocate(device, len)?;
        if len == 0 {
            return Ok(output);
        }

        {
            let out_storage = out_layout.storage_dims(len)?;
            let lhs = self.tensor(lhs_layout, &lhs_storage)?;
            let rhs = rhs.tensor(rhs_layout, &rhs_storage)?;
            let out = output.tensor(&out_layout, &out_storage)?;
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
            // Both inputs have the output's logical shape, independent of their physical storage lengths.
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
