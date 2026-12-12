//! Subset of acl/acl_rt.h, aclnn/acl_meta.h and aclnnop/aclnn_add.h used by this crate.

use std::ffi::{c_char, c_void};

pub type Handle = *mut c_void;
pub const ACL_FLOAT: i32 = 0;
pub const ACL_FORMAT_ND: i32 = 2;
pub const ACL_MEM_MALLOC_NORMAL_ONLY: i32 = 2;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

#[cfg_attr(not(test), link(name = "ascendcl"))]
unsafe extern "C" {
    pub fn aclInit(config: *const c_char) -> i32;
    pub fn aclFinalize() -> i32;
    pub fn aclrtGetDeviceCount(count: *mut u32) -> i32;
    pub fn aclrtSetDevice(id: i32) -> i32;
    pub fn aclrtResetDevice(id: i32) -> i32;
    pub fn aclrtCreateContext(context: *mut Handle, id: i32) -> i32;
    pub fn aclrtSetCurrentContext(context: Handle) -> i32;
    pub fn aclrtDestroyContext(context: Handle) -> i32;
    pub fn aclrtCreateStream(stream: *mut Handle) -> i32;
    pub fn aclrtSynchronizeStream(stream: Handle) -> i32;
    pub fn aclrtDestroyStream(stream: Handle) -> i32;
    pub fn aclrtMalloc(ptr: *mut Handle, size: usize, policy: i32) -> i32;
    pub fn aclrtFree(ptr: Handle) -> i32;
    pub fn aclrtMemset(dst: Handle, capacity: usize, value: i32, size: usize) -> i32;
    pub fn aclrtMemcpy(
        dst: Handle,
        capacity: usize,
        src: *const c_void,
        size: usize,
        kind: i32,
    ) -> i32;
}

#[cfg_attr(not(test), link(name = "nnopbase"))]
unsafe extern "C" {
    pub fn aclCreateTensor(
        dims: *const i64,
        rank: u64,
        dtype: i32,
        strides: *const i64,
        offset: i64,
        format: i32,
        storage_dims: *const i64,
        storage_rank: u64,
        data: Handle,
    ) -> Handle;
    pub fn aclDestroyTensor(tensor: *const c_void) -> i32;
    pub fn aclCreateScalar(value: Handle, dtype: i32) -> Handle;
    pub fn aclDestroyScalar(scalar: *const c_void) -> i32;
    pub fn aclSetAclOpExecutorRepeatable(executor: Handle) -> i32;
    pub fn aclDestroyAclOpExecutor(executor: Handle) -> i32;
}

#[cfg_attr(not(test), link(name = "opapi"))]
unsafe extern "C" {
    pub fn aclnnAddGetWorkspaceSize(
        lhs: *const c_void,
        rhs: *const c_void,
        alpha: *const c_void,
        out: Handle,
        bytes: *mut u64,
        executor: *mut Handle,
    ) -> i32;
    pub fn aclnnAdd(workspace: Handle, bytes: u64, executor: Handle, stream: Handle) -> i32;
}
