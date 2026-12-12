//! Single-device, synchronous Ascend storage backed by CANN.

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{
    CpuStorage, CpuStorageRef, DType, DeviceLocation, Error, Layout, Result, Shape, WithDType,
};
use candle_cann::{SharedBuffer, SharedDevice, TensorLayout};

#[derive(Debug, Clone)]
pub struct AscendDevice(SharedDevice);

#[derive(Debug)]
pub struct AscendStorage {
    device: AscendDevice,
    buffer: SharedBuffer,
}

fn view(layout: &Layout) -> Result<TensorLayout> {
    Ok(TensorLayout::new(
        layout.dims(),
        layout.stride(),
        layout.start_offset(),
    )?)
}

impl AscendDevice {
    fn storage(&self, buffer: SharedBuffer) -> AscendStorage {
        AscendStorage {
            device: self.clone(),
            buffer,
        }
    }
}

impl BackendDevice for AscendDevice {
    type Storage = AscendStorage;

    fn new(ordinal: usize) -> Result<Self> {
        Ok(Self(SharedDevice::open(ordinal.try_into()?)?))
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Ascend {
            npu_id: self.0.ordinal() as usize,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        // All live handles for an ordinal share the same CANN context and stream.
        self.0.ordinal() == rhs.0.ordinal()
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        if dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(dtype, "ascend-zeros").bt());
        }
        let len = shape
            .dims()
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or(candle_cann::Error::SizeOverflow)?;
        Ok(self.storage(self.0.zeros(len)?))
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        // Keep the wrapper's guarantee that every publicly readable buffer is initialized.
        self.zeros_impl(shape, dtype)
    }

    fn storage_from_slice<T: WithDType>(&self, values: &[T]) -> Result<Self::Storage> {
        match T::cpu_storage_ref(values) {
            CpuStorageRef::F32(values) => Ok(self.storage(self.0.upload(values.to_vec())?)),
            _ => Err(Error::UnsupportedDTypeForOp(T::DTYPE, "ascend-upload").bt()),
        }
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        match storage {
            CpuStorage::F32(values) => self.storage_from_slice(values),
            _ => Err(Error::UnsupportedDTypeForOp(storage.dtype(), "ascend-upload").bt()),
        }
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        match storage {
            CpuStorage::F32(values) => Ok(self.storage(self.0.upload(values)?)),
            _ => Err(Error::UnsupportedDTypeForOp(storage.dtype(), "ascend-upload").bt()),
        }
    }

    fn synchronize(&self) -> Result<()> {
        Ok(self.0.synchronize()?)
    }
    fn rand_uniform(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(Error::UnsupportedAscendOp("rand_uniform").bt())
    }

    fn rand_normal(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(Error::UnsupportedAscendOp("rand_normal").bt())
    }

    fn set_seed(&self, _: u64) -> Result<()> {
        Err(Error::UnsupportedAscendOp("set_seed").bt())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Err(Error::UnsupportedAscendOp("get_current_seed").bt())
    }
}

impl BackendStorage for AscendStorage {
    type Device = AscendDevice;

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        // Tensor::copy keeps the original offset and strides, so copy the entire backing allocation.
        Ok(self.device.storage(self.buffer.try_clone()?))
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        Ok(CpuStorage::F32(self.buffer.to_vec()?))
    }

    fn affine(&self, _: &Layout, _: f64, _: f64) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("affine").bt())
    }

    fn powf(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("powf").bt())
    }

    fn elu(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("elu").bt())
    }

    fn reduce_op(&self, op: ReduceOp, _: &Layout, _: &[usize]) -> Result<Self> {
        Err(Error::UnsupportedAscendOp(op.name()).bt())
    }

    fn cmp(&self, _: CmpOp, _: &Self, _: &Layout, _: &Layout) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("cmp").bt())
    }

    fn to_dtype(&self, _: &Layout, _: DType) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("to_dtype").bt())
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if B::KERNEL != crate::op::Relu::KERNEL {
            return Err(Error::UnsupportedAscendOp(B::NAME).bt());
        }
        Ok(self.device.storage(self.buffer.relu(view(layout)?)?))
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if B::KERNEL != crate::op::Add::KERNEL {
            return Err(Error::UnsupportedAscendOp(B::NAME).bt());
        }
        let buffer = self.buffer.add(&rhs.buffer, view(lhs_l)?, view(rhs_l)?)?;
        Ok(self.device.storage(buffer))
    }

    fn where_cond(&self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("where_cond").bt())
    }

    fn conv1d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("conv1d").bt())
    }

    fn conv_transpose1d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("conv_transpose1d").bt())
    }

    fn conv2d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("conv2d").bt())
    }

    fn conv_transpose2d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("conv_transpose2d").bt())
    }

    fn avg_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("avg_pool2d").bt())
    }

    fn max_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("max_pool2d").bt())
    }

    fn upsample_nearest1d(&self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("upsample_nearest1d").bt())
    }

    fn upsample_nearest2d(&self, _: &Layout, _: usize, _: usize) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("upsample_nearest2d").bt())
    }

    fn upsample_bilinear2d(
        &self,
        _: &Layout,
        _: usize,
        _: usize,
        _: bool,
        _: Option<f64>,
        _: Option<f64>,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("upsample_bilinear2d").bt())
    }

    fn gather(&self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("gather").bt())
    }

    fn scatter_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::UnsupportedAscendOp("scatter_set").bt())
    }

    fn scatter_add_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::UnsupportedAscendOp("scatter_add_set").bt())
    }

    fn index_select(&self, _: &Self, _: &Layout, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("index_select").bt())
    }

    fn index_add(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<Self> {
        Err(Error::UnsupportedAscendOp("index_add").bt())
    }

    fn matmul(
        &self,
        rhs: &Self,
        (batch, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if batch != 1 || lhs_l.dims() != [m, k] || rhs_l.dims() != [k, n] {
            return Err(Error::UnsupportedAscendOp("batched matmul").bt());
        }
        let buffer = self
            .buffer
            .matmul(&rhs.buffer, view(lhs_l)?, view(rhs_l)?)?;
        Ok(self.device.storage(buffer))
    }

    fn copy_strided_src(&self, _: &mut Self, _: usize, _: &Layout) -> Result<()> {
        Err(Error::UnsupportedAscendOp("copy_strided_src").bt())
    }

    #[allow(clippy::too_many_arguments)]
    fn copy2d(
        &self,
        _: &mut Self,
        _d1: usize,
        _d2: usize,
        _src_stride1: usize,
        _dst_stride1: usize,
        _src_offset: usize,
        _dst_offset: usize,
    ) -> Result<()> {
        Err(Error::UnsupportedAscendOp("copy2d").bt())
    }

    fn const_set(&mut self, value: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        if !matches!(value, crate::scalar::Scalar::F32(v) if v.to_bits() == 0) {
            return Err(Error::UnsupportedAscendOp("const_set").bt());
        }
        let (start, end) = layout
            .contiguous_offsets()
            .ok_or(Error::RequiresContiguous { op: "zero_set" })?;
        Ok(self.buffer.zero_range(start..end)?)
    }
}
