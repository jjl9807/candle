pub(crate) mod conv;
pub(crate) mod norm;
pub(crate) mod softmax;

use candle::{Device, Result};

pub(crate) trait BenchDevice {
    fn sync(&self) -> Result<()>;

    fn bench_name<S: Into<String>>(&self, name: S) -> String;
}

impl BenchDevice for Device {
    fn sync(&self) -> Result<()> {
        self.synchronize()
    }

    fn bench_name<S: Into<String>>(&self, name: S) -> String {
        let backend = if self.is_cpu() && cfg!(feature = "accelerate") {
            "accelerate"
        } else if self.is_cpu() && cfg!(feature = "mkl") {
            "mkl"
        } else {
            self.backend_name()
        };
        format!("{backend}_{}", name.into())
    }
}

struct BenchDeviceHandler {
    devices: Vec<Device>,
}

impl BenchDeviceHandler {
    pub fn new() -> Result<Self> {
        let mut devices = Vec::new();
        if cfg!(feature = "metal") {
            devices.push(Device::new_metal(0)?);
        } else if cfg!(feature = "cuda") {
            devices.push(Device::new_cuda(0)?);
        } else {
            devices.push(Device::Cpu);
        }
        Ok(Self { devices })
    }
}
