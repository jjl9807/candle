#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use anyhow::Result;
use candle_core::{Device, Tensor};

fn main() -> Result<()> {
    let ordinal = match std::env::var("CANDLE_CANN_DEVICE") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(err) => return Err(err.into()),
    };
    let device = Device::new_ascend(ordinal)?;
    let x = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let y = Tensor::new(&[[0.5f32, 1., -1.], [1., 0., -0.5]], &Device::Cpu)?;
    let bias = Tensor::new(&[10f32, 20., 30.], &Device::Cpu)?;
    let expected = x.add(&y)?.broadcast_add(&bias)?.to_vec2::<f32>()?;

    let x = x.to_device(&device)?;
    let y = y.to_device(&device)?;
    let bias = bias.to_device(&device)?;
    let sum = x.add(&y)?;
    let output = sum.broadcast_add(&bias)?;
    assert!(sum.device().same_device(&device) && output.device().same_device(&device));
    let values = output.to_vec2::<f32>()?;
    assert_eq!(values, expected);
    println!("Ascend {ordinal} output {values:?}");
    Ok(())
}
