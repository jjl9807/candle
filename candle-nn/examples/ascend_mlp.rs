//! Compare a two-layer MLP on CPU and Ascend with synthetic inputs or local MNIST data.

#[path = "ascend_mlp/mnist.rs"]
mod mnist;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;
#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use anyhow::{ensure, Result};
use candle::{DType, Device, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder};
use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::path::PathBuf;

/// Run the synthetic checks by default, or train and evaluate a two-layer MNIST model.
#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Train on the CPU with the uncompressed MNIST training files and save F32 safetensors.
    Train { data: PathBuf, weights: PathBuf },
    /// Compare CPU and Ascend on the complete MNIST test split using the same weights.
    Eval {
        data: PathBuf,
        weights: PathBuf,
        /// Write row-major, little-endian F32 scores to cpu.f32 and ascend.f32 in this directory.
        #[arg(long)]
        save_logits: Option<PathBuf>,
    },
}

struct Mlp {
    ln1: Linear,
    ln2: Linear,
}

impl Mlp {
    fn new(vs: VarBuilder, inputs: usize, hidden: usize, labels: usize) -> candle::Result<Self> {
        let ln1 = linear(inputs, hidden, vs.pp("ln1"))?;
        let ln2 = linear(hidden, labels, vs.pp("ln2"))?;
        Ok(Self { ln1, ln2 })
    }

    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        let xs = self.ln1.forward(xs)?;
        let xs = xs.relu()?;
        self.ln2.forward(&xs)
    }
}

struct Inputs {
    x: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
}

impl Inputs {
    fn small() -> candle::Result<Self> {
        let cpu = &Device::Cpu;
        Ok(Self {
            x: Tensor::new(&[[1f32, 2., -1.], [0., -1., 2.]], cpu)?,
            w1: Tensor::new(
                &[[1f32, 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., -1., 1.]],
                cpu,
            )?,
            b1: Tensor::new(&[0f32, 1., -1., 1.], cpu)?,
            w2: Tensor::new(&[[1f32, 2., -1., 1.], [0., 1., 1., -1.]], cpu)?,
            b2: Tensor::new(&[-1f32, 2.], cpu)?,
        })
    }

    fn mnist(value: fn(usize, usize) -> f32) -> candle::Result<Self> {
        let tensor = |dims: &[usize], seed| {
            let values = (0..dims.iter().product()).map(|i| value(i, seed)).collect();
            Tensor::from_vec(values, dims, &Device::Cpu)
        };
        Ok(Self {
            w1: tensor(&[100, 784], 1)?,
            b1: tensor(&[100], 2)?,
            w2: tensor(&[10, 100], 3)?,
            b2: tensor(&[10], 4)?,
            x: tensor(&[2, 784], 5)?,
        })
    }

    fn run(&self, device: &Device) -> Result<Vec<Vec<f32>>> {
        let (batch, inputs) = self.x.dims2()?;
        let hidden = self.b1.dims1()?;
        let labels = self.b2.dims1()?;
        let params = HashMap::from([
            ("ln1.weight".into(), self.w1.clone()),
            ("ln1.bias".into(), self.b1.clone()),
            ("ln2.weight".into(), self.w2.clone()),
            ("ln2.bias".into(), self.b2.clone()),
        ]);
        let vs = VarBuilder::from_tensors(params, DType::F32, device);
        let model = Mlp::new(vs, inputs, hidden, labels)?;
        let x = self.x.to_device(device)?;
        let output = model.forward(&x)?;
        ensure!(
            output.device().same_device(device),
            "output changed devices"
        );
        ensure!(output.dims2()? == (batch, labels) && output.dtype() == DType::F32);
        let values = output.to_vec2::<f32>()?;
        ensure!(
            values.iter().flatten().all(|v| v.is_finite()),
            "non-finite MLP output"
        );
        Ok(values)
    }
}

fn integer(i: usize, seed: usize) -> f32 {
    ((17 * i + seed) % 13) as f32 - 6.
}

fn check_fractional(device: &Device) -> Result<()> {
    let inputs =
        Inputs::mnist(|i, seed| ((((17 + seed) * i + 11 * seed) % 101) as f32 - 50.) / 503.)?;
    let reference = inputs.run(&Device::Cpu)?;
    let output = inputs.run(device)?;
    compare_logits("Fractional", &reference, &output)
}

fn compare_logits(name: &str, reference: &[Vec<f32>], output: &[Vec<f32>]) -> Result<()> {
    const ATOL: f32 = 1e-5;
    const RTOL: f32 = 1e-4;
    ensure!(
        reference.len() == output.len()
            && reference
                .iter()
                .zip(output)
                .all(|(a, b)| a.len() == b.len()),
        "mismatched {name} output shapes"
    );
    let (mut max_abs, mut max_rel) = (0f32, 0f32);
    for (i, (&cpu, &npu)) in reference
        .iter()
        .flatten()
        .zip(output.iter().flatten())
        .enumerate()
    {
        let diff = (npu - cpu).abs();
        ensure!(
            diff <= ATOL + RTOL * cpu.abs(),
            "output {i} differs between CPU ({cpu}) and Ascend ({npu})"
        );
        max_abs = max_abs.max(diff);
        if cpu != 0. {
            max_rel = max_rel.max(diff / cpu.abs());
        }
    }
    println!("{name} MLP max_abs={max_abs:e} max_rel={max_rel:e} atol={ATOL:e} rtol={RTOL:e}");
    Ok(())
}

fn main() -> Result<()> {
    match Args::parse().command {
        Some(Command::Train { data, weights }) => mnist::train(&data, &weights),
        Some(Command::Eval {
            data,
            weights,
            save_logits,
        }) => mnist::eval(&data, &weights, save_logits.as_deref()),
        None => synthetic(),
    }
}

fn ordinal() -> Result<usize> {
    match std::env::var("CANDLE_CANN_DEVICE") {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(err) => Err(err.into()),
    }
}

fn synthetic() -> Result<()> {
    let ordinal = ordinal()?;
    let device = Device::new_ascend(ordinal)?;
    for (name, inputs) in [
        ("Small", Inputs::small()?),
        ("MNIST", Inputs::mnist(integer)?),
    ] {
        let reference = inputs.run(&Device::Cpu)?;
        let values = inputs.run(&device)?;
        assert_eq!(values, reference);
        println!("{name} MLP on Ascend {ordinal} {values:?}");
    }
    check_fractional(&device)
}

#[cfg(feature = "ascend")]
#[test]
#[ignore = "requires CANN and an accessible Ascend device"]
fn ascend_forward() -> Result<()> {
    synthetic()
}

#[test]
fn logits_require_matching_shapes_and_values() -> Result<()> {
    let reference = [vec![0., 10.]];
    compare_logits("test", &reference, &[vec![1e-6, 10.0005]])?;
    assert!(compare_logits("test", &reference, &[]).is_err());
    assert!(compare_logits("test", &reference, &[vec![0.]]).is_err());
    assert!(compare_logits("test", &reference, &[vec![1e-4, 10.]]).is_err());
    Ok(())
}

#[test]
fn cpu_reference() -> Result<()> {
    assert_eq!(Inputs::small()?.run(&Device::Cpu)?, [[6., 5.], [2., -1.]]);
    assert_eq!(
        Inputs::mnist(integer)?.run(&Device::Cpu)?,
        [
            [
                -185172., -175483., 179291., 182727., 29240., 38929., 393690., 397139., -4076.,
                -399584.
            ],
            [
                186296., 31093., 34490., 389771., 400656., 4277., -397627., -394230., -38936.,
                -28064.
            ],
        ]
    );
    Ok(())
}
