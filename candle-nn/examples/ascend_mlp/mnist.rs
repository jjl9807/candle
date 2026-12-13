use super::{ordinal, Inputs, Mlp};
use anyhow::{ensure, Context, Result};
use candle::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use std::fs;
use std::path::Path;

const PIXELS: usize = 28 * 28;
const HIDDEN: usize = 100;
const CLASSES: usize = 10;

// Load only the requested split so the inference host needs just the two test files.
fn read_idx(path: &Path, header: &[u32], len: usize) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let prefix: Vec<_> = header.iter().flat_map(|v| v.to_be_bytes()).collect();
    ensure!(
        bytes.len() == prefix.len() + len && bytes.starts_with(&prefix),
        "invalid IDX header or length in {}",
        path.display()
    );
    Ok(bytes[prefix.len()..].to_vec())
}

fn load_split(dir: &Path, split: &str, count: usize) -> Result<(Tensor, Vec<u8>)> {
    let images = read_idx(
        &dir.join(format!("{split}-images-idx3-ubyte")),
        &[2051, count as u32, 28, 28],
        count * PIXELS,
    )?;
    let labels = read_idx(
        &dir.join(format!("{split}-labels-idx1-ubyte")),
        &[2049, count as u32],
        count,
    )?;
    ensure!(labels.iter().all(|&y| y < CLASSES as u8), "invalid label");
    let pixels = images.into_iter().map(|v| v as f32 / 255.).collect();
    Ok((
        Tensor::from_vec(pixels, (count, PIXELS), &Device::Cpu)?,
        labels,
    ))
}

pub(super) fn train(data: &Path, weights: &Path) -> Result<()> {
    const COUNT: usize = 60_000;
    const BATCH: usize = 250;
    let (images, labels) = load_split(data, "train", COUNT)?;
    let labels = Tensor::from_vec(labels, COUNT, &Device::Cpu)?.to_dtype(DType::U32)?;
    let mut vars = VarMap::new();
    let vs = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
    let model = Mlp::new(vs, PIXELS, HIDDEN, CLASSES)?;

    // Seed both initialization and shuffling so the saved model can be reproduced.
    let mut rng = StdRng::seed_from_u64(42);
    for (name, rows, cols) in [("ln1", HIDDEN, PIXELS), ("ln2", CLASSES, HIDDEN)] {
        let scale = (2. / cols as f32).sqrt();
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| rng.sample::<f32, _>(rand_distr::StandardNormal) * scale)
            .collect();
        vars.set_one(
            format!("{name}.weight"),
            Tensor::from_vec(w, (rows, cols), &Device::Cpu)?,
        )?;
        vars.set_one(
            format!("{name}.bias"),
            Tensor::zeros(rows, DType::F32, &Device::Cpu)?,
        )?;
    }
    let mut optimizer = AdamW::new(
        vars.all_vars(),
        ParamsAdamW {
            lr: 0.002,
            ..Default::default()
        },
    )?;
    let mut order: Vec<_> = (0..COUNT as u32).collect();
    for epoch in 1..=12 {
        order.shuffle(&mut rng);
        let mut total = 0.;
        for ids in order.chunks(BATCH) {
            let index = Tensor::from_slice(ids, ids.len(), &Device::Cpu)?;
            let logits = model.forward(&images.index_select(&index, 0)?)?;
            let loss = loss::cross_entropy(&logits, &labels.index_select(&index, 0)?)?;
            total += loss.to_scalar::<f32>()? * ids.len() as f32;
            optimizer.backward_step(&loss)?;
        }
        ensure!(total.is_finite(), "non-finite loss at epoch {epoch}");
        println!("CPU epoch {epoch:2} mean loss {:.6}", total / COUNT as f32);
    }
    vars.save(weights)?;
    println!("Saved weights to {}", weights.display());
    Ok(())
}

fn prediction(row: &[f32]) -> usize {
    (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

pub(super) fn eval(data: &Path, weights: &Path, save_logits: Option<&Path>) -> Result<()> {
    let (x, labels) = load_split(data, "t10k", 10_000)?;
    let mut params = candle::safetensors::load(weights, &Device::Cpu)?;
    let mut get = |name: &str, dims: &[usize]| -> Result<Tensor> {
        let t = params
            .remove(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dims() == dims && t.dtype() == DType::F32,
            "invalid {name}"
        );
        Ok(t)
    };
    let inputs = Inputs {
        x,
        w1: get("ln1.weight", &[HIDDEN, PIXELS])?,
        b1: get("ln1.bias", &[HIDDEN])?,
        w2: get("ln2.weight", &[CLASSES, HIDDEN])?,
        b2: get("ln2.bias", &[CLASSES])?,
    };
    let cpu = inputs.run(&Device::Cpu)?;
    let device = Device::new_ascend(ordinal()?)?;
    let ascend = inputs.run(&device)?;
    if let Some(dir) = save_logits {
        fs::create_dir_all(dir)?;
        for (name, rows) in [("cpu.f32", &cpu), ("ascend.f32", &ascend)] {
            let bytes: Vec<_> = rows
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            fs::write(dir.join(name), bytes)?;
        }
    }

    check_predictions(&labels, &cpu, &ascend)
}

fn check_predictions(labels: &[u8], cpu: &[Vec<f32>], ascend: &[Vec<f32>]) -> Result<()> {
    ensure!(
        !labels.is_empty() && labels.len() == cpu.len(),
        "invalid label count"
    );
    super::compare_logits("MNIST", cpu, ascend)?;
    let mut cpu_correct = 0;
    let mut ascend_correct = 0;
    let mut mismatches = 0;
    for ((a, b), &label) in cpu.iter().zip(ascend).zip(labels) {
        let (a, b) = (prediction(a), prediction(b));
        cpu_correct += usize::from(a == label as usize);
        ascend_correct += usize::from(b == label as usize);
        mismatches += usize::from(a != b);
    }
    let n = labels.len();
    for (name, hits) in [("CPU", cpu_correct), ("Ascend", ascend_correct)] {
        println!(
            "{name} accuracy {hits}/{n} ({:.2}%)",
            100. * hits as f64 / n as f64
        );
    }
    println!("Prediction mismatches {mismatches}/{n}");
    ensure!(mismatches == 0, "predicted labels differ");
    Ok(())
}

#[test]
fn same_accuracy_can_hide_different_predictions() {
    let cpu = [vec![1., 0.999999], vec![0.999999, 1.]];
    let swapped = [cpu[1].clone(), cpu[0].clone()];
    assert!(check_predictions(&[0, 0], &cpu, &cpu).is_ok());
    assert!(check_predictions(&[0, 0], &cpu, &swapped).is_err());
}
