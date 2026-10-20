//! `azul-eval <model-file> <shard>...`
//!
//! Losses and top move accuracy of a trained network on each shard, for
//! instance on moves of human players it never trained on.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use azul_encoding::{Sample, read_samples};
use azul_nn::{Batch, ModelConfig, NetworkEvaluator, default_device, evaluate, policy_accuracy};

const BATCH_SIZE: usize = 512;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [model, shards @ ..] = arguments.as_slice() else {
        bail!("usage: azul-eval <model-file> <shard>...");
    };
    if shards.is_empty() {
        bail!("usage: azul-eval <model-file> <shard>...");
    }
    let device = default_device();
    let evaluator =
        NetworkEvaluator::load(Path::new(model), ModelConfig::default(), device.clone())?;
    for shard in shards {
        let samples = load(&PathBuf::from(shard))?;
        report(shard, &samples, &evaluator, &device);
    }
    Ok(())
}

fn load(path: &Path) -> Result<Vec<Sample>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    read_samples(BufReader::new(file)).with_context(|| format!("bad shard {}", path.display()))
}

/// Sample-weighted means over consecutive batches.
fn report(
    name: &str,
    samples: &[Sample],
    evaluator: &NetworkEvaluator,
    device: &burn::prelude::Device,
) {
    let network = evaluator.network();
    let (mut policy, mut value, mut accuracy) = (0.0, 0.0, 0.0);
    for chunk in samples.chunks(BATCH_SIZE) {
        let weight = chunk.len() as f64;
        let losses = evaluate(network, Batch::new(chunk, device));
        policy += f64::from(losses.policy) * weight;
        value += f64::from(losses.value) * weight;
        accuracy += f64::from(policy_accuracy(network, Batch::new(chunk, device))) * weight;
    }
    let count = samples.len().max(1) as f64;
    println!(
        "{name}: {} samples, policy {:.3}, value {:.4}, top move {:.1} %",
        samples.len(),
        policy / count,
        value / count,
        100.0 * accuracy / count
    );
}
