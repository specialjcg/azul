//! `azul-train <shard-dir> <model-file> [epochs [init-model]]`
//!
//! Trains the network on every shard of `<shard-dir>`, from `init-model`'s
//! weights if given, else from scratch. Whole shards are held out for
//! validation, and keeps the weights of the epoch with the
//! lowest validation loss.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_encoding::{Sample, read_samples};
use azul_nn::{
    AzulNet, Batch, Losses, ModelConfig, TrainConfig, Trainer, default_device, evaluate,
};
use burn::module::Module;
use burn::prelude::Device;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

const BATCH_SIZE: usize = 512;
/// One shard in this many is held out for validation.
const VALIDATION_EVERY: usize = 20;
const LOG_EVERY_STEPS: usize = 200;
const DEFAULT_EPOCHS: usize = 10;
const SHUFFLE_SEED: u64 = 0;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (shard_dir, model_file, epochs, init_model) = match arguments.as_slice() {
        [shard_dir, model_file] => (shard_dir, model_file, DEFAULT_EPOCHS, None),
        [shard_dir, model_file, epochs] => (shard_dir, model_file, parse_epochs(epochs)?, None),
        [shard_dir, model_file, epochs, init_model] => (
            shard_dir,
            model_file,
            parse_epochs(epochs)?,
            Some(Path::new(init_model)),
        ),
        _ => bail!("usage: azul-train <shard-dir> <model-file> [epochs [init-model]]"),
    };
    let (mut training, validation) = load_split(Path::new(shard_dir))?;
    eprintln!(
        "{} training samples, {} validation samples",
        training.len(),
        validation.len()
    );

    let device = default_device().autodiff();
    let mut network = AzulNet::new(ModelConfig::default(), &device);
    if let Some(init_model) = init_model {
        network = network
            .try_load_file(init_model)
            .with_context(|| format!("cannot load {}", init_model.display()))?;
    }
    let mut trainer = Trainer::new(network, TrainConfig::default());
    let mut shuffler = ChaCha8Rng::seed_from_u64(SHUFFLE_SEED);
    let mut best_validation = f32::INFINITY;
    for epoch in 1..=epochs {
        let started = Instant::now();
        shuffle(&mut training, &mut shuffler);
        let train_losses = train_epoch(&mut trainer, &training, &device);
        let validation_losses = validate(trainer.network(), &validation, &device);
        eprintln!(
            "epoch {epoch}: train {train_losses:?}, validation {validation_losses:?} ({:.1?})",
            started.elapsed()
        );
        if validation_losses.total() < best_validation {
            best_validation = validation_losses.total();
            trainer
                .network()
                .clone()
                .save_file(PathBuf::from(model_file))
                .context("cannot save model")?;
            eprintln!("epoch {epoch}: best validation so far, model saved");
        }
    }
    Ok(())
}

fn parse_epochs(epochs: &str) -> Result<usize> {
    epochs.parse().context("epochs must be a positive integer")
}

/// Reads every shard; one shard in [`VALIDATION_EVERY`] goes to validation.
fn load_split(shard_dir: &Path) -> Result<(Vec<Sample>, Vec<Sample>)> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(shard_dir)
        .with_context(|| format!("cannot list {}", shard_dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|path| path.extension().is_some_and(|extension| extension == "bin"));
    paths.sort();
    let mut training = Vec::new();
    let mut validation = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let samples = read_samples(BufReader::new(file))
            .with_context(|| format!("bad shard {}", path.display()))?;
        let destination = if index % VALIDATION_EVERY == 0 {
            &mut validation
        } else {
            &mut training
        };
        destination.extend(samples);
    }
    Ok((training, validation))
}

/// Fisher-Yates shuffle.
fn shuffle(samples: &mut [Sample], shuffler: &mut ChaCha8Rng) {
    for last in (1..samples.len()).rev() {
        let other = (shuffler.next_u64() % (last as u64 + 1)) as usize;
        samples.swap(last, other);
    }
}

fn train_epoch(trainer: &mut Trainer, samples: &[Sample], device: &Device) -> Losses {
    let mut step = 0;
    mean_losses(samples, device, |batch| {
        let losses = trainer.step(batch);
        step += 1;
        if step % LOG_EVERY_STEPS == 0 {
            eprintln!("  step {step}: {losses:?}");
        }
        losses
    })
}

/// Losses on held-out samples. Runs without autodiff: a forward pass on an
/// autodiff device records a graph that, with no backward pass, is never freed.
fn validate(network: &AzulNet, samples: &[Sample], training_device: &Device) -> Losses {
    let plain_network = network.valid();
    let plain_device = training_device.clone().inner();
    mean_losses(samples, &plain_device, |batch| {
        evaluate(&plain_network, batch)
    })
}

/// Sample-weighted mean of `per_batch` over consecutive batches.
fn mean_losses(
    samples: &[Sample],
    device: &Device,
    mut per_batch: impl FnMut(Batch) -> Losses,
) -> Losses {
    let mut policy_sum = 0.0;
    let mut value_sum = 0.0;
    for chunk in samples.chunks(BATCH_SIZE) {
        let losses = per_batch(Batch::new(chunk, device));
        policy_sum += losses.policy * chunk.len() as f32;
        value_sum += losses.value * chunk.len() as f32;
    }
    let count = samples.len().max(1) as f32;
    Losses {
        policy: policy_sum / count,
        value: value_sum / count,
    }
}
