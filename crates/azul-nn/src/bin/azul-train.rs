//! `azul-train [options] <shard-dir> <model-file> [epochs [init-model]]`
//!
//! Trains the network on every shard of `<shard-dir>`, from `init-model`'s
//! weights if given, else from scratch. Whole shards are held out for
//! validation. Keeps the weights of the epoch with the lowest validation
//! value loss, the head that overfits, and stops after `--patience` epochs
//! without improvement.
//!
//! Options: `--value-weight <w>` (default 1), `--margin-weight <w>`
//! (default 0.5, the margin head learning from format 2 shards only),
//! `--weight-decay <d>` (default 1e-4), `--dropout <p>` (default 0), `--patience <epochs>`
//! (default 2), `--learning-rate <r>` (default 1e-3).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_encoding::{Sample, read_samples};
use azul_nn::{
    AzulNet, Batch, EarlyStopping, Losses, ModelConfig, TrainConfig, Trainer, Verdict,
    default_device, evaluate,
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

/// Command line, parsed.
#[derive(Debug, Clone, PartialEq)]
struct Arguments {
    shard_dir: PathBuf,
    model_file: PathBuf,
    epochs: usize,
    init_model: Option<PathBuf>,
    train: TrainConfig,
    dropout: f64,
    patience: usize,
}

const USAGE: &str = "usage: azul-train [--value-weight <w>] [--margin-weight <w>] [--weight-decay <d>] \
    [--dropout <p>] [--patience <epochs>] [--learning-rate <r>] <shard-dir> <model-file> [epochs [init-model]]";
const DEFAULT_PATIENCE: usize = 2;

fn parse_arguments(arguments: &[String]) -> Result<Arguments> {
    let mut train = TrainConfig::default();
    let mut dropout = 0.0;
    let mut patience = DEFAULT_PATIENCE;
    let mut positional = Vec::new();
    let mut remaining = arguments.iter();
    while let Some(argument) = remaining.next() {
        let Some(option) = argument.strip_prefix("--") else {
            positional.push(argument.as_str());
            continue;
        };
        let value = remaining
            .next()
            .with_context(|| format!("--{option} needs a value"))?;
        match option {
            "value-weight" => train.value_weight = parse_number(option, value)?,
            "margin-weight" => train.margin_weight = parse_number(option, value)?,
            "weight-decay" => train.weight_decay = parse_number(option, value)?,
            "dropout" => dropout = parse_number(option, value)?,
            "patience" => patience = parse_number(option, value)?,
            "learning-rate" => train.learning_rate = parse_number(option, value)?,
            _ => bail!("unknown option --{option}\n{USAGE}"),
        }
    }
    let (shard_dir, model_file, epochs, init_model) = match positional.as_slice() {
        [shard_dir, model_file] => (shard_dir, model_file, DEFAULT_EPOCHS, None),
        [shard_dir, model_file, epochs] => {
            (shard_dir, model_file, parse_number("epochs", epochs)?, None)
        }
        [shard_dir, model_file, epochs, init_model] => (
            shard_dir,
            model_file,
            parse_number("epochs", epochs)?,
            Some(PathBuf::from(init_model)),
        ),
        _ => bail!(USAGE),
    };
    Ok(Arguments {
        shard_dir: PathBuf::from(shard_dir),
        model_file: PathBuf::from(model_file),
        epochs,
        init_model,
        train,
        dropout,
        patience,
    })
}

fn parse_number<T: std::str::FromStr>(name: &str, value: &str) -> Result<T> {
    value
        .parse()
        .map_err(|_| anyhow::anyhow!("{name}: not a number: {value}"))
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments = parse_arguments(&arguments)?;
    let (mut training, validation) = load_split(&arguments.shard_dir)?;
    eprintln!(
        "{} training samples, {} validation samples, {:?}, dropout {}",
        training.len(),
        validation.len(),
        arguments.train,
        arguments.dropout
    );

    let device = default_device().autodiff();
    let model = ModelConfig {
        dropout: arguments.dropout,
        ..ModelConfig::default()
    };
    let mut network = AzulNet::new(model, &device);
    if let Some(init_model) = &arguments.init_model {
        network = network
            .load_weights(init_model)
            .with_context(|| format!("cannot load {}", init_model.display()))?;
    }
    let mut trainer = Trainer::new(network, arguments.train);
    let mut shuffler = ChaCha8Rng::seed_from_u64(SHUFFLE_SEED);
    let mut stopping = EarlyStopping::new(arguments.patience);
    for epoch in 1..=arguments.epochs {
        let started = Instant::now();
        shuffle(&mut training, &mut shuffler);
        let train_losses = train_epoch(&mut trainer, &training, &device);
        let validation_losses = validate(trainer.network(), &validation, &device);
        eprintln!(
            "epoch {epoch}: train {train_losses:?}, validation {validation_losses:?} ({:.1?})",
            started.elapsed()
        );
        match stopping.observe(validation_losses.value) {
            Verdict::Improved => {
                trainer
                    .network()
                    .clone()
                    .save_file(arguments.model_file.clone())
                    .context("cannot save model")?;
                eprintln!("epoch {epoch}: best validation value so far, model saved");
            }
            Verdict::Continue => {}
            Verdict::Stop => {
                eprintln!(
                    "epoch {epoch}: no value improvement for {} epochs, stopping",
                    arguments.patience
                );
                break;
            }
            Verdict::Diverged => {
                bail!("epoch {epoch}: validation loss is not finite, training diverged")
            }
        }
    }
    Ok(())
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
    let mut margin_sum = 0.0;
    let mut margin_count = 0;
    for chunk in samples.chunks(BATCH_SIZE) {
        let batch = Batch::new(chunk, device);
        let known_margins = batch.margin_count;
        let losses = per_batch(batch);
        policy_sum += losses.policy * chunk.len() as f32;
        value_sum += losses.value * chunk.len() as f32;
        margin_sum += losses.margin * known_margins as f32;
        margin_count += known_margins;
    }
    let count = samples.len().max(1) as f32;
    Losses {
        policy: policy_sum / count,
        value: value_sum / count,
        margin: margin_sum / margin_count.max(1) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Arguments> {
        let arguments: Vec<String> = line.split_whitespace().map(String::from).collect();
        parse_arguments(&arguments)
    }

    #[test]
    fn positional_arguments_keep_the_defaults() {
        let arguments = parse("shards model.bpk 4 gen3.bpk").expect("valid line");

        assert_eq!(arguments.epochs, 4);
        assert_eq!(arguments.init_model, Some(PathBuf::from("gen3.bpk")));
        assert_eq!(arguments.train, TrainConfig::default());
        assert_eq!(arguments.patience, DEFAULT_PATIENCE);
    }

    #[test]
    fn options_set_the_regularization() {
        let arguments = parse(
            "--value-weight 0.5 shards --weight-decay 0.01 model.bpk --dropout 0.1 --patience 3 --margin-weight 0.2",
        )
        .expect("valid line");

        assert_eq!(arguments.train.value_weight, 0.5);
        assert_eq!(arguments.train.margin_weight, 0.2);
        assert_eq!(arguments.train.weight_decay, 0.01);
        assert_eq!(arguments.dropout, 0.1);
        assert_eq!(arguments.patience, 3);
        assert_eq!(arguments.epochs, DEFAULT_EPOCHS);
    }

    #[test]
    fn unknown_options_and_missing_values_are_rejected() {
        assert!(parse("--learning-rate 1 shards model.bpk").is_err());
        assert!(parse("shards model.bpk --dropout").is_err());
    }
}
