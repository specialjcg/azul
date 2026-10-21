//! `azul-selfplay <games> <iterations> <output-dir> [first-seed [model-file [half]]]`
//!
//! Plays games and writes shards of samples to `<output-dir>`. Game `n` uses
//! seed `first-seed + n`, so runs with distinct seed ranges can be merged.
//!
//! Without a model, every core searches with playouts. With one, the network
//! guides the search: many games run at once and their leaves are evaluated
//! together on the default device, in half precision with `half`.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_encoding::Sample;
use azul_encoding::write_samples;
use azul_mcts::{RootNoise, SearchConfig};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};
use azul_selfplay::{ConcurrentConfig, SelfPlayConfig, play_concurrently, play_game};

const GAMES_PER_SHARD: u64 = 50;
const SAMPLED_MOVES: u32 = 8;
/// Games in progress at once with a network, hence its batch size.
const NETWORK_CONCURRENCY: usize = 256;

struct Arguments {
    games: u64,
    config: SelfPlayConfig,
    output: PathBuf,
    first_seed: u64,
    model: Option<PathBuf>,
    /// Network inference in half precision.
    half_precision: bool,
}

fn main() -> Result<()> {
    let arguments = parse_arguments()?;
    fs::create_dir_all(&arguments.output).context("cannot create output directory")?;
    let started = Instant::now();
    match &arguments.model {
        None => run_playout_workers(&arguments)?,
        Some(model) => run_network(&arguments, model)?,
    }
    eprintln!("{} games in {:.1?}", arguments.games, started.elapsed());
    Ok(())
}

/// Playout search on every core, one shard per task.
fn run_playout_workers(arguments: &Arguments) -> Result<()> {
    let shard_count = arguments.games.div_ceil(GAMES_PER_SHARD);
    let next_shard = AtomicU64::new(0);
    let workers = thread::available_parallelism().map_or(1, usize::from);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| scope.spawn(|| run_worker(arguments, &next_shard, shard_count)))
            .collect();
        handles
            .into_iter()
            .try_for_each(|handle| handle.join().expect("worker thread panicked"))
    })
}

/// Network-guided search, every running game sharing each network call.
fn run_network(arguments: &Arguments, model: &Path) -> Result<()> {
    let mut evaluator = NetworkEvaluator::load(model, ModelConfig::default(), default_device())?;
    if arguments.half_precision {
        evaluator = evaluator.half_precision();
    }
    let config = ConcurrentConfig {
        search: SearchConfig {
            root_noise: Some(RootNoise::ALPHA_ZERO),
            ..SearchConfig::puct(arguments.config.iterations)
        },
        sampled_moves: arguments.config.sampled_moves,
        concurrency: NETWORK_CONCURRENCY,
    };
    let seeds = arguments.first_seed..arguments.first_seed + arguments.games;
    let mut pending = PendingShard::default();
    let mut outcome = Ok(());
    play_concurrently(
        config,
        seeds,
        |requests| evaluator.evaluate_batch(requests),
        |seed, samples| {
            if outcome.is_ok() {
                outcome = pending.add(&arguments.output, seed, samples);
            }
        },
    );
    outcome?;
    pending.flush(&arguments.output)
}

/// Finished games waiting to fill a shard.
#[derive(Default)]
struct PendingShard {
    games: u64,
    lowest_seed: Option<u64>,
    samples: Vec<Sample>,
    written: u64,
}

impl PendingShard {
    fn add(&mut self, output: &Path, seed: u64, samples: Vec<Sample>) -> Result<()> {
        self.games += 1;
        self.lowest_seed = Some(self.lowest_seed.map_or(seed, |lowest| lowest.min(seed)));
        self.samples.extend(samples);
        if self.games < GAMES_PER_SHARD {
            return Ok(());
        }
        self.flush(output)
    }

    /// Writes the pending games, named after their lowest seed.
    fn flush(&mut self, output: &Path) -> Result<()> {
        let Some(lowest_seed) = self.lowest_seed.take() else {
            return Ok(());
        };
        save_shard(&shard_path(output, lowest_seed), &self.samples)?;
        self.written += self.games;
        eprintln!("{} games written", self.written);
        self.games = 0;
        self.samples.clear();
        Ok(())
    }
}

const USAGE: &str =
    "usage: azul-selfplay <games> <iterations> <output-dir> [first-seed [model-file [half]]]";

fn parse_arguments() -> Result<Arguments> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [games, iterations, output, optional @ ..] = arguments.as_slice() else {
        bail!(USAGE);
    };
    let (first_seed, model, half_precision) = match optional {
        [] => ("0", None, false),
        [first_seed] => (first_seed.as_str(), None, false),
        [first_seed, model] => (first_seed.as_str(), Some(PathBuf::from(model)), false),
        [first_seed, model, half] if half == "half" => {
            (first_seed.as_str(), Some(PathBuf::from(model)), true)
        }
        _ => bail!(USAGE),
    };
    Ok(Arguments {
        games: games.parse().context("games must be a positive integer")?,
        config: SelfPlayConfig {
            iterations: iterations
                .parse()
                .context("iterations must be a positive integer")?,
            sampled_moves: SAMPLED_MOVES,
        },
        output: PathBuf::from(output),
        first_seed: first_seed
            .parse()
            .context("first-seed must be an integer")?,
        model,
        half_precision,
    })
}

fn run_worker(arguments: &Arguments, next_shard: &AtomicU64, shard_count: u64) -> Result<()> {
    loop {
        let shard = next_shard.fetch_add(1, Ordering::Relaxed);
        if shard >= shard_count {
            return Ok(());
        }
        let sample_count = write_shard(arguments, shard)?;
        eprintln!("shard {}/{shard_count}: {sample_count} samples", shard + 1);
    }
}

/// Plays the games of one shard and writes them.
fn write_shard(arguments: &Arguments, shard: u64) -> Result<usize> {
    let first_game = shard * GAMES_PER_SHARD;
    let last_game = (first_game + GAMES_PER_SHARD).min(arguments.games);
    let samples: Vec<_> = (first_game..last_game)
        .flat_map(|game| play_game(arguments.config, arguments.first_seed + game))
        .collect();
    let path = shard_path(&arguments.output, arguments.first_seed + first_game);
    save_shard(&path, &samples)?;
    Ok(samples.len())
}

/// Writes `samples` atomically: temporary file, then rename.
fn save_shard(path: &Path, samples: &[Sample]) -> Result<()> {
    let temporary = path.with_extension("tmp");
    let file = File::create(&temporary)
        .with_context(|| format!("cannot create {}", temporary.display()))?;
    write_samples(BufWriter::new(file), samples).context("cannot write shard")?;
    fs::rename(&temporary, path).context("cannot finalize shard")
}

fn shard_path(output: &Path, first_seed: u64) -> PathBuf {
    output.join(format!("shard-{first_seed:010}.bin"))
}
