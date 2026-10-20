//! `azul-selfplay <games> <iterations> <output-dir> [first-seed]`
//!
//! Plays games on every core and writes shards of samples to `<output-dir>`.
//! Game `n` uses seed `first-seed + n`, so runs with distinct seed ranges can
//! be merged.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_encoding::write_samples;
use azul_selfplay::{SelfPlayConfig, play_game};

const GAMES_PER_SHARD: u64 = 50;
const SAMPLED_MOVES: u32 = 8;

struct Arguments {
    games: u64,
    config: SelfPlayConfig,
    output: PathBuf,
    first_seed: u64,
}

fn main() -> Result<()> {
    let arguments = parse_arguments()?;
    fs::create_dir_all(&arguments.output).context("cannot create output directory")?;
    let shard_count = arguments.games.div_ceil(GAMES_PER_SHARD);
    let next_shard = AtomicU64::new(0);
    let workers = thread::available_parallelism().map_or(1, usize::from);
    let started = Instant::now();

    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| scope.spawn(|| run_worker(&arguments, &next_shard, shard_count)))
            .collect();
        handles
            .into_iter()
            .try_for_each(|handle| handle.join().expect("worker thread panicked"))
    })?;
    eprintln!("{} games in {:.1?}", arguments.games, started.elapsed());
    Ok(())
}

fn parse_arguments() -> Result<Arguments> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (games, iterations, output, first_seed) = match arguments.as_slice() {
        [games, iterations, output] => (games, iterations, output, "0"),
        [games, iterations, output, first_seed] => (games, iterations, output, first_seed.as_str()),
        _ => bail!("usage: azul-selfplay <games> <iterations> <output-dir> [first-seed]"),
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

/// Plays the games of one shard and writes them atomically (temporary file, then rename).
fn write_shard(arguments: &Arguments, shard: u64) -> Result<usize> {
    let first_game = shard * GAMES_PER_SHARD;
    let last_game = (first_game + GAMES_PER_SHARD).min(arguments.games);
    let samples: Vec<_> = (first_game..last_game)
        .flat_map(|game| play_game(arguments.config, arguments.first_seed + game))
        .collect();
    let path = shard_path(&arguments.output, arguments.first_seed + first_game);
    let temporary = path.with_extension("tmp");
    let file = File::create(&temporary)
        .with_context(|| format!("cannot create {}", temporary.display()))?;
    write_samples(BufWriter::new(file), &samples).context("cannot write shard")?;
    fs::rename(&temporary, &path).context("cannot finalize shard")?;
    Ok(samples.len())
}

fn shard_path(output: &Path, first_seed: u64) -> PathBuf {
    output.join(format!("shard-{first_seed:010}.bin"))
}
