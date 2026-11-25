//! `azul-selfplay <games> <iterations> <output-dir> [first-seed [model-file [half]]]
//! [--fast <iterations> --full-fraction <share>] [--players <counts>]
//! [--victim <model-file>]`
//!
//! Plays games and writes shards of samples to `<output-dir>`. Game `n` uses
//! seed `first-seed + n`, so runs with distinct seed ranges can be merged.
//!
//! With `--fast`, each move gets the full search of `<iterations>` with
//! probability `--full-fraction` (0.25 by default), otherwise a fast search
//! that only picks the move; only full searches become samples. Without it,
//! every move gets the full search.
//!
//! `--players` takes comma-separated player counts, cycled through by seed
//! (`2,3,4` plays a third of each); two-player games only by default.
//!
//! Without a model, every core searches with playouts. With one, the network
//! guides the search: many games run at once and their leaves are evaluated
//! together on the default device, in half precision with `half`.
//!
//! With `--victim` (and a model), the model learns to beat a frozen one:
//! the victim holds one seat of each game, turning with the seed, searches
//! as in the arena (no root noise, most visited move) and gives no
//! samples. The trained seats' searches value their leaves with the model
//! but expect the victim's moves from the victim's own priors.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_encoding::Sample;
use azul_encoding::write_samples;
use azul_mcts::{Evaluation, LeafRequest, RootNoise, SearchConfig};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};
use azul_selfplay::{
    ConcurrentConfig, LeafOwner, PlayerCounts, PlayoutCap, SelfPlayConfig, play_concurrently,
    play_game,
};

const GAMES_PER_SHARD: u64 = 50;
const SAMPLED_MOVES: u32 = 8;
/// Share of moves searched fully with `--fast` alone.
const DEFAULT_FULL_FRACTION: f32 = 0.25;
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
    /// Frozen network to learn to beat, if any.
    victim: Option<PathBuf>,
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
    let load = |path: &Path| -> Result<NetworkEvaluator> {
        let evaluator = NetworkEvaluator::load(path, ModelConfig::default(), default_device())?;
        Ok(if arguments.half_precision {
            evaluator.half_precision()
        } else {
            evaluator
        })
    };
    let evaluator = load(model)?;
    let victim = arguments.victim.as_deref().map(load).transpose()?;
    let config = ConcurrentConfig {
        search: SearchConfig {
            root_noise: Some(RootNoise::ALPHA_ZERO),
            ..SearchConfig::puct(arguments.config.iterations)
        },
        playout_cap: arguments.config.playout_cap,
        sampled_moves: arguments.config.sampled_moves,
        concurrency: NETWORK_CONCURRENCY,
        players: arguments.config.players,
        victim: victim
            .as_ref()
            .map(|_| SearchConfig::puct(arguments.config.iterations)),
    };
    let seeds = arguments.first_seed..arguments.first_seed + arguments.games;
    let mut pending = PendingShard::default();
    let mut outcome = Ok(());
    play_concurrently(
        config,
        seeds,
        |requests, owners| match &victim {
            None => evaluator.evaluate_batch(requests),
            Some(victim) => evaluate_against(&evaluator, victim, requests, owners),
        },
        |seed, samples| {
            if outcome.is_ok() {
                outcome = pending.add(&arguments.output, seed, samples);
            }
        },
    );
    outcome?;
    pending.flush(&arguments.output)
}

/// Leaves of games against a victim. The victim's search sees only the
/// victim network; a trained seat's search takes every value from the
/// trained network and, where the victim is to move, the victim's priors,
/// so that it plans against the moves the victim will likely play.
fn evaluate_against(
    trained: &NetworkEvaluator,
    victim: &NetworkEvaluator,
    requests: &[LeafRequest],
    owners: &[Option<LeafOwner>],
) -> Vec<Evaluation> {
    let owner = |index: usize| owners[index].expect("every game has a victim");
    let victim_judges = |index: usize| {
        let owner = owner(index);
        let game = &requests[index].game;
        owner.victim_searching
            || (game.outcome().is_none() && game.current_player() == owner.victim)
    };
    let gather = |judged: &dyn Fn(usize) -> bool| -> Vec<LeafRequest> {
        (0..requests.len())
            .filter(|&index| judged(index))
            .map(|index| requests[index].clone())
            .collect()
    };
    let mut trained_answers = trained
        .evaluate_batch(&gather(&|index| !owner(index).victim_searching))
        .into_iter();
    let mut victim_answers = victim.evaluate_batch(&gather(&victim_judges)).into_iter();
    (0..requests.len())
        .map(|index| {
            let victim_answer = victim_judges(index)
                .then(|| victim_answers.next().expect("one answer per victim leaf"));
            if owner(index).victim_searching {
                return victim_answer.expect("the victim judges its own leaves");
            }
            let mut answer = trained_answers.next().expect("one answer per trained leaf");
            if let Some(victim_answer) = victim_answer {
                answer.priors = victim_answer.priors;
            }
            answer
        })
        .collect()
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

const USAGE: &str = "usage: azul-selfplay <games> <iterations> <output-dir> \
    [first-seed [model-file [half]]] [--fast <iterations> --full-fraction <share>] \
    [--players <counts>] [--victim <model-file>]";

fn parse_arguments() -> Result<Arguments> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let split = all.iter().position(|argument| argument.starts_with("--"));
    let (arguments, options) = all.split_at(split.unwrap_or(all.len()));
    let [games, iterations, output, optional @ ..] = arguments else {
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
    let (playout_cap, players, victim) = parse_options(options)?;
    if victim.is_some() && model.is_none() {
        bail!("--victim needs a model-file");
    }
    Ok(Arguments {
        games: games.parse().context("games must be a positive integer")?,
        config: SelfPlayConfig {
            iterations: iterations
                .parse()
                .context("iterations must be a positive integer")?,
            sampled_moves: SAMPLED_MOVES,
            playout_cap,
            players,
        },
        output: PathBuf::from(output),
        first_seed: first_seed
            .parse()
            .context("first-seed must be an integer")?,
        model,
        half_precision,
        victim,
    })
}

/// `--fast <iterations>`, `--full-fraction <share>`, `--players <counts>`
/// and `--victim <model-file>`, in any order.
fn parse_options(
    mut options: &[String],
) -> Result<(Option<PlayoutCap>, PlayerCounts, Option<PathBuf>)> {
    let (mut fast_iterations, mut full_fraction, mut victim) = (None, None, None);
    let mut players = PlayerCounts::TWO;
    while let [option, value, rest @ ..] = options {
        options = rest;
        match option.as_str() {
            "--fast" => {
                fast_iterations = Some(value.parse().context("--fast takes a simulation count")?);
            }
            "--full-fraction" => {
                let share: f32 = value.parse().context("--full-fraction takes a share")?;
                if !(0.0..=1.0).contains(&share) {
                    bail!("--full-fraction must be between 0 and 1");
                }
                full_fraction = Some(share);
            }
            "--players" => {
                let counts: Vec<u8> = value
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .context("--players takes comma-separated player counts")?;
                players = PlayerCounts::new(&counts)
                    .context("--players takes one to eight counts from 2 to 4")?;
            }
            "--victim" => victim = Some(PathBuf::from(value)),
            _ => bail!(USAGE),
        }
    }
    if !options.is_empty() {
        bail!(USAGE);
    }
    let playout_cap = match (fast_iterations, full_fraction) {
        (Some(fast_iterations), share) => Some(PlayoutCap {
            fast_iterations,
            full_fraction: share.unwrap_or(DEFAULT_FULL_FRACTION),
        }),
        (None, Some(_)) => bail!("--full-fraction needs --fast"),
        (None, None) => None,
    };
    Ok((playout_cap, players, victim))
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
