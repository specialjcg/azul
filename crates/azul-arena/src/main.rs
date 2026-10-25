//! `azul-arena <games> <contender> <opponent> [--players <n>] [--concurrent <n>] [--sprt <elo0>,<elo1>] [--half]`,
//! agents being `random`, `greedy`, `mcts:<iterations>` or `puct:<iterations>:<model-file>`.
//!
//! With `--players` (2 by default, at most 4), the contender faces that many
//! players less one copies of the opponent; networks only play two-player
//! games.
//!
//! Two `puct` agents play `<n>` games at once (256 by default), the leaves
//! of each side evaluated together on the default device (in half
//! precision with `--half`); other agents play one game per core. With `--sprt`, the match stops as soon as it
//! tells whether the contender is `<elo1>` stronger or no more than `<elo0>`;
//! `<games>` is then a maximum.

use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_arena::{
    AgentSpec, BatchedConfig, MatchResult, OPPONENT_SEED_OFFSET, PreparedAgent, Side, Sprt,
    Verdict, play_batched_match, play_table_match,
};
use azul_mcts::SearchConfig;
use azul_nn::NetworkEvaluator;

/// Games in progress at once between two networks, hence their batch size.
const DEFAULT_CONCURRENCY: usize = 256;

const USAGE: &str = "usage: azul-arena <games> <contender> <opponent> [--players <n>] [--concurrent <n>] [--sprt <elo0>,<elo1>] [--half]";

/// Players of a game unless `--players` says otherwise.
const DEFAULT_PLAYERS: u8 = 2;

struct Arguments {
    games: u64,
    contender: String,
    opponent: String,
    players: u8,
    concurrency: Option<usize>,
    sprt: Option<Sprt>,
    half_precision: bool,
}

fn main() -> Result<()> {
    let arguments = parse_arguments()?;
    let contender = arguments.contender.parse::<AgentSpec>()?.prepare()?;
    let opponent = arguments.opponent.parse::<AgentSpec>()?.prepare()?;

    let started = Instant::now();
    let networks = matches!(
        (&contender, &opponent),
        (PreparedAgent::Puct { .. }, PreparedAgent::Puct { .. })
    );
    let uses_network = |agent: &PreparedAgent| matches!(agent, PreparedAgent::Puct { .. });
    if arguments.players != DEFAULT_PLAYERS && (uses_network(&contender) || uses_network(&opponent))
    {
        bail!("puct agents only play two-player games");
    }
    let result = if networks {
        let concurrency = arguments.concurrency.unwrap_or(DEFAULT_CONCURRENCY);
        play_networks(&arguments, concurrency, contender, opponent)?
    } else {
        if arguments.concurrency.is_some() || arguments.sprt.is_some() || arguments.half_precision {
            bail!("--concurrent, --sprt and --half need two puct agents");
        }
        {
            play_table_match(
                |seed| contender.build(seed),
                |seed| opponent.build(seed + OPPONENT_SEED_OFFSET),
                arguments.players,
                arguments.games,
                thread::available_parallelism().map_or(1, usize::from),
            )
        }
    };
    println!(
        "{} vs {}: {} wins, {} losses, {} draws, score {:.1} % ± {:.1} ({:.1?})",
        arguments.contender,
        arguments.opponent,
        result.contender_wins,
        result.opponent_wins,
        result.draws,
        result.contender_score_rate() * 100.0,
        result.score_margin() * 100.0,
        started.elapsed(),
    );
    if arguments.players != DEFAULT_PLAYERS {
        println!(
            "{} players: an even contender wins {:.1} %",
            arguments.players,
            100.0 / f64::from(arguments.players)
        );
    }
    if let Some(sprt) = arguments.sprt {
        println!(
            "SPRT: LLR {:.2}, {:?}",
            sprt.log_likelihood_ratio(&result),
            sprt.verdict(&result)
        );
    }
    Ok(())
}

/// Two networks, many games at once, each side's leaves in one call.
fn play_networks(
    arguments: &Arguments,
    concurrency: usize,
    contender: PreparedAgent,
    opponent: PreparedAgent,
) -> Result<MatchResult> {
    let (contender_search, contender_network) = network_search(contender, arguments)?;
    let (opponent_search, opponent_network) = network_search(opponent, arguments)?;
    let config = BatchedConfig {
        contender: contender_search,
        opponent: opponent_search,
        concurrency,
    };
    let mut reported = 0;
    Ok(play_batched_match(
        config,
        arguments.games,
        |side, requests| match side {
            Side::Contender => contender_network.evaluate_batch(requests),
            Side::Opponent => opponent_network.evaluate_batch(requests),
        },
        |result| {
            let games = result.games();
            if games / 50 > reported {
                reported = games / 50;
                eprintln!(
                    "{games} games: score {:.1} %",
                    result.contender_score_rate() * 100.0
                );
            }
            arguments
                .sprt
                .is_some_and(|sprt| sprt.verdict(result) != Verdict::Undecided)
        },
    ))
}

/// Search and network of a `puct` agent.
fn network_search(
    agent: PreparedAgent,
    arguments: &Arguments,
) -> Result<(SearchConfig, NetworkEvaluator)> {
    let PreparedAgent::Puct {
        iterations,
        evaluator,
    } = agent
    else {
        bail!("expected a puct agent");
    };
    let network = if arguments.half_precision {
        (*evaluator).half_precision()
    } else {
        *evaluator
    };
    Ok((SearchConfig::puct(iterations), network))
}

fn parse_arguments() -> Result<Arguments> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [games, contender, opponent, options @ ..] = arguments.as_slice() else {
        bail!(USAGE);
    };
    let mut parsed = Arguments {
        games: games.parse().context("games must be a positive integer")?,
        contender: contender.clone(),
        opponent: opponent.clone(),
        players: DEFAULT_PLAYERS,
        concurrency: None,
        sprt: None,
        half_precision: false,
    };
    let mut options = options;
    while let [option, rest @ ..] = options {
        options = rest;
        match option.as_str() {
            "--half" => parsed.half_precision = true,
            "--players" | "--concurrent" | "--sprt" => {
                let [value, rest @ ..] = options else {
                    bail!(USAGE);
                };
                options = rest;
                if option == "--players" {
                    let players = value.parse().context("--players takes a player count")?;
                    if !(2..=4).contains(&players) {
                        bail!("--players takes 2, 3 or 4");
                    }
                    parsed.players = players;
                } else if option == "--concurrent" {
                    let concurrency = value.parse().context("--concurrent takes a game count")?;
                    parsed.concurrency = Some(concurrency);
                } else {
                    parsed.sprt = Some(parse_sprt(value)?);
                }
            }
            _ => bail!(USAGE),
        }
    }
    Ok(parsed)
}

/// Parses `<elo0>,<elo1>`.
fn parse_sprt(value: &str) -> Result<Sprt> {
    let (elo0, elo1) = value
        .split_once(',')
        .context("--sprt takes <elo0>,<elo1>")?;
    let elo0: f64 = elo0.parse().context("elo0 must be a number")?;
    let elo1: f64 = elo1.parse().context("elo1 must be a number")?;
    if elo0 >= elo1 {
        bail!("--sprt needs elo0 < elo1");
    }
    Ok(Sprt::new(
        elo0,
        elo1,
        Sprt::DEFAULT_ERROR_RATE,
        Sprt::DEFAULT_ERROR_RATE,
    ))
}
