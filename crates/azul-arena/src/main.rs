//! `azul-arena <games> <contender> <opponent> [--players <n>] [--concurrent <n>] [--sprt <elo0>,<elo1>] [--half] [--first-game <n>]`,
//! agents being `random`, `greedy`, `mcts:<iterations>` or `puct[b|d]:<iterations>:<model-file>`
//! (`puctb` adding `azul_prior_bonus::bonus` to the network's move logits, `puctd`
//! favouring moves taking black tiles by `AZUL_DENY_BLACK` logits, 1 by default).
//!
//! With `--first-game`, a batched match deals from game `<n>` on, a multiple
//! of the player count, rather than from game 0.
//!
//! With `--players` (2 by default, at most 4), the contender faces that many
//! players less one copies of the opponent.
//!
//! As soon as a `puct` agent plays, `<n>` games run at once (256 by
//! default), the leaves of each network evaluated together on the default
//! device (in half precision with `--half`); other agents play one game per
//! core. With `--sprt`, the match stops as soon as it
//! tells whether the contender is `<elo1>` stronger or no more than `<elo0>`;
//! `<games>` is then a maximum.

use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_arena::{
    AgentSpec, BatchedConfig, MatchResult, OPPONENT_SEED_OFFSET, Player, PreparedAgent, Side, Sprt,
    Verdict, play_batched_match, play_table_match,
};
use azul_mcts::{Agent, SearchConfig};
use azul_nn::NetworkEvaluator;

/// Games in progress at once between two networks, hence their batch size.
const DEFAULT_CONCURRENCY: usize = 256;

const USAGE: &str = "usage: azul-arena <games> <contender> <opponent> [--players <n>] [--concurrent <n>] [--sprt <elo0>,<elo1>] [--half] [--first-game <n>]";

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
    first_game: u64,
}

fn main() -> Result<()> {
    let arguments = parse_arguments()?;
    let contender = arguments.contender.parse::<AgentSpec>()?.prepare()?;
    let opponent = arguments.opponent.parse::<AgentSpec>()?.prepare()?;

    let started = Instant::now();
    let uses_network = |agent: &PreparedAgent| matches!(agent, PreparedAgent::Puct { .. });
    let result = if uses_network(&contender) || uses_network(&opponent) {
        play_batched(&arguments, &contender, &opponent)
    } else {
        if arguments.concurrency.is_some()
            || arguments.sprt.is_some()
            || arguments.half_precision
            || arguments.first_game != 0
        {
            bail!("--concurrent, --sprt, --half and --first-game need a puct agent");
        }
        play_table_match(
            |seed| contender.build(seed),
            |seed| opponent.build(seed + OPPONENT_SEED_OFFSET),
            arguments.players,
            arguments.games,
            thread::available_parallelism().map_or(1, usize::from),
        )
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
    if azul_prior_bonus::calls() > 0 {
        println!(
            "prior bonus: {} calls, {} repaired",
            azul_prior_bonus::calls(),
            azul_prior_bonus::repairs()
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

/// Many games at once, each network's leaves in one call.
fn play_batched(
    arguments: &Arguments,
    contender: &PreparedAgent,
    opponent: &PreparedAgent,
) -> MatchResult {
    let build_contender = |seed| contender.build(seed);
    let build_opponent = |seed| opponent.build(seed);
    let (contender_player, contender_network) = player(contender, &build_contender, arguments);
    let (opponent_player, opponent_network) = player(opponent, &build_opponent, arguments);
    let config = BatchedConfig {
        contender: contender_player,
        opponent: opponent_player,
        players: arguments.players,
        concurrency: arguments.concurrency.unwrap_or(DEFAULT_CONCURRENCY),
        first_game: arguments.first_game,
    };
    let mut reported = 0;
    play_batched_match(
        config,
        arguments.games,
        |side, requests| {
            let network = match side {
                Side::Contender => &contender_network,
                Side::Opponent => &opponent_network,
            };
            network
                .as_ref()
                .expect("only searching sides send leaves")
                .evaluate_batch(requests)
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
    )
}

/// How `agent` plays a batched match, with its network if it searches.
fn player<'a>(
    agent: &PreparedAgent,
    build: &'a dyn Fn(u64) -> Box<dyn Agent>,
    arguments: &Arguments,
) -> (Player<'a>, Option<NetworkEvaluator>) {
    let PreparedAgent::Puct {
        iterations,
        evaluator,
    } = agent
    else {
        return (Player::Agent(build), None);
    };
    let network = evaluator.as_ref().clone();
    let network = if arguments.half_precision {
        network.half_precision()
    } else {
        network
    };
    (
        Player::Search(SearchConfig::puct(*iterations)),
        Some(network),
    )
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
        first_game: 0,
    };
    let mut sprt_bounds = None;
    let mut options = options;
    while let [option, rest @ ..] = options {
        options = rest;
        match option.as_str() {
            "--half" => parsed.half_precision = true,
            "--players" | "--concurrent" | "--sprt" | "--first-game" => {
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
                } else if option == "--first-game" {
                    parsed.first_game =
                        value.parse().context("--first-game takes a game number")?;
                } else if option == "--concurrent" {
                    let concurrency = value.parse().context("--concurrent takes a game count")?;
                    parsed.concurrency = Some(concurrency);
                } else {
                    sprt_bounds = Some(parse_sprt(value)?);
                }
            }
            _ => bail!(USAGE),
        }
    }
    if parsed.first_game % u64::from(parsed.players) != 0 {
        bail!("--first-game takes a multiple of the player count");
    }
    // Built once the player count is known, whatever the option order.
    parsed.sprt = sprt_bounds.map(|(elo0, elo1)| {
        Sprt::new(
            elo0,
            elo1,
            parsed.players,
            Sprt::DEFAULT_ERROR_RATE,
            Sprt::DEFAULT_ERROR_RATE,
        )
    });
    Ok(parsed)
}

/// Parses `<elo0>,<elo1>`.
fn parse_sprt(value: &str) -> Result<(f64, f64)> {
    let (elo0, elo1) = value
        .split_once(',')
        .context("--sprt takes <elo0>,<elo1>")?;
    let elo0: f64 = elo0.parse().context("elo0 must be a number")?;
    let elo1: f64 = elo1.parse().context("elo1 must be a number")?;
    if elo0 >= elo1 {
        bail!("--sprt needs elo0 < elo1");
    }
    Ok((elo0, elo1))
}
