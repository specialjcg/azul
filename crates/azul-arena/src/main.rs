//! `azul-arena <games> <contender> <opponent>`, agents being `random` or `mcts:<iterations>`.

use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use azul_arena::{AgentSpec, play_match};

/// Distinct seeds for the two sides, so they never mirror each other's randomness.
const OPPONENT_SEED_OFFSET: u64 = 1 << 32;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [games, contender, opponent] = arguments.as_slice() else {
        bail!("usage: azul-arena <games> <contender> <opponent>");
    };
    let games: u64 = games.parse().context("games must be a positive integer")?;
    let contender_agent = contender.parse::<AgentSpec>()?.prepare()?;
    let opponent_agent = opponent.parse::<AgentSpec>()?.prepare()?;

    let started = Instant::now();
    let result = play_match(
        |seed| contender_agent.build(seed),
        |seed| opponent_agent.build(seed + OPPONENT_SEED_OFFSET),
        games,
        thread::available_parallelism().map_or(1, usize::from),
    );
    println!(
        "{contender} vs {opponent}: {} wins, {} losses, {} draws, score {:.1} % ({:.1?})",
        result.contender_wins,
        result.opponent_wins,
        result.draws,
        result.contender_score_rate() * 100.0,
        started.elapsed(),
    );
    Ok(())
}
