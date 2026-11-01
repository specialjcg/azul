//! `azul-dtc <model> [ignored...]`: plays one match of the Digital Tabletop
//! Competition on standard input and output, with the network in `<model>`.
//! Arguments after the model are ignored, so that the runner can start it
//! in place of a Python bot, whose source file it appends.
//!
//! Each turn spends a share of the time left on a PUCT search, its
//! simulations sized by the speed measured on the previous turns.

mod protocol;

use std::io::{self, BufRead, Write};
use std::time::Instant;

use anyhow::{Context, Result};
use azul_mcts::{Mcts, SearchConfig};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};

/// Share of the time left that one turn spends.
const TURN_SHARE: f64 = 0.08;
/// Simulations of the first search, before any speed is known.
const FIRST_SIMULATIONS: u32 = 32;
const MIN_SIMULATIONS: u32 = 8;
const MAX_SIMULATIONS: u32 = 4000;

fn main() -> Result<()> {
    let model = std::env::args().nth(1).context("usage: azul-dtc <model>")?;
    let weights = std::fs::read(&model).with_context(|| format!("cannot read {model}"))?;
    let evaluator =
        NetworkEvaluator::from_bytes(weights, ModelConfig::default(), default_device())?;

    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{}", protocol::INPUT_FORM)?;
    stdout.flush()?;
    let mut lines = io::stdin().lock().lines().map_while(Result::ok);
    let mut round = 0_u8;
    let mut millis_per_simulation: Option<f64> = None;
    for seed in 0.. {
        let Ok(turn) = protocol::read_turn(&mut lines) else {
            return Ok(());
        };
        let started = Instant::now();
        round += turn.restocks;
        let game = turn.state.game(round)?;
        let budget = turn.remaining_ms as f64 * TURN_SHARE;
        let simulations = millis_per_simulation.map_or(FIRST_SIMULATIONS, |speed| {
            (budget / speed).clamp(f64::from(MIN_SIMULATIONS), f64::from(MAX_SIMULATIONS)) as u32
        });
        let report =
            Mcts::new(SearchConfig::puct(simulations), evaluator.clone(), seed).search(&game);
        let chosen = report.best_move().context("no legal move")?;
        writeln!(stdout, "{}", protocol::format_move(chosen))?;
        stdout.flush()?;
        let spent = started.elapsed().as_secs_f64() * 1000.0;
        millis_per_simulation = Some(spent / f64::from(simulations));
        eprintln!("round {round}: {simulations} simulations in {spent:.0} ms");
    }
    Ok(())
}
