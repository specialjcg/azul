//! `azul-agent <agent> [seed]`: one agent answering positions from elsewhere,
//! such as another Azul engine pitting its own players against ours.
//!
//! Reads one game per line on stdin, as the engine serializes it, and writes
//! the chosen move on stdout, one line each. The agent is `random`,
//! `mcts:<iterations>` or `puct:<iterations>:<model-file>`.

use std::io::{self, BufRead, Write};

use anyhow::{Context, Result, bail};
use azul_arena::AgentSpec;
use azul_engine::Game;

const USAGE: &str = "usage: azul-agent <agent> [seed]";

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let Some(spec) = arguments.next() else {
        bail!(USAGE);
    };
    let seed = match arguments.next() {
        Some(seed) => seed.parse().context(USAGE)?,
        None => 0,
    };
    let mut agent = spec.parse::<AgentSpec>()?.prepare()?.build(seed);

    let mut output = io::stdout().lock();
    for (turn, line) in io::stdin().lock().lines().enumerate() {
        let mut game: Game = serde_json::from_str(&line?).context("a game per line")?;
        // Serialized games lose their generator; draws beyond this round
        // would otherwise repeat from one turn to the next.
        game.reseed(seed.wrapping_add(turn as u64));
        let chosen = agent.choose(&game).context("the game is over")?;
        serde_json::to_writer(&mut output, &chosen)?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}
