//! `azul-replay < games.jsonl > tables.jsonl`
//!
//! Replays the games written by `azul-stats` from their deals and moves, and
//! writes, for each game, what lay on the table before every move: the tile
//! counts by color of each factory, then of the center. Lets the analysis see
//! which moves were open to a player without playing the games again.

use std::io::{BufRead, Write};

use anyhow::{Context, Result, bail};
use azul_arena::deal_seed;
use azul_engine::{Color, Destination, FactoryId, Game, Move, Row, Source};
use serde_json::{Value, json};

fn main() -> Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in std::io::stdin().lock().lines() {
        let record: Value = serde_json::from_str(&line?)?;
        writeln!(out, "{}", replay(&record)?)?;
    }
    Ok(())
}

fn replay(record: &Value) -> Result<Value> {
    let number = record["game"].as_u64().context("game number")?;
    let mut game = Game::with_players(2, deal_seed(number * 2)).context("two players")?;
    let mut tables = Vec::new();
    for (index, recorded) in record["moves"]
        .as_array()
        .context("moves")?
        .iter()
        .enumerate()
    {
        let chosen = parse_move(recorded)?;
        let taken = game.tiles(chosen.source).count(chosen.color);
        if Some(u64::from(taken)) != recorded["n"].as_u64() {
            bail!("game {number}, move {index}: replay diverges");
        }
        tables.push(table(&game));
        game.play(chosen)
            .with_context(|| format!("game {number}, move {index}"))?;
    }
    Ok(json!({ "game": number, "tables": tables }))
}

fn parse_move(recorded: &Value) -> Result<Move> {
    let source = match recorded["src"].as_i64().context("src")? {
        -1 => Source::Center,
        f => Source::Factory(FactoryId::new(u8::try_from(f)?).context("factory")?),
    };
    let color = *Color::ALL
        .get(usize::try_from(recorded["c"].as_u64().context("c")?)?)
        .context("color")?;
    let destination = match recorded["row"].as_u64() {
        None => Destination::Floor,
        Some(row) => Destination::PatternLine(Row::new(u8::try_from(row)?).context("row")?),
    };
    Ok(Move {
        source,
        color,
        destination,
    })
}

/// Counts by color of each factory, then of the center.
fn table(game: &Game) -> Vec<Vec<u8>> {
    (0..game.factory_count())
        .filter_map(|f| FactoryId::new(u8::try_from(f).ok()?))
        .map(Source::Factory)
        .chain([Source::Center])
        .map(|source| {
            let tiles = game.tiles(source);
            Color::ALL.iter().map(|&c| tiles.count(c)).collect()
        })
        .collect()
}
