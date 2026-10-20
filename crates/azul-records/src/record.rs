//! The Faïence record format: one JSON object per game and per line.

use azul_engine::FACTORY_COUNT;
use serde::Deserialize;
use thiserror::Error;

/// The only format version understood.
const FAIENCE_FORMAT: &str = "faience-game/1";
pub(crate) const COLOR_COUNT: usize = 5;
const PLAYER_COUNT: usize = 2;

/// One recorded game.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FaienceGame {
    /// Seed of the recording engine (its draws are replaced by `deals`).
    pub seed: u64,
    /// Seat of the human player, 0 being the first to move.
    pub human_seat: u8,
    /// Moves in play order.
    pub moves: Vec<RecordedMove>,
    /// Deal of each round, in order.
    pub deals: Vec<RecordedDeal>,
    /// How the game ended.
    #[serde(rename = "final")]
    pub result: RecordedResult,
}

/// One recorded move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct RecordedMove {
    /// Move number, from 1.
    pub ply: u32,
    /// Seat of the mover.
    pub player: u8,
    /// `source * 30 + color * 6 + destination`, as our move slots.
    pub action: usize,
}

/// Tile counts per color right after a round's deal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct RecordedDeal {
    /// Round number, from 0.
    pub round: u8,
    /// Tiles on each factory.
    pub factories: [[u8; COLOR_COUNT]; FACTORY_COUNT],
    /// Tiles left in the bag.
    pub bag: [u8; COLOR_COUNT],
    /// Tiles in the lid.
    pub lid: [u8; COLOR_COUNT],
}

/// End of a recorded game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct RecordedResult {
    /// `false` for an abandoned game.
    pub finished: bool,
    /// Final score of each seat.
    pub scores: [u16; PLAYER_COUNT],
}

/// Why a line is not a usable record.
#[derive(Debug, Error)]
pub enum RecordError {
    /// Not the expected JSON.
    #[error("malformed record: {0}")]
    Json(#[from] serde_json::Error),
    /// Another format version.
    #[error("unsupported record format {0:?}")]
    UnknownFormat(String),
}

#[derive(Deserialize)]
struct FormatTag {
    format: String,
}

/// Reads one line of a Faïence `.jsonl` file.
///
/// # Errors
///
/// When the line is not a `faience-game/1` record.
pub fn parse_line(line: &str) -> Result<FaienceGame, RecordError> {
    let tag: FormatTag = serde_json::from_str(line)?;
    if tag.format != FAIENCE_FORMAT {
        return Err(RecordError::UnknownFormat(tag.format));
    }
    Ok(serde_json::from_str(line)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../tests/fixtures/faience-game.jsonl");

    #[test]
    fn reads_a_recorded_game() {
        let game = parse_line(FIXTURE.trim()).expect("valid record");

        assert_eq!(game.seed, 881_062_950);
        assert_eq!(game.moves.len(), 52);
        assert_eq!(game.deals.len(), 5);
        assert_eq!(game.result.scores, [48, 64]);
        assert_eq!(game.deals[0].factories[0], [3, 1, 0, 0, 0]);
    }

    #[test]
    fn refuses_another_format() {
        let line = FIXTURE.replace("faience-game/1", "faience-game/2");

        let error = parse_line(line.trim()).expect_err("unknown version");

        assert!(matches!(error, RecordError::UnknownFormat(_)), "{error}");
    }
}
