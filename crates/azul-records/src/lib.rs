//! Games recorded by other Azul engines, replayed through ours so that their
//! moves become training or test samples.
//!
//! Supported: the Faïence records (`faience-game/1`), human against network.

mod record;
mod replay;

pub use record::{
    FaienceGame, RecordError, RecordedDeal, RecordedMove, RecordedResult, parse_line,
};
pub use replay::{Replay, ReplayError, ReplayedMove, replay};
