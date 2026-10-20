//! Azul rules engine for two players.
//!
//! The engine is pure and deterministic: randomness comes from a seeded
//! generator stored inside the game state, so any game can be replayed.

pub mod board;
mod color;
mod game;
mod moves;
mod row;
mod score;
mod tiles;

pub use color::Color;
pub use game::{Deal, DealError, Game, IllegalMove, Outcome, PlayerId};
pub use moves::{Destination, FACTORY_COUNT, FactoryId, Move, Source};
pub use row::Row;
pub use score::Score;
pub use tiles::TileCounts;
