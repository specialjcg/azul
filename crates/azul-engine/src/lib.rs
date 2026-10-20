//! Azul rules engine for two players.
//!
//! The engine is pure and deterministic: randomness comes from a seeded
//! generator stored inside the game state, so any game can be replayed.

pub mod board;
mod color;
mod row;
mod tiles;

pub use color::Color;
pub use row::Row;
pub use tiles::TileCounts;
