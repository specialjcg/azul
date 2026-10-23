use crate::{Color, Row};

/// Number of factories in a two-player game.
pub const FACTORY_COUNT: usize = 5;

/// A factory index, guaranteed to be in `0..5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FactoryId(u8);

impl FactoryId {
    /// Every factory.
    pub const ALL: [Self; FACTORY_COUNT] = [Self(0), Self(1), Self(2), Self(3), Self(4)];

    /// Parses a factory index, rejecting values outside `0..5`.
    #[must_use]
    pub fn new(index: u8) -> Option<Self> {
        (usize::from(index) < FACTORY_COUNT).then_some(Self(index))
    }

    /// Zero-based index of this factory.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Where tiles are taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Source {
    /// One of the factories.
    Factory(FactoryId),
    /// The center of the table.
    Center,
}

/// Where the taken tiles go on the player's board.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Destination {
    /// A pattern line.
    PatternLine(Row),
    /// Straight to the floor line.
    Floor,
}

/// One turn: take every tile of `color` from `source` and put it on `destination`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Move {
    /// Where tiles come from.
    pub source: Source,
    /// Color taken.
    pub color: Color,
    /// Where tiles go.
    pub destination: Destination,
}
