/// Tile color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Color {
    /// Blue tile.
    Blue,
    /// Yellow tile.
    Yellow,
    /// Red tile.
    Red,
    /// Black tile.
    Black,
    /// White tile.
    White,
}

impl Color {
    /// Number of distinct colors.
    pub const COUNT: usize = 5;

    /// Every color, in wall order of the first row.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Blue,
        Self::Yellow,
        Self::Red,
        Self::Black,
        Self::White,
    ];

    /// Stable index in `0..Color::COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}
