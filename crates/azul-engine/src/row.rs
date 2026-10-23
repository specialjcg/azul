/// Number of rows on a board (pattern lines and wall).
pub const ROW_COUNT: usize = 5;

/// A row index on a player board, guaranteed to be in `0..5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Row(u8);

impl Row {
    /// Every row, top to bottom.
    pub const ALL: [Self; ROW_COUNT] = [Self(0), Self(1), Self(2), Self(3), Self(4)];

    /// Parses a row index, rejecting values outside `0..5`.
    #[must_use]
    pub fn new(index: u8) -> Option<Self> {
        (usize::from(index) < ROW_COUNT).then_some(Self(index))
    }

    /// Zero-based index of this row.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Number of tiles the pattern line of this row can hold.
    #[must_use]
    pub const fn capacity(self) -> u8 {
        self.0 + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_row_index_out_of_board() {
        assert_eq!(Row::new(5), None);
    }

    #[test]
    fn capacity_grows_with_row_index() {
        let capacities: Vec<u8> = Row::ALL.iter().map(|row| row.capacity()).collect();

        assert_eq!(capacities, vec![1, 2, 3, 4, 5]);
    }
}
