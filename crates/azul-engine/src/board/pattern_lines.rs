use crate::row::ROW_COUNT;
use crate::{Color, Row};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum PatternLine {
    #[default]
    Empty,
    Filling {
        color: Color,
        count: u8,
    },
}

/// The five staging lines where tiles wait before reaching the wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PatternLines([PatternLine; ROW_COUNT]);

impl PatternLines {
    /// Whether `row` can receive `color`: empty, or same color and not full.
    #[must_use]
    pub fn accepts(&self, row: Row, color: Color) -> bool {
        match self.content(row) {
            None => true,
            Some((line_color, count)) => line_color == color && count < row.capacity(),
        }
    }

    /// Color and tile count of `row`, if not empty.
    #[must_use]
    pub fn content(&self, row: Row) -> Option<(Color, u8)> {
        match self.0[row.index()] {
            PatternLine::Empty => None,
            PatternLine::Filling { color, count } => Some((color, count)),
        }
    }

    /// Adds `amount` tiles of `color` to `row` and returns the overflow.
    pub(crate) fn fill(&mut self, row: Row, color: Color, amount: u8) -> u8 {
        debug_assert!(self.accepts(row, color), "pattern line refuses {color:?}");
        let already_placed = self.content(row).map_or(0, |(_, count)| count);
        let placed = amount.min(row.capacity() - already_placed);
        self.0[row.index()] = PatternLine::Filling {
            color,
            count: already_placed + placed,
        };
        amount - placed
    }

    /// Empties `row` if it is full and returns its color.
    pub(crate) fn take_if_full(&mut self, row: Row) -> Option<Color> {
        let (color, count) = self.content(row)?;
        if count < row.capacity() {
            return None;
        }
        self.0[row.index()] = PatternLine::Empty;
        Some(color)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(index: u8) -> Row {
        Row::new(index).expect("test row index is valid")
    }

    #[test]
    fn empty_line_accepts_any_color() {
        assert!(PatternLines::default().accepts(row(2), Color::Red));
    }

    #[test]
    fn started_line_accepts_only_its_color() {
        let mut lines = PatternLines::default();
        lines.fill(row(2), Color::Red, 1);

        assert!(lines.accepts(row(2), Color::Red));
        assert!(!lines.accepts(row(2), Color::Blue));
    }

    #[test]
    fn full_line_accepts_nothing() {
        let mut lines = PatternLines::default();
        lines.fill(row(1), Color::Red, 2);

        assert!(!lines.accepts(row(1), Color::Red));
    }

    #[test]
    fn fill_returns_tiles_beyond_capacity() {
        let mut lines = PatternLines::default();

        let overflow = lines.fill(row(1), Color::Black, 4);

        assert_eq!(overflow, 2);
        assert_eq!(lines.content(row(1)), Some((Color::Black, 2)));
    }

    #[test]
    fn take_if_full_empties_complete_line() {
        let mut lines = PatternLines::default();
        lines.fill(row(0), Color::White, 1);

        assert_eq!(lines.take_if_full(row(0)), Some(Color::White));
        assert_eq!(lines.content(row(0)), None);
    }

    #[test]
    fn take_if_full_leaves_incomplete_line_untouched() {
        let mut lines = PatternLines::default();
        lines.fill(row(3), Color::Blue, 2);

        assert_eq!(lines.take_if_full(row(3)), None);
        assert_eq!(lines.content(row(3)), Some((Color::Blue, 2)));
    }
}
