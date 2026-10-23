use crate::row::ROW_COUNT;
use crate::{Color, Row};

const SIDE: usize = ROW_COUNT;
const ROW_BONUS: u16 = 2;
const COLUMN_BONUS: u16 = 7;
const COLOR_BONUS: u16 = 10;

/// The 5×5 wall, one bit per cell. Cell colors follow the fixed Azul pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Wall(u32);

impl Wall {
    /// Column where `color` sits in `row`.
    #[must_use]
    pub const fn column_of(row: Row, color: Color) -> usize {
        (color.index() + row.index()) % SIDE
    }

    /// Whether `row` already holds `color`.
    #[must_use]
    pub fn has_color(&self, row: Row, color: Color) -> bool {
        self.is_filled(row.index(), Self::column_of(row, color))
    }

    /// Places `color` in `row` and returns the adjacency points it scores.
    pub(crate) fn place(&mut self, row: Row, color: Color) -> u16 {
        let column = Self::column_of(row, color);
        debug_assert!(
            !self.is_filled(row.index(), column),
            "wall cell already filled"
        );
        self.0 |= Self::bit(row.index(), column);
        self.adjacency_points(row.index(), column)
    }

    /// Whether at least one horizontal row is complete (end-of-game trigger).
    #[must_use]
    pub fn has_complete_row(&self) -> bool {
        self.complete_row_count() > 0
    }

    /// Number of complete horizontal rows (tie-breaker).
    #[must_use]
    pub fn complete_row_count(&self) -> usize {
        (0..SIDE)
            .filter(|&row_index| (0..SIDE).all(|column| self.is_filled(row_index, column)))
            .count()
    }

    /// End-of-game bonus: +2 per row, +7 per column, +10 per complete color.
    #[must_use]
    pub fn end_bonus(&self) -> u16 {
        let complete_columns = (0..SIDE)
            .filter(|&column| (0..SIDE).all(|row_index| self.is_filled(row_index, column)))
            .count();
        let complete_colors = Color::ALL
            .into_iter()
            .filter(|&color| Row::ALL.into_iter().all(|row| self.has_color(row, color)))
            .count();
        bonus(self.complete_row_count(), ROW_BONUS)
            + bonus(complete_columns, COLUMN_BONUS)
            + bonus(complete_colors, COLOR_BONUS)
    }

    /// Tiles on the wall.
    #[cfg(test)]
    pub(crate) const fn tile_count(&self) -> u32 {
        self.0.count_ones()
    }

    const fn bit(row_index: usize, column: usize) -> u32 {
        1 << (row_index * SIDE + column)
    }

    const fn is_filled(&self, row_index: usize, column: usize) -> bool {
        self.0 & Self::bit(row_index, column) != 0
    }

    fn adjacency_points(&self, row_index: usize, column: usize) -> u16 {
        let horizontal = self.run_length(row_index, column, (0, 1));
        let vertical = self.run_length(row_index, column, (1, 0));
        match (horizontal, vertical) {
            (1, 1) => 1,
            (1, _) => vertical,
            (_, 1) => horizontal,
            _ => horizontal + vertical,
        }
    }

    /// Length of the contiguous run through a cell along one axis.
    fn run_length(&self, row_index: usize, column: usize, step: (usize, usize)) -> u16 {
        let forward = self.filled_cells_from(row_index, column, step, usize::checked_add);
        let backward = self.filled_cells_from(row_index, column, step, usize::checked_sub);
        1 + forward + backward
    }

    fn filled_cells_from(
        &self,
        row_index: usize,
        column: usize,
        step: (usize, usize),
        advance: fn(usize, usize) -> Option<usize>,
    ) -> u16 {
        let mut cell = (row_index, column);
        let mut count = 0;
        while let (Some(next_row), Some(next_column)) =
            (advance(cell.0, step.0), advance(cell.1, step.1))
        {
            if next_row >= SIDE || next_column >= SIDE || !self.is_filled(next_row, next_column) {
                break;
            }
            cell = (next_row, next_column);
            count += 1;
        }
        count
    }
}

fn bonus(count: usize, points_each: u16) -> u16 {
    // At most five rows, columns or colors, so the cast never truncates.
    count as u16 * points_each
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(index: u8) -> Row {
        Row::new(index).expect("test row index is valid")
    }

    fn wall_with(cells: &[(u8, Color)]) -> Wall {
        let mut wall = Wall::default();
        for &(row_index, color) in cells {
            wall.place(row(row_index), color);
        }
        wall
    }

    #[test]
    fn colors_shift_one_column_right_per_row() {
        assert_eq!(Wall::column_of(row(0), Color::Blue), 0);
        assert_eq!(Wall::column_of(row(1), Color::Blue), 1);
        assert_eq!(Wall::column_of(row(1), Color::White), 0);
        assert_eq!(Wall::column_of(row(4), Color::Yellow), 0);
    }

    #[test]
    fn remembers_placed_color() {
        let wall = wall_with(&[(2, Color::Red)]);

        assert!(wall.has_color(row(2), Color::Red));
        assert!(!wall.has_color(row(2), Color::Blue));
    }

    #[test]
    fn isolated_tile_scores_one() {
        let mut wall = Wall::default();

        assert_eq!(wall.place(row(0), Color::Blue), 1);
    }

    #[test]
    fn horizontal_run_scores_its_length() {
        let mut wall = wall_with(&[(0, Color::Blue), (0, Color::Yellow)]);

        assert_eq!(wall.place(row(0), Color::Red), 3);
    }

    #[test]
    fn vertical_run_scores_its_length() {
        // Column 0 holds Blue in row 0 and White in row 1.
        let mut wall = wall_with(&[(0, Color::Blue)]);

        assert_eq!(wall.place(row(1), Color::White), 2);
    }

    #[test]
    fn tile_joining_both_runs_scores_both_lengths() {
        // Row 1: White(col 0) placed below Blue(col 0); Blue(col 1) next to it.
        let mut wall = wall_with(&[(0, Color::Blue), (1, Color::Blue)]);

        assert_eq!(wall.place(row(1), Color::White), 4);
    }

    #[test]
    fn gap_breaks_the_run() {
        let mut wall = wall_with(&[(0, Color::Blue)]);

        assert_eq!(wall.place(row(0), Color::Red), 1);
    }

    #[test]
    fn complete_row_triggers_end_and_earns_two() {
        let wall = wall_with(&Color::ALL.map(|color| (3, color)));

        assert!(wall.has_complete_row());
        assert_eq!(wall.complete_row_count(), 1);
        assert_eq!(wall.end_bonus(), 2);
    }

    #[test]
    fn complete_column_earns_seven() {
        let column_zero = Row::ALL.map(|row| {
            let color = Color::ALL
                .into_iter()
                .find(|&color| Wall::column_of(row, color) == 0)
                .expect("every row has a color in column 0");
            (row.index() as u8, color)
        });
        let wall = wall_with(&column_zero);

        assert!(!wall.has_complete_row());
        assert_eq!(wall.end_bonus(), 7);
    }

    #[test]
    fn complete_color_earns_ten() {
        let wall = wall_with(&Row::ALL.map(|row| (row.index() as u8, Color::Red)));

        assert_eq!(wall.end_bonus(), 10);
    }
}
