use super::{Floor, PatternLines, Wall};
use crate::moves::Destination;
use crate::{Color, Row, Score, TileCounts};

/// Everything a single player owns: pattern lines, wall, floor and score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlayerBoard {
    pattern_lines: PatternLines,
    wall: Wall,
    floor: Floor,
    score: Score,
}

impl PlayerBoard {
    /// Current score.
    #[must_use]
    pub const fn score(&self) -> Score {
        self.score
    }

    /// The wall.
    #[must_use]
    pub const fn wall(&self) -> &Wall {
        &self.wall
    }

    /// The pattern lines.
    #[must_use]
    pub const fn pattern_lines(&self) -> &PatternLines {
        &self.pattern_lines
    }

    /// The floor line.
    #[must_use]
    pub const fn floor(&self) -> &Floor {
        &self.floor
    }

    /// Whether `row` can take `color`: the line accepts it and the wall row lacks it.
    #[must_use]
    pub fn can_receive(&self, row: Row, color: Color) -> bool {
        self.pattern_lines.accepts(row, color) && !self.wall.has_color(row, color)
    }

    /// Puts tiles on `destination`; overflow falls to the floor.
    /// Returns the tiles that did not fit on the floor either (they go to the lid).
    pub(crate) fn receive(&mut self, color: Color, amount: u8, destination: Destination) -> u8 {
        let to_floor = match destination {
            Destination::PatternLine(row) => self.pattern_lines.fill(row, color, amount),
            Destination::Floor => amount,
        };
        self.floor.add_tiles(color, to_floor)
    }

    /// Puts the first player token on the floor.
    pub(crate) fn take_first_player_token(&mut self) {
        self.floor.add_first_player_token();
    }

    /// End-of-round tiling: moves full lines to the wall, scores them, applies
    /// the floor penalty. Returns the tiles discarded to the lid.
    pub(crate) fn tile_wall(&mut self) -> TileCounts {
        let mut discarded = TileCounts::default();
        for row in Row::ALL {
            if let Some(color) = self.pattern_lines.take_if_full(row) {
                let points = self.wall.place(row, color);
                self.score.gain(points);
                discarded.add(color, row.capacity() - 1);
            }
        }
        self.score.lose(self.floor.penalty());
        discarded.absorb(&mut self.floor.clear());
        discarded
    }

    /// Adds the end-of-game wall bonus to the score.
    pub(crate) fn apply_end_bonus(&mut self) {
        self.score.gain(self.wall.end_bonus());
    }

    /// Tiles of `color` on the pattern lines and the wall (the floor is
    /// empty between rounds).
    pub(crate) fn color_count(&self, color: Color) -> u8 {
        let in_lines: u8 = Row::ALL
            .into_iter()
            .filter_map(|row| self.pattern_lines.content(row))
            .filter(|&(line_color, _)| line_color == color)
            .map(|(_, count)| count)
            .sum();
        let on_wall = Row::ALL
            .into_iter()
            .filter(|&row| self.wall.has_color(row, color))
            .count();
        in_lines + u8::try_from(on_wall).expect("a wall has five rows")
    }

    /// Tiles physically on this board (pattern lines, wall, floor).
    #[cfg(test)]
    pub(crate) fn tile_count(&self) -> u32 {
        let in_lines: u32 = Row::ALL
            .into_iter()
            .filter_map(|row| self.pattern_lines.content(row))
            .map(|(_, count)| u32::from(count))
            .sum();
        in_lines + self.wall.tile_count() + u32::from(self.floor.tile_count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(index: u8) -> Row {
        Row::new(index).expect("test row index is valid")
    }

    fn line(index: u8) -> Destination {
        Destination::PatternLine(row(index))
    }

    #[test]
    fn refuses_color_already_on_wall_row() {
        let mut board = PlayerBoard::default();
        board.receive(Color::Red, 1, line(0));
        board.tile_wall();

        assert!(!board.can_receive(row(0), Color::Red));
        assert!(board.can_receive(row(0), Color::Blue));
    }

    #[test]
    fn pattern_line_overflow_falls_to_floor() {
        let mut board = PlayerBoard::default();

        let discarded = board.receive(Color::Blue, 3, line(0));

        assert_eq!(discarded, 0);
        assert_eq!(board.floor().penalty(), 2);
    }

    #[test]
    fn floor_overflow_is_discarded() {
        let mut board = PlayerBoard::default();

        let discarded = board.receive(Color::Blue, 9, Destination::Floor);

        assert_eq!(discarded, 2);
    }

    /// Board with a full Yellow line in row 2 and one Red tile in row 3.
    fn board_ready_to_tile() -> PlayerBoard {
        let mut board = PlayerBoard::default();
        board.receive(Color::Yellow, 3, line(2));
        board.receive(Color::Red, 1, line(3));
        board
    }

    #[test]
    fn tiling_moves_full_line_to_wall_and_scores_it() {
        let mut board = board_ready_to_tile();

        board.tile_wall();

        assert!(board.wall().has_color(row(2), Color::Yellow));
        assert_eq!(board.score().value(), 1);
    }

    #[test]
    fn tiling_discards_extra_tiles_of_full_line() {
        let mut board = board_ready_to_tile();

        let discarded = board.tile_wall();

        assert_eq!(discarded.count(Color::Yellow), 2);
    }

    #[test]
    fn tiling_keeps_incomplete_line() {
        let mut board = board_ready_to_tile();

        board.tile_wall();

        assert_eq!(board.pattern_lines().content(row(3)), Some((Color::Red, 1)));
    }

    #[test]
    fn tiling_applies_floor_penalty_without_going_below_zero() {
        let mut board = PlayerBoard::default();
        board.receive(Color::White, 1, line(0));
        board.receive(Color::Black, 3, Destination::Floor);

        let discarded = board.tile_wall();

        assert_eq!(board.score().value(), 0);
        assert_eq!(discarded.count(Color::Black), 3);
        assert_eq!(board.floor().penalty(), 0);
    }

    #[test]
    fn end_bonus_adds_wall_bonus_to_score() {
        let mut board = PlayerBoard::default();
        for color in Color::ALL {
            board.receive(color, 1, line(0));
            board.tile_wall();
        }
        let score_before_bonus = board.score().value();

        board.apply_end_bonus();

        assert_eq!(board.score().value(), score_before_bonus + 2);
    }
}
