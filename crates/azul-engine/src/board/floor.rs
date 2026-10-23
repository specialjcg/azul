use crate::{Color, TileCounts};

const PENALTIES: [u16; 7] = [1, 1, 2, 2, 2, 3, 3];
const SLOTS: u8 = PENALTIES.len() as u8;

/// The floor line: tiles that could not be placed, and the first player token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Floor {
    tiles: TileCounts,
    has_first_player_token: bool,
}

impl Floor {
    /// Adds tiles and returns those beyond the seven slots (they go to the lid).
    pub(crate) fn add_tiles(&mut self, color: Color, amount: u8) -> u8 {
        let placed = amount.min(SLOTS.saturating_sub(self.occupied_slots()));
        self.tiles.add(color, placed);
        amount - placed
    }

    /// Takes the first player token, which always gets a slot.
    pub(crate) fn add_first_player_token(&mut self) {
        self.has_first_player_token = true;
    }

    /// Whether the first player token is on this floor.
    #[must_use]
    pub const fn has_first_player_token(&self) -> bool {
        self.has_first_player_token
    }

    /// Points lost at the end of the round.
    #[must_use]
    pub fn penalty(&self) -> u16 {
        PENALTIES
            .iter()
            .take(usize::from(self.occupied_slots()))
            .sum()
    }

    /// Empties the floor and returns its tiles (the token is dropped).
    pub(crate) fn clear(&mut self) -> TileCounts {
        std::mem::take(self).tiles
    }

    /// Tiles on the floor by color, token excluded.
    #[must_use]
    pub const fn tiles(&self) -> &TileCounts {
        &self.tiles
    }

    /// Tiles on the floor, token excluded.
    #[cfg(test)]
    pub(crate) fn tile_count(&self) -> u8 {
        self.tiles.total()
    }

    fn occupied_slots(&self) -> u8 {
        self.tiles.total() + u8::from(self.has_first_player_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_grows_with_each_slot() {
        let mut floor = Floor::default();

        floor.add_tiles(Color::Red, 3);

        assert_eq!(floor.penalty(), 4);
    }

    #[test]
    fn first_player_token_costs_a_slot() {
        let mut floor = Floor::default();

        floor.add_first_player_token();
        floor.add_tiles(Color::Red, 1);

        assert!(floor.has_first_player_token());
        assert_eq!(floor.penalty(), 2);
    }

    #[test]
    fn tiles_beyond_seven_slots_overflow() {
        let mut floor = Floor::default();
        floor.add_first_player_token();

        let overflow = floor.add_tiles(Color::Blue, 9);

        assert_eq!(overflow, 3);
    }

    #[test]
    fn penalty_is_capped_at_seven_slots() {
        let mut floor = Floor::default();
        floor.add_first_player_token();

        floor.add_tiles(Color::Blue, 9);

        assert_eq!(floor.penalty(), 14);
    }

    #[test]
    fn tiles_exclude_the_token() {
        let mut floor = Floor::default();
        floor.add_first_player_token();
        floor.add_tiles(Color::Yellow, 2);

        assert_eq!(floor.tiles().count(Color::Yellow), 2);
        assert_eq!(floor.tiles().total(), 2);
    }

    #[test]
    fn clear_returns_tiles_and_drops_token() {
        let mut floor = Floor::default();
        floor.add_first_player_token();
        floor.add_tiles(Color::White, 2);

        let tiles = floor.clear();

        assert_eq!(tiles.count(Color::White), 2);
        assert_eq!(floor, Floor::default());
    }
}
