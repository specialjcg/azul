use crate::Color;

/// Tile count per color: the content of a bag, lid, factory or the center.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TileCounts([u8; Color::COUNT]);

impl TileCounts {
    /// Tiles of `color`.
    #[must_use]
    pub const fn count(&self, color: Color) -> u8 {
        self.0[color.index()]
    }

    /// Total number of tiles.
    #[must_use]
    pub fn total(&self) -> u8 {
        self.0.iter().sum()
    }

    /// Whether there is no tile at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }

    /// Colors with at least one tile, in [`Color::ALL`] order.
    pub fn colors(&self) -> impl Iterator<Item = Color> + '_ {
        Color::ALL
            .into_iter()
            .filter(|&color| self.count(color) > 0)
    }

    /// Adds `amount` tiles of `color`.
    pub fn add(&mut self, color: Color, amount: u8) {
        self.0[color.index()] += amount;
    }

    /// Removes one tile of `color`.
    pub fn remove(&mut self, color: Color) {
        debug_assert!(self.count(color) > 0, "no {color:?} tile to remove");
        self.0[color.index()] -= 1;
    }

    /// Moves every tile of `other` into `self`.
    pub fn absorb(&mut self, other: &mut Self) {
        for color in Color::ALL {
            let amount = other.take_all(color);
            self.add(color, amount);
        }
    }

    /// Removes and returns every tile of `color`.
    pub fn take_all(&mut self, color: Color) -> u8 {
        std::mem::take(&mut self.0[color.index()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_tiles_per_color_and_in_total() {
        let mut tiles = TileCounts::default();

        tiles.add(Color::Red, 2);
        tiles.add(Color::Blue, 1);

        assert_eq!(tiles.count(Color::Red), 2);
        assert_eq!(tiles.total(), 3);
        assert_eq!(
            tiles.colors().collect::<Vec<_>>(),
            vec![Color::Blue, Color::Red]
        );
    }

    #[test]
    fn take_all_empties_one_color() {
        let mut tiles = TileCounts::default();
        tiles.add(Color::Black, 3);
        tiles.add(Color::White, 1);

        let taken = tiles.take_all(Color::Black);

        assert_eq!(taken, 3);
        assert_eq!(tiles.total(), 1);
    }

    #[test]
    fn absorb_moves_every_tile() {
        let mut center = TileCounts::default();
        let mut factory = TileCounts::default();
        factory.add(Color::Yellow, 2);

        center.absorb(&mut factory);

        assert_eq!(center.count(Color::Yellow), 2);
        assert!(factory.is_empty());
    }
}
