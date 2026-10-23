use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use crate::{Color, TileCounts};

pub(crate) const TILES_PER_COLOR: u8 = 20;

/// The bag tiles are drawn from, the lid discarded tiles wait in, and the
/// seeded generator that makes every draw reproducible.
///
/// Serialized without its generator, so a position sent away never reveals
/// the coming draws; deserialized, it draws from seed 0 until reseeded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(from = "Contents", into = "Contents")
)]
pub(crate) struct Supply {
    bag: TileCounts,
    lid: TileCounts,
    rng: ChaCha8Rng,
}

/// Bag and lid of a serialized [`Supply`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct Contents {
    bag: TileCounts,
    lid: TileCounts,
}

#[cfg(feature = "serde")]
impl From<Contents> for Supply {
    fn from(contents: Contents) -> Self {
        Self {
            bag: contents.bag,
            lid: contents.lid,
            rng: ChaCha8Rng::seed_from_u64(0),
        }
    }
}

#[cfg(feature = "serde")]
impl From<Supply> for Contents {
    fn from(supply: Supply) -> Self {
        Self {
            bag: supply.bag,
            lid: supply.lid,
        }
    }
}

impl Supply {
    /// A full bag of 100 tiles, empty lid.
    pub(crate) fn new(seed: u64) -> Self {
        let mut bag = TileCounts::default();
        for color in Color::ALL {
            bag.add(color, TILES_PER_COLOR);
        }
        Self {
            bag,
            lid: TileCounts::default(),
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Draws one tile, refilling the bag from the lid when it runs out.
    /// Returns `None` when both are empty.
    pub(crate) fn draw(&mut self) -> Option<Color> {
        if self.bag.is_empty() {
            self.bag.absorb(&mut self.lid);
        }
        let total = u64::from(self.bag.total());
        if total == 0 {
            return None;
        }
        // Modulo bias is below 1e-17 for at most 100 tiles.
        let mut rank = self.rng.next_u64() % total;
        let drawn = Color::ALL.into_iter().find(|&color| {
            let count = u64::from(self.bag.count(color));
            if rank < count {
                return true;
            }
            rank -= count;
            false
        })?;
        self.bag.remove(drawn);
        Some(drawn)
    }

    /// Replaces the generator; bag and lid contents are kept.
    pub(crate) fn reseed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    /// Replaces bag and lid contents; the generator is kept.
    pub(crate) fn replace(&mut self, bag: TileCounts, lid: TileCounts) {
        self.bag = bag;
        self.lid = lid;
    }

    /// Moves `tiles` into the lid.
    pub(crate) fn discard(&mut self, tiles: &mut TileCounts) {
        self.lid.absorb(tiles);
    }

    /// Tiles in bag and lid.
    #[cfg(test)]
    pub(crate) fn tile_count(&self) -> u32 {
        u32::from(self.bag.total()) + u32::from(self.lid.total())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_all(supply: &mut Supply) -> Vec<Color> {
        std::iter::from_fn(|| supply.draw()).collect()
    }

    #[test]
    fn bag_holds_twenty_tiles_of_each_color() {
        let drawn = draw_all(&mut Supply::new(7));

        for color in Color::ALL {
            let count = drawn.iter().filter(|&&tile| tile == color).count();
            assert_eq!(count, usize::from(TILES_PER_COLOR), "{color:?}");
        }
    }

    #[test]
    fn same_seed_draws_same_sequence() {
        assert_eq!(
            draw_all(&mut Supply::new(42)),
            draw_all(&mut Supply::new(42))
        );
    }

    #[test]
    fn empty_bag_refills_from_lid() {
        let mut supply = Supply::new(1);
        draw_all(&mut supply);
        let mut discarded = TileCounts::default();
        discarded.add(Color::Red, 3);

        supply.discard(&mut discarded);

        assert_eq!(draw_all(&mut supply), vec![Color::Red; 3]);
    }
}
