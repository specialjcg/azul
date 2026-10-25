use super::supply::Supply;
use crate::{Color, FACTORY_COUNT, FactoryId, MAX_FACTORY_COUNT, Source, TileCounts};

pub(crate) const TILES_PER_FACTORY: usize = 4;

/// Tiles taken by one move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Taken {
    pub(crate) amount: u8,
    pub(crate) with_first_player_token: bool,
}

/// Factories, center, and whether the first player token is still in the center.
/// Only the first `factory_count` factories are in play; the others stay empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Table {
    factories: [TileCounts; MAX_FACTORY_COUNT],
    factory_count: u8,
    center: TileCounts,
    has_first_player_token: bool,
}

impl Table {
    /// An empty table of `factory_count` factories, at most [`MAX_FACTORY_COUNT`].
    pub(crate) fn new(factory_count: u8) -> Self {
        debug_assert!(usize::from(factory_count) <= MAX_FACTORY_COUNT);
        Self {
            factories: [TileCounts::default(); MAX_FACTORY_COUNT],
            factory_count,
            center: TileCounts::default(),
            has_first_player_token: false,
        }
    }

    /// Number of factories in play.
    pub(crate) const fn factory_count(&self) -> usize {
        self.factory_count as usize
    }

    /// The factories in play.
    fn factory_ids(&self) -> &'static [FactoryId] {
        &FactoryId::ALL[..self.factory_count()]
    }

    /// Fills each factory with four tiles and puts the token back in the center.
    pub(crate) fn refill(&mut self, supply: &mut Supply) {
        debug_assert!(self.is_empty(), "refilling a table that still has tiles");
        let in_play = self.factory_count();
        for factory in &mut self.factories[..in_play] {
            for color in std::iter::from_fn(|| supply.draw()).take(TILES_PER_FACTORY) {
                factory.add(color, 1);
            }
        }
        self.has_first_player_token = true;
    }

    /// Puts the factories of a two-player game out, the center empty but for
    /// the token.
    pub(crate) fn deal(&mut self, factories: [TileCounts; FACTORY_COUNT]) {
        debug_assert_eq!(self.factory_count(), FACTORY_COUNT);
        self.factories[..FACTORY_COUNT].copy_from_slice(&factories);
        self.center = TileCounts::default();
        self.has_first_player_token = true;
    }

    /// Whether no tile was taken yet this round.
    pub(crate) fn is_fresh(&self) -> bool {
        self.has_first_player_token && self.center.is_empty()
    }

    /// Whether the first player token is still in the center.
    pub(crate) const fn has_first_player_token(&self) -> bool {
        self.has_first_player_token
    }

    /// Tiles in a source.
    pub(crate) fn tiles(&self, source: Source) -> &TileCounts {
        match source {
            Source::Factory(factory_id) => &self.factories[factory_id.index()],
            Source::Center => &self.center,
        }
    }

    /// Whether every factory and the center are empty (end of drafting).
    pub(crate) fn is_empty(&self) -> bool {
        self.center.is_empty() && self.factories.iter().all(TileCounts::is_empty)
    }

    /// Every non-empty (source, color) pair.
    pub(crate) fn picks(&self) -> impl Iterator<Item = (Source, Color)> + '_ {
        self.factory_ids()
            .iter()
            .map(|&factory_id| Source::Factory(factory_id))
            .chain(std::iter::once(Source::Center))
            .flat_map(|source| {
                self.tiles(source)
                    .colors()
                    .map(move |color| (source, color))
            })
    }

    /// Takes every tile of `color` from `source`. A factory's other tiles slide
    /// to the center; the first taker from the center gets the token.
    pub(crate) fn take(&mut self, source: Source, color: Color) -> Taken {
        match source {
            Source::Factory(factory_id) => {
                let factory = &mut self.factories[factory_id.index()];
                let amount = factory.take_all(color);
                self.center.absorb(factory);
                Taken {
                    amount,
                    with_first_player_token: false,
                }
            }
            Source::Center => Taken {
                amount: self.center.take_all(color),
                with_first_player_token: std::mem::take(&mut self.has_first_player_token),
            },
        }
    }

    /// Tiles on the table.
    #[cfg(test)]
    pub(crate) fn tile_count(&self) -> u32 {
        self.factories
            .iter()
            .chain(std::iter::once(&self.center))
            .map(|tiles| u32::from(tiles.total()))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factory(index: u8) -> Source {
        Source::Factory(FactoryId::new(index).expect("test factory index is valid"))
    }

    fn refilled_table() -> Table {
        let mut table = Table::new(5);
        table.refill(&mut Supply::new(3));
        table
    }

    #[test]
    fn refill_puts_four_tiles_on_each_factory_and_token_in_center() {
        let table = refilled_table();

        for &factory_id in table.factory_ids() {
            assert_eq!(
                usize::from(table.tiles(Source::Factory(factory_id)).total()),
                TILES_PER_FACTORY
            );
        }
        assert!(table.tiles(Source::Center).is_empty());
        assert!(table.has_first_player_token);
    }

    #[test]
    fn taking_from_factory_slides_the_rest_to_center() {
        let mut table = refilled_table();
        let color = table
            .tiles(factory(0))
            .colors()
            .next()
            .expect("factory is full");
        let expected = table.tiles(factory(0)).count(color);

        let taken = table.take(factory(0), color);

        assert_eq!(taken.amount, expected);
        assert!(!taken.with_first_player_token);
        assert!(table.tiles(factory(0)).is_empty());
        assert_eq!(
            usize::from(table.tiles(Source::Center).total()),
            TILES_PER_FACTORY - usize::from(expected)
        );
    }

    #[test]
    fn first_taker_from_center_gets_the_token_once() {
        let mut table = refilled_table();
        for &factory_id in table.factory_ids() {
            let color = table.tiles(Source::Factory(factory_id)).colors().next();
            table.take(Source::Factory(factory_id), color.expect("factory is full"));
        }
        let mut center_colors = table.tiles(Source::Center).colors().collect::<Vec<_>>();
        let second_color = center_colors.pop().expect("center has tiles");
        let first_color = center_colors.pop().expect("center has two colors");

        assert!(
            table
                .take(Source::Center, first_color)
                .with_first_player_token
        );
        assert!(
            !table
                .take(Source::Center, second_color)
                .with_first_player_token
        );
    }

    #[test]
    fn picks_list_each_color_of_each_source() {
        let table = refilled_table();

        let picks: Vec<_> = table.picks().collect();

        let expected: usize = table
            .factory_ids()
            .iter()
            .map(|&factory_id| table.tiles(Source::Factory(factory_id)).colors().count())
            .sum();
        assert_eq!(picks.len(), expected);
        assert!(
            picks
                .iter()
                .all(|&(source, color)| table.tiles(source).count(color) > 0)
        );
    }

    #[test]
    fn table_is_empty_once_every_tile_is_taken() {
        let mut table = refilled_table();

        loop {
            let next_pick = table.picks().next();
            let Some((source, color)) = next_pick else {
                break;
            };
            table.take(source, color);
        }

        assert!(table.is_empty());
    }
}
