//! Rounds dealt from outside, to replay games recorded elsewhere.

use thiserror::Error;

use super::Game;
use super::supply::TILES_PER_COLOR;
use crate::{Color, FACTORY_COUNT, TileCounts};

/// Bag, lid and factories right after the deal of a round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Deal {
    /// Tiles on each factory.
    pub factories: [TileCounts; FACTORY_COUNT],
    /// Tiles left in the bag.
    pub bag: TileCounts,
    /// Tiles waiting in the lid.
    pub lid: TileCounts,
}

/// Why a deal was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DealError {
    /// Moves were already played this round, or the game is over.
    #[error("a deal replaces a round before its first move")]
    RoundUnderway,
    /// Deals are recorded for two-player games only.
    #[error("a deal replaces the round of a two-player game")]
    NotTwoPlayers,
    /// The deal does not hold the tiles the boards leave out.
    #[error("deal holds {dealt} {color:?} tiles, the boards leave {expected}")]
    TileCountMismatch {
        /// Color whose count is wrong.
        color: Color,
        /// Tiles of that color in the deal.
        dealt: u8,
        /// Tiles of that color off the boards.
        expected: u8,
    },
}

impl Game {
    /// Replaces the deal of the current round, before its first move.
    ///
    /// # Errors
    ///
    /// When the round is underway, or when the deal and the boards do not
    /// add up to every tile of the game.
    pub fn redeal(&mut self, deal: Deal) -> Result<(), DealError> {
        if self.player_count != 2 {
            return Err(DealError::NotTwoPlayers);
        }
        if self.outcome.is_some() || !self.table.is_fresh() {
            return Err(DealError::RoundUnderway);
        }
        for color in Color::ALL {
            let dealt = deal.bag.count(color)
                + deal.lid.count(color)
                + deal
                    .factories
                    .iter()
                    .map(|tiles| tiles.count(color))
                    .sum::<u8>();
            let on_boards: u8 = self
                .boards
                .iter()
                .map(|board| board.color_count(color))
                .sum();
            let expected = TILES_PER_COLOR - on_boards;
            if dealt != expected {
                return Err(DealError::TileCountMismatch {
                    color,
                    dealt,
                    expected,
                });
            }
        }
        self.table.deal(deal.factories);
        self.supply.replace(deal.bag, deal.lid);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Destination, FactoryId, Row, Source};

    /// The deal of `seed`'s first round, built from what a game shows.
    fn first_round_of(seed: u64) -> Deal {
        let game = Game::new(seed);
        let mut deal = Deal::default();
        for (index, factory) in deal.factories.iter_mut().enumerate() {
            let id =
                FactoryId::new(u8::try_from(index).expect("few factories")).expect("valid factory");
            *factory = *game.tiles(Source::Factory(id));
        }
        for color in Color::ALL {
            let on_factories: u8 = deal.factories.iter().map(|tiles| tiles.count(color)).sum();
            deal.bag.add(color, TILES_PER_COLOR - on_factories);
        }
        deal
    }

    #[test]
    fn deal_replaces_factories_of_a_fresh_round() {
        let mut game = Game::new(1);

        game.redeal(first_round_of(2)).expect("valid deal");

        assert_eq!(game, {
            let mut expected = Game::new(1);
            expected.table = Game::new(2).table;
            expected
                .supply
                .replace(first_round_of(2).bag, TileCounts::default());
            expected
        });
    }

    #[test]
    fn deal_is_refused_once_the_round_is_underway() {
        let mut game = Game::new(3);
        let opening = game.legal_moves()[0];
        game.play(opening).expect("legal move");

        assert_eq!(
            game.redeal(first_round_of(4)),
            Err(DealError::RoundUnderway)
        );
    }

    #[test]
    fn deal_missing_a_tile_is_refused() {
        let mut deal = first_round_of(5);
        deal.bag.remove(Color::Red);

        assert_eq!(
            Game::new(5).redeal(deal),
            Err(DealError::TileCountMismatch {
                color: Color::Red,
                dealt: TILES_PER_COLOR - 1,
                expected: TILES_PER_COLOR,
            })
        );
    }

    #[test]
    fn deal_counts_the_tiles_left_on_the_boards() {
        let mut game = Game::new(6);
        // A first row is full with one tile, which stays on the wall.
        let first_row_pick = game
            .legal_moves()
            .into_iter()
            .find(|candidate| {
                candidate.destination == Destination::PatternLine(Row::new(0).expect("first row"))
            })
            .expect("a first row pick");
        game.play(first_row_pick).expect("legal move");
        while game.round() == 1 {
            let next = game.legal_moves()[0];
            game.play(next).expect("legal move");
        }

        let error = game
            .redeal(first_round_of(7))
            .expect_err("tiles sit on the boards");

        assert!(
            matches!(error, DealError::TileCountMismatch { .. }),
            "{error}"
        );
    }
}
