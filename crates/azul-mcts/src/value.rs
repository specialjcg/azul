use azul_engine::{Game, MAX_PLAYER_COUNT, PlayerId};

const WIN: f64 = 1.0;
const LOSS: f64 = 0.0;

/// Expected share of the win of each player, in `0.0..=1.0`: 1 for a sole
/// winner, split evenly between the players of a draw, 0 for a loser.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Value([f64; MAX_PLAYER_COUNT]);

impl Value {
    /// Value of a finished game.
    #[must_use]
    pub fn of_finished(game: &Game) -> Self {
        let leaders = game.leaders();
        let share = WIN / leaders.len() as f64;
        let mut shares = [LOSS; MAX_PLAYER_COUNT];
        for leader in leaders {
            shares[leader.index()] = share;
        }
        Self(shares)
    }

    /// Value of a two-player game where the first player expects
    /// `expected`, clamped to `0.0..=1.0`.
    #[must_use]
    pub fn for_first_player(expected: f64) -> Self {
        let first = expected.clamp(LOSS, WIN);
        let mut shares = [LOSS; MAX_PLAYER_COUNT];
        shares[PlayerId::FIRST.index()] = first;
        shares[PlayerId::SECOND.index()] = WIN - first;
        Self(shares)
    }

    /// Value from one expected share per seat.
    #[must_use]
    pub const fn from_shares(shares: [f64; MAX_PLAYER_COUNT]) -> Self {
        Self(shares)
    }

    /// Expected result from `player`'s point of view.
    #[must_use]
    pub const fn for_player(self, player: PlayerId) -> f64 {
        self.0[player.index()]
    }

    /// Value as `root` sees it when every other player of `players` plays
    /// against it: each opponent expects what `root` does not.
    #[must_use]
    pub fn against(self, root: PlayerId, players: impl Iterator<Item = PlayerId>) -> Self {
        let own = self.for_player(root);
        let mut shares = [LOSS; MAX_PLAYER_COUNT];
        for player in players {
            shares[player.index()] = WIN - own;
        }
        shares[root.index()] = own;
        Self(shares)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAW: f64 = 0.5;

    fn finished_game(players: u8, seed: u64) -> Game {
        let mut game = Game::with_players(players, seed).expect("valid player count");
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        game
    }

    #[test]
    fn finished_game_shares_the_win_between_its_leaders() {
        let game = finished_game(3, 1);
        let leaders = game.leaders();

        let value = Value::of_finished(&game);

        for player in game.players() {
            let expected = if leaders.contains(&player) {
                WIN / leaders.len() as f64
            } else {
                LOSS
            };
            assert!((value.for_player(player) - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn shares_of_a_finished_game_add_up_to_one_win() {
        let game = finished_game(4, 2);

        let value = Value::of_finished(&game);

        let total: f64 = game.players().map(|player| value.for_player(player)).sum();
        assert!((total - WIN).abs() < 1e-12);
    }

    #[test]
    fn second_player_expects_what_the_first_does_not() {
        let value = Value::for_first_player(0.3);

        assert!((value.for_player(PlayerId::SECOND) - 0.7).abs() < 1e-12);
    }

    #[test]
    fn even_estimate_is_half_for_both() {
        let value = Value::for_first_player(DRAW);

        assert_eq!(value.for_player(PlayerId::FIRST), DRAW);
        assert_eq!(value.for_player(PlayerId::SECOND), DRAW);
    }

    #[test]
    fn estimate_is_clamped_to_unit_interval() {
        assert_eq!(
            Value::for_first_player(1.7).for_player(PlayerId::FIRST),
            WIN
        );
    }

    #[test]
    fn opponents_of_the_root_expect_what_it_does_not() {
        let third = PlayerId::new(2).expect("valid seat");
        let game = Game::with_players(3, 3).expect("valid player count");
        let value = Value::from_shares([0.5, 0.3, 0.2, 0.0]).against(third, game.players());

        assert!((value.for_player(third) - 0.2).abs() < 1e-12);
        assert!((value.for_player(PlayerId::FIRST) - 0.8).abs() < 1e-12);
        assert!((value.for_player(PlayerId::SECOND) - 0.8).abs() < 1e-12);
    }

    #[test]
    fn two_player_value_is_unchanged_against_either_player() {
        let value = Value::for_first_player(0.6);

        let game = Game::new(4);

        assert_eq!(value.against(PlayerId::FIRST, game.players()), value);
        assert_eq!(value.against(PlayerId::SECOND, game.players()), value);
    }
}
