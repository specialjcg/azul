//! Static judgement of a position, used when a playout stops before the end.

use azul_engine::{Game, MAX_PLAYER_COUNT, PlayerId};

use crate::Value;

/// Points of lead that make a two-player win about 73 % likely (one
/// logistic unit).
const LEAD_SCALE: f64 = 10.0;

/// Value of a position from the projected scores: current score plus the end
/// bonuses already secured by complete rows, columns and colors.
#[must_use]
pub fn position_value(game: &Game) -> Value {
    let projected_score = |player: PlayerId| {
        let board = game.board(player);
        i32::from(board.score().value()) + i32::from(board.wall().end_bonus())
    };
    let mut scores = [None; MAX_PLAYER_COUNT];
    for player in game.players() {
        scores[player.index()] = Some(projected_score(player));
    }
    value_of_scores(scores)
}

/// Softmax of the projected scores of the seats in play: with two players,
/// the logistic map of the lead.
fn value_of_scores(scores: [Option<i32>; MAX_PLAYER_COUNT]) -> Value {
    let best = scores.iter().flatten().max().copied().unwrap_or(0);
    let weights = scores.map(|score| {
        score.map_or(0.0, |score| (f64::from(score - best) / LEAD_SCALE).exp())
    });
    let total: f64 = weights.iter().sum();
    Value::from_shares(weights.map(|weight| weight / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_players(first: i32, second: i32) -> [Option<i32>; MAX_PLAYER_COUNT] {
        [Some(first), Some(second), None, None]
    }

    #[test]
    fn even_position_is_worth_half() {
        assert_eq!(
            position_value(&Game::new(1)).for_player(PlayerId::FIRST),
            0.5
        );
    }

    #[test]
    fn even_position_of_four_is_worth_a_quarter() {
        let game = Game::with_players(4, 1).expect("valid player count");

        let value = position_value(&game);

        for player in game.players() {
            assert!((value.for_player(player) - 0.25).abs() < 1e-12);
        }
    }

    #[test]
    fn leader_is_favoured() {
        assert!(value_of_scores(two_players(5, 0)).for_player(PlayerId::FIRST) > 0.5);
    }

    #[test]
    fn two_player_value_is_the_logistic_of_the_lead() {
        let logistic = 1.0 / (1.0 + (-8.0 / LEAD_SCALE).exp());

        let value = value_of_scores(two_players(20, 12)).for_player(PlayerId::FIRST);

        assert!((value - logistic).abs() < 1e-12);
    }

    #[test]
    fn lead_is_symmetric_between_players() {
        let ahead = value_of_scores(two_players(8, 0)).for_player(PlayerId::FIRST);
        let behind = value_of_scores(two_players(0, 8)).for_player(PlayerId::SECOND);

        assert!((ahead - behind).abs() < 1e-12);
    }

    #[test]
    fn seats_out_of_play_expect_nothing() {
        let value = value_of_scores([Some(3), Some(9), Some(1), None]);

        assert_eq!(value.for_player(PlayerId::new(3).expect("valid seat")), 0.0);
    }
}
