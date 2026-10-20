//! Static judgement of a position, used when a playout stops before the end.

use azul_engine::{Game, PlayerId};

use crate::Value;

/// Points of lead that make a win about 73 % likely (one logistic unit).
const LEAD_SCALE: f64 = 10.0;

/// Value of a position from the projected score: current score plus the end
/// bonuses already secured by complete rows, columns and colors.
#[must_use]
pub fn position_value(game: &Game) -> Value {
    let projected_score = |player: PlayerId| {
        let board = game.board(player);
        i32::from(board.score().value()) + i32::from(board.wall().end_bonus())
    };
    value_of_lead(projected_score(PlayerId::First) - projected_score(PlayerId::Second))
}

/// Logistic map from the first player's projected lead to a win estimate.
fn value_of_lead(lead: i32) -> Value {
    Value::for_first_player(1.0 / (1.0 + (-f64::from(lead) / LEAD_SCALE).exp()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_position_is_worth_half() {
        assert_eq!(
            position_value(&Game::new(1)).for_player(PlayerId::First),
            0.5
        );
    }

    #[test]
    fn leader_is_favoured() {
        assert!(value_of_lead(5).for_player(PlayerId::First) > 0.5);
    }

    #[test]
    fn lead_is_symmetric_between_players() {
        let ahead = value_of_lead(8).for_player(PlayerId::First);
        let behind = value_of_lead(-8).for_player(PlayerId::Second);

        assert!((ahead - behind).abs() < 1e-12);
    }
}
