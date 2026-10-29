//! Margin target: the final score difference, a richer signal than the
//! result alone, squashed so that runaway games do not dominate the loss.

use azul_engine::{Game, PlayerId};

/// Score difference that maps to a margin of `tanh(1)`, about 0.76.
pub const MARGIN_SCALE: f32 = 20.0;

/// Margin target of a player who scored `own` against `opponent`, in `-1..=1`.
#[must_use]
pub fn margin_target(own: u16, opponent: u16) -> f32 {
    ((f32::from(own) - f32::from(opponent)) / MARGIN_SCALE).tanh()
}

/// Margin target of `player` in a finished `game`, against the best of the
/// other players.
#[must_use]
pub fn final_margin(game: &Game, player: PlayerId) -> f32 {
    let score = |player: PlayerId| game.board(player).score().value();
    let best_other = game
        .players()
        .filter(|&other| other != player)
        .map(score)
        .max()
        .expect("games have two players or more");
    margin_target(score(player), best_other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_scores_have_no_margin() {
        assert!(margin_target(37, 37).abs() < f32::EPSILON);
    }

    #[test]
    fn margin_is_symmetric() {
        assert!((margin_target(50, 30) + margin_target(30, 50)).abs() < f32::EPSILON);
    }

    #[test]
    fn scale_points_give_tanh_one() {
        assert!((margin_target(20, 0) - 1_f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn margin_is_bounded() {
        assert!(margin_target(u16::MAX, 0) <= 1.0);
        assert!(margin_target(0, u16::MAX) >= -1.0);
        assert!(margin_target(90, 0) > margin_target(60, 0));
    }
}
