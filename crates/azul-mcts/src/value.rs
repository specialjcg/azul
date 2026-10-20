use azul_engine::{Outcome, PlayerId};

const WIN: f64 = 1.0;
const DRAW: f64 = 0.5;
const LOSS: f64 = 0.0;

/// Expected result from the first player's point of view: 1 win, 0.5 draw, 0 loss.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Value(f64);

impl Value {
    /// Value of a finished game.
    #[must_use]
    pub const fn from_outcome(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Winner(PlayerId::First) => Self(WIN),
            Outcome::Winner(PlayerId::Second) => Self(LOSS),
            Outcome::Draw => Self(DRAW),
        }
    }

    /// Value for the first player, clamped to `0.0..=1.0`.
    #[must_use]
    pub fn for_first_player(expected: f64) -> Self {
        Self(expected.clamp(LOSS, WIN))
    }

    /// Expected result from `player`'s point of view.
    #[must_use]
    pub const fn for_player(self, player: PlayerId) -> f64 {
        match player {
            PlayerId::First => self.0,
            PlayerId::Second => WIN - self.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_is_one_for_winner_and_zero_for_loser() {
        let value = Value::from_outcome(Outcome::Winner(PlayerId::Second));

        assert_eq!(value.for_player(PlayerId::Second), WIN);
        assert_eq!(value.for_player(PlayerId::First), LOSS);
    }

    #[test]
    fn draw_is_half_for_both() {
        let value = Value::from_outcome(Outcome::Draw);

        assert_eq!(value.for_player(PlayerId::First), DRAW);
        assert_eq!(value.for_player(PlayerId::Second), DRAW);
    }

    #[test]
    fn estimate_is_clamped_to_unit_interval() {
        assert_eq!(
            Value::for_first_player(1.7).for_player(PlayerId::First),
            WIN
        );
    }
}
