//! Sequential probability ratio test: stops a match as soon as its result
//! tells whether the contender is stronger by a margin.

use crate::MatchResult;

/// What a match says about the contender so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// At least `elo1` stronger: the alternative hypothesis holds.
    Stronger,
    /// No more than `elo0` stronger: the null hypothesis holds.
    NotStronger,
    /// Too few games to tell.
    Undecided,
}

/// Test of `elo0` against `elo1`, with error rates `alpha` (wrongly
/// accepting the contender) and `beta` (wrongly rejecting it).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprt {
    /// Expected score under the null hypothesis.
    null_score: f64,
    /// Expected score under the alternative hypothesis.
    alternative_score: f64,
    /// Log-likelihood ratio below which the null hypothesis is accepted.
    lower_bound: f64,
    /// Log-likelihood ratio above which the alternative is accepted.
    upper_bound: f64,
}

impl Sprt {
    /// Error rate used for both kinds of mistakes by default.
    pub const DEFAULT_ERROR_RATE: f64 = 0.05;

    /// Test of `elo0` against `elo1` at tables of `players`, with the given
    /// error rates.
    #[must_use]
    pub fn new(elo0: f64, elo1: f64, players: u8, alpha: f64, beta: f64) -> Self {
        Self {
            null_score: expected_score(elo0, players),
            alternative_score: expected_score(elo1, players),
            lower_bound: (beta / (1.0 - alpha)).ln(),
            upper_bound: ((1.0 - beta) / alpha).ln(),
        }
    }

    /// Log-likelihood ratio of the alternative against the null hypothesis,
    /// by the normal approximation of the score. One win and one loss are
    /// added beforehand, so that a few lucky games do not end the test.
    #[must_use]
    pub fn log_likelihood_ratio(&self, result: &MatchResult) -> f64 {
        let wins = f64::from(result.contender_wins) + 1.0;
        let losses = f64::from(result.opponent_wins) + 1.0;
        let draws = f64::from(result.draws);
        let games = wins + losses + draws;
        let mean = (wins + draws / 2.0) / games;
        let variance =
            (wins * (1.0 - mean).powi(2) + draws * (0.5 - mean).powi(2) + losses * mean.powi(2))
                / games;
        let (null, alternative) = (self.null_score, self.alternative_score);
        games * (alternative - null) * (2.0 * mean - null - alternative) / (2.0 * variance)
    }

    /// Verdict on `result`.
    #[must_use]
    pub fn verdict(&self, result: &MatchResult) -> Verdict {
        let ratio = self.log_likelihood_ratio(result);
        if ratio >= self.upper_bound {
            Verdict::Stronger
        } else if ratio <= self.lower_bound {
            Verdict::NotStronger
        } else {
            Verdict::Undecided
        }
    }
}

/// Expected score of a side `elo` points stronger than each of the others
/// at a table of `players`: its share of the table when even.
fn expected_score(elo: f64, players: u8) -> f64 {
    let others = f64::from(players) - 1.0;
    1.0 / (1.0 + others * 10_f64.powf(-elo / 400.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn result(contender_wins: u32, opponent_wins: u32) -> MatchResult {
        MatchResult {
            contender_wins,
            opponent_wins,
            draws: 0,
        }
    }

    fn test() -> Sprt {
        Sprt::new(
            0.0,
            35.0,
            2,
            Sprt::DEFAULT_ERROR_RATE,
            Sprt::DEFAULT_ERROR_RATE,
        )
    }

    #[test]
    fn thirty_five_elo_is_a_score_of_fifty_five_percent() {
        assert!((expected_score(35.0, 2) - 0.5502).abs() < 1e-4);
        assert!((expected_score(0.0, 2) - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn even_contender_scores_its_share_of_the_table() {
        assert!((expected_score(0.0, 4) - 0.25).abs() < f64::EPSILON);
        assert!((expected_score(0.0, 3) - 1.0 / 3.0).abs() < f64::EPSILON);
    }

    #[test]
    fn stronger_contender_scores_more_than_its_share() {
        assert!(expected_score(35.0, 4) > 0.25);
    }

    #[test]
    fn even_share_of_a_four_player_table_rejects_the_contender() {
        let sprt = Sprt::new(0.0, 35.0, 4, Sprt::DEFAULT_ERROR_RATE, Sprt::DEFAULT_ERROR_RATE);

        assert_eq!(sprt.verdict(&result(250, 750)), Verdict::NotStronger);
    }

    #[test]
    fn even_score_favours_the_null_hypothesis() {
        assert!(test().log_likelihood_ratio(&result(50, 50)) < 0.0);
    }

    #[test]
    fn high_score_favours_the_alternative() {
        assert!(test().log_likelihood_ratio(&result(70, 30)) > 0.0);
    }

    #[test]
    fn few_games_are_undecided() {
        assert_eq!(test().verdict(&result(5, 5)), Verdict::Undecided);
        assert_eq!(test().verdict(&result(3, 0)), Verdict::Undecided);
    }

    #[test]
    fn clear_win_accepts_the_contender() {
        assert_eq!(test().verdict(&result(300, 100)), Verdict::Stronger);
    }

    #[test]
    fn long_even_match_rejects_the_contender() {
        assert_eq!(test().verdict(&result(400, 400)), Verdict::NotStronger);
    }
}
