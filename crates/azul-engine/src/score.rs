/// A player's score. Never negative: penalties stop at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
pub struct Score(u16);

impl Score {
    /// Points as a plain number.
    #[must_use]
    pub const fn value(self) -> u16 {
        self.0
    }

    /// Adds points.
    pub fn gain(&mut self, points: u16) {
        self.0 += points;
    }

    /// Removes points, stopping at zero.
    pub fn lose(&mut self, points: u16) {
        self.0 = self.0.saturating_sub(points);
    }
}
