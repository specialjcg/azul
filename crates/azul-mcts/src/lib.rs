//! Monte Carlo tree search for Azul.
//!
//! The tree covers the current round only: inside a round the game is
//! deterministic. Beyond it, an [`Evaluator`] plays on a copy whose future
//! draws are reseeded every iteration (determinization), so the search never
//! relies on the hidden order of the bag.

mod agent;
mod evaluator;
mod search;
mod tree;
mod value;

pub use agent::{Agent, MctsAgent, RandomAgent};
pub use evaluator::{Evaluator, RandomPlayout};
pub use search::{Mcts, MoveStats, SearchConfig, SearchReport};
pub use value::Value;
