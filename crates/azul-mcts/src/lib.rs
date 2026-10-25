//! Monte Carlo tree search for Azul.
//!
//! The tree covers the current round only: inside a round the game is
//! deterministic. Beyond it, an [`Evaluator`] plays on a copy whose future
//! draws are reseeded every iteration (determinization), so the search never
//! relies on the hidden order of the bag.

mod agent;
mod evaluator;
pub mod heuristic;
mod noise;
mod playout;
mod random;
mod search;
mod session;
mod tree;
mod value;

pub use agent::{Agent, MctsAgent, PolicyAgent, RandomAgent};
pub use evaluator::{Evaluation, Evaluator};
pub use noise::RootNoise;
pub use playout::{GreedyPolicy, Horizon, Playout, PlayoutPolicy, UniformPolicy};
pub use search::{Mcts, MoveStats, Rivalry, SearchConfig, SearchReport, Selection};
pub use session::{LeafRequest, SearchSession};
pub use value::Value;
