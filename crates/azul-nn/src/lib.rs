//! Transformer network predicting move priors and the result of a position.

mod batch;
mod evaluator;
mod model;
#[cfg(test)]
mod test_support;
mod train;

pub use batch::Batch;
pub use evaluator::NetworkEvaluator;
pub use model::{AzulNet, ModelConfig, Prediction};
pub use train::{Losses, TrainConfig, Trainer, evaluate};
