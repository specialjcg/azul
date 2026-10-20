//! Transformer network predicting move priors and the result of a position.

mod batch;
mod model;
#[cfg(test)]
mod test_support;

pub use batch::Batch;
pub use model::{AzulNet, ModelConfig, Prediction};
