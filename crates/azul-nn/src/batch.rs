use azul_encoding::{FEATURE_COUNT, MOVE_SLOTS, Position, Sample, TOKEN_COUNT, TOKEN_TYPES};
use azul_engine::MAX_PLAYER_COUNT;
use burn::prelude::*;

/// Samples stacked into tensors.
#[derive(Debug, Clone)]
pub struct Batch {
    /// `[batch, TOKEN_COUNT, FEATURE_COUNT]`.
    pub tokens: Tensor<3>,
    /// `[batch, TOKEN_COUNT]`, the same roles for every sample.
    pub token_types: Tensor<2, Int>,
    /// Visit shares, `[batch, MOVE_SLOTS]`.
    pub policy: Tensor<2>,
    /// Share of the win of every seat, the player to move first,
    /// `[batch, MAX_PLAYER_COUNT]`.
    pub value: Tensor<2>,
    /// Margin targets, 0 where unknown, `[batch, 1]`.
    pub margin: Tensor<2>,
    /// 1 where the margin is known, else 0, `[batch, 1]`.
    pub margin_known: Tensor<2>,
    /// Samples whose margin is known.
    pub margin_count: usize,
}

impl Batch {
    /// Stacks `samples` on `device`.
    #[must_use]
    pub fn new(samples: &[Sample], device: &Device) -> Self {
        let count = samples.len();
        let positions: Vec<&Position> = samples.iter().map(|sample| &sample.position).collect();
        let (tokens, token_types) = position_tensors(&positions, device);
        let policy: Vec<f32> = samples.iter().flat_map(|sample| sample.policy).collect();
        let value: Vec<f32> = samples.iter().flat_map(|sample| sample.value).collect();
        let margin: Vec<f32> = samples
            .iter()
            .map(|sample| sample.margin.unwrap_or(0.0))
            .collect();
        let margin_known: Vec<f32> = samples
            .iter()
            .map(|sample| if sample.margin.is_some() { 1.0 } else { 0.0 })
            .collect();
        Self {
            tokens,
            token_types,
            policy: Tensor::from_data(TensorData::new(policy, [count, MOVE_SLOTS]), device),
            value: Tensor::from_data(TensorData::new(value, [count, MAX_PLAYER_COUNT]), device),
            margin: Tensor::from_data(TensorData::new(margin, [count, 1]), device),
            margin_known: Tensor::from_data(TensorData::new(margin_known, [count, 1]), device),
            margin_count: samples
                .iter()
                .filter(|sample| sample.margin.is_some())
                .count(),
        }
    }
}

/// Network inputs for `positions`: tokens and their roles.
pub(crate) fn position_tensors(
    positions: &[&Position],
    device: &Device,
) -> (Tensor<3>, Tensor<2, Int>) {
    let count = positions.len();
    let tokens: Vec<f32> = positions
        .iter()
        .flat_map(|position| position.tokens.as_flattened().iter().copied())
        .collect();
    let token_types: Vec<i64> = positions
        .iter()
        .flat_map(|_| TOKEN_TYPES.map(i64::from))
        .collect();
    (
        Tensor::from_data(
            TensorData::new(tokens, [count, TOKEN_COUNT, FEATURE_COUNT]),
            device,
        ),
        Tensor::from_data(TensorData::new(token_types, [count, TOKEN_COUNT]), device),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{device, opening_sample};

    #[test]
    fn stacks_samples_along_the_first_axis() {
        let batch = Batch::new(
            &[opening_sample(1), opening_sample(2), opening_sample(3)],
            &device(),
        );

        assert_eq!(batch.tokens.dims(), [3, TOKEN_COUNT, FEATURE_COUNT]);
        assert_eq!(batch.token_types.dims(), [3, TOKEN_COUNT]);
        assert_eq!(batch.policy.dims(), [3, MOVE_SLOTS]);
        assert_eq!(batch.value.dims(), [3, MAX_PLAYER_COUNT]);
    }

    #[test]
    fn keeps_value_targets() {
        let mut sample = opening_sample(1);
        sample.value = [1.0, 0.0, 0.0, 0.0];

        let values: Vec<f32> = Batch::new(&[sample], &device())
            .value
            .into_data()
            .try_to_vec()
            .expect("tensor holds f32");

        assert_eq!(values, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn unknown_margins_are_masked() {
        let mut known = opening_sample(1);
        known.margin = Some(-0.5);
        let mut unknown = opening_sample(2);
        unknown.margin = None;

        let batch = Batch::new(&[known, unknown], &device());
        let floats = |tensor: Tensor<2>| -> Vec<f32> {
            tensor.into_data().try_to_vec().expect("tensor holds f32")
        };

        assert_eq!(batch.margin_count, 1);
        assert_eq!(floats(batch.margin), vec![-0.5, 0.0]);
        assert_eq!(floats(batch.margin_known), vec![1.0, 0.0]);
    }
}
