use burn::prelude::Device;

/// Device for training and inference: the first CUDA GPU when built with
/// the `cuda` feature, the CPU otherwise.
#[must_use]
pub fn default_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Device::flex()
    }
}
