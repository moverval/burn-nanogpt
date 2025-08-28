#![recursion_limit = "256"]
use std::path::Path;

use burn::{
    backend::{Autodiff, Wgpu, wgpu::WgpuDevice},
    optim::AdamConfig,
};
use burn_transformer::transformer::decoder::DecoderTransformerConfig;
use nanogpt::model::NanoGptConfig;
use nanogpt::training::{TrainingConfig, train};

fn main() {
    type MyBackend = Wgpu;
    type MyAutodiffBackend = Autodiff<MyBackend>;
    let d_input = 64;
    let gpt_config = NanoGptConfig::new(
        DecoderTransformerConfig::new(d_input, 256, 256)
            .with_d_blocks(5)
            .with_d_model(256),
    );
    let training_config = TrainingConfig::new(gpt_config, AdamConfig::new())
        .with_num_epochs(1)
        .with_d_input(d_input)
        .with_num_workers(6);
    let device = WgpuDevice::default();
    train::<MyAutodiffBackend>(&Path::new("/tmp/nanogpt"), training_config, device);
    // let model = gpt_config.init::<MyBackend>(&device);
    // let tensor = Tensor::from_data(TensorData::new([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].to_vec(), Shape::new([1, 16])), &device);
    // let result = model.forward(tensor);
    // println!("Result: {}", result.to_data());
}
