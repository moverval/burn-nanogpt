#![recursion_limit = "256"]
use std::path::Path;

use burn::{
    backend::{Autodiff, Wgpu, wgpu::WgpuDevice},
    optim::AdamConfig,
    tensor::{Shape, Tensor, TensorData},
};
use burn_transformer::transformer::decoder::DecoderTransformerConfig;
use model::NanoGptConfig;
use training::{TrainingConfig, train};

pub mod batcher;
pub mod dataset;
pub mod model;
pub mod training;

fn main() {
    println!("Hello, world!");
    type MyBackend = Wgpu;
    type MyAutodiffBackend = Autodiff<MyBackend>;
    let gpt_config =
        NanoGptConfig::new(DecoderTransformerConfig::new(16, 256, 256).with_d_blocks(2));
    let training_config = TrainingConfig::new(gpt_config, AdamConfig::new()).with_num_epochs(1);
    let device = WgpuDevice::default();
    train::<MyAutodiffBackend>(&Path::new("/tmp/nanogpt"), training_config, device);
    // let model = gpt_config.init::<MyBackend>(&device);
    // let tensor = Tensor::from_data(TensorData::new([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].to_vec(), Shape::new([1, 16])), &device);
    // let result = model.forward(tensor);
    // println!("Result: {}", result.to_data());
}
