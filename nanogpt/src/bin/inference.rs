#![recursion_limit = "256"]

use std::path::Path;

use burn::{
    backend::{Wgpu, wgpu::WgpuDevice},
    config::Config,
    module::Module,
    prelude::Backend,
    record::{CompactRecorder, Recorder},
};
use nanogpt::{model::NanoGpt, training::TrainingConfig};

fn infer<B: Backend>(dir: &str, device: &B::Device) -> NanoGpt<B> {
    let config = TrainingConfig::load(&Path::new(&format!("{dir}/config.json")))
        .expect("Trained model should exist");
    let record = CompactRecorder::new()
        .load(format!("{dir}/model").into(), device)
        .expect("Should find model");
    let model = config.model.init::<B>(device).load_record(record);

    model
}

fn main() {
    type MyBackend = Wgpu;
    let device = WgpuDevice::default();

    let model = infer::<MyBackend>("/tmp/nanogpt", &device);
    let mut text = String::from("To be or not to ");
    println!("Prompt Input: {}", text);
    print!("{}", text);
    loop {
        let tensor = NanoGpt::text_to_tensor(&device, &text, 64);
        let output = model.forward(tensor);
        let chr = NanoGpt::tensor_to_char(output, 0.5);
        text.push(chr);
        print!("{}", chr);
    }
}
