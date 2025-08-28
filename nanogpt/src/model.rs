use burn::{
    config::Config,
    module::Module,
    nn::loss::{CrossEntropyLoss, CrossEntropyLossConfig},
    prelude::Backend,
    tensor::{Int, Shape, Tensor, TensorData, activation::softmax, backend::AutodiffBackend},
    train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep},
};
use burn_transformer::transformer::decoder::{DecoderTransformer, DecoderTransformerConfig};
use rand::Rng;

use crate::batcher::CharBatch;

#[derive(Module, Debug)]
pub struct NanoGpt<B: Backend> {
    transformer: DecoderTransformer<B>,
}

impl<B: Backend> NanoGpt<B> {
    pub fn text_to_tensor(device: &B::Device, text: &str, len: usize) -> Tensor<B, 2, Int> {
        let index = if text.len() > len {
            text.len() - len
        } else {
            0
        };
        let snippet = &text[index..];
        let mut tokens = Vec::with_capacity(len);

        for index in 0..len {
            tokens.push(
                snippet
                    .chars()
                    .nth(index)
                    .map(|chr| chr as u8)
                    .unwrap_or(0u8),
            );
        }

        Tensor::from_data(TensorData::new(tokens, Shape::new([1, len])), device)
    }

    pub fn tensor_to_char(tensor: Tensor<B, 3>, temperature: f64) -> char {
        assert_eq!(tensor.dims()[0], 1);
        let indices = Tensor::from_ints([tensor.clone().dims()[1] - 1], &tensor.clone().device());
        let [_, _, embds] = tensor.clone().dims();
        let output = tensor.clone().select(1, indices).reshape([embds]);
        let temp_tensor: Tensor<B, 1> =
            Tensor::from_floats([temperature], &tensor.clone().device());
        let output = softmax(output / temp_tensor, 0);

        let mut rng = rand::rng();
        let mut num = rng.random_range(0.0..1.0);
        let vec = output.to_data().to_vec::<f32>().expect("Should convert");

        for (index, item) in vec.iter().enumerate() {
            num -= item;

            if num <= 0.0 {
                return (index as u8) as char;
            }
        }

        255u8 as char
    }

    pub fn generate_sequence(
        &self,
        device: &B::Device,
        text: &str,
        context_window: usize,
        len: usize,
    ) -> String {
        let mut text = String::from(text);
        while text.len() < len {
            let tensor = Self::text_to_tensor(device, &text, context_window);
            let output = self.forward(tensor);
            text.push(Self::tensor_to_char(output, 1.0));
        }

        text
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.transformer.forward(input)
    }

    pub fn forward_classification(
        &self,
        samples: Tensor<B, 2, Int>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(samples);
        let indices = Tensor::from_ints([output.clone().dims()[1] - 1], &output.clone().device());
        let [batch, _, embds] = output.clone().dims();
        let output = output.clone().select(1, indices).reshape([batch, embds]);

        let loss = CrossEntropyLossConfig::new()
            .init(&output.clone().device())
            .forward(output.clone(), targets.clone());

        ClassificationOutput::new(loss, output, targets)
    }
}

impl<B: AutodiffBackend> TrainStep<CharBatch<B>, ClassificationOutput<B>> for NanoGpt<B> {
    fn step(&self, item: CharBatch<B>) -> burn::train::TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(item.samples, item.targets);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<CharBatch<B>, ClassificationOutput<B>> for NanoGpt<B> {
    fn step(&self, item: CharBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(item.samples, item.targets)
    }
}

#[derive(Config)]
pub struct NanoGptConfig {
    transformer_config: DecoderTransformerConfig,
}

impl NanoGptConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> NanoGpt<B> {
        let transformer = self.transformer_config.init::<B>(device);

        NanoGpt { transformer }
    }
}
