use burn::{
    config::Config,
    module::Module,
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig},
    prelude::Backend,
    tensor::{Bool, Int, Shape, Tensor, TensorData},
};

use crate::{
    attention::multi_head::{MultiHeadAttention, MultiHeadAttentionConfig},
    feed_forward::{FeedForward, FeedForwardConfig},
};

#[derive(Module, Debug)]
pub struct DecoderTransformer<B: Backend> {
    position: Embedding<B>,
    tokens: Embedding<B>,
    blocks: Vec<DecoderTransformerBlock<B>>,
    output: Linear<B>,
}

impl<B: Backend> DecoderTransformer<B> {
    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let x = input.clone();

        let token_count = input.dims()[1];

        let incremental: Vec<i32> = (0..token_count).map(|i| i as i32).collect();
        let incremental: Tensor<B, 2, Int> = Tensor::from_data(
            TensorData::new(incremental, Shape::new([1, token_count])),
            &input.clone().device(),
        );

        let mut x = self.tokens.forward(x) + self.position.forward(incremental);

        let mask = decode_mask::<B>(x.dims()[1], &x.device());

        for block in &self.blocks {
            x = block.forward(mask.clone(), x);
        }

        self.output.forward(x)
    }
}

#[derive(Config)]
pub struct DecoderTransformerConfig {
    #[config(default = 4)]
    d_heads: usize,
    d_input: usize,
    #[config(default = 16)]
    d_model: usize,
    d_output: usize,
    #[config(default = 1)]
    d_blocks: usize,
    d_vocab: usize,
}

impl DecoderTransformerConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> DecoderTransformer<B> {
        let position = EmbeddingConfig::new(self.d_input, self.d_model).init::<B>(device);
        let tokens = EmbeddingConfig::new(self.d_vocab, self.d_model).init::<B>(device);
        let blocks = (0..self.d_blocks)
            .map(|_| {
                DecoderTransformerBlockConfig::new(
                    self.d_heads,
                    self.d_input,
                    self.d_model,
                )
                .init::<B>(device)
            })
            .collect();
        let output = LinearConfig::new(self.d_model, self.d_output).with_bias(false).init::<B>(device);

        DecoderTransformer {
            position,
            tokens,
            blocks,
            output,
        }
    }
}

#[derive(Module, Debug)]
pub struct DecoderTransformerBlock<B: Backend> {
    normalize1: RmsNorm<B>,
    attention: MultiHeadAttention<B>,
    normalize2: RmsNorm<B>,
    feed_forward: FeedForward<B>,
}

pub fn decode_mask<B: Backend>(input_size: usize, device: &B::Device) -> Tensor<B, 4, Bool> {
    let mut vec = Vec::with_capacity(input_size * input_size);
    for i in 0..input_size {
        for j in 0..input_size {
            vec.push(if j <= i { false } else { true });
        }
    }

    Tensor::<_, 2, _>::from_data(
        TensorData::new(vec, Shape::new([input_size, input_size])),
        device,
    )
    .unsqueeze_dim::<3>(0)
    .unsqueeze_dim::<4>(0)
}

impl<B: Backend> DecoderTransformerBlock<B> {
    pub fn forward(&self, mask: Tensor<B, 4, Bool>, input: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = input;

        let x = self.normalize1.forward(x);
        let x = x.clone() + self.attention.forward(mask, x.clone(), x);
        let x = self.normalize2.forward(x);
        x.clone() + self.feed_forward.forward(x)
    }
}

#[derive(Config)]
pub struct DecoderTransformerBlockConfig {
    d_heads: usize,
    d_input: usize,
    d_model: usize,
}

impl DecoderTransformerBlockConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> DecoderTransformerBlock<B> {
        let normalize1 = RmsNormConfig::new(self.d_model).init::<B>(device);
        let normalize2 = RmsNormConfig::new(self.d_model).init::<B>(device);
        let attention = MultiHeadAttentionConfig::new(
            self.d_heads,
            self.d_model,
            self.d_model,
        )
        .init::<B>(device);
        let feed_forward = FeedForwardConfig::new(self.d_model, self.d_model, self.d_model).init::<B>(device);

        DecoderTransformerBlock {
            normalize1,
            normalize2,
            attention,
            feed_forward,
        }
    }
}
