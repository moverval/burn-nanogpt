use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::Backend,
    tensor::{Bool, Tensor},
};

use super::Attention;

#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    heads: usize,
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> MultiHeadAttention<B> {
    fn multi_head_expand(&self, input: Tensor<B, 3>) -> Tensor<B, 4> {
        let [batch_size, seq, embeddings] = input.dims();
        assert!(embeddings % self.heads == 0);

        input
            .reshape([batch_size, seq, self.heads, embeddings / self.heads])
            .permute([0, 2, 1, 3])
    }

    fn multi_head_reduce(input: Tensor<B, 4>) -> Tensor<B, 3> {
        let [batch_size, heads, seq, embeddings] = input.dims();
        input
            .permute([0, 2, 1, 3])
            .reshape([batch_size, seq, heads * embeddings])
    }

    // [batch_size, seq, embeddings]
    pub fn forward(
        &self,
        mask: Tensor<B, 4, Bool>,
        source: Tensor<B, 3>,
        input: Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        let q = self.multi_head_expand(self.query.forward(input.clone()));
        let k = self.multi_head_expand(self.key.forward(source.clone()));
        let v = self.multi_head_expand(self.value.forward(source.clone()));

        let attention = Attention::attention(q.dims(), mask, q, k, v);

        self.output.forward(Self::multi_head_reduce(attention))
    }

    #[inline]
    pub fn forward_self(&self, mask: Tensor<B, 4, Bool>, input: Tensor<B, 3>) -> Tensor<B, 3> {
        self.forward(mask, input.clone(), input)
    }
}

#[derive(Config)]
pub struct MultiHeadAttentionConfig {
    d_heads: usize,
    d_model: usize,
    d_output: usize,
}

impl MultiHeadAttentionConfig {
    pub fn new_self_attention(
        d_heads: usize,
        d_model: usize,
        d_output: usize,
    ) -> MultiHeadAttentionConfig {
        MultiHeadAttentionConfig {
            d_heads,
            d_model,
            d_output,
        }
    }

    pub fn init<B: Backend>(&self, device: &B::Device) -> MultiHeadAttention<B> {
        let head_dim_query = self.d_heads * self.d_model;
        let head_dim_output = self.d_heads * self.d_output;

        let query = LinearConfig::new(self.d_model, head_dim_query)
            .with_bias(false)
            .init::<B>(device);
        let key = LinearConfig::new(self.d_model, head_dim_query)
            .with_bias(false)
            .init::<B>(device);
        let value = LinearConfig::new(self.d_model, head_dim_output)
            .with_bias(false)
            .init::<B>(device);
        let output = LinearConfig::new(head_dim_output, self.d_output)
            .with_bias(false)
            .init::<B>(device);

        MultiHeadAttention {
            heads: self.d_heads,
            query,
            key,
            value,
            output,
        }
    }
}
