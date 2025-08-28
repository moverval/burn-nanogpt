use core::f64;

use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::Backend,
    tensor::{self, Bool, Shape, Tensor, TensorData},
};

pub mod multi_head;

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
}

impl<B: Backend> Attention<B> {
    pub fn forward<const D: usize>(
        &self,
        mask: Tensor<B, D, Bool>,
        source: Tensor<B, D>,
        input: Tensor<B, D>,
    ) -> Tensor<B, D> {
        let q = self.query.forward(input.clone());
        let k = self.key.forward(source.clone());
        let v = self.value.forward(source.clone());

        Self::attention(q.dims(), mask, q, k, v)
    }

    #[inline]
    pub fn forward_self<const D: usize>(
        &self,
        mask: Tensor<B, D, Bool>,
        input: Tensor<B, D>,
    ) -> Tensor<B, D> {
        self.forward(mask, input.clone(), input)
    }

    #[inline]
    pub fn attention<const D: usize>(
        dims: [usize; D],
        mask: Tensor<B, D, Bool>,
        q: Tensor<B, D>,
        k: Tensor<B, D>,
        v: Tensor<B, D>,
    ) -> Tensor<B, D> {
        let div_sqrt_dk = (dims[D - 1] as f64).powf(-0.5);
        // Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))*V
        let scores = (q.matmul(k.transpose()) * div_sqrt_dk).mask_fill(mask, -1e9);
        tensor::activation::softmax(scores, D - 1).matmul(v)
    }
}

#[derive(Config)]
pub struct AttentionConfig {
    query_size: usize,
    output_size: usize,
}

impl AttentionConfig {
    pub fn new_self_attention(
        query_size: usize,
        output_size: usize,
    ) -> AttentionConfig {
        AttentionConfig {
            query_size,
            output_size,
        }
    }

    pub fn init<B: Backend>(&self, device: &B::Device) -> Attention<B> {
        let query = LinearConfig::new(self.query_size, self.query_size)
            .with_bias(false)
            .init::<B>(device);
        let key = LinearConfig::new(self.query_size, self.query_size)
            .with_bias(false)
            .init::<B>(device);
        let value = LinearConfig::new(self.query_size, self.output_size)
            .with_bias(false)
            .init::<B>(device);

        Attention { query, key, value }
    }
}
