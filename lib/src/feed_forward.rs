use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    prelude::Backend,
    tensor::Tensor,
};

#[derive(Module, Debug)]
pub struct FeedForward<B: Backend> {
    linear: Linear<B>,
    relu: Relu,
    linear2: Linear<B>,
}

impl<B: Backend> FeedForward<B> {
    pub fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let x = self.linear.forward(input.clone());
        let x = self.relu.forward(x);
        let x = self.linear2.forward(x);
        input + x
    }
}

#[derive(Config)]
pub struct FeedForwardConfig {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
}

impl FeedForwardConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> FeedForward<B> {
        let linear = LinearConfig::new(self.input_size, self.hidden_size).init::<B>(device);
        let linear2 = LinearConfig::new(self.hidden_size, self.output_size).init::<B>(device);

        FeedForward {
            linear,
            linear2,
            relu: Relu,
        }
    }
}
