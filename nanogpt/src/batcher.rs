use burn::{
    data::dataloader::batcher::Batcher,
    prelude::Backend,
    tensor::{Int, Shape, Tensor, TensorData},
};

#[derive(Default, Clone)]
pub struct CharBatcher;

#[derive(Debug, Clone)]
pub struct CharBatch<B: Backend> {
    pub samples: Tensor<B, 2, Int>,
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> CharBatch<B> {
    pub fn new(samples: Tensor<B, 2, Int>, targets: Tensor<B, 1, Int>) -> CharBatch<B> {
        CharBatch { samples, targets }
    }

    pub fn from_sample(sample: Vec<char>, device: &B::Device) -> CharBatch<B> {
        let len = sample.len();
        let mut samples = Vec::with_capacity((len - 2) * (len - 1));
        let mut targets = Vec::with_capacity(len - 1);

        for index in 1..(len - 1) {
            targets.push(sample.get(index + 1).map(|i| *i as u8).unwrap());
            for item in 0..(len - 1) {
                samples.push(if item <= index {
                    let char = sample.get(item).unwrap();
                    *char as u8
                } else {
                    0u8
                })
            }
        }

        let samples = Tensor::<B, 2, Int>::from_data(
            TensorData::new(samples, Shape::new([len - 2, len - 1])),
            device,
        );
        let targets =
            Tensor::<B, 1, Int>::from_data(TensorData::new(targets, Shape::new([len - 2])), device);

        CharBatch { samples, targets }
    }
}

impl<B: Backend> Batcher<B, Vec<char>, CharBatch<B>> for CharBatcher {
    fn batch(&self, items: Vec<Vec<char>>, device: &<B as Backend>::Device) -> CharBatch<B> {
        let (samples, targets): (Vec<_>, Vec<_>) = items
            .into_iter()
            .map(|item| {
                let batch = CharBatch::<B>::from_sample(item, device);
                (batch.samples, batch.targets)
            })
            .collect();

        let samples = Tensor::cat(samples, 0);
        let targets = Tensor::cat(targets, 0);

        CharBatch::<B>::new(samples, targets)
    }
}
