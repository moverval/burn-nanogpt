use std::path::Path;

use burn::{
    config::Config, data::dataloader::DataLoaderBuilder, module::Module, optim::AdamConfig, prelude::Backend, record::CompactRecorder, tensor::backend::AutodiffBackend, train::{metric::{AccuracyMetric, LossMetric}, LearnerBuilder}
};

use crate::{batcher::CharBatcher, dataset::CharDataset, model::NanoGptConfig};

fn create_dir(path: &Path) {
    std::fs::remove_dir_all(path).ok();
    std::fs::create_dir_all(path).ok();
}

#[derive(Config)]
pub struct TrainingConfig {
    pub model: NanoGptConfig,
    pub optimizer: AdamConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 4)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
    #[config(default = 16)]
    pub d_input: usize,
}

pub fn train<B: AutodiffBackend>(path: &Path, config: TrainingConfig, device: B::Device) {
    create_dir(path);
    let mut config_path = path.to_path_buf();
    config_path.push("config.json");
    config
        .save(config_path.as_path())
        .expect("Config should save");

    B::seed(config.seed);

    let batcher = CharBatcher::default();

    let dataset =
        CharDataset::load(&Path::new("pg100.txt"), config.d_input + 1).expect("Data should exist");
    let (dataset, _) = dataset.split(0.1);
    let (train_dataset, test_dataset) = dataset.split(0.8);

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
            .batch_size(config.batch_size)
            .shuffle(config.seed)
            .num_workers(config.num_workers)
            .build(train_dataset);
    let dataloader_test = DataLoaderBuilder::new(batcher.clone())
            .batch_size(config.batch_size)
            .shuffle(config.seed)
            .num_workers(config.num_workers)
            .build(test_dataset);

    let model = config.model.init::<B>(&device);

    let learner = LearnerBuilder::new(path)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .summary()
        .build(
            model,
            config.optimizer.init(),
            config.learning_rate,
        );

    let model_trained = learner.fit(dataloader_train, dataloader_test);

    let mut model_path = path.to_path_buf();
    model_path.push("model");

    model_trained.save_file(model_path.as_path(), &CompactRecorder::new()).expect("Model should save");
}
