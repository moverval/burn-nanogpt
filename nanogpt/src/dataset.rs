use std::{fs::read_to_string, path::Path};

use burn::data::dataloader::Dataset;

pub struct CharDataset {
    chars: Vec<char>,
    sample_len: usize,
}

impl CharDataset {
    pub fn load(file: &Path, sample_len: usize) -> std::io::Result<CharDataset> {
        let file = read_to_string(file)?;

        Ok(CharDataset {
            chars: file.chars().collect(),
            sample_len,
        })
    }

    pub fn new(chars: Vec<char>, sample_len: usize) -> CharDataset {
        CharDataset { chars, sample_len }
    }

    pub fn split(&self, percent: f64) -> (CharDataset, CharDataset) {
        let CharDataset { chars, sample_len } = self;

        let first_len = ((chars.len() as f64) * percent) as usize;

        let first = chars.iter().take(first_len).copied().collect();
        let second = chars.iter().skip(first_len).copied().collect();

        (
            CharDataset::new(first, *sample_len),
            CharDataset::new(second, *sample_len),
        )
    }
}

impl Dataset<Vec<char>> for CharDataset {
    fn get(&self, index: usize) -> Option<Vec<char>> {
        Some(
            self.chars
                .iter()
                .skip(index)
                .take(self.sample_len)
                .copied()
                .collect(),
        )
    }

    fn len(&self) -> usize {
        self.chars.len() - self.sample_len
    }
}
