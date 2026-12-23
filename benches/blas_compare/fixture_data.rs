//! Deterministic benchmark fixture generation.

pub(super) fn keyed_seed(seed: u64, key: &str) -> u64 {
    key.bytes().fold(seed, |state, byte| {
        (state ^ u64::from(byte)).wrapping_mul(1099511628211)
    })
}

pub(super) struct Data(u64);

impl Data {
    pub(super) fn new(seed: u64, key: &str) -> Self {
        Self(keyed_seed(seed, key))
    }

    pub(super) fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 48) as f64 - 32768.) / 32768.
    }
}

pub(super) fn column_major(row: &[f64], n: usize, stride: usize) -> Vec<f64> {
    let mut output = vec![0.; row.len()];
    for i in 0..n {
        for j in 0..n {
            output[j * stride + i] = row[i * stride + j];
        }
    }
    output
}
