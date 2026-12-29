//! CPython-compatible `random.Random` helpers layered over the core MT19937 stream.

use std::collections::HashSet;

use hermes_evolve_core::PyRandom;

use crate::{FactoryError, Result};

/// A deterministic Python-compatible random stream.
#[derive(Clone, Debug)]
pub struct PythonRandom {
    rng: PyRandom,
}

impl PythonRandom {
    /// Construct a stream seeded with a signed integer (magnitude-seeded).
    pub fn from_seed(seed: i64) -> Self {
        Self {
            rng: PyRandom::from_seed_i64(seed),
        }
    }

    /// Return the next 53-bit `random()` value.
    pub fn random(&mut self) -> f64 {
        self.rng.random()
    }

    /// Return a uniform integer in `[0, bound)`.
    pub fn randbelow(&mut self, bound: u64) -> Result<u64> {
        self.rng
            .randbelow(bound)
            .map_err(|error| core_error(&error))
    }

    /// Return a uniform integer in `[0, stop)`.
    pub fn randrange(&mut self, stop: u64) -> Result<u64> {
        if stop == 0 {
            return Err(FactoryError::Value(
                "empty range for randrange()".to_owned(),
            ));
        }
        self.randbelow(stop)
    }

    /// Return a uniform integer in `[0, radix)` after adding a nonzero offset.
    pub fn randrange_one_to(&mut self, radix: u64) -> Result<u64> {
        if radix <= 1 {
            return Err(FactoryError::Value(format!(
                "empty range in randrange(1, {radix})"
            )));
        }
        Ok(1 + self.randbelow(radix - 1)?)
    }

    /// Return a uniform integer in the inclusive range `[low, high]`.
    pub fn randint(&mut self, low: u64, high: u64) -> Result<u64> {
        if high < low {
            return Err(FactoryError::Value(format!(
                "empty range in randint({low}, {high})"
            )));
        }
        let width = (high - low)
            .checked_add(1)
            .ok_or_else(|| FactoryError::Value("randint range too large".to_owned()))?;
        let offset = self.randbelow(width)?;
        low.checked_add(offset)
            .ok_or_else(|| FactoryError::Value("randint overflow".to_owned()))
    }

    /// Choose an index into a non-empty sequence, mirroring `random.choice`.
    pub fn choice_index(&mut self, length: usize) -> Result<usize> {
        if length == 0 {
            return Err(FactoryError::Value(
                "Cannot choose from an empty sequence".to_owned(),
            ));
        }
        let bound = u64::try_from(length)
            .map_err(|_| FactoryError::Value("sequence too large".to_owned()))?;
        let index = self.randbelow(bound)?;
        usize::try_from(index)
            .map_err(|_| FactoryError::Value("sequence index too large".to_owned()))
    }

    /// Choose a uniform index sample without replacement, mirroring
    /// `random.sample(range(length), k)` including its RNG call pattern.
    pub fn sample_indices(&mut self, length: usize, k: usize) -> Result<Vec<usize>> {
        if k > length {
            return Err(FactoryError::Value(
                "Sample larger than population or is negative".to_owned(),
            ));
        }
        let setsize = if k <= 5 {
            21_usize
        } else {
            let exponent = (3.0 * k as f64).log(4.0).ceil();
            let growth = 4_usize.checked_pow(exponent as u32).unwrap_or(usize::MAX);
            21_usize.saturating_add(growth)
        };
        let mut result = Vec::with_capacity(k);
        if length <= setsize {
            let mut pool: Vec<usize> = (0..length).collect();
            for i in 0..k {
                let j = self.choice_index(length - i)?;
                result.push(pool[j]);
                pool[j] = pool[length - i - 1];
            }
        } else {
            let mut selected = HashSet::new();
            for _ in 0..k {
                let mut j = self.choice_index(length)?;
                while selected.contains(&j) {
                    j = self.choice_index(length)?;
                }
                selected.insert(j);
                result.push(j);
            }
        }
        Ok(result)
    }

    /// Generate `count` random bytes exactly like CPython 3.14 `randbytes`.
    pub fn randbytes(&mut self, count: usize) -> Result<Vec<u8>> {
        let total_bits = count
            .checked_mul(8)
            .ok_or_else(|| FactoryError::Value("randbytes size overflow".to_owned()))?;
        let mut output = Vec::with_capacity(count);
        let mut remaining = u64::try_from(total_bits)
            .map_err(|_| FactoryError::Value("randbytes size overflow".to_owned()))?;
        while remaining > 0 {
            let take_bits = remaining.min(32);
            let take = u32::try_from(take_bits)
                .map_err(|_| FactoryError::Value("randbytes chunk overflow".to_owned()))?;
            let value = self
                .rng
                .getrandbits(take)
                .map_err(|error| core_error(&error))?;
            let byte_count = take_bits / 8;
            for index in 0..byte_count {
                output.push(((value >> (8 * index)) & 0xff) as u8);
            }
            remaining -= take_bits;
        }
        Ok(output)
    }
}

fn core_error(error: &hermes_evolve_core::EvolutionError) -> FactoryError {
    FactoryError::Value(error.to_string())
}
