//! CPython-compatible MT19937 random streams.

use num_bigint::{BigInt, BigUint};
use rand_mt::Mt;
use sha2::{Digest, Sha512};

use crate::{EvolutionError, Result};

const STATE_SIZE: usize = 624;

/// CPython-compatible MT19937 generator with exact seed and word ordering.
#[derive(Clone, Debug)]
pub struct PyRandom {
    mt: Mt,
}

impl PyRandom {
    /// Construct a stream from a signed 64-bit integer seed.
    pub fn from_seed_i64(seed: i64) -> Self {
        Self::from_seed_bigint(&BigInt::from(seed))
    }

    /// Construct a stream from an unsigned 64-bit integer seed.
    pub fn from_seed_u64(seed: u64) -> Self {
        Self::from_seed_bigint(&BigInt::from(seed))
    }

    /// Construct a stream from an arbitrary-precision integer seed.
    pub fn from_seed_bigint(seed: &BigInt) -> Self {
        let mut key = seed.magnitude().to_u32_digits();
        if key.is_empty() {
            key.push(0);
        }
        Self::from_key(&key)
    }

    /// Construct a stream from a UTF-8 string seed.
    pub fn from_seed_str(seed: &str) -> Self {
        Self::from_seed_bytes(seed.as_bytes())
    }

    /// Construct a stream from a byte string seed.
    pub fn from_seed_bytes(seed: &[u8]) -> Self {
        let hash = Sha512::digest(seed);
        let mut augmented = Vec::with_capacity(seed.len() + hash.len());
        augmented.extend_from_slice(seed);
        augmented.extend_from_slice(&hash);
        let mut key = BigUint::from_bytes_be(&augmented).to_u32_digits();
        if key.is_empty() {
            key.push(0);
        }
        Self::from_key(&key)
    }

    /// Return up to 64 random bits using CPython word ordering.
    pub fn getrandbits(&mut self, k: u32) -> Result<u64> {
        match k {
            0 => Ok(0),
            1..=32 => Ok(u64::from(self.mt.next_u32() >> (32 - k))),
            33..=64 => {
                let low = u64::from(self.mt.next_u32());
                let high = u64::from(self.mt.next_u32() >> (64 - k));
                Ok(low | (high << 32))
            }
            _ => Err(EvolutionError::InvalidRange(
                "getrandbits() argument must be between 0 and 64".to_owned(),
            )),
        }
    }

    /// Return up to 32 random bits as an unsigned 32-bit integer.
    pub fn getrandbits_u32(&mut self, k: u32) -> Result<u32> {
        match k {
            0 => Ok(0),
            1..=32 => Ok(self.mt.next_u32() >> (32 - k)),
            _ => Err(EvolutionError::InvalidRange(
                "getrandbits_u32() argument must be between 0 and 32".to_owned(),
            )),
        }
    }

    /// Return a uniform integer below a positive upper bound.
    pub fn randbelow(&mut self, n: u64) -> Result<u64> {
        if n == 0 {
            return Err(EvolutionError::InvalidRange(
                "randbelow() argument must be greater than zero".to_owned(),
            ));
        }
        let k = 64 - n.leading_zeros();
        loop {
            let value = self.getrandbits(k)?;
            if value < n {
                return Ok(value);
            }
        }
    }

    /// Return a uniform integer in the half-open range from zero to `stop`.
    pub fn randrange(&mut self, stop: u64) -> Result<u64> {
        self.randbelow(stop)
    }

    /// Return the next uniformly distributed 53-bit floating-point value.
    pub fn random(&mut self) -> f64 {
        let a = f64::from(self.mt.next_u32() >> 5);
        let b = f64::from(self.mt.next_u32() >> 6);
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Shuffle a slice in place using the Fisher-Yates algorithm.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let Ok(bound) = u64::try_from(i + 1) else {
                return;
            };
            let Ok(value) = self.randbelow(bound) else {
                return;
            };
            let Ok(j) = usize::try_from(value) else {
                return;
            };
            slice.swap(i, j);
        }
    }

    fn from_key(key: &[u32]) -> Self {
        let mt = if key.len() <= STATE_SIZE {
            Mt::new_with_key(key.iter().copied())
        } else {
            init_long_key(key)
        };
        Self { mt }
    }
}

fn init_long_key(key: &[u32]) -> Mt {
    let mut state = [0_u32; STATE_SIZE];
    state[0] = 19_650_218;
    for i in 1..STATE_SIZE {
        state[i] = 1_812_433_253_u32
            .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
            .wrapping_add(index_to_u32(i));
    }

    let mut i = 1;
    let mut j = 0;
    for _ in 0..STATE_SIZE.max(key.len()) {
        state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1_664_525)))
            .wrapping_add(key[j])
            .wrapping_add(index_to_u32(j));
        i += 1;
        j += 1;
        if i >= STATE_SIZE {
            state[0] = state[STATE_SIZE - 1];
            i = 1;
        }
        if j >= key.len() {
            j = 0;
        }
    }
    for _ in 0..STATE_SIZE - 1 {
        state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1_566_083_941)))
            .wrapping_sub(index_to_u32(i));
        i += 1;
        if i >= STATE_SIZE {
            state[0] = state[STATE_SIZE - 1];
            i = 1;
        }
    }
    state[0] = 0x8000_0000;
    match Mt::recover(state.into_iter().map(temper)) {
        Ok(mt) => mt,
        Err(_) => unreachable!("a complete MT19937 state is always recoverable"),
    }
}

fn index_to_u32(index: usize) -> u32 {
    match u32::try_from(index) {
        Ok(value) => value,
        Err(_) => unreachable!("MT19937 state indices fit in u32"),
    }
}

fn temper(mut value: u32) -> u32 {
    value ^= value >> 11;
    value ^= (value << 7) & 0x9d2c_5680;
    value ^= (value << 15) & 0xefc6_0000;
    value ^= value >> 18;
    value
}
