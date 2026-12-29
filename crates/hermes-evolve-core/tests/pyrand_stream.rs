//! Integration tests verifying CPython MT19937 parity against golden fixture streams.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;

use hermes_evolve_core::PyRandom;
use num_bigint::BigInt;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixtures {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    seed_type: String,
    getrandbits_32: Vec<u32>,
    getrandbits_64: Vec<u64>,
    randrange_10: Vec<u64>,
    randrange_1000: Vec<u64>,
    random_f64: Vec<f64>,
    shuffled_10: Vec<u64>,
}

#[test]
fn all_cpython_streams_match() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/cpython_mt19937.json");
    let raw = fs::read_to_string(path).unwrap();
    let fixtures: Fixtures = serde_json::from_str(&raw).unwrap();
    let seeds = raw_seed_tokens(&raw);
    assert_eq!(fixtures.cases.len(), 8);
    assert_eq!(seeds.len(), fixtures.cases.len());

    for (case, raw_seed) in fixtures.cases.into_iter().zip(seeds) {
        let mut rng = match case.seed_type.as_str() {
            "int" => {
                let seed = BigInt::parse_bytes(raw_seed.as_bytes(), 10).unwrap();
                PyRandom::from_seed_bigint(&seed)
            }
            "str" => {
                let seed: String = serde_json::from_str(raw_seed).unwrap();
                PyRandom::from_seed_str(&seed)
            }
            other => panic!("unsupported seed type: {other}"),
        };
        for expected in case.getrandbits_32 {
            assert_eq!(rng.getrandbits(32).unwrap(), u64::from(expected));
        }
        for expected in case.getrandbits_64 {
            assert_eq!(rng.getrandbits(64).unwrap(), expected);
        }
        for expected in case.randrange_10 {
            assert_eq!(rng.randrange(10).unwrap(), expected);
        }
        for expected in case.randrange_1000 {
            assert_eq!(rng.randrange(1000).unwrap(), expected);
        }
        for expected in case.random_f64 {
            assert_eq!(rng.random().to_bits(), expected.to_bits());
        }
        let mut values: Vec<u64> = (0..10).collect();
        rng.shuffle(&mut values);
        assert_eq!(values, case.shuffled_10);
    }
}

#[test]
fn long_keys_and_numeric_boundaries_are_stable() {
    let seed = "a".repeat(3000);
    let mut left = PyRandom::from_seed_str(&seed);
    let mut right = PyRandom::from_seed_str(&seed);
    for _ in 0..700 {
        assert_eq!(
            left.getrandbits(32).unwrap(),
            right.getrandbits(32).unwrap()
        );
    }
    assert_eq!(left.getrandbits(0).unwrap(), 0);
    assert!(left.getrandbits(65).is_err());
    assert_eq!(left.getrandbits_u32(0).unwrap(), 0);
    assert!(left.getrandbits_u32(33).is_err());
    assert!(left.randbelow(0).is_err());
    assert_eq!(left.randbelow(1).unwrap(), 0);
    assert!(left.randrange(0).is_err());
}

#[test]
fn integer_magnitude_and_byte_seeding_match() {
    let mut negative = PyRandom::from_seed_i64(-1);
    let mut positive = PyRandom::from_seed_u64(1);
    for _ in 0..20 {
        assert_eq!(
            negative.getrandbits(32).unwrap(),
            positive.getrandbits(32).unwrap()
        );
    }

    let mut bytes = PyRandom::from_seed_bytes(b"abc123");
    let mut string = PyRandom::from_seed_str("abc123");
    for _ in 0..20 {
        assert_eq!(
            bytes.getrandbits(64).unwrap(),
            string.getrandbits(64).unwrap()
        );
    }
}

fn raw_seed_tokens(raw: &str) -> Vec<&str> {
    raw.lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("\"seed\":")
                .map(|token| token.trim().trim_end_matches(',').trim())
        })
        .collect()
}
