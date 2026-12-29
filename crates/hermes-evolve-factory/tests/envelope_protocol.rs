//! Transfer-envelope protocol parity tests against Python zlib/gzip fixtures.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref,
    clippy::unnecessary_wraps,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::unreadable_literal
)]

use hermes_evolve_factory::Loss;
use hermes_evolve_factory::envelope::{
    EnvelopeTask, Faults, FixtureResult, benchmark, cases, fixture, grade,
};
use hermes_evolve_factory::gzip::{crc32, gzip_compress, inflate_gzip};
use serde_json::Value;

const PY_GZIP_JSON: &str = "1f8b08000000000000ffab56cacf56b22a292a4dad0500905fd4a70b000000";
const PY_GZIP_DYNAMIC: &str = "1f8b08000000000004ff0d8fbb4d68410c445b413746c25edb6b9b569e0876fd1121126488980e90288198125e2f8832d8f48cce8ce6f57a5a2f8fcfd7fdcdbfebffd7ddeff7fbcfc7e7757b738d0c565d81903340377501584f9a40aa44a40c696b74a2ec5d33177ba53950cc617b895ad85480dd7e40872559bbb23544d60eb309e9642a62ee0a343c239273214010bae0b0c15b45614ec232f204187bec6574fa684d9705dcc5c9bd274341b68fec6d534e4ab858250b483a0ec8925adab4711485a708a7770d43c08c148fe9845c5eca91b0108fda13c7316a9e19565c00cdae82d58de47d9eb25d0f6f7fb12af82f48010000";
const PY_RAW_DYNAMIC: &str = "7b227061746873223a205b22c3a92fe8b387e69699222c2022326463343737616331306436633037623366653030386636333630333737333333373430643861326664313562626536646134396564383930336336323862613537386338363730306266393632386663386433386639373438663063646562633838363064393338373535383939373033323964636364346461313030633331393531323832346237353730363633316538333964303032623262613833666338336136393561303466653464346662363430653064663932646662383635336136333161343735646530333566633533616465356561376633623132653363396435353464396665323831303164636435396336393331346539653734636430613131653033663631323362316536666534343731613030663439373531656666313339663862613438225d7d";

fn decode_hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    let bytes = text.as_bytes();
    let mut output = Vec::with_capacity(text.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let high = (pair[0] as char).to_digit(16).unwrap() as u8;
        let low = (pair[1] as char).to_digit(16).unwrap() as u8;
        output.push((high << 4) | low);
    }
    output
}

fn task(valid: bool, faults: Faults, expected: bool) -> EnvelopeTask {
    ((valid, faults), expected)
}

#[test]
fn crc32_matches_standard_vector() {
    assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    assert_eq!(crc32(b""), 0);
}

#[test]
fn gzip_compress_round_trips_and_writes_reference_headers() {
    for level in [-2, 10] {
        let error = gzip_compress(b"x", level).unwrap_err();
        assert_eq!(error.to_string(), "Bad compression level");
    }
    let raw = br#"{"ok":true}"#;
    for (level, xfl) in [(-1_i32, 0_u8), (0, 4), (1, 4), (6, 0), (9, 2)] {
        let packed = gzip_compress(raw, level).unwrap();
        let expected_header: [u8; 10] = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, xfl, 0xff];
        assert_eq!(&packed[..10], &expected_header[..]);
        let trailer = &packed[packed.len() - 8..];
        let crc_bytes = crc32(raw).to_le_bytes();
        let size_bytes = (raw.len() as u32).to_le_bytes();
        assert_eq!(&trailer[..4], &crc_bytes[..]);
        assert_eq!(&trailer[4..], &size_bytes[..]);
        let outcome = inflate_gzip(&packed, None);
        assert_eq!(outcome.error, None);
        assert!(outcome.eof);
        assert_eq!(outcome.output.as_slice(), &raw[..]);
        assert_eq!(outcome.unconsumed_tail, [] as [u8; 0]);
        assert_eq!(outcome.unused_data, [] as [u8; 0]);
        assert_eq!(
            fixture(&packed, raw.len() as i64 + 1),
            (true, (false, false, false))
        );
    }

    let all_bytes: Vec<u8> = (0..=255).collect();
    for level in [0, 1, 6, 9] {
        let packed = gzip_compress(&all_bytes, level).unwrap();
        let outcome = inflate_gzip(&packed, None);
        assert_eq!(outcome.output, all_bytes, "level {level}");
        assert!(outcome.eof);
        assert_eq!(outcome.error, None);
    }
    let large: Vec<u8> = (0..70_000).map(|index| (index % 251) as u8).collect();
    let packed = gzip_compress(&large, 0).unwrap();
    let outcome = inflate_gzip(&packed, None);
    assert_eq!(outcome.output, large);
    assert!(outcome.eof);
    assert_eq!(outcome.error, None);
}

#[test]
fn hard_decompression_ceiling_is_public_and_enforced_without_cap() {
    assert_eq!(
        hermes_evolve_factory::gzip::HARD_MAX_DECOMPRESSED_BYTES,
        64 * 1024 * 1024
    );
    assert_eq!(
        hermes_evolve_factory::envelope::HARD_MAX_DECOMPRESSED_BYTES,
        hermes_evolve_factory::gzip::HARD_MAX_DECOMPRESSED_BYTES
    );

    let packed = gzip_compress(br#"{"ok":true}"#, 6).unwrap();
    assert!(inflate_gzip(&packed, None).eof);
    assert!(inflate_gzip(&packed, Some(0)).eof);
    assert_eq!(fixture(&packed, 0), (true, (false, false, false)));
}

#[test]
fn inflate_matches_python_fixed_stream_and_caps() {
    let packed = decode_hex(PY_GZIP_JSON);
    let outcome = inflate_gzip(&packed, None);
    let expected: &[u8] = br#"{"ok":true}"#;
    assert_eq!(outcome.output.as_slice(), expected);
    assert!(outcome.eof);
    assert_eq!(outcome.error, None);
    assert_eq!(outcome.unused_data, [] as [u8; 0]);

    assert_eq!(fixture(&packed, 12), (true, (false, false, false)));
    assert_eq!(fixture(&packed, 11), (true, (false, false, false)));
    assert_eq!(fixture(&packed, 0), (true, (false, false, false)));
    assert_eq!(fixture(&packed, 10), (false, (true, true, false)));
    assert_eq!(fixture(&packed, -1), (false, (true, false, false)));

    let mut with_junk = packed.clone();
    with_junk.extend_from_slice(b"junk");
    assert_eq!(fixture(&with_junk, 12), (true, (false, false, true)));
    let mut doubled = packed.clone();
    doubled.extend_from_slice(&packed);
    assert_eq!(fixture(&doubled, 12), (true, (false, false, true)));

    assert_eq!(
        fixture(&packed[..packed.len() - 1], 12),
        (true, (true, false, false))
    );
    assert_eq!(
        fixture(&packed[..packed.len() - 8], 12),
        (true, (true, false, false))
    );

    let mut bad_size = packed.clone();
    let last = bad_size.len() - 1;
    bad_size[last] ^= 1;
    assert_eq!(fixture(&bad_size, 12), (false, (true, false, false)));

    let mut bad_crc = packed.clone();
    let crc_index = bad_crc.len() - 8;
    bad_crc[crc_index] ^= 1;
    assert_eq!(fixture(&bad_crc, 12), (false, (true, true, false)));

    let mut bad_method = packed.clone();
    bad_method[2] = 9;
    assert_eq!(fixture(&bad_method, 12), (false, (true, true, false)));
    assert_eq!(fixture(b"junk", 10), (false, (true, true, false)));
    assert_eq!(fixture(b"", 10), (false, (true, false, false)));

    let capped = inflate_gzip(&packed, Some(10));
    assert_eq!(capped.output.len(), 10);
    assert!(!capped.eof);
    assert_eq!(capped.error, None);
    assert_ne!(capped.unconsumed_tail, [] as [u8; 0]);
    assert_eq!(capped.unused_data, [] as [u8; 0]);
    assert!(inflate_gzip(&packed, Some(0)).eof);

    let whitespace = gzip_compress(b"{}   ", 6).unwrap();
    assert_eq!(fixture(&whitespace, 3), (true, (true, true, false)));

    let non_object = gzip_compress(b"[]", 6).unwrap();
    assert_eq!(fixture(&non_object, 10), (false, (false, false, false)));
    let invalid_json = gzip_compress(b"{", 6).unwrap();
    assert_eq!(fixture(&invalid_json, 10), (false, (false, false, false)));
    let invalid_utf8 = gzip_compress(&[0xff, 0xfe], 6).unwrap();
    assert_eq!(fixture(&invalid_utf8, 10), (false, (false, false, false)));
    let bom = gzip_compress(b"\xef\xbb\xbf{}", 6).unwrap();
    assert_eq!(fixture(&bom, 10), (true, (false, false, false)));
    let nan_json = gzip_compress(b"{\"a\": NaN}", 6).unwrap();
    assert_eq!(fixture(&nan_json, 20), (true, (false, false, false)));
}

#[test]
fn inflate_decodes_python_dynamic_huffman_stream() {
    let packed = decode_hex(PY_GZIP_DYNAMIC);
    let raw = decode_hex(PY_RAW_DYNAMIC);
    let outcome = inflate_gzip(&packed, None);
    assert_eq!(outcome.error, None);
    assert!(outcome.eof);
    assert_eq!(outcome.output, raw);
    assert_eq!(
        fixture(&packed, raw.len() as i64 + 1),
        (true, (false, false, false))
    );
}

#[test]
fn cases_training_suite_matches_python_flags() {
    let tasks = cases(br#"{"ok":true}"#, 6, false).unwrap();
    let expected = vec![
        task(true, (false, false, false), true),
        task(true, (false, false, false), true),
        task(false, (true, true, false), false),
        task(true, (false, false, true), false),
        task(true, (false, false, true), false),
        task(true, (true, false, false), false),
        task(true, (true, false, false), false),
        task(false, (true, false, false), false),
        task(false, (true, false, false), false),
        task(false, (true, false, false), false),
        task(false, (true, false, false), false),
        task(false, (true, true, false), false),
        task(false, (true, true, false), false),
        task(false, (true, true, false), false),
        task(false, (true, true, false), false),
    ];
    assert_eq!(tasks.len(), 15);
    assert_eq!(tasks, expected);

    for task in &tasks {
        assert_eq!(grade(&[1, 1, 1], task), Some(Loss::Int(0)));
    }
    assert_eq!(grade(&[0, 1, 0], &tasks[0]), Some(Loss::Int(0)));
    assert_eq!(grade(&[0, 1, 0], &tasks[3]), Some(Loss::Int(1)));
    assert_eq!(grade(&[0, 1, 0], &tasks[5]), Some(Loss::Int(1)));
    assert_eq!(grade(&[0, 0, 0], &tasks[0]), Some(Loss::Int(0)));
    assert_eq!(grade(&[], &tasks[0]), Some(Loss::Int(0)));

    let violation = task(false, (false, false, false), true);
    assert_eq!(grade(&[0, 1, 0], &violation), None);
    let eof_fault = task(true, (true, false, false), true);
    assert_eq!(grade(&[0, 0, 0], &eof_fault), Some(Loss::Int(0)));
    assert_eq!(grade(&[1, 0, 0], &eof_fault), None);
    let extra_policy_bit = task(true, (true, false, false), false);
    assert_eq!(grade(&[1, 0, 0, 1], &extra_policy_bit), Some(Loss::Int(0)));
}

#[test]
fn cases_exhaustive_properties_and_counts() {
    let stored_empty = gzip_compress(b"{}", 0).unwrap();
    assert_eq!(stored_empty.len(), 25);
    let exhaustive = cases(b"{}", 0, true).unwrap();
    assert_eq!(exhaustive.len(), 5 + stored_empty.len() + 8);
    assert_eq!(cases(b"{}", 0, false).unwrap().len(), 15);
    for task in &exhaustive {
        assert_eq!(grade(&[1, 1, 1], task), Some(Loss::Int(0)));
    }
    for level in [0, 1, 6, 9] {
        let all = cases(br#"{"ok":true}"#, level, true).unwrap();
        assert_eq!(
            all.len(),
            5 + gzip_compress(br#"{"ok":true}"#, level).unwrap().len() + 8
        );
        for task in &all {
            assert_eq!(grade(&[1, 1, 1], task), Some(Loss::Int(0)), "level {level}");
        }
    }
}

#[test]
fn inflate_parses_optional_headers_and_reports_errors_directly() {
    let base = gzip_compress(br#"{"ok":true}"#, 6).unwrap();
    let mut header = vec![0x1f, 0x8b, 8, 0x1e, 0, 0, 0, 0, 0, 0xff];
    header.extend_from_slice(&[2, 0, b'a', b'b']);
    header.extend_from_slice(b"name\0comment\0");
    let header_crc = (crc32(&header) & 0xffff) as u16;
    let mut payload = header.clone();
    payload.extend_from_slice(&header_crc.to_le_bytes());
    payload.extend_from_slice(&base[10..]);
    let outcome = inflate_gzip(&payload, None);
    assert_eq!(outcome.error, None);
    assert!(outcome.eof);
    let expected: &[u8] = br#"{"ok":true}"#;
    assert_eq!(outcome.output.as_slice(), expected);
    assert_eq!(fixture(&payload, 12), (true, (false, false, false)));

    let mut bad = header;
    bad.extend_from_slice(&(header_crc ^ 1).to_le_bytes());
    bad.extend_from_slice(&base[10..]);
    let outcome = inflate_gzip(&bad, None);
    assert!(outcome.error.is_some());
    assert!(!outcome.eof);
    assert_eq!(outcome.unconsumed_tail.len(), 21);
    assert_eq!(fixture(&bad, 12), (false, (true, true, false)));

    assert_eq!(inflate_gzip(b"x", None).error, None);
    assert_eq!(fixture(b"x", 10), (false, (true, false, false)));
    let mut corrupt = decode_hex(PY_GZIP_JSON);
    let crc_index = corrupt.len() - 8;
    corrupt[crc_index] ^= 1;
    let outcome = inflate_gzip(&corrupt, None);
    assert!(outcome.error.is_some());
    assert!(!outcome.eof);
    assert_eq!(outcome.unconsumed_tail.len(), 4);
    assert!(cases(b"{}", 10, false).is_err());
}

#[test]
fn benchmark_matches_reference_rates_and_exhaustive_record() {
    let report: Value = benchmark().unwrap();
    let rates = report["four_policy_success_rate"].as_object().unwrap();
    assert_eq!(rates.len(), 7);
    assert_eq!(rates.get("random").unwrap().as_f64().unwrap(), 0.76);
    assert_eq!(rates.get("walk").unwrap().as_f64().unwrap(), 0.6);
    assert_eq!(rates.get("hill").unwrap().as_f64().unwrap(), 0.69);
    assert_eq!(rates.get("archive").unwrap().as_f64().unwrap(), 0.6);
    assert_eq!(rates.get("no_cross").unwrap().as_f64().unwrap(), 0.5);
    assert_eq!(rates.get("flat").unwrap().as_f64().unwrap(), 0.55);
    assert_eq!(rates.get("static").unwrap().as_f64().unwrap(), 0.6);

    let exhaustive = &report["exhaustive"];
    assert_eq!(exhaustive["winner"], serde_json::json!([1, 1, 1]));
    assert_eq!(exhaustive["calls"].as_u64().unwrap(), 120);
    assert_eq!(exhaustive["niches"].as_u64().unwrap(), 4);
    assert_eq!(exhaustive["stop"].as_str().unwrap(), "exhaustive");
    assert_eq!(
        exhaustive["commitment"].as_str().unwrap(),
        "5a3f98dd424f1d65f80170e3876539dc1fd715306f052d60507c3275114c4b28"
    );
    assert_eq!(exhaustive["history"].as_array().unwrap().len(), 8);

    let stress = &report["stress"];
    assert!(stress["cases"].as_u64().unwrap() > 0);
    assert!(stress["baseline_errors"].as_u64().unwrap() > 0);
    assert_eq!(stress["winner_errors"].as_u64().unwrap(), 0);
    assert_eq!(stress["regressions"].as_u64().unwrap(), 0);

    let direct: FixtureResult = fixture(&decode_hex(PY_GZIP_JSON), 12);
    assert_eq!(direct, (true, (false, false, false)));
}
