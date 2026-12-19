//! Contract tests for canonical JSON, the Python random stream, and bounded search.

#![allow(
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

use hermes_evolve_factory::json::{
    DumpOptions, PyJson, canonical_string, compact_value, digest_pyjson, digest_value, dump_python,
    mean_integral, python_str_value, repr_f64, repr_str, round_f64, true_divide, truthy_value,
};
use hermes_evolve_factory::pyrandom::PythonRandom;
use hermes_evolve_factory::{
    Loss, METHODS, SearchConfig, SearchResult, digest, replay, replay_result, search,
};
use serde_json::{Value, json};

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::new();
    for byte in bytes {
        output.push(char::from(DIGITS[usize::from(byte >> 4)]));
        output.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    output
}

#[test]
fn digest_matches_python_reference() {
    let cases = [
        (
            json!(null),
            "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b",
        ),
        (
            json!(true),
            "b5bea41b6c623f7c09f1bf24dcae58ebab3c0cdd90ad966bc43a45b44867e12b",
        ),
        (
            json!(false),
            "fcbcf165908dd18a9e49f7ff27810176db8e9f63b4352213741664245224f8aa",
        ),
        (
            json!(0),
            "5feceb66ffc86f38d952786c6d696c79c2dbc239dd4e91b46729d73a27fb57e9",
        ),
        (
            json!(1),
            "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b",
        ),
        (
            json!(-2),
            "cf3bae39dd692048a8bf961182e6a34dfd323eeb0748e162eaf055107f1cb873",
        ),
        (
            json!(3.5),
            "8a199b120cf400d69c300e1dd6eacdc8b0002353e3044bbab21e0125b32c9fd6",
        ),
        (
            json!(1.0),
            "d0ff5974b6aa52cf562bea5921840c032a860a91a3512f7fe8f768f6bbe005f6",
        ),
        (
            json!(-0.0),
            "c26617c7ccbcaa6631b45d851b8cf56e21d2ca624bdb1193afdbd4b560702cec",
        ),
        (
            json!(1e16),
            "a144838520595009e7daf5aff8472573f9ce6a4bcd8c30673675618883464ab0",
        ),
        (
            json!(1e-5),
            "5a9530d3c6d5faad6ba8afe16fb8e438df23865128370b2ec14ef622bb5f2ec9",
        ),
        (
            json!(1e-4),
            "e539aebac7fd2ed8aba8854fedeaa65436962f8ee1c82341b394698f085b6496",
        ),
        (
            json!([1, 2]),
            "49a64717d5d4cb19952e6eac2946415cf6879adacf9908e7d872332d32c6e684",
        ),
        (
            json!({"b": 1, "a": [true, null, "é😀"]}),
            "cefd1359a6bd8f4dc705d8627e07fa360b4b37c2049839037391de3f85d8af38",
        ),
        (
            json!({"x": "\u{7f}\n\t\"\\"}),
            "f03c933af3671d8bb73afa4ac4b7b97192c374d210f45fa40b169fc4dc79499a",
        ),
    ];
    for (value, expected) in cases {
        assert_eq!(digest(&value).unwrap(), expected, "value {value}");
        assert_eq!(digest_value(&value).unwrap(), expected);
    }
    assert_eq!(
        digest_pyjson(&PyJson::object(vec![])).unwrap(),
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    );
    assert_eq!(
        digest(&json!([])).unwrap(),
        "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    );
    assert_eq!(
        CanonicalCheck::compact(&json!({"a": 1, "b": 2})),
        "{\"a\":1,\"b\":2}"
    );
}

struct CanonicalCheck;

impl CanonicalCheck {
    fn compact(value: &Value) -> String {
        compact_value(value).unwrap()
    }
}

#[test]
fn json_writer_formats_python_layouts_and_numbers() {
    let manual = PyJson::object(vec![
        ("b", PyJson::Int(1)),
        ("a", PyJson::Array(vec![PyJson::Int(1), PyJson::Int(2)])),
    ]);
    assert_eq!(
        dump_python(&manual, &DumpOptions::python_default(true)).unwrap(),
        "{\"b\": 1, \"a\": [1, 2]}"
    );
    let sorted = DumpOptions {
        ensure_ascii: true,
        sort_keys: true,
        indent: None,
        compact: true,
        allow_nan: false,
    };
    assert_eq!(
        dump_python(&manual, &sorted).unwrap(),
        "{\"a\":[1,2],\"b\":1}"
    );
    assert_eq!(canonical_string(&manual).unwrap(), "{\"a\":[1,2],\"b\":1}");
    let indented = PyJson::object(vec![(
        "a",
        PyJson::Array(vec![PyJson::Int(1), PyJson::Int(2)]),
    )]);
    assert_eq!(
        dump_python(&indented, &DumpOptions::python_indent(1, false)).unwrap(),
        "{\n \"a\": [\n  1,\n  2\n ]\n}"
    );
    assert_eq!(
        dump_python(
            &PyJson::String("é\u{7f}\n".to_owned()),
            &DumpOptions::python_default(false)
        )
        .unwrap(),
        "\"é\u{7f}\\n\""
    );
    assert_eq!(
        dump_python(
            &PyJson::String("é\u{7f}\n".to_owned()),
            &DumpOptions::python_default(true)
        )
        .unwrap(),
        "\"\\u00e9\\u007f\\n\""
    );
    assert_eq!(
        canonical_string(&PyJson::Object(vec![
            ("z".to_owned(), PyJson::Bool(true)),
            ("a".to_owned(), PyJson::Null),
        ]))
        .unwrap(),
        "{\"a\":null,\"z\":true}"
    );
    assert!(
        dump_python(
            &PyJson::Float(f64::NAN),
            &DumpOptions {
                allow_nan: false,
                ..DumpOptions::python_default(true)
            }
        )
        .unwrap_err()
        .to_string()
        .contains("Out of range float")
    );
    assert_eq!(
        dump_python(&PyJson::Float(f64::NAN), &DumpOptions::python_default(true)).unwrap(),
        "NaN"
    );
    assert_eq!(
        dump_python(
            &PyJson::Float(f64::INFINITY),
            &DumpOptions::python_default(true)
        )
        .unwrap(),
        "Infinity"
    );
    assert_eq!(
        dump_python(
            &PyJson::Float(f64::NEG_INFINITY),
            &DumpOptions::python_default(true)
        )
        .unwrap(),
        "-Infinity"
    );

    assert_eq!(repr_f64(1.0), "1.0");
    assert_eq!(repr_f64(-0.0), "-0.0");
    assert_eq!(repr_f64(1e16), "1e+16");
    assert_eq!(repr_f64(1e-5), "1e-05");
    assert_eq!(repr_f64(1e-4), "0.0001");
    assert_eq!(repr_f64(1e15), "1000000000000000.0");
    assert_eq!(repr_f64(f64::NAN), "nan");
    assert_eq!(repr_f64(f64::INFINITY), "inf");
    assert_eq!(repr_f64(f64::NEG_INFINITY), "-inf");

    assert_eq!(round_f64(1.234567, 4), 1.2346);
    assert_eq!(round_f64(2.675, 2), 2.67);
    assert_eq!(round_f64(2.5, 0), 2.0);
    assert_eq!(round_f64(3.5, 0), 4.0);
    assert_eq!(round_f64(2.0_f64.powi(-55), 6), 0.0);
    assert!(round_f64(-0.0001, 2).is_sign_negative());
    assert!(round_f64(f64::NAN, 4).is_nan());
    assert_eq!(true_divide(1, 2), 0.5);
    assert_eq!(mean_integral(100, 100), PyJson::Int(1));
    assert_eq!(mean_integral(0, 100), PyJson::Int(0));
    assert_eq!(mean_integral(76, 100), PyJson::Float(0.76));
    assert!(matches!(mean_integral(2, 3), PyJson::Float(_)));

    assert_eq!(repr_str("demo"), "'demo'");
    assert_eq!(repr_str("it's"), "\"it's\"");
    assert_eq!(repr_str("a\nb"), "'a\\nb'");

    let value = PyJson::from_value(&json!({"a": [1, "x"], "b": true}));
    assert_eq!(value.get("b"), Some(&PyJson::Bool(true)));
    assert_eq!(value.to_value().unwrap(), json!({"a": [1, "x"], "b": true}));
    assert_eq!(
        PyJson::from_value(&json!(255)).to_value().unwrap(),
        json!(255)
    );
    assert_eq!(
        PyJson::from_value(&json!(1.5)).to_value().unwrap(),
        json!(1.5)
    );
    assert!(PyJson::Float(f64::NAN).to_value().is_err());
    assert!(PyJson::Int(i128::MAX).to_value().is_err());

    assert_eq!(python_str_value(&json!(null)), "None");
    assert_eq!(python_str_value(&json!(true)), "True");
    assert_eq!(python_str_value(&json!(1.5)), "1.5");
    assert!(truthy_value(&json!(1)));
    assert!(!truthy_value(&json!(0)));
    assert!(!truthy_value(&json!("")));
    assert!(truthy_value(&json!([0])));
    assert!(!truthy_value(&json!({})));
}

#[test]
fn python_random_helpers_match_reference_streams() {
    let mut rng = PythonRandom::from_seed(412);
    assert_eq!(hex(&rng.randbytes(0).unwrap()), "");
    assert_eq!(hex(&rng.randbytes(8).unwrap()), "99a99849c8db58dd");

    let mut fresh = PythonRandom::from_seed(412);
    assert_eq!(hex(&fresh.randbytes(1).unwrap()), "49");
    let mut five = PythonRandom::from_seed(412);
    assert_eq!(hex(&five.randbytes(5).unwrap()), "99a99849dd");
    let mut thirteen = PythonRandom::from_seed(412);
    assert_eq!(
        hex(&thirteen.randbytes(13).unwrap()),
        "99a99849c8db58dd36a2e1b5c9"
    );
    let mut thirty_three = PythonRandom::from_seed(412);
    assert_eq!(
        hex(&thirty_three.randbytes(33).unwrap()),
        "99a99849c8db58dd36a2e1b5791ef5c9f545db0e67aa451b712aa9fe0f24a9321d"
    );

    let mut stream = PythonRandom::from_seed(7);
    assert_eq!(stream.random(), 0.32383276483316237);
    assert_eq!(stream.randbelow(10).unwrap(), 2);
    assert_eq!(stream.randrange(5).unwrap(), 3);
    assert_eq!(stream.randint(1, 3).unwrap(), 3);
    assert_eq!(stream.choice_index(5).unwrap(), 0);
    assert_eq!(stream.sample_indices(7, 3).unwrap(), vec![0, 4, 6]);
    assert_eq!(
        stream.sample_indices(30, 6).unwrap(),
        vec![11, 18, 1, 16, 6, 27]
    );
    assert_eq!(stream.randrange_one_to(3).unwrap(), 1);
    assert_eq!(stream.randbelow(1).unwrap(), 0);
    assert_eq!(stream.random(), 0.41817215137075947);

    let mut negative = PythonRandom::from_seed(-7);
    let mut positive = PythonRandom::from_seed(7);
    assert_eq!(negative.random(), positive.random());
    let mut zero = PythonRandom::from_seed(0);
    assert_eq!(zero.random(), 0.8444218515250481);

    assert!(zero.randbelow(0).is_err());
    assert!(zero.randrange(0).is_err());
    assert!(zero.randrange_one_to(1).is_err());
    assert!(zero.randint(3, 2).is_err());
    assert!(zero.choice_index(0).is_err());
    assert!(zero.sample_indices(2, 3).is_err());
    assert_eq!(zero.sample_indices(2, 0).unwrap(), Vec::<usize>::new());
}

fn docs_grade(genes: &[u64], task: &i64) -> hermes_evolve_factory::Result<Option<Loss>> {
    let sum: u64 = genes.iter().sum();
    if sum > 4 {
        return Ok(None);
    }
    Ok(Some(Loss::Int((i128::from(sum) - i128::from(*task)).abs())))
}

#[test]
fn docs_search_example_matches_reference() {
    let config = SearchConfig::new(vec![3, 4], vec![0, 0], vec![2_i64, 3], 24, 7);
    let result = search(docs_grade, &config).unwrap();
    assert_eq!(result.winner, vec![0, 3]);
    assert_eq!(result.calls, 23);
    assert_eq!(result.niches, 3);
    assert_eq!(result.stop, "exhaustive");
    assert_eq!(
        result.commitment,
        "db2e1b8235d3f6a7cd360107b43490a4676d2f9c479e998396408f459d08da8b"
    );
    assert_eq!(result.history.len(), 12);
    assert_eq!(result.history[0].genes, vec![0, 0]);
    assert_eq!(result.history[0].op, "control");
    assert_eq!(result.history[0].parents, Vec::<Vec<u64>>::new());
    assert_eq!(
        result.history[0].losses,
        vec![Some(Loss::Int(2)), Some(Loss::Int(3))]
    );
    assert_eq!(result.history[10].status, "refuted");
    assert_eq!(result.history[10].genes, vec![2, 3]);
    assert_eq!(result.history[10].parents, vec![vec![0, 3], vec![2, 2]]);
    assert_eq!(result.history[10].op, "cross");
    assert_eq!(result.history[10].order, vec![0]);
    assert_eq!(result.history[10].losses, vec![None, None]);
    assert_eq!(result.history[11].status, "scored");

    let mut record = result.to_value().unwrap();
    replay(&record, docs_grade, &config).unwrap();
    assert_eq!(result.digest().unwrap(), digest(&record).unwrap());
    record["calls"] = json!(24);
    let error = replay(&record, docs_grade, &config).unwrap_err();
    assert_eq!(error.to_string(), "replay mismatch");

    let wrong = config.clone().with_radius(Some(1));
    let error = replay(&result.to_value().unwrap(), docs_grade, &wrong).unwrap_err();
    assert_eq!(error.to_string(), "replay mismatch");
    replay_result(&result, docs_grade, &config).unwrap();

    let row = &result.history[0];
    assert_eq!(
        row.to_pyjson().get("op"),
        Some(&PyJson::String("control".to_owned()))
    );
    assert_eq!(row.to_value().unwrap()["genes"], json!([0, 0]));
    assert_eq!(row.to_pyjson_without_chain().get("chain"), None);
    assert_eq!(
        result.to_pyjson().to_value().unwrap(),
        result.to_value().unwrap()
    );
}

#[test]
fn archive_budget_search_matches_reference() {
    let config = SearchConfig::new(vec![3, 3, 3], vec![0, 0, 0], vec![3_i64, 4, 5], 48, 23);
    let result = search(
        |genes: &[u64], task: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            let sum: u64 = genes.iter().sum();
            if sum > 4 {
                return Ok(None);
            }
            Ok(Some(Loss::Int((i128::from(sum) - i128::from(*task)).abs())))
        },
        &config,
    )
    .unwrap();
    assert_eq!(result.winner, vec![2, 0, 2]);
    assert_eq!(result.calls, 47);
    assert_eq!(result.niches, 2);
    assert_eq!(result.stop, "budget");
    assert_eq!(
        result.commitment,
        "62824e45ed95127cad6898a0e556fe8ec514ed8d1d39faa723cbcad5079410d7"
    );
    assert_eq!(result.history.len(), 17);
    assert_eq!(result.history[4].status, "refuted");
    assert_eq!(result.history[15].status, "refuted");
    assert!(
        result
            .history
            .iter()
            .all(|row| row.status == "scored" || row.status == "refuted")
    );
    replay_result(
        &result,
        |genes: &[u64], task: &i64| {
            let sum: u64 = genes.iter().sum();
            if sum > 4 {
                return Ok(None);
            }
            Ok(Some(Loss::Int((i128::from(sum) - i128::from(*task)).abs())))
        },
        &config,
    )
    .unwrap();
}

#[test]
fn sparse_search_exhausts_only_legal_neighbors() {
    let base = SearchConfig::new(vec![1, 3, 4], vec![0, 2, 1], vec![1_i64], 99, 3);
    let expected = [
        (
            "random",
            "69e86728e81104425af5e4293e273fbd43ea1256c3664270b65c64b98df85fb2",
        ),
        (
            "hill",
            "ef93b88f678f47db22682a959d1557723e7eb1fbd3dbee615161aece6b0e301f",
        ),
        (
            "archive",
            "bf793eb23631e4853f878375257570b425c8980f611dfdf323f05c7eb8ebdd79",
        ),
        (
            "walk",
            "0f00e31cb87c367fd7ddebd7484c0fa1256db76806a588ab98c610c6da215d22",
        ),
    ];
    for (method, commitment) in expected {
        let config = base.clone().with_method(method).with_radius(Some(1));
        let result = search(
            |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                Ok(Some(Loss::Int(1)))
            },
            &config,
        )
        .unwrap();
        assert_eq!(result.stop, "exhaustive");
        assert_eq!(result.calls, 6);
        assert_eq!(result.winner, vec![0, 2, 1]);
        assert_eq!(result.commitment, commitment);
        assert_eq!(result.history.len(), 6);
        for row in &result.history {
            let distance = row
                .genes
                .iter()
                .zip([0_u64, 2, 1].iter())
                .filter(|(left, right)| left != right)
                .count();
            assert!(distance <= 1, "row {row:?}");
        }
        let wider = base.clone().with_method(method).with_radius(Some(2));
        let error = replay(
            &result.to_value().unwrap(),
            |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                Ok(Some(Loss::Int(1)))
            },
            &wider,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "replay mismatch");
    }
    let invalid_radius = base.clone().with_radius(Some(0));
    let error = search(
        |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            Ok(Some(Loss::Int(1)))
        },
        &invalid_radius,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "invalid radius");
}

#[test]
fn random_method_search_matches_reference() {
    let config = SearchConfig::new(
        vec![3, 4, 2],
        vec![1, 0, 1],
        vec!["a".to_owned(), "b".to_owned()],
        30,
        42,
    )
    .with_method("random");
    let result = search(
        |genes: &[u64], task: &String| -> hermes_evolve_factory::Result<Option<Loss>> {
            let loss = if task.as_str() == "a" {
                genes[0] + 2 * genes[1]
            } else {
                genes[2]
            };
            Ok(Some(Loss::Int(i128::from(loss))))
        },
        &config,
    )
    .unwrap();
    assert_eq!(result.winner, vec![0, 0, 0]);
    assert_eq!(result.calls, 30);
    assert_eq!(result.niches, 3);
    assert_eq!(result.stop, "budget");
    assert_eq!(
        result.commitment,
        "1baae4988b9d2bd2e77a2cab6ed4ee3cd93bdbc73ec380f1a156d58d4aa3d4b1"
    );
    assert_eq!(result.history.len(), 15);
    assert_eq!(result.history[0].op, "control");
    assert!(result.history[1..].iter().all(|row| row.op == "sample"));
    replay_result(
        &result,
        |genes: &[u64], task: &String| -> hermes_evolve_factory::Result<Option<Loss>> {
            let loss = if task.as_str() == "a" {
                genes[0] + 2 * genes[1]
            } else {
                genes[2]
            };
            Ok(Some(Loss::Int(i128::from(loss))))
        },
        &config,
    )
    .unwrap();
}

#[test]
fn ranking_keeps_exact_totals_and_breakdowns() {
    let config = SearchConfig::new(vec![2], vec![0], vec![0_i64, 1_i64], 4, 12);
    let cases = [
        (
            [Loss::Int(1), Loss::Int(1_i128 << 53)],
            [Loss::Int(0), Loss::Int(1_i128 << 53)],
        ),
        (
            [Loss::Float(1e308), Loss::Float(1e308)],
            [Loss::Float(1e308), Loss::Float(9e307)],
        ),
        (
            [Loss::Float(1.0), Loss::Float(2.0_f64.powi(-55))],
            [Loss::Float(1.0), Loss::Float(0.0)],
        ),
        ([Loss::Int(2), Loss::Int(0)], [Loss::Int(1), Loss::Int(1)]),
    ];
    for (original, better) in cases {
        let result = search(
            |genes: &[u64], task: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                let task_index = usize::try_from(*task).unwrap();
                let table = if genes[0] == 0 {
                    &original[..]
                } else {
                    &better[..]
                };
                Ok(Some(table[task_index].clone()))
            },
            &config,
        )
        .unwrap();
        assert_eq!(result.winner, vec![1]);
        replay_result(
            &result,
            |genes: &[u64], task: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                let task_index = usize::try_from(*task).unwrap();
                let table = if genes[0] == 0 {
                    &original[..]
                } else {
                    &better[..]
                };
                Ok(Some(table[task_index].clone()))
            },
            &config,
        )
        .unwrap();
    }
}

#[test]
fn invalid_grades_and_baseline_abort_like_reference() {
    let config = SearchConfig::new(vec![3], vec![0], vec![1_i64, 2], 6, 3);
    let error = search(
        |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> { Ok(None) },
        &config,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "invalid baseline");

    for bad in [
        Loss::Float(f64::NAN),
        Loss::Float(f64::INFINITY),
        Loss::Float(-1.0),
        Loss::Int(-1),
    ] {
        let value = bad;
        let error = search(
            move |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                Ok(Some(value.clone()))
            },
            &config,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "invalid grade");
    }

    let result = search(
        |genes: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            if genes.len() == 1 && genes[0] == 0 {
                Ok(Some(Loss::Int(1)))
            } else {
                Ok(None)
            }
        },
        &config,
    )
    .unwrap();
    assert_eq!(result.winner, vec![0]);
    assert_eq!(result.calls, 4);

    let error = search(
        |genes: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            if genes.len() == 1 && genes[0] == 0 {
                Ok(Some(Loss::Int(1)))
            } else {
                Err(hermes_evolve_factory::FactoryError::Value(
                    "timeout".to_owned(),
                ))
            }
        },
        &config,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "timeout");
}

#[test]
fn search_contract_validation_covers_every_field() {
    fn reject<T, F>(config: &SearchConfig<T>, grade: F, message: &str)
    where
        T: Clone + Eq + std::hash::Hash + serde::Serialize,
        F: FnMut(&[u64], &T) -> hermes_evolve_factory::Result<Option<Loss>>,
    {
        let error = search(grade, config).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
    let ok_grade = |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
        Ok(Some(Loss::Int(0)))
    };

    let mut invalid = SearchConfig::new(vec![], vec![], vec![1_i64], 1, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0, 1], vec![1_i64], 1, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0], Vec::<i64>::new(), 1, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![0], vec![0], vec![1_i64], 1, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![2], vec![1_i64], 1, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0], vec![1_i64, 1], 2, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0], vec![1_i64], 0, 1);
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0], vec![1_i64], 1, 1).with_method("bogus");
    reject(&invalid, ok_grade, "invalid search contract");
    invalid = SearchConfig::new(vec![2], vec![0], vec![1_i64], 1, 1).with_radius(Some(0));
    reject(&invalid, ok_grade, "invalid radius");

    assert_eq!(
        METHODS,
        [
            "random", "walk", "hill", "archive", "no_cross", "flat", "static"
        ]
    );
    for method in METHODS {
        let config =
            SearchConfig::new(vec![2, 2, 2], vec![0, 0, 0], vec![1_i64], 12, 9).with_method(method);
        let result = search(
            |genes: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                Ok(Some(Loss::Int(i128::from(genes.iter().sum::<u64>()))))
            },
            &config,
        )
        .unwrap();
        replay_result(
            &result,
            |genes: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
                Ok(Some(Loss::Int(i128::from(genes.iter().sum::<u64>()))))
            },
            &config,
        )
        .unwrap();
    }

    let fallback = SearchConfig::new(vec![1, 2], vec![0, 0], vec![1_i64], 4, 1)
        .with_method("hill")
        .with_radius(Some(1));
    let result = search(
        |_: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            Ok(Some(Loss::Int(1)))
        },
        &fallback,
    )
    .unwrap();
    assert_eq!(result.stop, "exhaustive");
    assert_eq!(result.calls, 2);
    assert_eq!(result.history.len(), 2);
}

#[test]
fn search_result_types_and_float_wire_format() {
    assert!(Loss::Int(0).validate().is_ok());
    assert!(Loss::Int(-1).validate().is_err());
    assert!(Loss::Float(-0.0).validate().is_ok());
    assert!(Loss::Float(f64::NAN).validate().is_err());
    assert!(Loss::Float(f64::INFINITY).validate().is_err());
    assert_eq!(Loss::Int(3).to_pyjson(), PyJson::Int(3));
    assert_eq!(Loss::Float(1.5).to_pyjson(), PyJson::Float(1.5));
    assert_eq!(Loss::from(1_i64), Loss::Int(1));
    assert_eq!(Loss::from(2_i32), Loss::Int(2));
    assert_eq!(Loss::from(3_u64), Loss::Int(3));
    assert_eq!(Loss::from(4_u32), Loss::Int(4));
    assert_eq!(Loss::from(5_usize), Loss::Int(5));
    assert_eq!(Loss::from(1.5_f64), Loss::Float(1.5));

    let config = SearchConfig::new(vec![2], vec![0], vec![0_i64, 1], 4, 12)
        .with_method("flat")
        .with_radius(None);
    let result: SearchResult = search(
        |genes: &[u64], _: &i64| -> hermes_evolve_factory::Result<Option<Loss>> {
            if genes[0] == 0 {
                Ok(Some(Loss::Float(1.0)))
            } else {
                Ok(Some(Loss::Float(0.5)))
            }
        },
        &config,
    )
    .unwrap();
    assert_eq!(result.winner, vec![1]);
    let record = result.to_value().unwrap();
    assert_eq!(record["winner"], json!([1]));
    assert!(record["history"][0]["losses"][0].is_f64());
    assert_eq!(result.niches, 2);
    assert_eq!(result.history[0].op, "control");
    replay_result(
        &result,
        |genes: &[u64], _: &i64| {
            if genes[0] == 0 {
                Ok(Some(Loss::Float(1.0)))
            } else {
                Ok(Some(Loss::Float(0.5)))
            }
        },
        &config,
    )
    .unwrap();
    assert_eq!(hermes_evolve_factory::CRATE_VERSION, "0.1.0");
}

#[test]
fn error_type_formats_io_and_json_failures() {
    use hermes_evolve_factory::FactoryError;
    let io = FactoryError::from(std::io::Error::other("disk full"));
    assert_eq!(io.to_string(), "i/o error: disk full");
    let json_error = serde_json::from_str::<Value>("{").unwrap_err();
    let json = FactoryError::Json(json_error);
    assert!(json.to_string().starts_with("json error: "));
    assert_eq!(FactoryError::Value("plain".to_owned()).to_string(), "plain");
    assert!(matches!(io, FactoryError::Io(_)));
    assert!(matches!(json, FactoryError::Json(_)));
}
