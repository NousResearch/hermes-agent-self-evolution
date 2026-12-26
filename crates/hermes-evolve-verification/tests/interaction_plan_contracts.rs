//! Deterministic contracts for declared edit interaction plans.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::interaction_plan::plan;
use hermes_evolve_verification::json::parse_unique;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[allow(clippy::needless_pass_by_value)]
fn edit(name: &str, reads: Value, writes: Value) -> Value {
    json!({"id": name, "reads": reads, "writes": writes})
}

#[allow(clippy::needless_pass_by_value)]
fn needs(edits: &Value, reads: Value, sites: &[&str]) -> TestResult<Vec<String>> {
    let panel_sites = serde_json::to_value(sites)?;
    let result = plan(&panel_sites, edits, &json!([{"id": "r", "reads": reads}]))?;
    let build = result["builds"][0]["edits"]
        .as_array()
        .ok_or("missing build")?
        .iter()
        .map(|name| {
            name.as_str()
                .map(str::to_owned)
                .ok_or("edit names must be strings")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(build)
}

struct MemoryTransport {
    files: BTreeMap<String, Vec<u8>>,
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
        let bytes = self
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))?;
        String::from_utf8(bytes).map_err(|error| VerificationError::Value(error.to_string()))
    }

    fn read_bytes(&self, path: &str) -> VResult<Vec<u8>> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))
    }

    fn write(&self, _path: &str, _text: &str, _exclusive: bool) -> VResult<()> {
        Err(VerificationError::Value("read-only transport".to_owned()))
    }
}

fn all_subsets<T: Copy>(items: &[T]) -> Vec<Vec<T>> {
    let mut output = Vec::new();
    for mask in 0..(1_usize << items.len()) {
        output.push(
            items
                .iter()
                .enumerate()
                .filter(|(index, _)| mask & (1_usize << index) != 0)
                .map(|(_, item)| *item)
                .collect(),
        );
    }
    output
}

fn pair_options<T: Clone>(left: &[Vec<T>], right: &[Vec<T>]) -> Vec<(Vec<T>, Vec<T>)> {
    let mut output = Vec::new();
    for reads in left {
        for writes in right {
            output.push((reads.clone(), writes.clone()));
        }
    }
    output
}

fn cartesian<T: Clone>(pool: &[T], repeat: usize) -> Vec<Vec<T>> {
    let mut output = vec![Vec::new()];
    for _ in 0..repeat {
        let mut layer = Vec::new();
        for base in &output {
            for item in pool {
                let mut grown = base.clone();
                grown.push(item.clone());
                layer.push(grown);
            }
        }
        output = layer;
    }
    output
}

/// Run edits as uninterpreted functions, so equal terms mean equal for all edits.
fn run_world(steps: &[(Vec<&str>, Vec<&str>)], chosen: &[usize]) -> BTreeMap<String, String> {
    let mut state: BTreeMap<String, String> = ["x", "y"]
        .iter()
        .map(|site| ((*site).to_owned(), (*site).to_owned()))
        .collect();
    for &index in chosen {
        let (reads, writes) = &steps[index];
        let seen: Vec<String> = reads
            .iter()
            .map(|site| state.get(*site).cloned().unwrap_or_default())
            .collect();
        for site in writes {
            let previous = state.get(*site).cloned().unwrap_or_default();
            state.insert(
                (*site).to_owned(),
                format!("({index},{site},{previous},[{}])", seen.join(",")),
            );
        }
    }
    state
}

#[test]
fn projection_is_exact_on_every_small_world() -> TestResult {
    let sites = ["x", "y"];
    let every = all_subsets(&sites);
    let nonempty: Vec<Vec<&str>> = every
        .iter()
        .filter(|set| !set.is_empty())
        .cloned()
        .collect();
    let step_options = pair_options(&every, &nonempty);
    for size in 1..=3_usize {
        let all_chosen: Vec<usize> = (0..size).collect();
        let chosen_subsets = all_subsets(&all_chosen);
        for steps in cartesian(&step_options, size) {
            let full = run_world(&steps, &all_chosen);
            let mut edit_rows = Vec::with_capacity(steps.len());
            for (index, (reads, writes)) in steps.iter().enumerate() {
                edit_rows.push(edit(
                    &index.to_string(),
                    serde_json::to_value(reads)?,
                    serde_json::to_value(writes)?,
                ));
            }
            let edits = Value::Array(edit_rows);
            for reads in &nonempty {
                let mut needed = BTreeSet::new();
                for name in needs(&edits, serde_json::to_value(reads)?, &sites)? {
                    needed.insert(
                        name.parse::<usize>()
                            .map_err(|_| "edit ids must be numeric")?,
                    );
                }
                for chosen in &chosen_subsets {
                    let state = run_world(&steps, chosen);
                    let same = reads.iter().all(|site| state.get(*site) == full.get(*site));
                    let chosen_set: BTreeSet<usize> = chosen.iter().copied().collect();
                    assert_eq!(
                        same,
                        needed.is_subset(&chosen_set),
                        "steps {steps:?}, reads {reads:?}, chosen {chosen:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reads_chain_through_edits_in_application_order() -> TestResult {
    let first = edit("a", json!([]), json!(["x"]));
    let second = edit("b", json!(["x"]), json!(["y"]));
    let third = edit("c", json!(["y"]), json!(["z"]));
    let sites = ["x", "y", "z"];
    assert_eq!(
        needs(
            &json!([first.clone(), second.clone(), third.clone()]),
            json!(["z"]),
            &sites
        )?,
        ["a", "b", "c"]
    );
    // An edit applied after its reader cannot have influenced it.
    assert_eq!(
        needs(
            &json!([third.clone(), second.clone(), first.clone()]),
            json!(["z"]),
            &sites
        )?,
        ["c"]
    );
    // Overlapping writers both stay; the last one may leave the site alone.
    let other = edit("d", json!([]), json!(["x"]));
    assert_eq!(
        needs(&json!([first.clone(), other]), json!(["x"]), &sites)?,
        ["a", "d"]
    );
    // No edit writes what the requirement reads: the unedited base is enough.
    assert_eq!(
        needs(&json!([first]), json!(["z"]), &sites)?,
        Vec::<String>::new()
    );
    Ok(())
}

#[test]
fn unknown_and_shared_budget_force_the_full_build() -> TestResult {
    let edits = json!([
        edit("a", json!([]), json!(["x"])),
        edit("b", json!([]), json!(["y"]))
    ]);
    let requirements = json!([
        {"id": "x", "reads": ["x"]},
        {"id": "size", "reads": "shared-budget"},
        {"id": "odd", "reads": "unknown"}
    ]);
    let result = plan(&json!(["x", "y"]), &edits, &requirements)?;
    assert_eq!(
        result["builds"],
        json!([
            {"edits": ["a"], "requirements": ["x"]},
            {"edits": ["a", "b"], "requirements": ["size", "odd"]}
        ])
    );
    assert_eq!(
        result["forced_full"],
        json!({"size": "shared-budget", "odd": "unknown"})
    );
    assert_eq!(result["full_build_required"], json!(true));
    assert_eq!(result["decision"], json!("plan_only"));
    for field in ["reads", "writes"] {
        let mut changed = edits.clone();
        changed[1][field] = json!("unknown");
        let result = plan(
            &json!(["x", "y"]),
            &changed,
            &json!([{"id": "x", "reads": ["x"]}]),
        )?;
        assert_eq!(
            result["builds"],
            json!([{"edits": ["a", "b"], "requirements": ["x"]}])
        );
        assert_eq!(result["unknown_edits"], json!(["b"]));
        assert_eq!(result["forced_full"], json!({"x": "unknown-edit"}));
        assert_eq!(result["full_build_required"], json!(true));
    }
    Ok(())
}

#[test]
fn declared_guard_acts_as_a_read_and_plans_earlier_edits_only() -> TestResult {
    let sites = json!(["x", "y", "z"]);
    let req = json!([{"id": "r", "reads": ["y"]}]);
    let edits = json!([
        {"id": "a", "reads": [], "writes": ["x"]},
        {"id": "b", "reads": [], "guard": ["x"], "writes": ["y"]},
        {"id": "c", "reads": [], "guard": ["z"], "writes": ["x"]}
    ]);
    let result = plan(&sites, &edits, &req)?;
    assert_eq!(result["builds"][0]["edits"], json!(["a", "b"]));
    assert_eq!(
        result["applicability"],
        json!([{"edit": "b", "after": ["a"]}, {"edit": "c", "after": []}])
    );
    let mut unknown_guard = edits.clone();
    unknown_guard[2]["guard"] = json!("unknown");
    let result = plan(&sites, &unknown_guard, &req)?;
    assert_eq!(result["full_build_required"], json!(true));
    assert_eq!(result["applicability"][1]["after"], json!(["a", "b"]));
    // A known guard after an edit with unknown writes still needs every earlier edit.
    let mut unknown_writes = edits.clone();
    unknown_writes[1]["writes"] = json!("unknown");
    let result = plan(&sites, &unknown_writes, &req)?;
    assert_eq!(
        result["applicability"][1],
        json!({"edit": "c", "after": ["a", "b"]})
    );
    let plain = plan(&sites, &json!([edits[0].clone()]), &req)?;
    assert!(plain.get("applicability").is_none());
    for bad in [
        json!({"id": "b", "reads": [], "guard": ["typo"], "writes": ["y"]}),
        json!({"id": "a", "reads": [], "writes": []}),
        json!({"id": "b", "reads": [], "guard": null, "writes": ["y"]}),
    ] {
        assert!(plan(&sites, &json!([bad]), &req).is_err());
    }
    Ok(())
}

#[test]
fn guarded_edits_may_write_nothing_and_check_no_earlier_edits() -> TestResult {
    let edits = json!([
        {"id": "maybe", "reads": [], "guard": [], "writes": []},
        {"id": "always", "reads": [], "writes": ["x"]}
    ]);
    let result = plan(&json!(["x"]), &edits, &json!([{"id": "r", "reads": ["x"]}]))?;
    assert_eq!(result["builds"][0]["edits"], json!(["always"]));
    assert_eq!(
        result["applicability"],
        json!([{"edit": "maybe", "after": []}])
    );
    assert_eq!(result["unknown_edits"], json!([]));
    assert_eq!(result["full_build_required"], json!(false));
    Ok(())
}

#[test]
fn requirements_group_by_build_in_first_appearance_order() -> TestResult {
    let edits = json!([
        edit("a", json!([]), json!(["x"])),
        edit("b", json!([]), json!(["y"]))
    ]);
    let requirements = json!([
        {"id": "untouched", "reads": ["z"]},
        {"id": "second-x", "reads": ["x"]},
        {"id": "first-x", "reads": ["x"]}
    ]);
    let result = plan(&json!(["x", "y", "z"]), &edits, &requirements)?;
    assert_eq!(
        result["builds"],
        json!([
            {"edits": [], "requirements": ["untouched"]},
            {"edits": ["a"], "requirements": ["second-x", "first-x"]}
        ])
    );
    assert_eq!(result["full_build"], json!(["a", "b"]));
    assert_eq!(result["full_build_required"], json!(false));
    assert_eq!(result["forced_full"], json!({}));
    Ok(())
}

#[test]
fn documented_panel_plans_each_requirement_once() -> TestResult {
    let panel = json!({
        "sites": ["opening", "closing", "limit"],
        "edits": [
            {"id": "open", "reads": [], "writes": ["opening"]},
            {"id": "close", "reads": ["opening"], "writes": ["closing"]},
            {"id": "wrap", "reads": [], "writes": ["limit"]}
        ],
        "requirements": [
            {"id": "closer", "reads": ["closing"]},
            {"id": "opener", "reads": ["opening"]},
            {"id": "size", "reads": "shared-budget"}
        ]
    });
    let result = plan(&panel["sites"], &panel["edits"], &panel["requirements"])?;
    assert_eq!(
        result,
        json!({
            "decision": "plan_only",
            "builds": [
                {"edits": ["open", "close"], "requirements": ["closer"]},
                {"edits": ["open"], "requirements": ["opener"]},
                {"edits": ["open", "close", "wrap"], "requirements": ["size"]}
            ],
            "full_build": ["open", "close", "wrap"],
            "full_build_required": true,
            "forced_full": {"size": "shared-budget"},
            "unknown_edits": []
        })
    );
    Ok(())
}

#[test]
fn cli_plans_without_approving() -> TestResult {
    let data = json!({
        "sites": ["x", "y"],
        "edits": [
            edit("a", json!([]), json!(["x"])),
            edit("b", json!([]), json!(["y"]))
        ],
        "requirements": [{"id": "r", "reads": ["x"]}]
    });
    let files = BTreeMap::from([("panel.json".to_owned(), serde_json::to_vec(&data)?)]);
    let outcome = run_with_transport(
        &["interaction-plan".to_owned(), "panel.json".to_owned()],
        &MemoryTransport { files },
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(report["decision"], json!("plan_only"));
    assert_eq!(report["full_build_required"], json!(false));
    assert_eq!(
        report["builds"],
        json!([{"edits": ["a"], "requirements": ["r"]}])
    );
    // The printed plan is exactly what the library call returns.
    let direct = plan(&data["sites"], &data["edits"], &data["requirements"])?;
    assert_eq!(report, direct);
    let mut extra = data.clone();
    extra["extra"] = json!(1);
    for raw in [
        "[".repeat(200_000),
        "[]".to_owned(),
        "{\"sites\":[\"x\"],\"sites\":[\"x\"]}".to_owned(),
        serde_json::to_string(&extra)?,
    ] {
        let files = BTreeMap::from([("panel.json".to_owned(), raw.into_bytes())]);
        let outcome = run_with_transport(
            &["interaction-plan".to_owned(), "panel.json".to_owned()],
            &MemoryTransport { files },
        );
        assert_eq!(outcome.exit_code, 2);
        assert_eq!(outcome.stdout, "");
    }
    let outcome = run_with_transport(
        &["interaction-plan".to_owned(), "missing.json".to_owned()],
        &MemoryTransport {
            files: BTreeMap::new(),
        },
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    Ok(())
}

#[test]
fn incomplete_or_malformed_declarations_are_rejected() {
    let one = json!([edit("a", json!([]), json!(["x"]))]);
    let requirement = json!([{"id": "r", "reads": ["x"]}]);
    let cases: Vec<(Value, Value, Value)> = vec![
        (json!(["x"]), json!([]), requirement.clone()),
        (json!(["x"]), one.clone(), json!([])),
        (json!([]), one.clone(), requirement.clone()),
        (json!(["x", "x"]), one.clone(), requirement.clone()),
        (
            json!(["x"]),
            json!([edit("a", json!([]), json!(["typo"]))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            json!([edit("a", json!(["typo"]), json!(["x"]))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            one.clone(),
            json!([{"id": "r", "reads": ["typo"]}]),
        ),
        (
            json!(["x"]),
            json!([edit("a", json!([]), json!([]))]),
            requirement.clone(),
        ),
        (json!(["x"]), one.clone(), json!([{"id": "r", "reads": []}])),
        (
            json!(["x"]),
            json!([edit("a", json!(null), json!(["x"]))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            json!([edit("a", json!("shared-budget"), json!(["x"]))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            json!([edit("a", json!([]), json!("x"))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            json!([{"id": "a", "writes": ["x"]}]),
            requirement.clone(),
        ),
        (json!(["x"]), one.clone(), json!([{"id": "r"}])),
        (
            json!(["x"]),
            json!([one[0].clone(), one[0].clone()]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            one.clone(),
            json!([requirement[0].clone(), requirement[0].clone()]),
        ),
        (
            json!(["x"]),
            json!([edit(" ", json!([]), json!(["x"]))]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            json!([edit("a", json!([]), json!([["x"]]))]),
            requirement.clone(),
        ),
        (json!(["x"]), json!("not a list"), requirement.clone()),
        (json!(["x"]), json!([null]), requirement.clone()),
        (json!([1]), one.clone(), requirement.clone()),
        (json!("x"), one.clone(), requirement.clone()),
        (
            json!(["x"]),
            json!([{"id": "a", "reads": [], "writes": ["x"], "extra": 1}]),
            requirement.clone(),
        ),
        (
            json!(["x"]),
            one.clone(),
            json!([{"id": "r", "reads": ["x"], "extra": 1}]),
        ),
        (json!(["x"]), one.clone(), json!([{"id": "r", "reads": 5}])),
        (
            json!(["x"]),
            json!([{"id": "a", "reads": [], "writes": ["x"], "guard": 5}]),
            requirement.clone(),
        ),
    ];
    for (sites, edits, requirements) in cases {
        assert!(
            plan(&sites, &edits, &requirements).is_err(),
            "sites {sites}, edits {edits}, requirements {requirements}"
        );
    }
}
