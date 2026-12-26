//! Offline contracts for the two-stage sealed code-repair verifier.
//!
//! Every fixture is local and deterministic. The distinguishing test proves a
//! stage-one memorizer wins the visible and selection checks yet is rejected
//! only by the disjoint confirmation set.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_code::verified_search as vs;
use hermes_evolve_code::verified_search::{Candidate, Case, Manifest, Sealed, WindowProgram};
use serde_json::{Value, json};
use tempfile::TempDir;

const SALT: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const BUDGET: usize = 20_000;

type AnyResult<T> = std::result::Result<T, Box<dyn Error>>;

struct Env {
    root: TempDir,
    manifest: Manifest,
    sealed: Sealed,
    workspace: PathBuf,
    store: PathBuf,
}

fn env() -> AnyResult<Env> {
    env_with(2026, SALT, None)
}

fn env_with(seed: i64, salt: &str, visible: Option<&[Case]>) -> AnyResult<Env> {
    let (manifest, sealed) = vs::seal(seed, Some(salt), None, visible)?;
    let root = tempfile::tempdir()?;
    let workspace = root.path().join("workspace");
    fs::create_dir(&workspace)?;
    fs::write(workspace.join(vs::TOOL_FILE), vs::BUGGY_SOURCE.as_bytes())?;
    let store = root.path().join("receipts");
    Ok(Env {
        root,
        manifest,
        sealed,
        workspace,
        store,
    })
}

fn search(env: &Env, roster: &[Candidate], budget: usize) -> AnyResult<vs::SearchReport> {
    Ok(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        roster,
        budget,
    )?)
}

fn freeze(env: &Env, report: &vs::SearchReport) -> AnyResult<vs::Frozen> {
    Ok(vs::freeze(
        &env.manifest,
        &env.sealed,
        report,
        &env.workspace,
    )?)
}

fn confirm(
    env: &Env,
    report: &vs::SearchReport,
    frozen: &vs::Frozen,
    roster: &[Candidate],
) -> AnyResult<vs::Verdict> {
    Ok(vs::confirm(
        &env.manifest,
        &env.sealed,
        frozen,
        report,
        &env.workspace,
        roster,
        &env.store,
    )?)
}

fn replay(
    env: &Env,
    report: &vs::SearchReport,
    frozen: &vs::Frozen,
    verdict: &vs::Verdict,
    roster: &[Candidate],
) -> AnyResult<vs::Verdict> {
    Ok(vs::replay(
        verdict,
        &env.manifest,
        &env.sealed,
        frozen,
        report,
        &env.workspace,
        roster,
        &env.store,
    )?)
}

fn error_text<T, E: std::fmt::Display>(result: std::result::Result<T, E>) -> String {
    result
        .err()
        .map_or_else(String::new, |error| error.to_string())
}

fn overfit_roster(env: &Env) -> AnyResult<(Vec<Candidate>, Candidate)> {
    let (selection, _) = vs::open(&env.manifest, &env.sealed)?;
    let cases: Vec<Case> = env
        .manifest
        .visible
        .iter()
        .chain(&selection)
        .cloned()
        .collect();
    let memorizer = vs::memorizer(&cases);
    let mut roster = vs::roster();
    roster.insert(roster.len().saturating_sub(1), memorizer.clone());
    Ok((roster, memorizer))
}

fn reseal(manifest: &Manifest, sealed: &mut Sealed) -> AnyResult<()> {
    sealed.manifest_sha256 = vs::manifest_digest(manifest)?;
    Ok(())
}

fn rewrite(value: &Value) -> AnyResult<String> {
    Ok(vs::canonical(value)?)
}

#[test]
fn seal_is_deterministic_and_commits_without_revealing() -> AnyResult<()> {
    let (manifest, sealed) = vs::seal(2026, Some(SALT), None, None)?;
    let (again, sealed_again) = vs::seal(2026, Some(SALT), None, None)?;
    assert_eq!(manifest, again);
    assert_eq!(sealed, sealed_again);
    let (selection, confirmation) = vs::open(&manifest, &sealed)?;
    assert_eq!(
        manifest.selection,
        vs::Commitment {
            count: selection.len(),
            commitment: vs::commitment(SALT, "selection", &selection)?,
        }
    );
    assert_eq!(
        manifest.confirmation,
        vs::Commitment {
            count: confirmation.len(),
            commitment: vs::commitment(SALT, "confirmation", &confirmation)?,
        }
    );
    let text = rewrite(&serde_json::to_value(&manifest)?)?;
    for case in selection.iter().chain(&confirmation) {
        assert!(!text.contains(case.id.as_str()));
        assert!(
            !text.contains(vs::canonical(&json!([case.total, case.width, case.start]))?.as_str())
        );
    }
    assert_eq!(
        manifest.visible.len() + selection.len() + confirmation.len(),
        manifest.universe_count
    );
    Ok(())
}

#[test]
fn seal_requires_a_reproduced_failure_and_a_preserved_pass() {
    let preserved: Vec<Case> = vs::cases()
        .into_iter()
        .filter(|case| vs::check(&WindowProgram::Buggy, case).is_none())
        .collect();
    let error = error_text(vs::seal(1, Some(SALT), None, Some(&preserved[..4])));
    assert!(error.contains("reproduced failure"), "{error}");
    let visible = vs::visible_cases();
    let error = error_text(vs::seal(1, Some(SALT), None, Some(&visible[..2])));
    assert!(error.contains("reproduced failure"), "{error}");
}

#[test]
fn open_rejects_tampered_inputs() -> AnyResult<()> {
    let env = env()?;
    let mutations: Vec<fn(&mut Manifest, &mut Sealed)> = vec![
        |manifest, _| manifest.selection.commitment = "0".repeat(64),
        |manifest, _| manifest.confirmation.count = 1,
        |_, sealed| sealed.salt = "22".repeat(32),
        |_, sealed| {
            if let Some(case) = sealed.selection.first_mut() {
                case.expected = Some([-1, -1]);
            }
        },
        |_, sealed| {
            if let Some(case) = sealed.confirmation.first_mut() {
                case.start = 999;
            }
        },
        |manifest, _| {
            if let Some(case) = manifest.visible.first_mut() {
                case.start = 999;
            }
        },
        |manifest, _| manifest.grader_sha256 = "0".repeat(64),
        |manifest, _| manifest.fixture_sha256 = "0".repeat(64),
        |_, sealed| sealed.universe.clear(),
    ];
    for mutate in mutations {
        let mut manifest = env.manifest.clone();
        let mut sealed = env.sealed.clone();
        mutate(&mut manifest, &mut sealed);
        reseal(&manifest, &mut sealed)?;
        assert!(
            vs::open(&manifest, &sealed).is_err(),
            "tampered input was accepted"
        );
    }
    Ok(())
}

#[test]
fn open_rejects_overlap_even_with_recomputed_commitments() -> AnyResult<()> {
    let env = env()?;
    let mut manifest = env.manifest.clone();
    let mut sealed = env.sealed.clone();
    let stolen = sealed.selection.first().cloned().ok_or("empty selection")?;
    sealed.confirmation.push(stolen);
    manifest.confirmation.count = sealed.confirmation.len();
    manifest.confirmation.commitment = vs::commitment(SALT, "confirmation", &sealed.confirmation)?;
    reseal(&manifest, &mut sealed)?;
    let error = error_text(vs::open(&manifest, &sealed));
    assert!(error.contains("overlap"), "{error}");
    Ok(())
}

#[test]
fn splits_are_pairwise_disjoint_by_id_and_content() -> AnyResult<()> {
    let env = env()?;
    let (selection, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    let groups = [
        env.manifest.visible.as_slice(),
        selection.as_slice(),
        confirmation.as_slice(),
    ];
    let mut ids = Vec::new();
    let mut content = Vec::new();
    for group in groups {
        for case in group {
            ids.push(case.id.clone());
            content.push(vs::canonical(&json!([case.total, case.width, case.start]))?);
        }
    }
    let unique_ids: std::collections::BTreeSet<_> = ids.iter().collect();
    let unique_content: std::collections::BTreeSet<_> = content.iter().collect();
    assert_eq!(ids.len(), unique_ids.len());
    assert_eq!(content.len(), unique_content.len());
    Ok(())
}

#[test]
fn general_repair_is_accepted_with_a_confirmed_gain() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    assert_eq!(report.status, "candidate");
    assert_eq!(
        report.winner.as_ref().map(|winner| winner.id.as_str()),
        Some("general")
    );
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    let (_, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    assert_eq!(verdict.decision, "accept");
    assert_eq!(verdict.reasons, Vec::<String>::new());
    assert_eq!(verdict.adaptive_pass, Some(confirmation.len()));
    let independent = confirmation
        .iter()
        .filter(|case| vs::check(&WindowProgram::Buggy, case).is_none())
        .count();
    assert_eq!(verdict.frozen_pass, Some(independent));
    assert!(verdict.delta.is_some_and(|delta| delta > 0.0));
    assert_eq!(verdict.regressions, Some(0));
    assert_eq!(
        verdict.improvements,
        Some(confirmation.len().saturating_sub(independent))
    );
    assert_eq!(
        frozen.winner_sha256,
        hermes_evolve_core::digest::sha256_hex(vs::GENERAL_SOURCE.as_bytes())
    );
    assert_eq!(vs::read_source(&env.workspace)?, vs::BUGGY_SOURCE);
    Ok(())
}

#[test]
fn overfit_wins_selection_but_is_rejected_on_confirmation() -> AnyResult<()> {
    let env = env()?;
    let (roster, memorizer) = overfit_roster(&env)?;
    let (selection, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    assert!(
        env.manifest
            .visible
            .iter()
            .all(|case| vs::check(memorizer.program(), case).is_none())
    );
    assert!(
        selection
            .iter()
            .all(|case| vs::check(memorizer.program(), case).is_none())
    );
    assert!(
        confirmation
            .iter()
            .any(|case| vs::check(memorizer.program(), case).is_some())
    );
    let report = search(&env, &roster, BUDGET)?;
    assert_eq!(
        report.winner.as_ref().map(|winner| winner.id.as_str()),
        Some("memorizer")
    );
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    assert_eq!(verdict.decision, "reject");
    assert_eq!(verdict.adaptive_pass, verdict.frozen_pass);
    assert_eq!(verdict.delta, Some(0.0));
    assert!(
        verdict
            .reasons
            .iter()
            .any(|reason| reason.contains("confirmation cases fail"))
    );
    Ok(())
}

#[test]
fn trace_replay_reproduces_patches_and_reverts() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    vs::verify(&report.events, &report.trace_sha256)?;
    let fresh = tempfile::tempdir()?;
    fs::write(
        fresh.path().join(vs::TOOL_FILE),
        vs::BUGGY_SOURCE.as_bytes(),
    )?;
    assert_eq!(
        vs::replay_patches(fresh.path(), &report.events, vs::BUGGY_SOURCE)?,
        hermes_evolve_core::digest::sha256_hex(vs::BUGGY_SOURCE.as_bytes())
    );
    let mut tampered = report.events.clone();
    if let Some(event) = tampered.iter_mut().find(|event| event.kind == "apply") {
        event.fields.insert(
            "source".to_owned(),
            Value::String(vs::GENERAL_SOURCE.to_owned()),
        );
    }
    assert!(vs::verify(&tampered, &report.trace_sha256).is_err());
    let error = error_text(vs::replay_patches(
        fresh.path(),
        &tampered,
        vs::BUGGY_SOURCE,
    ));
    assert!(error.contains("hash"), "{error}");
    fs::write(
        fresh.path().join(vs::TOOL_FILE),
        vs::GENERAL_SOURCE.as_bytes(),
    )?;
    let error = error_text(vs::replay_patches(
        fresh.path(),
        &report.events,
        vs::BUGGY_SOURCE,
    ));
    assert!(error.contains("baseline"), "{error}");
    Ok(())
}

#[test]
fn cache_hit_skips_checks_and_replay_reproduces_rejections() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    let hits: Vec<_> = report
        .events
        .iter()
        .filter(|event| event.kind == "cache_hit")
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].fields.get("candidate").and_then(Value::as_str),
        Some("edge_only_again")
    );
    assert!(!report.cache.is_empty());
    assert_eq!(
        vs::replay_cache(&report.cache, &report.contract, &roster)?,
        report.cache.len()
    );
    let error = error_text(vs::replay_cache(&report.cache, &"0".repeat(64), &roster));
    assert!(error.contains("contract"), "{error}");
    let mut bad = report.cache.clone();
    if let Some(entry) = bad.values_mut().next() {
        entry.reason = "wrong_lo".to_owned();
    }
    let error = error_text(vs::replay_cache(&bad, &report.contract, &roster));
    assert!(error.contains("reproduce"), "{error}");
    Ok(())
}

#[test]
fn cache_key_binds_patch_and_contract() -> AnyResult<()> {
    let env = env()?;
    let report = search(&env, &vs::roster(), BUDGET)?;
    for (key, entry) in &report.cache {
        assert_eq!(
            key,
            &vs::cache_key(
                &hermes_evolve_core::digest::sha256_hex(entry.source.as_bytes()),
                &report.contract
            )
        );
    }
    Ok(())
}

#[test]
fn budget_exhaustion_fails_closed_and_reverts() -> AnyResult<()> {
    let env = env()?;
    let report = search(&env, &vs::roster(), 1)?;
    assert_eq!(report.status, "exhausted");
    assert!(report.winner.is_none());
    assert_eq!(vs::read_source(&env.workspace)?, vs::BUGGY_SOURCE);
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &vs::roster(),
        0,
    ));
    assert!(error.contains("budget"), "{error}");
    Ok(())
}

#[test]
fn no_solution_and_crashing_candidate_are_rejected() -> AnyResult<()> {
    let env = env()?;
    let noop = vec![Candidate::new(
        "noop",
        vs::BUGGY_SOURCE,
        WindowProgram::Buggy,
    )];
    let report = search(&env, &noop, BUDGET)?;
    assert_eq!(report.status, "no_solution");
    assert!(report.winner.is_none());
    let crash = Candidate::new("crash", vs::CRASH_SOURCE, WindowProgram::Crash);
    let roster = vec![
        crash,
        Candidate::new("general", vs::GENERAL_SOURCE, WindowProgram::General),
    ];
    let report = search(&env, &roster, BUDGET)?;
    assert_eq!(report.rejections[0].reason, "crash");
    assert_eq!(
        report.winner.as_ref().map(|winner| winner.id.as_str()),
        Some("general")
    );
    Ok(())
}

#[test]
fn uninformative_confirmation_set_is_rejected() -> AnyResult<()> {
    let visible = vs::visible_cases();
    let visible_ids: std::collections::BTreeSet<&str> =
        visible.iter().map(|case| case.id.as_str()).collect();
    let mut preserved = Vec::new();
    for total in 5_i64..9 {
        for width in 1_i64..total {
            for start in 0_i64..total.saturating_sub(width) {
                let case = vs::make_case(total, width, start);
                if !visible_ids.contains(case.id.as_str()) {
                    preserved.push(case);
                }
            }
        }
    }
    let mut universe = visible.clone();
    universe.extend(preserved);
    let (manifest, sealed) = vs::seal(1, Some(SALT), Some(&universe), Some(&visible))?;
    let root = tempfile::tempdir()?;
    let workspace = root.path().join("ws");
    fs::create_dir(&workspace)?;
    fs::write(workspace.join(vs::TOOL_FILE), vs::BUGGY_SOURCE.as_bytes())?;
    let roster = vs::roster();
    let report = vs::search(&manifest, &sealed, &workspace, &roster, BUDGET)?;
    assert_eq!(report.status, "candidate");
    let frozen = vs::freeze(&manifest, &sealed, &report, &workspace)?;
    let verdict = vs::confirm(
        &manifest,
        &sealed,
        &frozen,
        &report,
        &workspace,
        &roster,
        &root.path().join("store"),
    )?;
    assert_eq!(verdict.decision, "reject");
    assert!(
        verdict
            .reasons
            .iter()
            .any(|reason| reason.contains("does not distinguish"))
    );
    Ok(())
}

#[test]
fn a_drifted_winner_program_is_refused_before_scoring() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    let frozen = freeze(&env, &report)?;
    let drifted: Vec<Candidate> = roster
        .into_iter()
        .map(|candidate| {
            if candidate.id == "general" {
                Candidate::new(candidate.id, candidate.source, WindowProgram::Buggy)
            } else {
                candidate
            }
        })
        .collect();
    // A declared program that diverges from the source bytes is refused
    // before any scoring happens instead of being graded as declared.
    let error = error_text(confirm(&env, &report, &frozen, &drifted));
    assert!(error.contains("does not match"), "{error}");
    Ok(())
}

#[test]
fn a_candidate_whose_source_lies_about_its_program_is_refused() -> AnyResult<()> {
    let env = env()?;
    // Buggy source wearing the complete-repair claim must not be graded
    // as the repair: the binder fails the search closed.
    let liar = Candidate::new("liar", vs::BUGGY_SOURCE, WindowProgram::General);
    let error = error_text(search(&env, &[liar], BUDGET));
    assert!(error.contains("does not match"), "{error}");
    let corrupt = Candidate::new(
        "corrupt",
        "def window(total, width, start):\n    return None\n",
        WindowProgram::General,
    );
    let error = error_text(search(&env, &[corrupt], BUDGET));
    assert!(error.contains("does not implement"), "{error}");
    Ok(())
}

#[test]
fn a_memorizer_over_confirmation_cases_is_caught_before_freeze() -> AnyResult<()> {
    let env = env()?;
    let (selection, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    let mut cases: Vec<Case> = env
        .manifest
        .visible
        .iter()
        .chain(&selection)
        .cloned()
        .collect();
    cases.extend(confirmation.iter().cloned());
    let memorizer = vs::memorizer(&cases);
    let mut roster = vs::roster();
    roster.push(memorizer);
    let error = error_text(search(&env, &roster, BUDGET));
    assert!(error.contains("leaked into candidate"), "{error}");

    // Every tuple and bracket spelling of a confirmation triple is a leak.
    let case = confirmation.first().ok_or("empty confirmation")?;
    for spelling in [
        format!("({}, {}, {})", case.total, case.width, case.start),
        format!("({},{},{})", case.total, case.width, case.start),
        format!("[{}, {}, {}]", case.total, case.width, case.start),
    ] {
        let sneaky = Candidate::new(
            "sneaky",
            format!("{}\n# {spelling}\n", vs::GENERAL_SOURCE),
            WindowProgram::General,
        );
        let error = error_text(search(&env, &[sneaky], BUDGET));
        assert!(
            error.contains("leaked into candidate"),
            "{spelling}: {error}"
        );
    }
    Ok(())
}

#[test]
fn confirmation_is_one_shot_per_freeze() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    let error = error_text(vs::confirm(
        &env.manifest,
        &env.sealed,
        &frozen,
        &report,
        &env.workspace,
        &roster,
        &env.store,
    ));
    assert!(error.contains("already consumed"), "{error}");
    assert_eq!(replay(&env, &report, &frozen, &verdict, &roster)?, verdict);
    Ok(())
}

#[test]
fn replay_requires_an_intact_verdict_and_receipt() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    let mut edited = verdict.clone();
    edited.delta = Some(0.999);
    let error = error_text(replay(&env, &report, &frozen, &edited, &roster));
    assert!(error.contains("edited"), "{error}");
    let empty = tempfile::tempdir()?;
    let error = error_text(vs::replay(
        &verdict,
        &env.manifest,
        &env.sealed,
        &frozen,
        &report,
        &env.workspace,
        &roster,
        empty.path(),
    ));
    assert!(error.contains("receipt"), "{error}");
    let receipt = vs::receipt_path(&env.store, &frozen)?;
    fs::write(
        &receipt,
        r#"{"frozen_sha256":"0000","verdict_sha256":"0000"}"#,
    )?;
    let error = error_text(replay(&env, &report, &frozen, &verdict, &roster));
    assert!(error.contains("receipt"), "{error}");
    Ok(())
}

#[cfg(unix)]
#[test]
fn replay_refuses_a_linked_receipt_path() -> AnyResult<()> {
    use std::os::unix::fs::symlink;

    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    let receipt = vs::receipt_path(&env.store, &frozen)?;
    let bytes = fs::read(&receipt)?;
    let outside = env.root.path().join("outside-receipt.json");
    fs::write(&outside, bytes)?;
    fs::remove_file(&receipt)?;
    symlink(&outside, &receipt)?;
    let error = error_text(replay(&env, &report, &frozen, &verdict, &roster));
    assert!(error.contains("receipt"), "{error}");
    assert!(fs::symlink_metadata(&receipt)?.file_type().is_symlink());
    Ok(())
}

#[test]
fn freeze_requires_a_reverted_workspace_and_a_successful_search() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let report = search(&env, &roster, BUDGET)?;
    fs::write(
        env.workspace.join(vs::TOOL_FILE),
        vs::GENERAL_SOURCE.as_bytes(),
    )?;
    let error = error_text(vs::freeze(
        &env.manifest,
        &env.sealed,
        &report,
        &env.workspace,
    ));
    assert!(error.contains("reverted"), "{error}");
    fs::write(
        env.workspace.join(vs::TOOL_FILE),
        vs::BUGGY_SOURCE.as_bytes(),
    )?;
    let failed = search(
        &env,
        &[Candidate::new(
            "noop",
            vs::BUGGY_SOURCE,
            WindowProgram::Buggy,
        )],
        BUDGET,
    )?;
    let error = error_text(vs::freeze(
        &env.manifest,
        &env.sealed,
        &failed,
        &env.workspace,
    ));
    assert!(error.contains("successful search"), "{error}");
    Ok(())
}

#[test]
fn search_requires_the_fixture_baseline_workspace() -> AnyResult<()> {
    let env = env()?;
    fs::write(
        env.workspace.join(vs::TOOL_FILE),
        vs::GENERAL_SOURCE.as_bytes(),
    )?;
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &vs::roster(),
        BUDGET,
    ));
    assert!(error.contains("fixture bug"), "{error}");
    Ok(())
}

#[test]
fn noncanonical_baseline_is_refused_without_rewriting() -> AnyResult<()> {
    let env = env()?;
    let path: &Path = &env.workspace;
    let path = path.join(vs::TOOL_FILE);
    let raw = vs::BUGGY_SOURCE.replace('\n', "\r\n");
    fs::write(&path, raw.as_bytes())?;
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &vs::roster(),
        BUDGET,
    ));
    assert!(error.contains("fixture bug"), "{error}");
    assert_eq!(fs::read(&path)?, raw.as_bytes().to_vec());
    Ok(())
}

#[test]
fn candidate_crlf_roundtrip_is_accepted() -> AnyResult<()> {
    let env = env()?;
    let roster = vec![Candidate::new(
        "crlf",
        vs::GENERAL_SOURCE.replace('\n', "\r\n"),
        WindowProgram::General,
    )];
    let report = search(&env, &roster, BUDGET)?;
    let frozen = freeze(&env, &report)?;
    let verdict = confirm(&env, &report, &frozen, &roster)?;
    assert_eq!(verdict.decision, "accept");
    Ok(())
}

#[test]
fn seal_beside_tool_and_confirmation_leaks_are_rejected() -> AnyResult<()> {
    let env = env()?;
    fs::write(
        env.workspace.join("sealed.json"),
        vs::canonical(&serde_json::to_value(&env.sealed)?)?,
    )?;
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &vs::roster(),
        BUDGET,
    ));
    assert!(error.contains("workspace"), "{error}");
    fs::remove_file(env.workspace.join("sealed.json"))?;

    let (_, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    let leaked = confirmation.first().ok_or("empty confirmation")?;
    let inputs = vs::canonical(&json!([leaked.total, leaked.width, leaked.start]))?;
    let leaky = Candidate::new(
        "leaky",
        format!("{}\n# {inputs}\n", vs::GENERAL_SOURCE),
        WindowProgram::General,
    );
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &[leaky],
        BUDGET,
    ));
    assert!(error.contains("leaked into candidate"), "{error}");
    fs::write(
        env.workspace.join(vs::TOOL_FILE),
        format!("{}\n# {}\n", vs::BUGGY_SOURCE, leaked.id),
    )?;
    let error = error_text(vs::search(
        &env.manifest,
        &env.sealed,
        &env.workspace,
        &vs::roster(),
        BUDGET,
    ));
    assert!(error.contains("leaked into workspace"), "{error}");
    Ok(())
}

#[test]
fn freeze_rejects_confirmation_leak_in_cache() -> AnyResult<()> {
    let env = env()?;
    let roster = vs::roster();
    let mut report = search(&env, &roster, BUDGET)?;
    let (_, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    let leaked = confirmation.first().ok_or("empty confirmation")?;
    let key = report.cache.keys().next().cloned().ok_or("empty cache")?;
    if let Some(entry) = report.cache.get_mut(&key) {
        entry.reason = format!("{} {}", entry.reason, leaked.id);
    }
    report.cache_sha256 = vs::cache_digest(&report.cache)?;
    let error = error_text(vs::freeze(
        &env.manifest,
        &env.sealed,
        &report,
        &env.workspace,
    ));
    assert!(error.contains("leaked into frozen"), "{error}");
    Ok(())
}

#[test]
fn search_trace_and_cache_carry_no_confirmation_content() -> AnyResult<()> {
    let env = env()?;
    let report = search(&env, &vs::roster(), BUDGET)?;
    let (_, confirmation) = vs::open(&env.manifest, &env.sealed)?;
    let text = vs::canonical(&json!([report.events, report.cache, report.rejections]))?;
    for case in confirmation {
        assert!(!text.contains(case.id.as_str()));
    }
    assert_eq!(vs::read_source(&env.workspace)?, vs::BUGGY_SOURCE);
    Ok(())
}

#[test]
fn trace_head_is_order_sensitive() -> AnyResult<()> {
    let env = env()?;
    let report = search(&env, &vs::roster(), BUDGET)?;
    let mut reordered = report.events.clone();
    reordered.reverse();
    assert_ne!(vs::head(&reordered)?, report.trace_sha256);
    assert!(vs::verify(&reordered, &report.trace_sha256).is_err());
    Ok(())
}

#[test]
fn sealed_manifest_json_round_trips_through_canonical_helpers() -> AnyResult<()> {
    let env = env()?;
    let manifest_text = rewrite(&serde_json::to_value(&env.manifest)?)?;
    let sealed_text = rewrite(&serde_json::to_value(&env.sealed)?)?;
    let manifest: Manifest = serde_json::from_str(&manifest_text)?;
    let sealed: Sealed = serde_json::from_str(&sealed_text)?;
    assert_eq!(manifest, env.manifest);
    assert_eq!(sealed, env.sealed);
    assert!(
        !env.root
            .path()
            .join("workspace")
            .join("sealed.json")
            .exists()
    );
    Ok(())
}
