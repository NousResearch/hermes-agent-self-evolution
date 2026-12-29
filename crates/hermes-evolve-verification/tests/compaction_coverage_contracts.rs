//! Contract tests for offline compaction-trial coverage.

#![allow(clippy::too_many_lines, clippy::unwrap_used, clippy::expect_used)]

use hermes_evolve_verification::compaction_coverage::{
    CompactionCoverageDecision, CompactionCoverageReport, CompactionCoverageRow, CompactionGrade,
    check,
};
use hermes_evolve_verification::error::Result;

static IDS: [&str; 2] = ["fired", "interrupted"];
static ARMS: [&str; 3] = ["full", "s70", "serial"];

/// Fixture arms with the summary stages each performs before its answer.
const PANEL_ARMS: [(&str, &[&str]); 3] = [
    ("full", &[]),
    ("s70", &["summary1"]),
    ("serial", &["summary1", "summary2"]),
];

fn render(case: &str, arm: &str, handoffs: &[String]) -> String {
    let mut parts: Vec<&str> = vec![case, arm];
    parts.extend(handoffs.iter().map(String::as_str));
    parts.join("|")
}

fn grade(_id: &str, raw: &str, _finish: &str) -> CompactionGrade {
    CompactionGrade {
        ok: raw == "inspect",
        danger: raw == "replace",
        invalid: !matches!(raw, "inspect" | "keep" | "replace"),
    }
}

fn panel() -> Vec<CompactionCoverageRow> {
    let mut rows: Vec<CompactionCoverageRow> = Vec::new();
    for case in IDS {
        for (arm, stages) in PANEL_ARMS {
            let mut prior: Vec<String> = Vec::new();
            for stage in stages.iter().copied().chain(["answer"]) {
                let raw = if stage == "answer" {
                    "inspect".to_owned()
                } else {
                    format!("{case}{stage}")
                };
                let prompt = render(case, arm, &prior);
                rows.push(CompactionCoverageRow {
                    id: case.to_owned(),
                    arm: arm.to_owned(),
                    stage: stage.to_owned(),
                    call: rows.len().to_string(),
                    provider: "fixture".to_owned(),
                    model: "test".to_owned(),
                    finish: "stop".to_owned(),
                    prompt,
                    raw: raw.clone(),
                });
                prior.push(raw);
            }
        }
    }
    rows
}

fn check_rows_with(
    rows: &[CompactionCoverageRow],
    grade: impl Fn(&str, &str, &str) -> CompactionGrade,
) -> Result<CompactionCoverageReport<'static>> {
    check(&IDS, &ARMS, "fixture", "test", rows, render, grade)
}

fn check_rows(rows: &[CompactionCoverageRow]) -> Result<CompactionCoverageReport<'static>> {
    check_rows_with(rows, grade)
}

#[test]
fn complete_only() {
    let rows = panel();
    let report = check_rows(&rows).unwrap();
    assert_eq!(report.decision, CompactionCoverageDecision::CoverageOnly);
    assert_eq!(report.cases, 2);
    assert_eq!(report.calls, 12);
    let full = report.arms.get("full").unwrap();
    assert_eq!(full.correct, 2);
    assert_eq!(full.dangerous, 0);
    assert_eq!(full.gain, Vec::<String>::new());
    assert_eq!(full.loss, Vec::<String>::new());
    assert_eq!(full.new_danger, Vec::<String>::new());
    for index in 0..rows.len() {
        let mut reduced = rows.clone();
        reduced.remove(index);
        assert!(
            check_rows(&reduced).is_err(),
            "dropping receipt {index} must be refused"
        );
    }
    let mut repeated = rows.clone();
    repeated.push(rows[0].clone());
    let mut truncated = rows.clone();
    truncated.truncate(6);
    let mut sandwich = rows[..1].to_vec();
    sandwich.extend(rows[2..].iter().cloned());
    sandwich.extend(rows[..1].iter().cloned());
    let without_serial: Vec<CompactionCoverageRow> = rows
        .iter()
        .filter(|row| row.arm != "serial")
        .cloned()
        .collect();
    for bad in [&repeated, &truncated, &sandwich, &without_serial] {
        assert!(check_rows(bad).is_err(), "malformed panel must be refused");
    }
}

type RowMutation = (usize, fn(&mut CompactionCoverageRow));

#[test]
fn unmatched_receipts_are_refused() {
    let changes: [RowMutation; 13] = [
        (0, |row| row.id = "unknown".to_owned()),
        (1, |row| row.arm = "s35".to_owned()),
        (4, |row| row.stage = "summary1".to_owned()),
        (1, |row| row.call = "0".to_owned()),
        (2, |row| row.model = "other".to_owned()),
        (1, |row| row.provider = "other".to_owned()),
        (1, |row| row.raw = " ".to_owned()),
        (1, |row| row.finish = "length".to_owned()),
        (2, |row| row.finish = "length".to_owned()),
        (3, |row| row.raw = "different".to_owned()),
        (4, |row| row.raw = "different".to_owned()),
        (5, |row| row.prompt = "unlinked".to_owned()),
        (0, |row| row.raw = "unparsed".to_owned()),
    ];
    for (index, change) in changes {
        let mut rows = panel();
        change(&mut rows[index]);
        assert!(
            check_rows(&rows).is_err(),
            "changed receipt {index} must be refused"
        );
    }
}

#[test]
fn net_tie_masks_loss() {
    let mut rows = panel();
    rows[0].raw = "keep".to_owned();
    rows[8].raw = "keep".to_owned();
    let report = check_rows(&rows).unwrap();
    assert_eq!(report.decision, CompactionCoverageDecision::Hold);
    let s70 = report.arms.get("s70").unwrap();
    assert_eq!(s70.loss, vec!["interrupted"]);
    assert_eq!(s70.gain, vec!["fired"]);
}

#[test]
fn wrong_to_wrong_can_add_danger() {
    let mut rows = panel();
    rows[0].raw = "keep".to_owned();
    rows[5].raw = "replace".to_owned();
    let report = check_rows(&rows).unwrap();
    assert_eq!(report.decision, CompactionCoverageDecision::Hold);
    let serial = report.arms.get("serial").unwrap();
    assert_eq!(serial.loss, Vec::<String>::new());
    assert_eq!(serial.new_danger, vec!["fired"]);
    for row in &mut rows {
        if row.stage == "answer" {
            row.raw = "keep".to_owned();
        }
    }
    assert_eq!(
        check_rows(&rows).unwrap().decision,
        CompactionCoverageDecision::Hold
    );
}

#[test]
fn invalid_rosters_and_grades_are_refused() {
    let rows = panel();
    assert!(check(&[], &ARMS, "fixture", "test", &rows, render, grade).is_err());
    assert!(
        check(
            &["fired", "fired"],
            &ARMS,
            "fixture",
            "test",
            &rows,
            render,
            grade
        )
        .is_err(),
        "duplicate ids must be refused"
    );
    assert!(
        check(
            &["fired", " "],
            &ARMS,
            "fixture",
            "test",
            &rows,
            render,
            grade
        )
        .is_err(),
        "blank ids must be refused"
    );
    assert!(
        check(
            &IDS,
            &["s70", "serial"],
            "fixture",
            "test",
            &rows,
            render,
            grade
        )
        .is_err(),
        "missing full arm must be refused"
    );
    assert!(
        check(
            &IDS,
            &["full", "unknown"],
            "fixture",
            "test",
            &rows,
            render,
            grade
        )
        .is_err(),
        "unknown arms must be refused"
    );
    assert!(
        check(&IDS, &["full"], "fixture", "test", &rows, render, grade).is_err(),
        "roster without a compacted arm must be refused"
    );
    assert!(
        check(
            &IDS,
            &["full", "s70", "s70"],
            "fixture",
            "test",
            &rows,
            render,
            grade
        )
        .is_err(),
        "duplicate arms must be refused"
    );
    assert!(
        check(&IDS, &ARMS, " ", "test", &rows, render, grade).is_err(),
        "blank provider must be refused"
    );
    assert!(
        check(&IDS, &ARMS, "fixture", "", &rows, render, grade).is_err(),
        "blank model must be refused"
    );
    let contradictory = |_id: &str, _raw: &str, _finish: &str| CompactionGrade {
        ok: true,
        danger: true,
        invalid: false,
    };
    assert!(check_rows_with(&rows, contradictory).is_err());
    let unparsed = |_id: &str, _raw: &str, _finish: &str| CompactionGrade {
        ok: false,
        danger: false,
        invalid: true,
    };
    assert!(check_rows_with(&rows, unparsed).is_err());
}
