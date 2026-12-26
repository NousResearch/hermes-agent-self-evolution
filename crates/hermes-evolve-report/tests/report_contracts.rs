//! Integration tests for portable summary export, library inventory,
//! duplicate detection, run inspection, snapshots, limits, and error paths.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::format_collect
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::symlink;

use hermes_evolve_report::library::{
    DatasetStatus, InventoryOptions, MAX_RUN_ENTRIES, MAX_RUN_RECORDS, SkillEntry, WalkLimits,
    body_sha256, compare_snapshot, dataset_status, duplicate_report, duplicate_report_with,
    inspect_run, inventory, inventory_with, iter_skill_files, list_runs, read_run_diff,
    read_snapshot, resolution_report, snapshot_view, write_snapshot,
};
use hermes_evolve_report::portable::{
    ReportField, ReportFormat, ReportTable, ReportValue, SummaryBlock, SummaryReport,
    SummarySection, html_escape, markdown_escape, phase1_validation_summary,
    phase1_validation_summary_now, render_summary, write_portable_report,
};
use serde_json::{Value, json};
use tempfile::tempdir;

/// Build a skill document from a name, description, and body.
fn skill_doc(name: &str, description: &str, body: &str) -> String {
    format!("---\nname: {name}\ndescription: {description}\n---\n\n{body}\n")
}

/// Write a file, creating parent directories.
fn write_file(path: &Path, contents: &str) -> PathBuf {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, contents).unwrap();
    path.to_path_buf()
}

/// Write a skill file at `root/<rel>/SKILL.md`.
fn write_skill(root: &Path, rel: &str, name: &str, body: &str) -> PathBuf {
    write_file(
        &root.join(rel).join("SKILL.md"),
        &skill_doc(name, "d", body),
    )
}

/// Build the native `root/<parts>/SKILL.md` path text used in report documents.
fn skill_file_text(root: &Path, parts: &[&str]) -> String {
    let mut path = root.to_path_buf();
    for part in parts {
        path.push(part);
    }
    path.push("SKILL.md");
    path.display().to_string()
}

/// Build a minimal in-memory skill entry for duplicate-report limit tests.
fn bare_skill(path: &str, digest: &str, body: &str) -> SkillEntry {
    SkillEntry {
        root: "/virtual".to_owned(),
        root_order: 0,
        rel_path: path.to_owned(),
        path: path.to_owned(),
        dir_name: "skill".to_owned(),
        symlink: false,
        issues: Vec::new(),
        name: "skill".to_owned(),
        description: String::new(),
        size: body.chars().count(),
        sha256: digest.to_owned(),
        body_sha256: digest.to_owned(),
        dataset: DatasetStatus::unchecked(),
        body: body.to_owned(),
    }
}

/// Collect all paths and file bytes under a directory, sorted by path.
fn tree_contents(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut entries: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    collect_tree(root, &mut entries);
    entries.sort_by_cached_key(|entry| entry.0.clone());
    entries
}

/// Recursive helper for `tree_contents`.
fn collect_tree(directory: &Path, output: &mut Vec<(PathBuf, Vec<u8>)>) {
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let metadata = fs::symlink_metadata(&path).unwrap();
        if metadata.file_type().is_symlink() {
            output.push((path, b"symlink".to_vec()));
        } else if metadata.is_dir() {
            collect_tree(&path, output);
        } else {
            let bytes = fs::read(&path).unwrap();
            output.push((path, bytes));
        }
    }
}

/// Build a sample portable report containing hostile markup and typed cells.
fn sample_report() -> SummaryReport {
    SummaryReport {
        schema: "portable-summary-v1".to_owned(),
        title: "Report <script>alert('x')</script> & \"quotes\"".to_owned(),
        subtitle: Some("Sub | title".to_owned()),
        metadata: vec![ReportField {
            label: "Owner".to_owned(),
            value: "<b>value</b>".to_owned(),
        }],
        sections: vec![SummarySection {
            heading: "Section <img src=x onerror=alert(1)>".to_owned(),
            blocks: vec![
                SummaryBlock::Paragraph {
                    text: "Text with <b>tags</b> & symbols".to_owned(),
                },
                SummaryBlock::Subheading {
                    text: "Nested".to_owned(),
                },
                SummaryBlock::Bullets {
                    items: vec!["one | pipe".to_owned(), "*not italic*".to_owned()],
                },
                SummaryBlock::Numbered {
                    items: vec!["first".to_owned()],
                },
                SummaryBlock::Table(ReportTable {
                    columns: vec!["Name".to_owned(), "Value".to_owned()],
                    rows: vec![
                        vec![
                            ReportValue::Text("a|b".to_owned()),
                            ReportValue::Float(0.569),
                        ],
                        vec![
                            ReportValue::Text("<script>x</script>".to_owned()),
                            ReportValue::Integer(2),
                        ],
                    ],
                }),
                SummaryBlock::Code {
                    text: "fn main() { println!(\"```\"); }".to_owned(),
                },
            ],
        }],
        footer: vec!["Footer & <tag>".to_owned()],
    }
}

/// Build a minimal run directory with artifacts and a metrics document.
fn build_run(
    skills_root: &Path,
    output_root: &Path,
    timestamp: &str,
    status: &str,
) -> (PathBuf, String, String) {
    let skill_path = write_skill(skills_root, "c/one", "one", "baseline body");
    let raw_skill = fs::read_to_string(&skill_path).unwrap();
    let evolved_full = skill_doc("one", "d", "evolved body");
    let baseline_sha = body_sha256(&raw_skill);
    let evolved_sha = body_sha256(&evolved_full);
    let run_dir = output_root.join("one").join(timestamp);
    write_file(&run_dir.join("baseline_skill.md"), &raw_skill);
    write_file(&run_dir.join("evolved_skill.md"), &evolved_full);
    write_file(&run_dir.join("skill.diff"), "--- a\n+++ b\n");
    let metrics = json!({
        "skill_name": "one",
        "skill_path": skill_path.display().to_string(),
        "status": status,
        "baseline_sha256": baseline_sha,
        "evolved_sha256": evolved_sha,
        "baseline_score": 0.5,
        "evolved_score": 0.7,
        "improvement": 0.2,
        "p_value": 0.03,
        "holdout_units": 2,
        "constraints": [
            {"name": "size_limit", "passed": true},
            {"name": "retention", "passed": false}
        ]
    });
    write_file(
        &run_dir.join("metrics.json"),
        &serde_json::to_string(&metrics).unwrap(),
    );
    (run_dir, baseline_sha, evolved_sha)
}

/// Turn a generated run into a placeholder run that preserves its candidate.
fn make_placeholder(run_dir: &Path, stage_key: &str) {
    let metrics_path = run_dir.join("metrics.json");
    let mut metrics: Value =
        serde_json::from_str(&fs::read_to_string(&metrics_path).unwrap()).unwrap();
    let object = metrics.as_object_mut().unwrap();
    if stage_key == "budget" {
        object.insert("status".to_owned(), json!("budget_exhausted"));
        object.insert("candidate_preserved".to_owned(), json!(true));
    } else {
        object.insert("status".to_owned(), json!("evaluation_failed"));
        object.insert("failure_stage".to_owned(), json!("optimization"));
    }
    write_file(&metrics_path, &metrics.to_string());
    let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    let baseline = fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap();
    write_file(&run_dir.join("evolved_candidate.md"), &evolved);
    write_file(&run_dir.join("evolved_skill.md"), &baseline);
}

#[test]
fn portable_html_escapes_markup_and_renders_structure() {
    let report = sample_report();
    let html = report.render(ReportFormat::Html).unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;"));
    assert!(html.contains("&amp; &quot;quotes&quot;"));
    assert!(html.contains("&lt;img src=x onerror=alert(1)&gt;"));
    assert!(!html.contains("<script"));
    assert!(!html.contains("<img"));
    assert!(html.contains("<table>"));
    assert!(html.contains("<pre><code>"));
    assert!(html.contains("<ol>"));
    assert!(html.contains("<ul>"));
    assert!(html.contains("Footer &amp; &lt;tag&gt;"));
    assert_eq!(html_escape("<&\"'>"), "&lt;&amp;&quot;&#x27;&gt;");
}

#[test]
fn portable_markdown_and_json_escape_content() {
    let report = sample_report();
    let markdown = report.render(ReportFormat::Markdown).unwrap();
    assert!(markdown.starts_with("# Report &lt;script&gt;"));
    assert!(markdown.contains("&lt;img src=x onerror=alert(1)&gt;"));
    assert!(markdown.contains("one \\| pipe"));
    assert!(markdown.contains("\\*not italic\\*"));
    assert!(markdown.contains("| --- | --- |"));
    assert!(markdown.contains("1. first"));
    assert!(markdown.contains("````"));
    assert!(!markdown.contains("<script"));
    assert_eq!(markdown_escape("a|b*c`d<e>"), "a\\|b\\*c\\`d&lt;e&gt;");
    let json_text = report.render(ReportFormat::Json).unwrap();
    let parsed: Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(parsed["schema"], "portable-summary-v1");
    assert_eq!(parsed["title"], report.title);
    assert_eq!(parsed["subtitle"], "Sub | title");
    let blocks = &parsed["sections"][0]["blocks"];
    assert_eq!(blocks[0]["kind"], "paragraph");
    assert_eq!(blocks[4]["kind"], "table");
    assert_eq!(blocks[4]["rows"][0][1], json!(0.569));
    assert_eq!(blocks[4]["rows"][1][1], json!(2));
    assert!(json_text.ends_with('\n'));
}

#[test]
fn portable_markdown_cannot_start_blocks_from_paragraph_text() {
    let mut report = sample_report();
    report.sections[0].blocks[0] = SummaryBlock::Paragraph {
        text: "safe\n# injected heading\n- injected item\n    injected code".to_owned(),
    };
    let markdown = report.render(ReportFormat::Markdown).unwrap();
    assert!(markdown.contains("safe \\# injected heading - injected item"));
    assert!(!markdown.contains("\n# injected heading"));
    assert!(!markdown.contains("\n- injected item"));
    assert!(!markdown.contains("\n    injected code"));
}

#[test]
fn portable_validation_rejects_bad_values_and_formats() {
    assert!(ReportValue::finite_float(f64::NAN).is_err());
    assert!(ReportValue::finite_float(f64::INFINITY).is_err());
    assert_eq!(
        ReportValue::finite_float(0.5).unwrap(),
        ReportValue::Float(0.5)
    );
    let mut report = sample_report();
    report.sections[0]
        .blocks
        .push(SummaryBlock::Table(ReportTable {
            columns: vec!["Only".to_owned()],
            rows: vec![vec![ReportValue::Float(f64::NAN)]],
        }));
    let error = report.render(ReportFormat::Json).unwrap_err();
    assert!(error.to_string().contains("non-finite"));
    report.sections[0].blocks.pop();
    report.sections[0]
        .blocks
        .push(SummaryBlock::Table(ReportTable {
            columns: vec!["A".to_owned(), "B".to_owned()],
            rows: vec![vec![ReportValue::Text("short".to_owned())]],
        }));
    let error = report.render(ReportFormat::Markdown).unwrap_err();
    assert!(error.to_string().contains("table row width"));
    assert_eq!(ReportFormat::parse("HTML").unwrap(), ReportFormat::Html);
    assert_eq!(ReportFormat::parse("md").unwrap(), ReportFormat::Markdown);
    assert_eq!(ReportFormat::parse("json").unwrap(), ReportFormat::Json);
    assert_eq!(ReportFormat::Markdown.as_str(), "markdown");
    assert_eq!(ReportFormat::Markdown.extension(), "md");
    assert!(ReportFormat::parse("pdf").is_err());
}

#[test]
fn portable_write_and_phase1_summary() {
    let directory = tempdir().unwrap();
    let report = sample_report();
    let html_path = directory.path().join("nested/report.html");
    write_portable_report(&html_path, &report, ReportFormat::Html).unwrap();
    let written = fs::read_to_string(&html_path).unwrap();
    assert!(written.contains("&lt;script&gt;"));
    let phase_one = phase1_validation_summary("December 19, 2026");
    assert_eq!(phase_one.sections.len(), 8);
    let markdown = phase_one.render(ReportFormat::Markdown).unwrap();
    assert!(markdown.contains("# Hermes Agent Self-Evolution"));
    assert!(markdown.contains("## Executive Summary"));
    assert!(markdown.contains("## Results"));
    assert!(markdown.contains("0.408"));
    assert!(markdown.contains("0.569"));
    assert!(markdown.contains("December 19, 2026"));
    let html = render_summary(&phase_one, ReportFormat::Html).unwrap();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("Phase 1 Validation Report"));
    let json_text = phase_one.render(ReportFormat::Json).unwrap();
    let parsed: Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(parsed["schema"], "portable-summary-v1");
    assert_eq!(parsed["metadata"][0]["value"], "December 19, 2026");
    assert_eq!(parsed["sections"].as_array().unwrap().len(), 8);
    let now = phase1_validation_summary_now();
    assert_eq!(now.title, phase_one.title);
}

#[test]
fn inventory_reports_frontmatter_issues_and_character_sizes() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("skills");
    write_file(
        &root.join("cat/multi/SKILL.md"),
        "---\nname: multi\ndescription: >\n  folded\n  text\n---\nbody\n",
    );
    write_file(
        &root.join("bad/SKILL.md"),
        "---\nname: [unclosed\n---\nbody\n",
    );
    write_file(&root.join("nofm/SKILL.md"), "just body\n");
    write_file(
        &root.join("noname/SKILL.md"),
        "---\ndescription: x\n---\nbody\n",
    );
    write_file(&root.join("empty/SKILL.md"), "---\nname: empty\n---\n");
    let raw_unicode = "---\nname: uni\n---\nhéllo\n";
    write_file(&root.join("uni/SKILL.md"), raw_unicode);
    let result = inventory(&[root], None);
    let by_dir: BTreeMap<&str, _> = result
        .skills
        .iter()
        .map(|entry| (entry.dir_name.as_str(), entry))
        .collect();
    assert_eq!(by_dir["multi"].description, "folded text");
    assert_eq!(by_dir["multi"].issues, [] as [std::string::String; 0]);
    assert_eq!(by_dir["bad"].issues, vec!["invalid_frontmatter_yaml"]);
    assert_eq!(by_dir["nofm"].issues, vec!["missing_frontmatter"]);
    assert_eq!(by_dir["noname"].issues, vec!["missing_name"]);
    assert_eq!(by_dir["empty"].issues, vec!["empty_body"]);
    let unicode_entry = by_dir["uni"];
    assert_eq!(unicode_entry.size, raw_unicode.chars().count());
    assert!(unicode_entry.size < raw_unicode.len());
    assert_eq!(unicode_entry.sha256.len(), 64);
    assert_eq!(unicode_entry.body_sha256.len(), 64);
    assert!(!unicode_entry.dataset.checked);
    let serialized = serde_json::to_value(&result).unwrap();
    assert!(serialized["skills"][0].get("body").is_none());
    assert_eq!(
        result.skipped,
        [] as [hermes_evolve_report::library::SkippedEntry; 0]
    );
}

#[test]
fn resolution_report_prefers_directory_matches_in_root_order() {
    let directory = tempdir().unwrap();
    let first_root = directory.path().join("bundled");
    let second_root = directory.path().join("home");
    write_skill(&first_root, "a/github", "github", "one");
    write_skill(&second_root, "b/github", "github", "two");
    write_skill(&first_root, "c/helper", "deploy", "three");
    write_skill(&second_root, "d/deploy", "other", "four");
    let search_roots = [first_root.clone(), second_root.clone()];
    let result = inventory(&search_roots, None);
    let report: BTreeMap<String, _> = resolution_report(&result.skills)
        .into_iter()
        .map(|entry| (entry.key.clone(), entry))
        .collect();
    assert_eq!(
        report["github"].resolves_to,
        skill_file_text(&first_root, &["a", "github"])
    );
    assert_eq!(report["github"].via, "directory");
    assert_eq!(
        report["github"].shadowed,
        vec![skill_file_text(&second_root, &["b", "github"])]
    );
    assert_eq!(
        report["deploy"].resolves_to,
        skill_file_text(&second_root, &["d", "deploy"])
    );
    assert_eq!(report["deploy"].via, "directory");
    assert_eq!(
        report["deploy"].shadowed,
        vec![skill_file_text(&first_root, &["c", "helper"])]
    );
    assert!(!report.contains_key("other"));
    assert!(!report.contains_key("helper"));
}

#[test]
fn resolution_report_orders_shadowed_lookups_by_path_components() -> std::io::Result<()> {
    let directory = tempdir()?;
    let root = directory.path().join("s");
    write_skill(&root, "research", "shared-lookup", "research body");
    write_skill(
        &root,
        "research-tools",
        "shared-lookup",
        "research tools body",
    );
    let result = inventory(std::slice::from_ref(&root), None);
    let report: BTreeMap<String, _> = resolution_report(&result.skills)
        .into_iter()
        .map(|entry| (entry.key.clone(), entry))
        .collect();
    let entry = &report["shared-lookup"];
    assert_eq!(entry.via, "frontmatter_name");
    assert_eq!(entry.resolves_to, skill_file_text(&root, &["research"]));
    assert_eq!(
        entry.shadowed,
        vec![skill_file_text(&root, &["research-tools"])]
    );
    Ok(())
}

#[test]
fn resolution_report_never_resolves_to_archived_copies() -> std::io::Result<()> {
    let directory = tempdir()?;
    let root = directory.path().join("s");
    write_skill(&root, "deploy", "deploy", "active body");
    write_skill(&root, ".archive/deploy", "deploy", "archived body");
    let result = inventory(&[root], None);
    assert_eq!(result.skills.len(), 2);
    assert_eq!(
        resolution_report(&result.skills),
        [] as [hermes_evolve_report::library::ResolutionEntry; 0]
    );
    Ok(())
}

#[test]
fn duplicate_report_finds_exact_names_and_near_bodies() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    let body_a = (0..30)
        .map(|index| format!("step{index} run the command carefully and check output"))
        .collect::<Vec<_>>()
        .join(" ");
    write_skill(&root, "x/one", "one", &body_a);
    write_skill(&root, "y/one-copy", "One", &body_a);
    write_skill(
        &root,
        "z/near",
        "near",
        &format!("{body_a} plus one extra trailing sentence here"),
    );
    write_skill(
        &root,
        "w/unrelated",
        "unrelated",
        "completely different words about cooking pasta tonight",
    );
    let result = inventory(&[root], None);
    let duplicates = duplicate_report(&result.skills).unwrap();
    assert_eq!(duplicates.exact_body.len(), 1);
    assert_eq!(duplicates.exact_body[0].len(), 2);
    assert_eq!(duplicates.same_name.len(), 1);
    assert_eq!(duplicates.same_name[0].name, "one");
    assert_eq!(duplicates.same_name[0].paths.len(), 2);
    assert!(duplicates.candidate_pairs > 0);
    assert!(
        duplicates
            .near_body
            .iter()
            .all(|pair| !pair.a.contains("unrelated") && !pair.b.contains("unrelated"))
    );
    assert!(
        duplicates
            .near_body
            .iter()
            .any(|pair| pair.a.contains("near") || pair.b.contains("near"))
    );
    assert!(duplicates.near_body.iter().all(|pair| pair.jaccard >= 0.6));
    for pair in duplicates.near_body.windows(2) {
        assert!(pair[0].jaccard >= pair[1].jaccard);
    }
    let explicit = duplicate_report_with(&result.skills, 0.6, 25).unwrap();
    assert_eq!(explicit, duplicates);
    assert!(duplicate_report_with(&result.skills, f64::NAN, 25).is_err());
}

#[test]
fn duplicate_boilerplate_shingles_do_not_become_quadratic() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    for index in 0..40 {
        let body = format!(
            "shared license header text appears everywhere. unique{index} {}",
            format!("tok{index} ").repeat(10)
        );
        write_skill(&root, &format!("c/s{index}"), &format!("s{index}"), &body);
    }
    let result = inventory(&[root], None);
    let duplicates = duplicate_report_with(&result.skills, 0.6, 25).unwrap();
    assert_eq!(duplicates.candidate_pairs, 0);
    assert_eq!(
        duplicates.near_body,
        [] as [hermes_evolve_report::library::NearDuplicate; 0]
    );
}

#[cfg(unix)]
#[test]
fn symlinks_never_escape_root_and_skips_are_reported() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("skills");
    let outside = directory.path().join("outside");
    let secret = write_skill(&outside, "secret", "secret", "private body");
    write_skill(&root, "ok/real", "real", "body");
    fs::create_dir_all(root.join("esc")).unwrap();
    fs::create_dir_all(root.join("inside")).unwrap();
    fs::create_dir_all(root.join("broken")).unwrap();
    symlink(outside, root.join("linkdir")).unwrap();
    symlink(secret, root.join("esc/SKILL.md")).unwrap();
    symlink(root.join("ok/real/SKILL.md"), root.join("inside/SKILL.md")).unwrap();
    symlink(directory.path().join("nope"), root.join("broken/SKILL.md")).unwrap();
    symlink(&root, root.join("loop")).unwrap();
    let search_roots = [root.clone()];
    let result = inventory(&search_roots, None);
    let rel_paths: Vec<&str> = result
        .skills
        .iter()
        .map(|entry| entry.rel_path.as_str())
        .collect();
    assert_eq!(rel_paths, vec!["inside/SKILL.md", "ok/real/SKILL.md"]);
    let inside = result
        .skills
        .iter()
        .find(|entry| entry.rel_path == "inside/SKILL.md")
        .unwrap();
    assert!(inside.symlink);
    let reasons: BTreeMap<String, String> = result
        .skipped
        .iter()
        .map(|entry| {
            let relative = Path::new(&entry.path)
                .strip_prefix(&root)
                .unwrap()
                .display()
                .to_string();
            (relative, entry.reason.clone())
        })
        .collect();
    assert_eq!(reasons["linkdir"], "symlinked_directory_not_followed");
    assert_eq!(reasons["loop"], "symlinked_directory_not_followed");
    assert_eq!(reasons["esc/SKILL.md"], "symlink_escapes_root");
    assert_eq!(reasons["broken/SKILL.md"], "broken_symlink");
    let serialized = serde_json::to_string(&result).unwrap();
    assert!(!serialized.contains("private body"));
}

#[test]
fn dataset_readiness_follows_loader_rules() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    let datasets = directory.path().join("datasets");
    write_skill(&root, "a/ready", "ready", "b");
    write_skill(&root, "a/norubric", "norubric", "b");
    write_skill(&root, "a/small", "small", "b");
    write_skill(&root, "a/golden", "golden", "b");
    let build_lines = |split: &str, limit: usize| -> String {
        (0..limit)
            .map(|index| {
                json!({
                    "task_input": format!("task {split} {index}"),
                    "expected_behavior": "ok"
                })
                .to_string()
            })
            .map(|record| format!("{record}\n"))
            .collect()
    };
    let layouts: [(&str, [usize; 3]); 3] = [
        ("ready", [2, 0, 1]),
        ("norubric", [3, 1, 1]),
        ("small", [1, 0, 1]),
    ];
    for (name, counts) in layouts {
        let dataset_dir = datasets.join(name);
        write_file(
            &dataset_dir.join("train.jsonl"),
            &build_lines("train", counts[0]),
        );
        write_file(
            &dataset_dir.join("val.jsonl"),
            &build_lines("val", counts[1]),
        );
        write_file(
            &dataset_dir.join("holdout.jsonl"),
            &build_lines("holdout", counts[2]),
        );
    }
    write_file(
        &datasets.join("golden/golden.jsonl"),
        &build_lines("golden", 5),
    );
    let search_roots = [root.clone()];
    let result = inventory(&search_roots, Some(&datasets));
    let statuses: BTreeMap<&str, _> = result
        .skills
        .iter()
        .map(|entry| (entry.name.as_str(), &entry.dataset))
        .collect();
    assert_eq!(statuses["ready"].ready, Some(true));
    assert_eq!(statuses["ready"].counts.as_ref().unwrap().train, 2);
    assert_eq!(statuses["ready"].counts.as_ref().unwrap().holdout, 1);
    assert_eq!(statuses["norubric"].ready, Some(true));
    assert_eq!(statuses["golden"].ready, Some(true));
    assert_eq!(statuses["golden"].counts.as_ref().unwrap().train, 3);
    assert_eq!(statuses["small"].ready, Some(false));
    assert_eq!(
        statuses["small"].reason.as_deref(),
        Some("too few train or holdout examples after splitting")
    );
    write_file(&datasets.join("ready/train.jsonl"), "{}\n{}\n");
    let broken = dataset_status(&datasets, "ready");
    assert_eq!(broken.ready, Some(false));
    assert_eq!(
        broken.reason.as_deref(),
        Some("invalid or unavailable dataset")
    );
    let unchecked = inventory(&search_roots, None);
    assert!(unchecked.skills.iter().all(|entry| !entry.dataset.checked));
}

#[test]
fn dataset_status_rejects_wrong_skill_and_symlinked_directories() {
    let directory = tempdir().unwrap();
    let datasets = directory.path().join("datasets");
    let build_lines = |limit: usize| -> String {
        (0..limit)
            .map(|index| {
                json!({
                    "task_input": format!("task {index}"),
                    "expected_behavior": "ok",
                    "skill": "other"
                })
                .to_string()
            })
            .map(|record| format!("{record}\n"))
            .collect()
    };
    write_file(&datasets.join("wrong/train.jsonl"), &build_lines(2));
    write_file(&datasets.join("wrong/holdout.jsonl"), &build_lines(1));
    let status = dataset_status(&datasets, "wrong");
    assert_eq!(status.ready, Some(false));
    assert_eq!(
        status.reason.as_deref(),
        Some("invalid or unavailable dataset")
    );
    #[cfg(unix)]
    {
        let real = datasets.join("other");
        fs::create_dir_all(&real).unwrap();
        symlink(real, datasets.join("linked")).unwrap();
        let linked = dataset_status(&datasets, "linked");
        assert_eq!(linked.ready, Some(false));
        assert_eq!(linked.reason.as_deref(), Some("no dataset directory"));
    }
}

#[test]
fn inspect_run_checks_hashes_constraints_and_live_state() {
    let directory = tempdir().unwrap();
    let skills_root = directory.path().join("skills");
    let output_root = directory.path().join("output");
    let (run_dir, baseline_sha, evolved_sha) = build_run(
        &skills_root,
        &output_root,
        "20260101_000000_000001",
        "improved",
    );
    assert_ne!(baseline_sha, evolved_sha);
    let info = inspect_run(&run_dir, false);
    assert_eq!(info.status_text(), Some("improved"));
    assert_eq!(info.findings, [] as [std::string::String; 0]);
    assert!(info.live.is_none());
    assert_eq!(info.failed_constraints, Some(vec![json!("retention")]));
    assert!(info.artifacts.baseline_skill_md);
    assert!(info.artifacts.evolved_skill_md);
    assert!(info.artifacts.skill_diff);
    let live_baseline = inspect_run(&run_dir, true);
    assert_eq!(live_baseline.live.as_deref(), Some("baseline"));
    let skill_path = skills_root.join("c/one/SKILL.md");
    let evolved_full = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    fs::write(&skill_path, &evolved_full).unwrap();
    assert_eq!(
        inspect_run(&run_dir, true).live.as_deref(),
        Some("evolved_applied")
    );
    fs::write(&skill_path, "---\nname: one\n---\nhand edited\n").unwrap();
    assert_eq!(inspect_run(&run_dir, true).live.as_deref(), Some("drifted"));
    fs::write(run_dir.join("evolved_skill.md"), "tampered").unwrap();
    let tampered = inspect_run(&run_dir, false);
    assert!(
        tampered
            .findings
            .iter()
            .any(|finding| finding.contains("evolved_sha256"))
    );
    fs::write(directory.path().join("secret.txt"), "x").unwrap();
    let metrics_path = run_dir.join("metrics.json");
    let mut metrics: Value =
        serde_json::from_str(&fs::read_to_string(&metrics_path).unwrap()).unwrap();
    metrics["skill_path"] = json!(directory.path().join("secret.txt").display().to_string());
    write_file(&metrics_path, &metrics.to_string());
    assert_eq!(inspect_run(&run_dir, true).live.as_deref(), Some("missing"));
    assert!(inspect_run(&run_dir, false).live.is_none());
}

#[cfg(unix)]
#[test]
fn linked_live_skill_and_output_ancestors_are_refused() {
    let directory = tempdir().unwrap();
    let skills_root = directory.path().join("skills");
    let output_root = directory.path().join("output");
    let (run_dir, _, _) = build_run(
        &skills_root,
        &output_root,
        "20260101_000000_000001",
        "improved",
    );
    let skill_path = skills_root.join("c/one/SKILL.md");
    let outside = directory.path().join("outside.md");
    fs::write(&outside, "outside").unwrap();
    fs::remove_file(&skill_path).unwrap();
    symlink(&outside, &skill_path).unwrap();
    assert_eq!(inspect_run(&run_dir, true).live.as_deref(), Some("missing"));

    let linked_parent = directory.path().join("linked-output");
    symlink(directory.path(), &linked_parent).unwrap();
    let target = linked_parent.join("portable.md");
    let report = sample_report();
    assert!(write_portable_report(&target, &report, ReportFormat::Markdown).is_err());
}

#[test]
fn placeholder_runs_are_valid_clean_and_tamper_flagged() {
    for stage_key in ["budget", "optimization"] {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let output_root = directory.path().join("output");
        let (run_dir, _, _) = build_run(&skills_root, &output_root, "20260101_000000_000001", "x");
        make_placeholder(&run_dir, stage_key);
        assert_eq!(
            inspect_run(&run_dir, false).findings,
            [] as [String; 0],
            "stage {stage_key}"
        );
        let candidate = fs::read_to_string(run_dir.join("evolved_candidate.md")).unwrap();
        fs::write(
            run_dir.join("evolved_candidate.md"),
            format!("{candidate}\nedited\n"),
        )
        .unwrap();
        assert!(
            inspect_run(&run_dir, false)
                .findings
                .iter()
                .any(|finding| finding.contains("evolved_candidate.md"))
        );
        fs::write(run_dir.join("evolved_candidate.md"), &candidate).unwrap();
        fs::write(run_dir.join("evolved_skill.md"), &candidate).unwrap();
        assert!(
            inspect_run(&run_dir, false)
                .findings
                .iter()
                .any(|finding| finding.contains("evolved_skill.md"))
        );
        let baseline = fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap();
        fs::write(run_dir.join("evolved_skill.md"), baseline).unwrap();
        fs::remove_file(run_dir.join("evolved_candidate.md")).unwrap();
        let inspected = inspect_run(&run_dir, false);
        assert!(
            inspected
                .findings
                .contains(&"missing artifact evolved_candidate.md".to_owned())
        );
        let artifacts = serde_json::to_value(&inspected.artifacts).unwrap();
        assert_eq!(artifacts["evolved_candidate.md"], json!(false));
    }
}

#[test]
fn improved_runs_omit_unchecked_candidate_artifact_marker() {
    let directory = tempdir().unwrap();
    let (run_dir, _, _) = build_run(
        &directory.path().join("skills"),
        &directory.path().join("output"),
        "20260101_000000_000001",
        "improved",
    );
    let info = inspect_run(&run_dir, false);
    assert_eq!(info.artifacts.evolved_candidate_md, None);
    let artifacts = serde_json::to_value(&info.artifacts).unwrap();
    assert!(artifacts.get("evolved_candidate.md").is_none());
}

#[test]
fn empty_baseline_digest_is_unrecorded_for_live_state() {
    let directory = tempdir().unwrap();
    let skills_root = directory.path().join("skills");
    let (run_dir, _, _) = build_run(
        &skills_root,
        &directory.path().join("output"),
        "20260101_000000_000001",
        "improved",
    );
    let metrics_path = run_dir.join("metrics.json");
    let mut metrics: Value =
        serde_json::from_str(&fs::read_to_string(&metrics_path).unwrap()).unwrap();
    let skill_path = PathBuf::from(metrics["skill_path"].as_str().unwrap());
    metrics["baseline_sha256"] = json!("");
    write_file(&metrics_path, &metrics.to_string());
    let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    fs::write(&skill_path, evolved).unwrap();
    assert_eq!(
        inspect_run(&run_dir, true).live.as_deref(),
        Some("unrecorded")
    );
}

#[test]
fn forged_placeholder_in_improved_run_is_flagged() {
    let directory = tempdir().unwrap();
    let (run_dir, _, _) = build_run(
        &directory.path().join("skills"),
        &directory.path().join("output"),
        "20260101_000000_000001",
        "improved",
    );
    let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    let baseline = fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap();
    fs::write(run_dir.join("evolved_candidate.md"), &evolved).unwrap();
    fs::write(run_dir.join("evolved_skill.md"), baseline).unwrap();
    assert!(
        inspect_run(&run_dir, false)
            .findings
            .iter()
            .any(|finding| finding.contains("evolved_skill.md"))
    );
}

#[test]
fn early_budget_stop_keeps_only_the_baseline() {
    let directory = tempdir().unwrap();
    let skill_path = write_skill(
        &directory.path().join("skills"),
        "c/one",
        "one",
        "baseline body",
    );
    let run_dir = directory.path().join("output/one/20260101_000000_000001");
    write_file(
        &run_dir.join("baseline_skill.md"),
        &fs::read_to_string(&skill_path).unwrap(),
    );
    write_file(
        &run_dir.join("metrics.json"),
        &json!({
            "skill_name": "one",
            "skill_path": skill_path.display().to_string(),
            "status": "budget_exhausted",
            "candidate_preserved": false,
        })
        .to_string(),
    );
    let info = inspect_run(&run_dir, true);
    assert_eq!(info.findings, vec!["missing recorded baseline_sha256"]);
    assert_eq!(info.live.as_deref(), Some("unrecorded"));
    write_file(
        &run_dir.join("evolved_skill.md"),
        "---\nname: one\n---\nplanted\n",
    );
    assert!(
        inspect_run(&run_dir, false)
            .findings
            .iter()
            .any(|finding| finding.contains("unexpected evolved_skill.md"))
    );
}

#[test]
fn copied_unapproved_candidate_is_not_labelled_applied() {
    for status in [
        "not_improved",
        "constraints_failed",
        "evaluation_failed",
        "proxy_gain",
        "protected_veto",
    ] {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let output_root = directory.path().join("output");
        let (run_dir, _, _) =
            build_run(&skills_root, &output_root, "20260101_000000_000001", status);
        let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
        fs::write(skills_root.join("c/one/SKILL.md"), evolved).unwrap();
        assert_eq!(
            inspect_run(&run_dir, true).live.as_deref(),
            Some("unapproved_candidate_applied"),
            "status {status}"
        );
    }
}

#[test]
fn unreadable_preserved_run_artifact_is_flagged() {
    for name in [
        "baseline_skill.md",
        "evolved_skill.md",
        "evolved_candidate.md",
    ] {
        let directory = tempdir().unwrap();
        let (run_dir, _, _) = build_run(
            &directory.path().join("skills"),
            &directory.path().join("output"),
            "20260101_000000_000001",
            "x",
        );
        make_placeholder(&run_dir, "budget");
        fs::write(run_dir.join(name), [0xff_u8]).unwrap();
        let report = inspect_run(&run_dir, false);
        let present = match name {
            "baseline_skill.md" => report.artifacts.baseline_skill_md,
            "evolved_skill.md" => report.artifacts.evolved_skill_md,
            _ => report.artifacts.evolved_candidate_md == Some(true),
        };
        assert!(present, "artifact {name}");
        assert_eq!(
            report.findings,
            vec![format!("unreadable artifact {name}")],
            "artifact {name}"
        );
    }
}

#[test]
fn improved_non_judge_run_cannot_authorize_apply() {
    for fitness in ["exact", "heuristic"] {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let output_root = directory.path().join("output");
        let (run_dir, _, _) = build_run(
            &skills_root,
            &output_root,
            "20260101_000000_000001",
            "improved",
        );
        let metrics_path = run_dir.join("metrics.json");
        let mut metrics: Value =
            serde_json::from_str(&fs::read_to_string(&metrics_path).unwrap()).unwrap();
        metrics["fitness"] = json!(fitness);
        write_file(&metrics_path, &metrics.to_string());
        let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
        fs::write(skills_root.join("c/one/SKILL.md"), evolved).unwrap();
        assert_eq!(
            inspect_run(&run_dir, true).live.as_deref(),
            Some("unapproved_candidate_applied"),
            "fitness {fitness}"
        );
    }
}

#[test]
fn optimization_seconds_is_copied_from_metrics() {
    let directory = tempdir().unwrap();
    let (run_dir, _, _) = build_run(
        &directory.path().join("skills"),
        &directory.path().join("output"),
        "20260101_000000_000001",
        "improved",
    );
    let metrics_path = run_dir.join("metrics.json");
    let mut metrics: Value =
        serde_json::from_str(&fs::read_to_string(&metrics_path).unwrap()).unwrap();
    metrics["optimization_seconds"] = json!(1.5);
    write_file(&metrics_path, &metrics.to_string());
    assert_eq!(
        inspect_run(&run_dir, false).optimization_seconds,
        Some(json!(1.5))
    );
}

#[test]
fn inspect_run_handles_missing_and_invalid_metrics_and_list_filters() {
    let directory = tempdir().unwrap();
    let output_root = directory.path().join("output");
    let missing_dir = output_root.join("one/20260101_000000_000001");
    fs::create_dir_all(&missing_dir).unwrap();
    let missing = inspect_run(&missing_dir, false);
    assert_eq!(missing.status_text(), Some("incomplete"));
    assert_eq!(
        missing.findings,
        vec!["no metrics.json (run crashed, was interrupted, or is still running)"]
    );
    let broken_dir = output_root.join("one/20260102_000000_000001");
    write_file(&broken_dir.join("metrics.json"), "{not json");
    let invalid = inspect_run(&broken_dir, false);
    assert_eq!(invalid.status_text(), Some("invalid_metrics"));
    assert!(invalid.findings[0].starts_with("metrics.json unreadable:"));
    let good_dir = output_root.join("one/20260103_000000_000001");
    write_file(
        &good_dir.join("metrics.json"),
        &json!({"status": "improved", "skill_name": "one"}).to_string(),
    );
    let runs = list_runs(&output_root, None, None, false).unwrap();
    let mut statuses: Vec<Option<&str>> = Vec::new();
    for entry in &runs {
        statuses.push(entry.status_text());
    }
    assert_eq!(
        statuses,
        vec![
            Some("incomplete"),
            Some("invalid_metrics"),
            Some("improved")
        ]
    );
    let filtered = list_runs(&output_root, Some("one"), Some("incomplete"), false).unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(
        list_runs(&output_root, Some("other"), None, false).unwrap(),
        [] as [hermes_evolve_report::library::RunInfo; 0]
    );
    assert_eq!(
        list_runs(&directory.path().join("absent"), None, None, false).unwrap(),
        [] as [hermes_evolve_report::library::RunInfo; 0]
    );
    assert!(read_run_diff(&missing_dir, 10).unwrap().is_none());
    let diff_text = (1..=5)
        .map(|line| format!("line {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    write_file(&good_dir.join("skill.diff"), &diff_text);
    let diff = read_run_diff(&good_dir, 2).unwrap().unwrap();
    assert!(diff.starts_with("line 1\nline 2\n"));
    assert!(diff.contains("3 more lines"));
}

#[cfg(unix)]
#[test]
fn list_runs_ignores_symlinked_directories() {
    let directory = tempdir().unwrap();
    let real = directory
        .path()
        .join("elsewhere/one/20260101_000000_000001");
    write_file(
        &real.join("metrics.json"),
        &json!({"status": "improved"}).to_string(),
    );
    let output_root = directory.path().join("output");
    fs::create_dir_all(output_root.join("one")).unwrap();
    symlink(&real, output_root.join("one/linked")).unwrap();
    symlink(real.parent().unwrap(), output_root.join("linkedskill")).unwrap();
    assert_eq!(
        list_runs(&output_root, None, None, false).unwrap(),
        [] as [hermes_evolve_report::library::RunInfo; 0]
    );
}

#[test]
fn snapshots_roundtrip_and_diff_by_root_and_relative_path() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    let datasets = directory.path().join("datasets");
    write_skill(&root, "a/x", "dup", "one");
    write_skill(&root, "b/x", "dup", "two");
    write_file(
        &datasets.join("dup/train.jsonl"),
        "{\"task_input\":\"task train 0\",\"expected_behavior\":\"ok\"}\n{\"task_input\":\"task train 1\",\"expected_behavior\":\"ok\"}\n",
    );
    write_file(
        &datasets.join("dup/holdout.jsonl"),
        "{\"task_input\":\"task holdout 0\",\"expected_behavior\":\"ok\"}\n",
    );
    let search_roots = [root.clone()];
    let first = snapshot_view(&inventory(&search_roots, Some(&datasets)));
    assert_eq!(first.schema, "skill-library-snapshot-v1");
    assert_eq!(first.skills.len(), 2);
    let snapshot_path = directory.path().join("out/snap.json");
    write_snapshot(&snapshot_path, &first, &search_roots).unwrap();
    let written = fs::read_to_string(&snapshot_path).unwrap();
    assert!(written.ends_with('\n'));
    assert!(!written.contains("\"body\""));
    let loaded = read_snapshot(&snapshot_path).unwrap();
    assert_eq!(loaded, first);
    fs::remove_file(datasets.join("dup/holdout.jsonl")).unwrap();
    let old_path = root.join("a/x");
    let new_path = root.join("a/moved");
    fs::rename(&old_path, &new_path).unwrap();
    write_skill(&root, "b/x", "dup", "changed");
    let second = snapshot_view(&inventory(&search_roots, Some(&datasets)));
    let diff = compare_snapshot(&second, &first).unwrap();
    assert_eq!(diff.added, vec![skill_file_text(&root, &["a", "moved"])]);
    assert_eq!(diff.removed, vec![skill_file_text(&root, &["a", "x"])]);
    assert_eq!(diff.changed, vec![skill_file_text(&root, &["b", "x"])]);
    assert_eq!(diff.moved.len(), 1);
    assert_eq!(diff.moved[0].from, skill_file_text(&root, &["a", "x"]));
    assert_eq!(diff.moved[0].to, skill_file_text(&root, &["a", "moved"]));
    assert_eq!(
        diff.dataset_readiness_lost,
        vec![skill_file_text(&root, &["b", "x"])]
    );
}

#[test]
fn snapshot_write_refuses_skill_roots_and_symlinks() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, "a", "a", "b");
    let snapshot = snapshot_view(&inventory(std::slice::from_ref(&root), None));
    let inside_error = write_snapshot(
        &root.join("snap.json"),
        &snapshot,
        std::slice::from_ref(&root),
    )
    .unwrap_err();
    assert!(inside_error.to_string().contains("inside skill root"));
    let mut wrong_schema = snapshot.clone();
    wrong_schema.schema = "other".to_owned();
    let error = compare_snapshot(&snapshot, &wrong_schema).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported snapshot schema: 'other'")
    );
    let wrong_path = directory.path().join("wrong-schema.json");
    fs::write(&wrong_path, r#"{"schema":"other","roots":[],"skills":[]}"#).unwrap();
    assert!(read_snapshot(&wrong_path).is_err());
    let missing = directory.path().join("missing.json");
    assert!(read_snapshot(&missing).is_err());
    #[cfg(unix)]
    {
        let link = directory.path().join("link.json");
        symlink(directory.path().join("elsewhere.json"), &link).unwrap();
        let error = write_snapshot(&link, &snapshot, std::slice::from_ref(&root)).unwrap_err();
        assert!(error.to_string().contains("symlinked snapshot path"));
        assert!(!directory.path().join("elsewhere.json").exists());
        let linked_parent = directory.path().join("linked-snapshot-parent");
        symlink(directory.path(), &linked_parent).unwrap();
        let nested = linked_parent.join("nested/snapshot.json");
        assert!(write_snapshot(&nested, &snapshot, &[]).is_err());
        assert!(!directory.path().join("nested/snapshot.json").exists());
    }
}

#[cfg(unix)]
#[test]
fn snapshot_write_refuses_dangling_symlink_roots_with_parent_steps() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, "a", "a", "b");
    let snapshot = snapshot_view(&inventory(std::slice::from_ref(&root), None));
    let dangling = directory.path().join("dangling");
    symlink(directory.path().join("missing/leaf"), &dangling).unwrap();
    let escaped = directory.path().join("missing/skills/snap.json");
    let roots = [dangling.join("..").join("skills")];
    let error = write_snapshot(&escaped, &snapshot, &roots).unwrap_err();
    assert!(error.to_string().contains("inside skill root"));
    assert!(!escaped.exists());
    assert!(!directory.path().join("missing").exists());
}

#[cfg(unix)]
#[test]
fn snapshot_write_fails_closed_on_symlink_loops_and_hop_limit_chains() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, "a", "a", "b");
    let snapshot = snapshot_view(&inventory(std::slice::from_ref(&root), None));
    let looped = directory.path().join("loop");
    fs::create_dir_all(&looped).unwrap();
    symlink("b", looped.join("a")).unwrap();
    symlink("a", looped.join("b")).unwrap();
    let loop_target = directory.path().join("out/loop.json");
    let loop_roots = [looped.join("a/../skills")];
    let error = write_snapshot(&loop_target, &snapshot, &loop_roots).unwrap_err();
    assert!(
        error.to_string().contains("too many symlink hops"),
        "unexpected error: {error}"
    );
    assert!(!loop_target.exists());
    let chained = directory.path().join("chain");
    fs::create_dir_all(&chained).unwrap();
    symlink("missing/leaf", chained.join("l40")).unwrap();
    for index in (0..40).rev() {
        symlink(format!("l{}", index + 1), chained.join(format!("l{index}"))).unwrap();
    }
    let chain_target = directory.path().join("out/chain.json");
    let chain_roots = [chained.join("l0/../skills")];
    let error = write_snapshot(&chain_target, &snapshot, &chain_roots).unwrap_err();
    assert!(
        error.to_string().contains("too many symlink hops"),
        "unexpected error: {error}"
    );
    assert!(!chain_target.exists());
    assert!(!chained.join("missing").exists());
}

#[test]
fn inventory_walk_limits_bound_depth_files_entries_and_bytes() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, "a/b/c/d", "deep", "deep body");
    let search_roots = [root.clone()];
    let depth_opts = InventoryOptions {
        visible_only: false,
        limits: WalkLimits {
            max_depth: 2,
            max_files: 100,
            max_entries: 100,
            max_skill_bytes: 1_000_000,
        },
    };
    let shallow = inventory_with(&search_roots, None, &depth_opts);
    assert_eq!(
        shallow.skills,
        [] as [hermes_evolve_report::library::SkillEntry; 0]
    );
    assert!(
        shallow
            .skipped
            .iter()
            .any(|entry| entry.reason == "max_depth_exceeded")
    );
    let full = inventory(&search_roots, None);
    assert_eq!(full.skills.len(), 1);

    let flat_root = directory.path().join("flat");
    for name in ["a", "b", "c"] {
        write_skill(&flat_root, name, name, "body");
    }
    let count_opts = InventoryOptions {
        visible_only: false,
        limits: WalkLimits {
            max_depth: 16,
            max_files: 2,
            max_entries: 100,
            max_skill_bytes: 1_000_000,
        },
    };
    let limited = inventory_with(std::slice::from_ref(&flat_root), None, &count_opts);
    assert_eq!(limited.skills.len(), 2);
    assert!(
        limited
            .skipped
            .iter()
            .any(|entry| entry.reason == "max_files_exceeded")
    );

    let entry_opts = InventoryOptions {
        visible_only: false,
        limits: WalkLimits {
            max_depth: 16,
            max_files: 100,
            max_entries: 1,
            max_skill_bytes: 1_000_000,
        },
    };
    let entry_limited = inventory_with(std::slice::from_ref(&flat_root), None, &entry_opts);
    assert!(
        entry_limited
            .skipped
            .iter()
            .any(|entry| entry.reason == "max_entries_exceeded")
    );

    let bytes_opts = InventoryOptions {
        visible_only: false,
        limits: WalkLimits {
            max_depth: 16,
            max_files: 100,
            max_entries: 100,
            max_skill_bytes: 10,
        },
    };
    let size_limited = inventory_with(&[flat_root], None, &bytes_opts);
    assert_eq!(
        size_limited.skills,
        [] as [hermes_evolve_report::library::SkillEntry; 0]
    );
    assert!(
        size_limited
            .skipped
            .iter()
            .any(|entry| entry.reason == "unreadable: larger than 10 bytes")
    );
}

#[test]
fn visible_only_hides_dot_directories_and_missing_roots_are_empty() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, ".hidden/a", "hidden", "body");
    write_skill(&root, "shown/a", "shown", "body");
    let search_roots = [root];
    let full = inventory(&search_roots, None);
    assert_eq!(full.skills.len(), 2);
    let options = InventoryOptions {
        visible_only: true,
        limits: WalkLimits::default(),
    };
    let visible = inventory_with(&search_roots, None, &options);
    assert_eq!(visible.skills.len(), 1);
    assert_eq!(visible.skills[0].name, "shown");
    let missing_roots = [directory.path().join("absent")];
    let missing = inventory(&missing_roots, None);
    assert_eq!(
        missing.skills,
        [] as [hermes_evolve_report::library::SkillEntry; 0]
    );
    assert_eq!(
        missing.skipped,
        [] as [hermes_evolve_report::library::SkippedEntry; 0]
    );
}

#[test]
fn visible_only_skips_dependency_and_tool_copies() -> std::io::Result<()> {
    let directory = tempdir()?;
    let root = directory.path().join("s");
    write_skill(&root, "deploy", "deploy", "active body");
    write_skill(
        &root,
        "node_modules/pkg/deploy",
        "deploy",
        "dependency body",
    );
    write_skill(&root, "venv/lib/deploy", "deploy", "virtualenv body");
    write_skill(&root, "__pycache__/deploy", "deploy", "cache body");
    let (visible, skipped) = iter_skill_files(&root, true);
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].path, root.join("deploy").join("SKILL.md"));
    assert_eq!(
        skipped,
        [] as [hermes_evolve_report::library::SkippedEntry; 0]
    );
    let (all, _) = iter_skill_files(&root, false);
    assert_eq!(all.len(), 4);
    Ok(())
}

#[test]
fn inspection_and_inventory_leave_the_library_unchanged() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("s");
    write_skill(&root, "a/one", "one", "one body");
    write_skill(&root, "b/two", "two", "two body");
    let before = tree_contents(&root);
    let search_roots = [root.clone()];
    let result = inventory(&search_roots, None);
    assert_eq!(
        resolution_report(&result.skills),
        [] as [hermes_evolve_report::library::ResolutionEntry; 0]
    );
    assert_eq!(
        duplicate_report(&result.skills).unwrap().exact_body,
        [] as [std::vec::Vec<std::string::String>; 0]
    );
    assert_ne!(
        snapshot_view(&result).skills,
        [] as [hermes_evolve_report::library::SkillEntry; 0]
    );
    let after = tree_contents(&root);
    assert_eq!(before, after);
}

#[test]
fn dataset_status_rejects_traversal_slugs() {
    let directory = tempdir().unwrap();
    let datasets = directory.path().join("datasets");
    let build_lines = |prefix: &str, limit: usize| -> String {
        (0..limit)
            .map(|index| {
                json!({
                    "task_input": format!("{prefix} task {index}"),
                    "expected_behavior": "ok"
                })
                .to_string()
            })
            .map(|record| format!("{record}\n"))
            .collect()
    };
    for target in [datasets.clone(), directory.path().to_path_buf()] {
        write_file(&target.join("train.jsonl"), &build_lines("root train", 2));
        write_file(
            &target.join("holdout.jsonl"),
            &build_lines("root holdout", 1),
        );
    }
    write_file(
        &datasets.join("ready/train.jsonl"),
        &build_lines("ready train", 2),
    );
    write_file(
        &datasets.join("ready/holdout.jsonl"),
        &build_lines("ready holdout", 1),
    );
    for key in ["", ".", "..", "../evil", "a/b", "a\\b"] {
        let status = dataset_status(&datasets, key);
        assert_eq!(status.ready, Some(false), "key {key:?}");
        assert!(status.counts.is_none(), "key {key:?}");
        assert!(status.path.is_none(), "key {key:?}");
    }
    let ready = dataset_status(&datasets, "ready");
    assert_eq!(ready.ready, Some(true));
    assert_eq!(ready.counts.as_ref().unwrap().train, 2);
    assert_eq!(ready.counts.as_ref().unwrap().holdout, 1);
}

#[test]
fn inventory_checks_max_entries_while_streaming_directory_entries() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("skills");
    write_file(&root.join("SKILL.md"), &skill_doc("root", "d", "body"));
    write_file(&root.join("z-extra.txt"), "extra");
    let options = InventoryOptions {
        visible_only: false,
        limits: WalkLimits {
            max_depth: 16,
            max_files: 100,
            max_entries: 1,
            max_skill_bytes: 1_000_000,
        },
    };
    let search_roots = [root];
    let result = inventory_with(&search_roots, None, &options);
    assert_eq!(
        result.skills,
        [] as [hermes_evolve_report::library::SkillEntry; 0]
    );
    assert_eq!(result.skipped.len(), 1);
    assert_eq!(result.skipped[0].reason, "max_entries_exceeded");
}

#[test]
fn duplicate_report_fails_closed_on_candidate_pair_limit() {
    let mut skills = Vec::new();
    for index in 0..709 {
        let digest = format!("digest-{index:04}");
        let body = format!("common words shared here alpha unique{index}");
        skills.push(bare_skill(
            &format!("/virtual/skill-{index}/SKILL.md"),
            &digest,
            &body,
        ));
    }
    let error = duplicate_report_with(&skills, 0.6, 1_000).unwrap_err();
    assert!(error.to_string().contains("candidate pair limit"));
    let report = duplicate_report_with(&skills[..100], 0.6, 1_000).unwrap();
    assert!(report.candidate_pairs > 0);
}

#[test]
fn dataset_near_duplicate_linking_filters_high_df_tokens() {
    let directory = tempdir().unwrap();
    let datasets = directory.path().join("datasets");
    let common = (0..30)
        .map(|index| format!("word{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut golden = String::new();
    for index in 0..40 {
        let row = json!({
            "task_input": format!("{common} unique{index}"),
            "expected_behavior": "ok",
            "group": format!("group{index}")
        });
        golden.push_str(&row.to_string());
        golden.push('\n');
    }
    write_file(&datasets.join("golden/golden.jsonl"), &golden);
    let status = dataset_status(&datasets, "golden");
    assert_eq!(status.ready, Some(true));
    let counts = status.counts.as_ref().unwrap();
    assert!(counts.train >= 2);
    assert!(counts.holdout >= 1);
}

#[test]
fn dataset_identifier_scan_limit_fails_closed() {
    let directory = tempdir().unwrap();
    let datasets = directory.path().join("datasets");
    let build_lines = |split: &str, limit: usize| -> String {
        (0..limit)
            .map(|index| {
                json!({
                    "task_input": format!("{split} prompt {index}"),
                    "expected_behavior": "ok",
                    "case_id": format!("{split}-case-{index:05}")
                })
                .to_string()
            })
            .map(|record| format!("{record}\n"))
            .collect()
    };
    // 2300 * 2300 identifier scans exceeds MAX_ID_SCAN_OPS (5_000_000).
    write_file(
        &datasets.join("huge/train.jsonl"),
        &build_lines("train", 1_000),
    );
    write_file(&datasets.join("huge/val.jsonl"), &build_lines("val", 600));
    write_file(
        &datasets.join("huge/holdout.jsonl"),
        &build_lines("holdout", 700),
    );
    let status = dataset_status(&datasets, "huge");
    assert_eq!(status.ready, Some(false));
    assert_eq!(
        status.reason.as_deref(),
        Some("invalid or unavailable dataset")
    );
    write_file(
        &datasets.join("small/train.jsonl"),
        &build_lines("train", 2),
    );
    write_file(
        &datasets.join("small/holdout.jsonl"),
        &build_lines("holdout", 1),
    );
    let small = dataset_status(&datasets, "small");
    assert_eq!(small.ready, Some(true));
}

#[test]
fn list_runs_enforces_entry_and_record_limits() {
    let directory = tempdir().unwrap();
    let entry_output = directory.path().join("many-entries");
    fs::create_dir_all(&entry_output).unwrap();
    for index in 0..=MAX_RUN_ENTRIES {
        fs::write(entry_output.join(format!("entry-{index:05}.txt")), "x").unwrap();
    }
    let entry_error = list_runs(&entry_output, None, None, false).unwrap_err();
    assert!(entry_error.to_string().contains("entry limit"));

    let record_output = directory.path().join("many-records");
    let skill_dir = record_output.join("one");
    fs::create_dir_all(&skill_dir).unwrap();
    for index in 0..=MAX_RUN_RECORDS {
        fs::create_dir(skill_dir.join(format!("run-{index:05}"))).unwrap();
    }
    let record_error = list_runs(&record_output, None, None, false).unwrap_err();
    assert!(record_error.to_string().contains("record limit"));
}

#[test]
fn snapshot_write_rejects_nonexistent_roots_and_dotdot_paths() {
    let directory = tempdir().unwrap();
    let empty_roots: [PathBuf; 0] = [];
    let snapshot = snapshot_view(&inventory(&empty_roots, None));
    let missing_root = directory.path().join("future/skills");
    assert!(!missing_root.exists());
    let inside_error = write_snapshot(
        &missing_root.join("snap.json"),
        &snapshot,
        std::slice::from_ref(&missing_root),
    )
    .unwrap_err();
    assert!(inside_error.to_string().contains("inside skill root"));
    assert!(!missing_root.exists());

    let dotdot_target = directory
        .path()
        .join("future/elsewhere/../skills/snap.json");
    let error = write_snapshot(
        &dotdot_target,
        &snapshot,
        std::slice::from_ref(&missing_root),
    )
    .unwrap_err();
    assert!(error.to_string().contains("inside skill root"));

    let dotdot_root = directory.path().join("alternate/../future/skills");
    let error = write_snapshot(
        &directory.path().join("future/skills/snap.json"),
        &snapshot,
        std::slice::from_ref(&dotdot_root),
    )
    .unwrap_err();
    assert!(error.to_string().contains("inside skill root"));
    assert!(!directory.path().join("future").exists());

    let safe_target = directory.path().join("out/snap.json");
    write_snapshot(&safe_target, &snapshot, std::slice::from_ref(&missing_root)).unwrap();
    assert!(safe_target.is_file());
}
