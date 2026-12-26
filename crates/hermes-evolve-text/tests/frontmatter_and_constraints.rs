//! Integration tests for frontmatter handling and text constraints.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_text::constraints::{
    ArtifactType, ConstraintLimits, ConstraintResult, ConstraintValidator, char_count,
    check_content_retention, check_growth, check_non_empty, check_size, check_skill_constraints,
    check_skill_structure, code_span_retention, extract_code_spans, has_nested_frontmatter,
};
use hermes_evolve_text::frontmatter::{
    collapse_whitespace, find_skill_in, frontmatter_field_text, load_skill, parse_frontmatter,
    parse_frontmatter_strict, reassemble_skill, skill_search_dirs_with, split_frontmatter,
};
use serde_json::json;

/// Default limits used by most assertions.
fn limits() -> ConstraintLimits {
    ConstraintLimits::default()
}

/// Builds a skill document from frontmatter text and a body.
fn skill_document(frontmatter: &str, body: &str) -> String {
    format!("---\n{frontmatter}\n---\n\n{body}")
}

/// A complete skill document used as a realistic baseline.
fn baseline_skill() -> String {
    skill_document(
        "name: demo\ndescription: Demo skill",
        "# Steps\nRun `gh pr view --json mergeStateStatus` first.\n\n```bash\ngit push -u origin HEAD\n```",
    )
}

/// Writes `SKILL.md` into `directory` and returns its path.
fn write_skill(directory: &Path, contents: &str) -> PathBuf {
    fs::create_dir_all(directory).unwrap();
    let path = directory.join("SKILL.md");
    fs::write(&path, contents).unwrap();
    path
}

/// Asserts two floats are equal within a small tolerance.
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "{actual} is not close to {expected}"
    );
}

#[test]
fn split_lf_frontmatter() {
    let raw = "---\nname: demo\ndescription: Demo skill\n---\n\n# Body\nStep one\n";
    let (frontmatter, body) = split_frontmatter(raw);
    assert_eq!(frontmatter, "name: demo\ndescription: Demo skill");
    assert_eq!(body, "# Body\nStep one");
}

#[test]
fn split_crlf_frontmatter() {
    let raw = "---\r\nname: demo\r\n---\r\n\r\nBody\r\nline two\r\n";
    let (frontmatter, body) = split_frontmatter(raw);
    assert_eq!(frontmatter, "name: demo");
    assert_eq!(body, "Body\nline two");
    assert_eq!(parse_frontmatter(&frontmatter)["name"], json!("demo"));
    assert_eq!(parse_frontmatter("name: demo\r\n")["name"], json!("demo"));
}

#[test]
fn absent_frontmatter_is_trimmed_body() {
    let (frontmatter, body) = split_frontmatter("Intro\n\nBody\n");
    assert!(frontmatter.is_empty());
    assert_eq!(body, "Intro\n\nBody");
}

#[test]
fn leading_blank_lines_before_the_fence_are_skipped() {
    let (frontmatter, body) = split_frontmatter("\n\n---\nname: demo\n---\nBody");
    assert_eq!(frontmatter, "name: demo");
    assert_eq!(body, "Body");
}

#[test]
fn unclosed_frontmatter_is_treated_as_body() {
    let raw = "---\nname: demo\nBody";
    let (frontmatter, body) = split_frontmatter(raw);
    assert!(frontmatter.is_empty());
    assert_eq!(body, "---\nname: demo\nBody");
}

#[test]
fn empty_frontmatter_block_yields_empty_field() {
    let (frontmatter, body) = split_frontmatter("---\n---\nBody");
    assert!(frontmatter.is_empty());
    assert_eq!(body, "Body");
}

#[test]
fn dashes_inside_the_body_do_not_split_it() {
    let raw = "---\nname: demo\n---\nIntro\n\n---\n\nMore";
    let (frontmatter, body) = split_frontmatter(raw);
    assert_eq!(frontmatter, "name: demo");
    assert_eq!(body, "Intro\n\n---\n\nMore");
}

#[test]
fn fence_lines_may_have_trailing_spaces() {
    let (frontmatter, body) = split_frontmatter("---  \nname: demo\n---  \nBody");
    assert_eq!(frontmatter, "name: demo");
    assert_eq!(body, "Body");
}

#[test]
fn opener_must_be_exactly_dashes() {
    let raw = "--- name: demo\n---\nBody";
    let (frontmatter, body) = split_frontmatter(raw);
    assert!(frontmatter.is_empty());
    assert_eq!(body, raw);
}

#[test]
fn parse_keeps_nested_values() {
    let value = parse_frontmatter(concat!(
        "name: demo\n",
        "description: A demo\n",
        "metadata:\n",
        "  version: 3\n",
        "  tags:\n",
        "    - one\n",
        "    - two\n",
        "  enabled: true\n",
        "  missing: null\n"
    ));
    assert_eq!(value["name"], json!("demo"));
    assert_eq!(value["metadata"]["version"], json!(3));
    assert_eq!(value["metadata"]["tags"], json!(["one", "two"]));
    assert_eq!(value["metadata"]["enabled"], json!(true));
    assert!(value["metadata"]["missing"].is_null());
}

#[test]
fn parse_missing_invalid_and_non_mapping_is_empty() {
    assert_eq!(parse_frontmatter(""), json!({}));
    assert_eq!(parse_frontmatter("   "), json!({}));
    assert_eq!(parse_frontmatter("name: [unclosed"), json!({}));
    assert_eq!(parse_frontmatter("- one\n- two"), json!({}));
    assert_eq!(parse_frontmatter("plain text"), json!({}));
}

#[test]
fn strict_parser_reports_the_failure_kind() {
    let not_mapping = parse_frontmatter_strict("- one\n").unwrap_err();
    assert_eq!(not_mapping.to_string(), "frontmatter is not a YAML mapping");
    let invalid = parse_frontmatter_strict("name: [unclosed").unwrap_err();
    assert!(invalid.to_string().starts_with("invalid YAML:"));
}

#[test]
fn duplicate_keys_stay_deterministic() {
    let frontmatter = "name: first\nname: second\n";
    let value = parse_frontmatter(frontmatter);
    assert!(value.is_object());
    if let Some(name) = value.get("name") {
        assert_eq!(name, &json!("second"));
    }
    assert_eq!(value, parse_frontmatter(frontmatter));
    let _ = parse_frontmatter_strict(frontmatter);
}

#[test]
fn anchors_aliases_and_merge_keys_are_rejected_before_parsing() {
    let anchor = "base: &base\n  x: 1\n  y: 2\nchild:\n  <<: *base\n  y: 3\n";
    let error = parse_frontmatter_strict(anchor).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(anchor), json!({}));

    let merge_list = "a: &a {x: 1}\nb: &b {x: 2, y: 2}\nchild:\n  <<: [*a, *b]\n";
    assert!(parse_frontmatter_strict(merge_list).is_err());

    let bomb = concat!(
        "a: &a [x, x, x, x, x, x, x, x, x, x]\n",
        "b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a, *a]\n",
        "c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b, *b]\n",
        "d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c, *c]\n",
        "root: *d\n"
    );
    assert!(parse_frontmatter_strict(bomb).is_err());
    assert_eq!(parse_frontmatter(bomb), json!({}));

    let quoted = "name: foo\ndescription: \"uses &ref and *star and <<: safely\"\n";
    assert_eq!(
        parse_frontmatter_strict(quoted).unwrap()["name"],
        json!("foo")
    );

    let plain_apostrophe = format!("note: don't\n{bomb}");
    assert!(parse_frontmatter_strict(&plain_apostrophe).is_err());
    assert_eq!(parse_frontmatter(&plain_apostrophe), json!({}));

    let dquoted_apostrophe = format!("note: \"don't\"\n{bomb}");
    assert!(parse_frontmatter_strict(&dquoted_apostrophe).is_err());
}

#[test]
fn invalid_merge_target_is_rejected() {
    let error = parse_frontmatter_strict("<<: 5\n").unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML merge keys are not allowed"
    );
    assert_eq!(parse_frontmatter("<<: 5\n"), json!({}));
}

#[test]
fn block_scalar_quote_cannot_bypass_yaml_alias_rejection() {
    let literal_bomb = concat!(
        "name: test\n",
        "description: |\n",
        "  'unclosed single quote in block scalar\n",
        "a: &a [1, 1, 1, 1, 1, 1, 1, 1, 1]\n",
        "b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]\n"
    );
    let error = parse_frontmatter_strict(literal_bomb).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(literal_bomb), json!({}));

    let folded_bomb = concat!(
        "name: test\n",
        "description: >\n",
        "  \"unclosed double quote in block scalar\n",
        "a: &a [1, 1, 1, 1, 1, 1, 1, 1, 1]\n",
        "b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]\n"
    );
    assert!(parse_frontmatter_strict(folded_bomb).is_err());
    assert_eq!(parse_frontmatter(folded_bomb), json!({}));

    let valid = concat!(
        "name: test\n",
        "description: |-\n",
        "  Literal &text and *text stay inside the block body.\n",
        "a: alpha\n"
    );
    let parsed = parse_frontmatter_strict(valid).unwrap();
    assert_eq!(parsed["name"], json!("test"));
    assert_eq!(
        parsed["description"],
        json!("Literal &text and *text stay inside the block body.")
    );
    assert_eq!(parsed["a"], json!("alpha"));

    let folded_valid = concat!(
        "name: test\n",
        "description: >-\n",
        "  folded &text\n",
        "  and *text\n"
    );
    assert_eq!(
        parse_frontmatter_strict(folded_valid).unwrap()["description"],
        json!("folded &text and *text")
    );
}

#[cfg(unix)]
#[test]
fn source_tree_discovery_does_not_follow_directory_symlinks() {
    let root = tempfile::tempdir().unwrap();
    let skills = root.path().join("skills");
    let external = root.path().join("external");
    std::fs::create_dir_all(&skills).unwrap();
    std::fs::create_dir_all(&external).unwrap();
    std::fs::write(
        external.join("SKILL.md"),
        "---\nname: escaped-skill\ndescription: outside\n---\nbody\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(&external, skills.join("mounted")).unwrap();
    assert_eq!(
        find_skill_in("escaped-skill", &[skills]),
        None,
        "source-tree discovery must not follow directory symlinks outside the checkout"
    );
}

#[cfg(unix)]
#[test]
fn skill_discovery_rejects_symlinks_under_non_canonical_root() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let bundle = root.path().join("bundle");
    let skills = bundle.join("skills");
    let external = root.path().join("external");
    fs::create_dir_all(&skills).unwrap();
    fs::create_dir_all(&external).unwrap();
    fs::write(
        external.join("SKILL.md"),
        "---\nname: escaped-skill\ndescription: Escape\n---\nbody\n",
    )
    .unwrap();
    let real_skill = write_skill(
        &skills.join("real"),
        "---\nname: real-skill\ndescription: Real\n---\nbody\n",
    );
    symlink(&external, skills.join("linked-dir")).unwrap();
    let linked_file_dir = skills.join("linked-file");
    fs::create_dir_all(&linked_file_dir).unwrap();
    symlink(external.join("SKILL.md"), linked_file_dir.join("SKILL.md")).unwrap();

    let non_canonical_root = bundle.join(".").join("skills");
    let search_dirs = [non_canonical_root];
    let discovered = find_skill_in("real-skill", &search_dirs).unwrap();
    assert_eq!(
        discovered.canonicalize().unwrap(),
        real_skill.canonicalize().unwrap()
    );
    assert_eq!(find_skill_in("escaped-skill", &search_dirs), None);
    assert_eq!(find_skill_in("linked-dir", &search_dirs), None);
    assert_eq!(find_skill_in("linked-file", &search_dirs), None);
}

#[cfg(unix)]
#[test]
fn symlinked_ancestor_directories_are_rejected() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let real_dir = root.path().join("real");
    let real_skill = write_skill(
        &real_dir,
        "---\nname: linked-skill\ndescription: Linked\n---\n\nBody\n",
    );
    let linked_dir = root.path().join("linked");
    symlink(&real_dir, &linked_dir).unwrap();
    let linked_skill = linked_dir.join("SKILL.md");

    assert!(load_skill(&linked_dir).is_err());
    assert!(load_skill(&linked_skill).is_err());
    assert_eq!(find_skill_in(linked_skill.to_str().unwrap(), &[]), None);

    let linked_root = root.path().join("linked-root");
    symlink(&real_dir, &linked_root).unwrap();
    assert_eq!(
        find_skill_in("real", &[linked_root]),
        None,
        "a symlinked search root must not contribute skill candidates"
    );

    assert!(load_skill(&real_skill).is_ok());
}

#[test]
fn excessive_nesting_is_rejected() {
    let nested = format!("{}1{}", "[".repeat(300), "]".repeat(300));
    assert!(parse_frontmatter_strict(&nested).is_err());
    assert_eq!(parse_frontmatter(&nested), json!({}));
}

#[test]
fn scalar_keys_are_stringified() {
    let value = parse_frontmatter("1: one\ntrue: two\nnull: three\n");
    assert_eq!(value["1"], json!("one"));
    assert_eq!(value["true"], json!("two"));
    assert_eq!(value["null"], json!("three"));
}

#[test]
fn yaml_1_2_scalars_stay_text() {
    let value = parse_frontmatter("flag: yes\nwhen: 2024-01-01\nratio: 1.5\ncount: 10\n");
    assert_eq!(value["flag"], json!("yes"));
    assert_eq!(value["when"], json!("2024-01-01"));
    assert_eq!(value["ratio"], json!(1.5));
    assert_eq!(value["count"], json!(10));
}

#[test]
fn field_text_matches_reference_truthiness() {
    let value =
        parse_frontmatter("zero: 0\nflag: false\nempty: \"\"\nlist: []\nmap: {}\nnumber: 42\n");
    assert_eq!(frontmatter_field_text(value.get("zero")), "");
    assert_eq!(frontmatter_field_text(value.get("flag")), "");
    assert_eq!(frontmatter_field_text(value.get("empty")), "");
    assert_eq!(frontmatter_field_text(value.get("list")), "");
    assert_eq!(frontmatter_field_text(value.get("map")), "");
    assert_eq!(frontmatter_field_text(value.get("number")), "42");
    assert_eq!(frontmatter_field_text(value.get("absent")), "");
}

#[test]
fn collapse_whitespace_normalizes_runs() {
    assert_eq!(collapse_whitespace("  a \n\t b  "), "a b");
    assert_eq!(collapse_whitespace(""), "");
}

#[test]
fn reassemble_round_trips_frontmatter() {
    let rebuilt = reassemble_skill("name: demo\ndescription: Demo", "# Body\n");
    assert_eq!(
        rebuilt,
        "---\nname: demo\ndescription: Demo\n---\n\n# Body\n"
    );
    let (frontmatter, body) = split_frontmatter(&rebuilt);
    assert_eq!(frontmatter, "name: demo\ndescription: Demo");
    assert_eq!(body, "# Body");
    assert_eq!(reassemble_skill("", "# Body"), "# Body\n");
}

#[test]
fn load_skill_accepts_file_or_directory() {
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("delta");
    let contents = "---\nname: delta\ndescription:  Delta   skill\n---\n\nBody text\n";
    let path = write_skill(&directory, contents);
    let from_directory = load_skill(&directory).unwrap();
    assert_eq!(from_directory.path, path);
    assert_eq!(from_directory.name, "delta");
    assert_eq!(from_directory.description, "Delta skill");
    assert_eq!(from_directory.body, "Body text");
    assert_eq!(from_directory.raw, contents);
    assert_eq!(load_skill(&path).unwrap(), from_directory);
    assert!(load_skill(&directory.join("absent")).is_err());
}

#[test]
fn find_skill_in_matches_directory_and_frontmatter() {
    let root = tempfile::tempdir().unwrap();
    let alpha = write_skill(
        &root.path().join("alpha"),
        "---\nname: alpha-skill\ndescription: Alpha\n---\n\nAlpha body\n",
    );
    let beta = write_skill(
        &root.path().join("nested/beta-dir"),
        "---\nname: beta-skill\ndescription: Beta\n---\n\nBeta body\n",
    );
    let directories = [root.path().to_path_buf()];
    assert_eq!(find_skill_in("alpha", &directories), Some(alpha));
    assert_eq!(find_skill_in("beta-skill", &directories), Some(beta));
    assert_eq!(find_skill_in("missing", &directories), None);
}

#[test]
fn find_skill_in_accepts_explicit_paths() {
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("gamma");
    let path = write_skill(
        &directory,
        "---\nname: gamma\ndescription: Gamma\n---\n\nBody\n",
    );
    assert_eq!(
        find_skill_in(path.to_str().unwrap(), &[]),
        Some(path.clone())
    );
    assert_eq!(find_skill_in(directory.to_str().unwrap(), &[]), Some(path));
}

#[test]
fn find_skill_in_rejects_traversal_outside_search_dirs() {
    let root = tempfile::tempdir().unwrap();
    let skills = root.path().join("skills");
    let outside = root.path().join("outside");
    let inside_md = write_skill(
        &skills.join("inside"),
        "---\nname: inside\ndescription: Inside\n---\n\nBody\n",
    );
    let outside_md = write_skill(
        &outside,
        "---\nname: outside\ndescription: Outside\n---\n\nBody\n",
    );
    let search_dirs = [skills];
    assert_eq!(
        find_skill_in(inside_md.to_str().unwrap(), &search_dirs),
        Some(inside_md)
    );
    assert_eq!(find_skill_in("../../outside/SKILL.md", &search_dirs), None);
    assert_eq!(
        find_skill_in(outside_md.to_str().unwrap(), &search_dirs),
        None
    );
    assert_eq!(find_skill_in(outside.to_str().unwrap(), &search_dirs), None);
}

#[test]
fn find_skill_in_skips_excluded_directories_but_honors_explicit_paths() -> std::io::Result<()> {
    let root = tempfile::tempdir()?;
    let active = write_skill(
        &root.path().join("deploy"),
        "---\nname: deploy\ndescription: Active\n---\n\nActive body\n",
    );
    write_skill(
        &root.path().join(".archive").join("deploy"),
        "---\nname: deploy\ndescription: Archived\n---\n\nArchived body\n",
    );
    write_skill(
        &root.path().join("node_modules").join("deploy"),
        "---\nname: deploy\ndescription: Dependency\n---\n\nDependency body\n",
    );
    let search_dirs = [root.path().to_path_buf()];
    assert_eq!(find_skill_in("deploy", &search_dirs), Some(active));
    let archived = root.path().join(".archive").join("deploy").join("SKILL.md");
    assert_eq!(
        find_skill_in(&archived.to_string_lossy(), &search_dirs),
        Some(archived)
    );
    Ok(())
}

#[test]
fn search_dirs_preserve_reference_order() {
    let directories = skill_search_dirs_with(
        Some(Path::new("/srv/demo-repo")),
        Some(Path::new("/srv/demo-home")),
        Some(Path::new("/srv/users/demo")),
    );
    assert_eq!(
        directories,
        vec![
            PathBuf::from("/srv/demo-repo/skills"),
            PathBuf::from("/srv/demo-repo/optional-skills"),
            PathBuf::from("/srv/demo-home/skills"),
        ]
    );
}

#[test]
fn search_dirs_expand_tilde_and_empty_home() {
    let expected = vec![PathBuf::from("/srv/users/demo/.hermes/skills")];
    assert_eq!(
        skill_search_dirs_with(
            None,
            Some(Path::new("~/.hermes")),
            Some(Path::new("/srv/users/demo"))
        ),
        expected
    );
    assert_eq!(
        skill_search_dirs_with(
            None,
            Some(Path::new("")),
            Some(Path::new("/srv/users/demo"))
        ),
        expected
    );
    assert!(skill_search_dirs_with(None, None, None).is_empty());
}

#[test]
fn search_dirs_deduplicate_repeated_entries() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir_all(root.path().join("skills")).unwrap();
    let repo = root.path().to_path_buf();
    let directories = skill_search_dirs_with(Some(&repo), Some(&repo), None);
    assert_eq!(
        directories,
        vec![repo.join("skills"), repo.join("optional-skills")]
    );
}

#[cfg(unix)]
#[test]
fn search_dirs_deduplicate_symlinked_roots() {
    let root = tempfile::tempdir().unwrap();
    let real = root.path().join("real");
    fs::create_dir_all(real.join("skills")).unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let directories = skill_search_dirs_with(Some(&real), Some(&link), None);
    assert_eq!(
        directories,
        vec![real.join("skills"), real.join("optional-skills")]
    );
}

#[test]
fn size_limits_are_per_artifact_type() {
    let limits = limits();
    let at_limit = check_size(&"x".repeat(15_000), ArtifactType::Skill, &limits);
    assert!(at_limit.passed);
    assert_eq!(at_limit.message, "Size OK: 15000/15000 chars");
    let over_skill = check_size(&"x".repeat(15_001), ArtifactType::Skill, &limits);
    assert!(!over_skill.passed);
    assert_eq!(
        over_skill.message,
        "Size exceeded: 15001/15000 chars (1 over)"
    );
    assert!(check_size(&"x".repeat(500), ArtifactType::ToolDescription, &limits).passed);
    assert!(!check_size(&"x".repeat(501), ArtifactType::ToolDescription, &limits).passed);
    assert!(check_size(&"x".repeat(200), ArtifactType::ParamDescription, &limits).passed);
    assert!(!check_size(&"x".repeat(201), ArtifactType::ParamDescription, &limits).passed);
    assert!(!check_size(&"x".repeat(15_001), ArtifactType::Other, &limits).passed);
}

#[test]
fn size_counts_characters_not_bytes() {
    let text = "é".repeat(500);
    assert_eq!(char_count(&text), 500);
    assert!(check_size(&text, ArtifactType::ToolDescription, &limits()).passed);
    assert!(!check_size(&"é".repeat(501), ArtifactType::ToolDescription, &limits()).passed);
}

#[test]
fn growth_messages_and_limits() {
    let baseline = "x".repeat(1_000);
    let ten_percent = check_growth(&"x".repeat(1_100), &baseline, &limits());
    assert!(ten_percent.passed);
    assert_eq!(ten_percent.message, "Growth OK: +10.0% (max +20.0%)");
    assert!(check_growth(&"x".repeat(800), &baseline, &limits()).passed);
    let thirty_percent = check_growth(&"x".repeat(1_300), &baseline, &limits());
    assert!(!thirty_percent.passed);
    assert_eq!(
        thirty_percent.message,
        "Growth exceeded: +30.0% (max +20.0%)"
    );
}

#[test]
fn growth_with_empty_baseline() {
    let result = check_growth("abc", "", &limits());
    assert!(!result.passed);
    assert_eq!(result.message, "Growth exceeded: +300.0% (max +20.0%)");
    assert!(check_growth("", "", &limits()).passed);
}

#[test]
fn non_empty_rejects_blank_text() {
    assert!(check_non_empty("content").passed);
    let blank = check_non_empty(" \n\t ");
    assert!(!blank.passed);
    assert_eq!(blank.message, "Artifact is empty");
}

#[test]
fn extract_code_spans_finds_inline_fenced_and_double_backtick() {
    let text = "Use `rg -n` and ``quoted value``.\n\n```bash\ncargo fmt --all\nx\n```\n";
    assert_eq!(
        extract_code_spans(text),
        vec![
            "cargo fmt --all".to_owned(),
            "quoted value".to_owned(),
            "rg -n".to_owned(),
        ]
    );
}

#[test]
fn extract_code_spans_drops_short_lines() {
    assert_eq!(
        extract_code_spans("```\nab\nabc\n```\n"),
        vec!["abc".to_owned()]
    );
    assert!(extract_code_spans("`a` and `ab`").is_empty());
    assert_eq!(extract_code_spans("`abc`"), vec!["abc".to_owned()]);
}

#[test]
fn inline_triple_backtick_does_not_desync_fenced_blocks() {
    let text = concat!(
        "Prose mentions ``` inline but is not a fence.\n",
        "Keep `inline span` here.\n\n",
        "```bash\n",
        "cargo fmt --all\n",
        "```\n\n",
        "````text\n",
        "quad four content\n",
        "````\n"
    );
    assert_eq!(
        extract_code_spans(text),
        vec![
            "cargo fmt --all".to_owned(),
            "inline span".to_owned(),
            "quad four content".to_owned(),
        ]
    );
}

#[test]
fn tilde_fences_are_not_code_fences() {
    assert!(extract_code_spans("~~~bash\nalpha one\n~~~\n").is_empty());
    assert_eq!(
        extract_code_spans("~~~\n`inside code`\n~~~\n"),
        vec!["inside code".to_owned()]
    );
}

#[test]
fn unmatched_backticks_yield_no_spans() {
    assert!(extract_code_spans("Use `rg now").is_empty());
    assert!(extract_code_spans("a `b\nc` d").is_empty());
    assert!(extract_code_spans("fence ``` open only").is_empty());
}

#[test]
fn retention_counts_reflowed_and_moved_spans() {
    let baseline = "Run `gh   pr view` then `cargo fmt --all`.";
    let (reflowed, lost) = code_span_retention("Run gh pr view then cargo fmt --all.", baseline);
    assert_close(reflowed, 1.0);
    assert!(lost.is_empty());
    let (moved, lost) = code_span_retention("```\ncargo fmt --all\n```\n\n`gh pr view`", baseline);
    assert_close(moved, 1.0);
    assert!(lost.is_empty());
}

#[test]
fn retention_reports_lost_spans_sorted() {
    let baseline = "`zulu two` and `alpha one` and `mike four`";
    let (retained, lost) = code_span_retention("`alpha one` only", baseline);
    assert_close(retained, 1.0 / 3.0);
    assert_eq!(lost, vec!["mike four".to_owned(), "zulu two".to_owned()]);
}

#[test]
fn retention_without_baseline_spans_is_full() {
    let (retained, lost) = code_span_retention("anything", "");
    assert_close(retained, 1.0);
    assert!(lost.is_empty());
}

#[test]
fn retention_boundary_is_inclusive() {
    let baseline = "`alpha one` `beta two` `gamma three` `delta four` `epsilon five`";
    let kept_four = "`alpha one` `beta two` `gamma three` `delta four`";
    let boundary = check_content_retention(kept_four, baseline, &limits());
    assert!(boundary.passed);
    assert_eq!(boundary.message, "Retained 80% of 5 code spans (min 80%)");
    let kept_three = "`alpha one` `beta two` `gamma three`";
    let below = check_content_retention(kept_three, baseline, &limits());
    assert!(!below.passed);
    let details = below.details.expect("details");
    assert_eq!(details, "- delta four\n- epsilon five");
}

#[test]
fn retention_minimum_can_be_lowered() {
    let baseline = "`alpha one` `beta two` `gamma three` `delta four` `epsilon five`";
    let kept_three = "`alpha one` `beta two` `gamma three`";
    let relaxed = ConstraintLimits {
        min_content_retention: 0.5,
        ..ConstraintLimits::default()
    };
    assert!(!check_content_retention(kept_three, baseline, &limits()).passed);
    assert!(check_content_retention(kept_three, baseline, &relaxed).passed);
}

#[test]
fn warning_lines_must_survive() {
    for line in [
        "Never delete data.",
        "**Warning** check the diff.",
        "- Important note.",
        "> Caution: slow step.",
        "# incident 42",
        "  - Never force push.",
    ] {
        let baseline = format!("Intro stays.\n{line}\nRun `git status` before anything.\n");
        let text = "Intro stays.\nRun `git status` before anything.\n";
        let result = check_content_retention(text, &baseline, &limits());
        assert!(!result.passed, "{line}");
        assert_eq!(result.message, "Removed or modified warning line", "{line}");
    }
}

#[test]
fn warning_prefix_requires_a_word_boundary() {
    let baseline = concat!(
        "Nevermind the details.\n",
        "Warningly worded text.\n",
        "Run `git status` before anything.\n",
        "Trailing guidance kept in place.\n"
    );
    let text = "Run `git status` before anything.\nTrailing guidance kept in place.\n";
    assert!(check_content_retention(text, baseline, &limits()).passed);
}

#[test]
fn removed_half_body_is_reported() {
    let baseline = skill_document(
        "name: demo\ndescription: Demo",
        "Run `alpha one` and `beta two` with a long trailing explanation that keeps the baseline long enough.",
    );
    let text = skill_document("name: demo\ndescription: Demo", "Run `alpha one`.");
    let result = check_content_retention(&text, &baseline, &limits());
    assert!(!result.passed);
    assert_eq!(result.message, "Removed over half of the original body");
    let details = result.details.expect("details");
    assert!(details.contains("beta two"));
}

#[test]
fn baseline_without_code_spans_passes_retention() {
    let baseline = skill_document("name: demo\ndescription: Demo", "Plain instructions only.");
    let text = skill_document(
        "name: demo\ndescription: Demo",
        "Plain instructions only, revised.",
    );
    let result = check_content_retention(&text, &baseline, &limits());
    assert!(result.passed);
    assert_eq!(result.message, "No code spans in baseline to retain");
}

#[test]
fn skill_structure_accepts_valid_documents() {
    let valid = skill_document("name: demo\ndescription: Demo", "Body");
    assert!(check_skill_structure(&valid).passed);
}

#[test]
fn skill_structure_requires_each_field() {
    let cases = [
        (
            "# Body only",
            "Skill missing: YAML frontmatter (---), name field, description field",
        ),
        (
            "---\n---\nBody",
            "Skill missing: YAML frontmatter (---), name field, description field",
        ),
        (
            "---\ndescription: Demo\n---\n\nBody",
            "Skill missing: name field",
        ),
        (
            "---\nname: demo\n---\n\nBody",
            "Skill missing: description field",
        ),
        (
            "---\nname: demo\ndescription: Demo\n---\n",
            "Skill missing: markdown body",
        ),
        (
            "---\nname: \"   \"\ndescription: Demo\n---\n\nBody",
            "Skill missing: name field",
        ),
    ];
    for (text, expected) in cases {
        let result = check_skill_structure(text);
        assert!(!result.passed, "{text:?}");
        assert_eq!(result.message, expected, "{text:?}");
    }
}

#[test]
fn skill_structure_rejects_non_mapping_frontmatter() {
    let result = check_skill_structure("---\n- one\n- two\n---\n\nBody");
    assert!(!result.passed);
    assert_eq!(
        result.message,
        "Skill missing: frontmatter is not a YAML mapping, name field, description field"
    );
}

#[test]
fn skill_structure_rejects_invalid_yaml() {
    let result = check_skill_structure("---\nname: [unclosed\n---\n\nBody");
    assert!(!result.passed);
    assert!(result.message.starts_with("Skill missing: invalid YAML: "));
}

#[test]
fn skill_structure_rejects_nested_frontmatter() {
    let text = "---\nname: demo\ndescription: Demo\n---\n---\nname: nested\n---\nBody";
    let result = check_skill_structure(text);
    assert!(!result.passed);
    assert_eq!(result.message, "Skill missing: nested skill frontmatter");
}

#[test]
fn nested_frontmatter_detected_after_heading_but_ignored_in_fenced_code() {
    let after_heading = "# Heading\n---\nname: injected\ndescription: injected\n---\n";
    assert!(has_nested_frontmatter(after_heading));

    let inside_fence = concat!(
        "# Heading\n\n",
        "```markdown\n",
        "---\n",
        "name: injected\n",
        "description: injected\n",
        "---\n",
        "```\n"
    );
    assert!(!has_nested_frontmatter(inside_fence));

    let after_fence = concat!(
        "```text\n",
        "---\n",
        "name: inside\n",
        "---\n",
        "```\n\n",
        "---\n",
        "name: outside\n",
        "---\n"
    );
    assert!(has_nested_frontmatter(after_fence));
    assert!(!has_nested_frontmatter(
        "# Heading\n\n---\nmetadata: inner\n---\n"
    ));
    assert!(!has_nested_frontmatter("Intro\n\n---\n\nMore"));
}

#[test]
fn yaml11_false_scalars_rejected_in_flow_quoted_key_and_multiline() {
    let rejected = [
        ("name: no\ndescription: Demo", "Skill missing: name field"),
        (
            "name: demo\ndescription: off",
            "Skill missing: description field",
        ),
        ("{name: no, description: Demo}", "Skill missing: name field"),
        (
            "{name: demo, description: off}",
            "Skill missing: description field",
        ),
        (
            "{ \"name\": off, description: Demo }",
            "Skill missing: name field",
        ),
        (
            "\"name\": no\ndescription: Demo",
            "Skill missing: name field",
        ),
        (
            "name: demo\n'description': off",
            "Skill missing: description field",
        ),
        (
            "name:\n  no\ndescription: Demo",
            "Skill missing: name field",
        ),
        (
            "name: demo\ndescription:\n  off",
            "Skill missing: description field",
        ),
        (
            "name: demo\ndescription: off # comment",
            "Skill missing: description field",
        ),
    ];
    for (frontmatter, expected) in rejected {
        let document = skill_document(frontmatter, "Body");
        let result = check_skill_structure(&document);
        assert!(!result.passed, "{frontmatter}");
        assert_eq!(result.message, expected, "{frontmatter}");
    }

    let flow_only_name = skill_document("{ \"name\": off }", "Body");
    let result = check_skill_structure(&flow_only_name);
    assert!(!result.passed);
    assert!(result.message.contains("name field"));

    let quoted_values = skill_document("name: \"no\"\ndescription: 'off'", "Body");
    assert!(check_skill_structure(&quoted_values).passed);
    let flow_quoted_values = skill_document("{name: \"no\", description: 'off'}", "Body");
    assert!(check_skill_structure(&flow_quoted_values).passed);
}

#[test]
fn skill_structure_uses_field_truthiness() {
    let zero_name = skill_document("name: 0\ndescription: Demo", "Body");
    assert_eq!(
        check_skill_structure(&zero_name).message,
        "Skill missing: name field"
    );
    let numeric_name = skill_document("name: 42\ndescription: Demo", "Body");
    assert!(check_skill_structure(&numeric_name).passed);
    let false_description = skill_document("name: demo\ndescription: false", "Body");
    assert_eq!(
        check_skill_structure(&false_description).message,
        "Skill missing: description field"
    );
}

#[test]
fn validate_all_runs_constraints_in_order() {
    let baseline = baseline_skill();
    let validator = ConstraintValidator::default();
    let skill_results = validator.validate_all(&baseline, ArtifactType::Skill, Some(&baseline));
    assert_eq!(
        skill_results
            .iter()
            .map(|result| result.constraint_name)
            .collect::<Vec<_>>(),
        vec![
            "size_limit",
            "growth_limit",
            "content_retention",
            "non_empty",
            "skill_structure"
        ]
    );
    let tool_results = validator.validate_all(
        "Search files by content",
        ArtifactType::ToolDescription,
        Some("Search"),
    );
    assert_eq!(
        tool_results
            .iter()
            .map(|result| result.constraint_name)
            .collect::<Vec<_>>(),
        vec!["size_limit", "growth_limit", "non_empty"]
    );
    let empty_baseline = validator.validate_all(&baseline, ArtifactType::Skill, Some(""));
    assert_eq!(
        empty_baseline
            .iter()
            .map(|result| result.constraint_name)
            .collect::<Vec<_>>(),
        vec!["size_limit", "non_empty", "skill_structure"]
    );
}

#[test]
fn tool_and_param_descriptions_use_own_budgets() {
    let validator = ConstraintValidator::default();
    let tool_ok = validator.check_tool_description(&"x".repeat(500));
    assert_eq!(tool_ok.len(), 2);
    assert!(tool_ok.iter().all(|result| result.passed));
    let tool_over = validator.check_tool_description(&"x".repeat(501));
    assert!(!tool_over[0].passed);
    assert!(tool_over[1].passed);
    let param_over = validator.check_param_description(&"x".repeat(201));
    assert_eq!(param_over[0].constraint_name, "size_limit");
    assert!(!param_over[0].passed);
    let param_empty = validator.check_param_description("");
    assert!(param_empty[0].passed);
    assert!(!param_empty[1].passed);
}

#[test]
fn skill_constraints_convenience_helper() {
    let baseline = baseline_skill();
    let results = check_skill_constraints(&baseline, &baseline, &limits());
    assert_eq!(results.len(), 5);
    assert!(results.iter().all(|result| result.passed));
}

#[test]
fn compact_sequence_block_scalar_and_explicit_indent_cannot_bypass_alias_rejection() {
    let auto_indent = concat!(
        "name: test\n",
        "sequence:\n",
        "  - description: |\n",
        "    a: &a [x, x]\n",
        "    b: &b [*a, *a]\n",
        "    root: *b\n"
    );
    let error = parse_frontmatter_strict(auto_indent).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(auto_indent), json!({}));

    let explicit_indent = concat!(
        "name: test\n",
        "sequence:\n",
        "  - description: |1\n",
        "     ok\n",
        "    a: &a [x, x]\n",
        "    root: *a\n"
    );
    let error = parse_frontmatter_strict(explicit_indent).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(explicit_indent), json!({}));

    let chomping_and_digit = concat!(
        "name: test\n",
        "sequence:\n",
        "  - description: |2-\n",
        "      ok\n",
        "    a: &a [x, x]\n",
        "    root: *a\n"
    );
    let error = parse_frontmatter_strict(chomping_and_digit).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
}

#[test]
fn plain_scalar_embedded_quotes_cannot_bypass_alias_rejection() {
    let single_quote = concat!(
        "name: test\n",
        "description: words 'unclosed\n",
        "a: &a [x, x]\n",
        "b: &b [*a, *a]\n",
        "root: *b\n"
    );
    let error = parse_frontmatter_strict(single_quote).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(single_quote), json!({}));

    let double_quote = concat!(
        "name: test\n",
        "description: words \"unclosed\n",
        "a: &a [x, x]\n",
        "root: *a\n"
    );
    let error = parse_frontmatter_strict(double_quote).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(double_quote), json!({}));

    let quoted = "name: foo\ndescription: \"uses &ref and *star and <<: safely\"";
    assert_eq!(
        parse_frontmatter_strict(quoted).unwrap()["description"],
        json!("uses &ref and *star and <<: safely")
    );

    let block = "name: foo\ndescription: |\n  uses &ref and *star safely";
    let parsed = parse_frontmatter_strict(block).unwrap();
    assert_eq!(parsed["name"], json!("foo"));
    assert_eq!(
        parsed["description"].as_str().unwrap().trim(),
        "uses &ref and *star safely"
    );

    let multiline_plain = concat!(
        "name: test\n",
        "description: words\n",
        "  'unclosed\n",
        "a: &a [x, x]\n",
        "root: *a\n"
    );
    let error = parse_frontmatter_strict(multiline_plain).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );

    for punctuation_quote in [
        "name: test\ndescription: words, 'unclosed\na: &a [x, x]\nroot: *a\n",
        "name: test\ndescription: words-'unclosed\na: &a [x, x]\nroot: *a\n",
    ] {
        let error = parse_frontmatter_strict(punctuation_quote).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid YAML: YAML anchors and aliases are not allowed"
        );
    }

    let blank_lines = concat!(
        "name: test\n",
        "description: |\n",
        "  first line\n",
        "\n",
        "  second line\n",
        "\n",
        "a: &a [x, x]\n",
        "root: *a\n"
    );
    let error = parse_frontmatter_strict(blank_lines).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
}

#[test]
fn hash_after_colon_without_whitespace_cannot_hide_aliases() {
    let flow = "{a: foo:#bar, b: &b [x, x], c: *b}";
    let error = parse_frontmatter_strict(flow).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid YAML: YAML anchors and aliases are not allowed"
    );
    assert_eq!(parse_frontmatter(flow), json!({}));

    let flow_comment = "{a: foo, # comment with &a and *a\nb: bar}";
    let parsed = parse_frontmatter_strict(flow_comment).unwrap();
    assert_eq!(parsed["a"], json!("foo"));
    assert_eq!(parsed["b"], json!("bar"));

    let leading = "# leading comment with &a\nname: demo\ndescription: Demo\n";
    assert_eq!(
        parse_frontmatter_strict(leading).unwrap()["name"],
        json!("demo")
    );

    let trailing = "name: test # comment with &a and *a\ndescription: Demo\n";
    assert_eq!(
        parse_frontmatter_strict(trailing).unwrap()["name"],
        json!("test")
    );
}

#[test]
fn escaped_quoted_key_with_yaml11_false_rejected_and_block_scalar_accepted() {
    let escaped = skill_document("\"na\\u006de\": no\ndescription: Demo", "Body");
    let result = check_skill_structure(&escaped);
    assert!(!result.passed);
    assert_eq!(result.message, "Skill missing: name field");

    let block = skill_document("name: demo\ndescription: |\n  name: no", "Body");
    let result = check_skill_structure(&block);
    assert!(result.passed);
}

#[test]
fn escaped_keys_with_explicitly_quoted_falsey_values_are_accepted() {
    let accepted_block = skill_document("\"na\\u006de\": \"no\"\ndescription: Demo", "Body");
    assert!(check_skill_structure(&accepted_block).passed);

    let accepted_flow = skill_document(
        "{\"na\\u006de\": \"no\", \"description\": \"Demo\"}",
        "Body",
    );
    assert!(check_skill_structure(&accepted_flow).passed);

    let rejected_block = skill_document("\"na\\u006de\": no\ndescription: Demo", "Body");
    let result = check_skill_structure(&rejected_block);
    assert!(!result.passed);
    assert_eq!(result.message, "Skill missing: name field");

    let rejected_flow = skill_document("{\"na\\u006de\": no, \"description\": \"Demo\"}", "Body");
    let result = check_skill_structure(&rejected_flow);
    assert!(!result.passed);
    assert_eq!(result.message, "Skill missing: name field");
}

#[test]
fn overlapping_nested_frontmatter_delimiter_windows_are_detected() {
    assert!(has_nested_frontmatter(
        "---\nunrelated\n\n---\nname: injected\n---\n"
    ));
}

#[test]
fn load_skill_and_find_skill_reject_symlinked_dirs_wrong_filenames_and_oversized_files() {
    let root = tempfile::tempdir().unwrap();

    let wrong_name = root.path().join("README.md");
    fs::write(
        &wrong_name,
        "---\nname: wrong\ndescription: Wrong\n---\n\nBody\n",
    )
    .unwrap();
    assert!(load_skill(&wrong_name).is_err());

    let oversized = root.path().join("oversized").join("SKILL.md");
    fs::create_dir_all(oversized.parent().unwrap()).unwrap();
    fs::write(&oversized, "x".repeat(2 * 1024 * 1024 + 1)).unwrap();
    assert!(load_skill(&oversized).is_err());
    assert_eq!(find_skill_in(oversized.to_str().unwrap(), &[]), None);
    assert_eq!(
        find_skill_in("oversized", &[root.path().to_path_buf()]),
        None
    );

    #[cfg(unix)]
    {
        let real_dir = root.path().join("real");
        let real_skill = write_skill(
            &real_dir,
            "---\nname: linked\ndescription: Linked\n---\n\nBody\n",
        );
        let linked_dir = root.path().join("linked");
        std::os::unix::fs::symlink(&real_dir, &linked_dir).unwrap();
        assert_eq!(find_skill_in(linked_dir.to_str().unwrap(), &[]), None);
        assert!(load_skill(&linked_dir).is_err());

        let linked_file_dir = root.path().join("linked-file");
        fs::create_dir_all(&linked_file_dir).unwrap();
        std::os::unix::fs::symlink(&real_skill, linked_file_dir.join("SKILL.md")).unwrap();
        assert_eq!(find_skill_in(linked_file_dir.to_str().unwrap(), &[]), None);
        assert!(load_skill(&linked_file_dir).is_err());
    }
}

#[test]
fn fenced_ranges_edge_cases() {
    let indented = "    ```\n    indented code text\n    ```\n";
    assert!(extract_code_spans(indented).is_empty());

    let indented_close = concat!(
        "```\n",
        "first code line\n",
        "    ```\n",
        "second code line\n",
        "```\n"
    );
    let spans = extract_code_spans(indented_close);
    assert!(spans.iter().any(|span| span.as_str() == "first code line"));
    assert!(spans.iter().any(|span| span.as_str() == "second code line"));

    let backtick_info = concat!("``` `xml\n", "---\n", "name: injected\n", "---\n", "```\n");
    assert!(extract_code_spans(backtick_info).is_empty());
    assert!(has_nested_frontmatter(backtick_info));

    let longer_close = concat!(
        "```bash\n",
        "cargo fmt --all\n",
        "````\n",
        "after the fence `inline span`\n"
    );
    assert_eq!(
        extract_code_spans(longer_close),
        vec!["cargo fmt --all".to_owned(), "inline span".to_owned()]
    );
}

#[test]
fn nested_frontmatter_recognizes_unicode_line_boundaries() {
    for boundary in ['\u{0085}', '\u{2028}', '\u{2029}'] {
        let body = format!("---{boundary}name: injected{boundary}---{boundary}Body");
        assert!(has_nested_frontmatter(&body), "{boundary:?}");
    }
}

#[test]
fn nested_frontmatter_survives_yaml_alias_rejection() {
    assert!(has_nested_frontmatter(
        "---\nname: &inner injected\n---\nBody"
    ));
    assert!(has_nested_frontmatter(
        "---\n\"description\": *inner\n---\nBody"
    ));
    assert!(!has_nested_frontmatter(
        "---\nmetadata: &inner value\n---\nBody"
    ));
}

#[test]
fn validator_rejects_invisible_tag_and_bidi_controls() {
    let validator = ConstraintValidator::default();
    for character in [
        '\u{061c}',
        '\u{202a}',
        '\u{202e}',
        '\u{2066}',
        '\u{2069}',
        '\u{e0001}',
        '\u{e007f}',
    ] {
        let text = format!("visible{character}text");
        let results = validator.check_tool_description(&text);
        assert_eq!(results.len(), 2);
        assert!(!results[1].passed, "{character:?}");
    }
    let results = validator.check_tool_description("Résumé \u{2014} 中文");
    assert!(results.iter().all(|result| result.passed));
}

/// Returns the result of the non-empty check, which also reports invisible controls.
fn non_empty_result(results: &[ConstraintResult]) -> &ConstraintResult {
    results
        .iter()
        .find(|result| result.constraint_name == "non_empty")
        .expect("non-empty result")
}

#[test]
fn validator_rejects_every_bidi_control_character() {
    let validator = ConstraintValidator::default();
    for character in [
        '\u{061c}', '\u{200e}', '\u{200f}', '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}',
        '\u{202e}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
    ] {
        let description = format!("visible{character}text");
        let results = validator.check_tool_description(&description);
        assert!(!non_empty_result(&results).passed, "{character:?}");

        let frontmatter = format!("name: demo\ndescription: reversed{character}");
        let document = skill_document(&frontmatter, "Body");
        let results = validator.validate_all(&document, ArtifactType::Skill, None);
        assert!(!non_empty_result(&results).passed, "{character:?}");
    }
}

#[test]
fn validator_rejects_controls_hidden_in_yaml_escaped_frontmatter() {
    let validator = ConstraintValidator::default();
    for frontmatter in [
        "name: demo\ndescription: \"\\u202e reversed\"",
        "name: demo\ndescription: \"\\U000E0001 tagged\"",
        "name: demo\ndescription: \"\\u200e left-to-right mark\"",
        "name: demo\ndescription: \"\\u200f right-to-left mark\"",
        "\"\\u202ename\": demo\ndescription: Demo",
        "name: demo\ndescription: Demo\nmetadata:\n  label: \"\\u202e nested\"",
        concat!(
            "name: demo\n",
            "description: Demo\n",
            "metadata:\n",
            "  labels:\n",
            "    - plain\n",
            "    - \"\\u2066 isolated\""
        ),
        concat!(
            "name: demo\n",
            "description: Demo\n",
            "metadata:\n",
            "  entries:\n",
            "    - label: \"\\u2066 isolated\""
        ),
        "name: demo\ndescription: Demo\nmetadata: {label: \"\\u202e flow\"}",
        "name: demo\ndescription: Demo\nmetadata: [\"\\u202e flow\"]",
    ] {
        let document = skill_document(frontmatter, "Body");
        // The source holds printable escape text only, so the raw scan alone
        // cannot reject it.
        assert!(document.is_ascii(), "{frontmatter}");
        let results = validator.validate_all(&document, ArtifactType::Skill, None);
        let non_empty = non_empty_result(&results);
        assert!(!non_empty.passed, "{frontmatter}");
        assert_eq!(
            non_empty.message,
            "Artifact contains invisible Unicode Tag or bidirectional formatting controls",
            "{frontmatter}"
        );
    }

    // The escapes do decode into real control characters.
    let reversed = format!("{} reversed", '\u{202e}');
    let document = skill_document("name: demo\ndescription: \"\\u202e reversed\"", "Body");
    let parsed = parse_frontmatter_strict(&split_frontmatter(&document).0).unwrap();
    assert_eq!(parsed["description"].as_str(), Some(reversed.as_str()));
    let tagged = format!("{} tagged", '\u{e0001}');
    let document = skill_document("name: demo\ndescription: \"\\U000E0001 tagged\"", "Body");
    let parsed = parse_frontmatter_strict(&split_frontmatter(&document).0).unwrap();
    assert_eq!(parsed["description"].as_str(), Some(tagged.as_str()));
}

#[test]
fn validator_keeps_legitimate_unicode_in_frontmatter() {
    let validator = ConstraintValidator::default();
    for frontmatter in [
        "name: demo\ndescription: Résumé \u{2014} 中文",
        "name: demo\ndescription: \"R\\u00e9sum\\u00e9 \\u2014 \\u4e2d\\u6587\"",
        concat!(
            "name: demo\n",
            "description: Demo\n",
            "metadata:\n",
            "  label: Résumé \u{2014} 中文\n",
            "  labels:\n",
            "    - Résumé \u{2014} 中文"
        ),
    ] {
        let document = skill_document(frontmatter, "Résumé \u{2014} 中文");
        let results = validator.validate_all(&document, ArtifactType::Skill, None);
        assert!(results.iter().all(|result| result.passed), "{frontmatter}");
    }

    // Legitimate escapes decode to the same legitimate text.
    let frontmatter = "name: demo\ndescription: \"R\\u00e9sum\\u00e9 \\u2014 \\u4e2d\\u6587\"";
    let document = skill_document(frontmatter, "Body");
    let parsed = parse_frontmatter_strict(&split_frontmatter(&document).0).unwrap();
    assert_eq!(parsed["description"].as_str(), Some("Résumé \u{2014} 中文"));
}

#[cfg(unix)]
#[test]
fn skill_loader_refuses_fifo_leaf() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("fifo").join("SKILL.md");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let status = std::process::Command::new("mkfifo")
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    assert!(load_skill(&path).is_err());
}
