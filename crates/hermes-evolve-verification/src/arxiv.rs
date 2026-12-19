//! Objective grading for arXiv retrieval tasks, split by paper.
//!
//! Facts come from a saved paper list. Grading uses only normalization and
//! bounded lexical checks; it never calls a model or executes graded text.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hermes_evolve_core::PyRandom;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, VerificationError};
use crate::json::{py_string_list_repr, py_string_repr, strict_i64};
use crate::unicode;
use crate::util::{MAX_SOURCE_BYTES, python_round_int, read_bounded};

/// Supported task kinds in task generation order.
pub const KINDS: [&str; 4] = ["arxiv-id", "title", "first-author", "year"];
/// Atom namespace URI.
pub const ATOM_NAMESPACE: &str = "http://www.w3.org/2005/Atom";
/// Maximum byte length accepted for an Atom XML document.
pub const MAX_ATOM_BYTES: usize = 16 * 1024 * 1024;
const MAX_XML_DEPTH: usize = 64;
const MAX_XML_ATTRIBUTES: usize = 64;
const MAX_XML_NAMESPACE_BINDINGS: usize = 64;

/// One paper's objective metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Paper {
    /// New-style arXiv identifier without a version suffix.
    pub arxiv_id: String,
    /// Paper title.
    pub title: String,
    /// First author's full name.
    pub first_author: String,
    /// Submission year derived from the identifier prefix.
    pub year: i64,
}

impl Paper {
    /// Validate this paper's metadata and identifier consistency.
    pub fn check(&self) -> Result<()> {
        if !is_new_id(&self.arxiv_id) {
            return Err(VerificationError::Integrity(format!(
                "unsupported arXiv id {}",
                py_string_repr(&self.arxiv_id)
            )));
        }
        let author_parts = self.first_author.split_whitespace().count();
        let normalized_parts = unicode::author_key(&self.first_author)
            .split_whitespace()
            .count();
        if self.title.trim().is_empty() || author_parts < 2 || normalized_parts < 2 {
            return Err(VerificationError::Integrity(format!(
                "incomplete metadata for {}",
                self.arxiv_id
            )));
        }
        let prefix = self.arxiv_id.get(0..4).unwrap_or("");
        if prefix.len() != 4 {
            return Err(VerificationError::Integrity(format!(
                "unsupported arXiv id {}",
                py_string_repr(&self.arxiv_id)
            )));
        }
        let year_part = prefix.parse::<i64>().unwrap_or(-1);
        let month_part = self
            .arxiv_id
            .get(2..4)
            .and_then(|text| text.parse::<i64>().ok())
            .unwrap_or(-1);
        let identifier_year = 2000 + (year_part / 100);
        if identifier_year != self.year || !(1..=12).contains(&month_part) {
            return Err(VerificationError::Integrity(format!(
                "{}: year {} disagrees with the YYMM prefix",
                self.arxiv_id, self.year
            )));
        }
        Ok(())
    }
}

/// Paper-disjoint train, validation, and hidden assignments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// Hidden papers.
    pub hidden: Vec<Paper>,
    /// Validation papers.
    pub val: Vec<Paper>,
    /// Training papers.
    pub train: Vec<Paper>,
}

impl Split {
    /// Convert the split into a JSON object with paper arrays.
    pub fn as_value(&self) -> Value {
        json!({
            "hidden": papers_json(&self.hidden),
            "val": papers_json(&self.val),
            "train": papers_json(&self.train),
        })
    }

    /// Return paper identifier groups keyed by split name.
    pub fn groups(&self) -> BTreeMap<String, Vec<String>> {
        let mut groups = BTreeMap::new();
        groups.insert(
            "hidden".to_owned(),
            self.hidden
                .iter()
                .map(|paper| paper.arxiv_id.clone())
                .collect(),
        );
        groups.insert(
            "val".to_owned(),
            self.val
                .iter()
                .map(|paper| paper.arxiv_id.clone())
                .collect(),
        );
        groups.insert(
            "train".to_owned(),
            self.train
                .iter()
                .map(|paper| paper.arxiv_id.clone())
                .collect(),
        );
        groups
    }
}

fn is_new_id(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 9 || bytes.len() > 10 {
        return false;
    }
    bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'.'
        && bytes[5..].iter().all(u8::is_ascii_digit)
}

/// Parse a saved arXiv Atom response, rejecting DTDs and entity declarations.
pub fn parse_atom(data: &[u8]) -> Result<Vec<Paper>> {
    if data.len() > MAX_ATOM_BYTES {
        return Err(VerificationError::Integrity(format!(
            "Atom input exceeds {MAX_ATOM_BYTES} bytes"
        )));
    }
    reject_dtd(data)?;
    let text = std::str::from_utf8(data)
        .map_err(|error| VerificationError::Integrity(format!("invalid Atom XML: {error}")))?;
    let mut parser = XmlParser {
        source: text.strip_prefix('\u{feff}').unwrap_or(text),
        pos: 0,
    };
    parser.skip_misc()?;
    let root_scope = BTreeMap::new();
    let root = parser.parse_element(&root_scope, 0)?;
    parser.skip_misc()?;
    if parser.pos != parser.source.len() {
        return Err(VerificationError::Integrity(
            "invalid Atom XML: trailing content".to_owned(),
        ));
    }
    let mut papers = Vec::new();
    for entry in &root.children {
        if entry.ns != ATOM_NAMESPACE || entry.local != "entry" {
            continue;
        }
        papers.push(parse_entry(entry)?);
    }
    validate_papers(papers)
}

fn reject_dtd(data: &[u8]) -> Result<()> {
    for needle in [b"<!DOCTYPE".as_slice(), b"<!ENTITY".as_slice()] {
        if data
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
        {
            return Err(VerificationError::Integrity(
                "Atom input must not declare a DTD or entities".to_owned(),
            ));
        }
    }
    Ok(())
}

fn parse_entry(entry: &Element) -> Result<Paper> {
    let id_text = entry
        .first_child(ATOM_NAMESPACE, "id")
        .map_or_default(Element::text_content);
    let raw_id_full = id_text.as_str();
    let trimmed = raw_id_full.trim_end_matches('/');
    let raw_id = trimmed.rsplit('/').next().unwrap_or("");
    let author = entry
        .first_child(ATOM_NAMESPACE, "author")
        .and_then(|element| element.first_child(ATOM_NAMESPACE, "name"));
    let published_text = entry
        .first_child(ATOM_NAMESPACE, "published")
        .map_or_default(Element::text_content);
    let published = published_text.as_str();
    let date_ok = is_published_date(published);
    if !date_ok || author.is_none() {
        return Err(VerificationError::Integrity(format!(
            "entry {} lacks a date or author",
            py_string_repr(raw_id)
        )));
    }
    let year = published
        .get(0..4)
        .and_then(|text| text.parse::<i64>().ok())
        .ok_or_else(|| {
            VerificationError::Integrity(format!(
                "entry {} lacks a date or author",
                py_string_repr(raw_id)
            ))
        })?;
    let title = entry
        .first_child(ATOM_NAMESPACE, "title")
        .map_or_else(String::new, |element| {
            collapse_whitespace(&element.text_content())
        });
    let first_author = author.map_or_else(String::new, |element| {
        collapse_whitespace(&element.text_content())
    });
    Ok(Paper {
        arxiv_id: strip_version(raw_id),
        title,
        first_author,
        year,
    })
}

fn is_published_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 11 || bytes[10] != b'T' || text.contains('\n') {
        return false;
    }
    bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(u8::is_ascii_digit)
}

fn strip_version(raw_id: &str) -> String {
    let bytes = raw_id.as_bytes();
    if bytes.is_empty() {
        return String::new();
    }
    let mut index = bytes.len();
    while index > 0 && bytes[index - 1].is_ascii_digit() {
        index -= 1;
    }
    if index < bytes.len() && index > 0 && bytes[index - 1] == b'v' {
        raw_id[..index - 1].to_owned()
    } else {
        raw_id.to_owned()
    }
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Validate and sort a paper list.
pub fn validate_papers<I>(papers: I) -> Result<Vec<Paper>>
where
    I: IntoIterator,
    I::Item: Borrow<Paper>,
{
    let mut output: Vec<Paper> = papers
        .into_iter()
        .map(|paper| paper.borrow().clone())
        .collect();
    for paper in &output {
        paper.check()?;
    }
    let ids: BTreeSet<&str> = output.iter().map(|paper| paper.arxiv_id.as_str()).collect();
    let titles: BTreeSet<String> = output.iter().map(|paper| title_key(&paper.title)).collect();
    if titles.contains("") {
        return Err(VerificationError::Integrity(
            "title is empty after grading normalization".to_owned(),
        ));
    }
    if ids.len() != output.len() || titles.len() != output.len() {
        return Err(VerificationError::Integrity(
            "duplicate papers in fact list".to_owned(),
        ));
    }
    if output.len() < 3 {
        return Err(VerificationError::Integrity(
            "need at least three papers".to_owned(),
        ));
    }
    output.sort_by(|left, right| left.arxiv_id.cmp(&right.arxiv_id));
    Ok(output)
}

/// Convert a JSON array of paper objects into validated papers.
pub fn validate_papers_value(value: &Value) -> Result<Vec<Paper>> {
    let items = value
        .as_array()
        .ok_or_else(|| VerificationError::Integrity("expected a paper list".to_owned()))?;
    let mut papers = Vec::with_capacity(items.len());
    for item in items {
        let object = item
            .as_object()
            .ok_or_else(|| VerificationError::Integrity("expected a paper object".to_owned()))?;
        if object.len() != 4
            || !object.contains_key("arxiv_id")
            || !object.contains_key("title")
            || !object.contains_key("first_author")
            || !object.contains_key("year")
        {
            return Err(VerificationError::Integrity(
                "expected arxiv_id, title, first_author and year".to_owned(),
            ));
        }
        let arxiv_id = object
            .get("arxiv_id")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("expected paper metadata".to_owned()))?;
        let title = object
            .get("title")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("expected paper metadata".to_owned()))?;
        let first_author = object
            .get("first_author")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("expected paper metadata".to_owned()))?;
        let year = object
            .get("year")
            .and_then(strict_i64)
            .ok_or_else(|| VerificationError::Integrity("expected paper metadata".to_owned()))?;
        papers.push(Paper {
            arxiv_id: arxiv_id.to_owned(),
            title: title.to_owned(),
            first_author: first_author.to_owned(),
            year,
        });
    }
    validate_papers(papers)
}

/// Load papers from an Atom XML or JSON file.
pub fn load_papers(path: &Path) -> Result<Vec<Paper>> {
    let data = read_bounded(path, MAX_SOURCE_BYTES)?;
    if lstrip_ascii(&data).starts_with(b"<") {
        return parse_atom(&data);
    }
    let text = std::str::from_utf8(&data)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let value = crate::json::parse_unique(text)?;
    validate_papers_value(&value)
}

fn lstrip_ascii(bytes: &[u8]) -> &[u8] {
    let mut index = 0;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    &bytes[index..]
}

/// Normalize text into lowercase ASCII words separated by single spaces.
pub fn normalize(text: &str) -> String {
    unicode::normalize(text)
}

/// Compact equivalence key used for titles and leak checks.
pub fn title_key(text: &str) -> String {
    unicode::title_key(text)
}

/// Derive the stable sixteen-character task identifier.
pub fn task_id(paper_id: &str, kind: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(paper_id.as_bytes());
    hasher.update([0_u8]);
    hasher.update(kind.as_bytes());
    hex::encode(&hasher.finalize()[..8])
}

/// Build the question text for one paper and kind.
pub fn question(paper: &Paper, kind: &str) -> Result<String> {
    match kind {
        "arxiv-id" => Ok(format!(
            "Find the arXiv ID of the paper titled \"{}\".",
            paper.title
        )),
        "title" => Ok(format!(
            "What is the exact title of arXiv paper {}?",
            paper.arxiv_id
        )),
        "first-author" => Ok(format!(
            "Who is the first author of the paper \"{}\" (arXiv {})?",
            paper.title, paper.arxiv_id
        )),
        "year" => Ok(format!(
            "In which year was arXiv paper {} first submitted?",
            paper.arxiv_id
        )),
        _ => Err(VerificationError::Integrity(format!(
            "unknown kind {}",
            py_string_repr(kind)
        ))),
    }
}

/// Build the expected answer text for one paper and kind.
pub fn answer(paper: &Paper, kind: &str) -> Result<String> {
    match kind {
        "arxiv-id" => Ok(paper.arxiv_id.clone()),
        "title" => Ok(paper.title.clone()),
        "first-author" => Ok(paper.first_author.clone()),
        "year" => Ok(paper.year.to_string()),
        _ => Err(VerificationError::Integrity(format!(
            "unknown kind {}",
            py_string_repr(kind)
        ))),
    }
}

fn question_unchecked(paper: &Paper, kind: &str) -> String {
    match kind {
        "arxiv-id" => format!("Find the arXiv ID of the paper titled \"{}\".", paper.title),
        "title" => format!("What is the exact title of arXiv paper {}?", paper.arxiv_id),
        "first-author" => format!(
            "Who is the first author of the paper \"{}\" (arXiv {})?",
            paper.title, paper.arxiv_id
        ),
        _ => format!(
            "In which year was arXiv paper {} first submitted?",
            paper.arxiv_id
        ),
    }
}

fn answer_unchecked(paper: &Paper, kind: &str) -> String {
    match kind {
        "arxiv-id" => paper.arxiv_id.clone(),
        "title" => paper.title.clone(),
        "first-author" => paper.first_author.clone(),
        _ => paper.year.to_string(),
    }
}

/// Generate all four tasks for each paper in input order.
pub fn tasks_for(papers: &[Paper]) -> Vec<Value> {
    let mut tasks = Vec::with_capacity(papers.len() * KINDS.len());
    for paper in papers {
        for kind in KINDS {
            tasks.push(json!({
                "id": task_id(&paper.arxiv_id, kind),
                "paper": paper.arxiv_id,
                "kind": kind,
                "question": question_unchecked(paper, kind),
                "answer": answer_unchecked(paper, kind),
            }));
        }
    }
    tasks
}

/// Assign whole papers to train, validation, and hidden splits.
#[allow(clippy::cast_precision_loss)]
pub fn split_by_paper(
    papers: &[Paper],
    seed: i64,
    hidden_fraction: f64,
    val_fraction: f64,
) -> Result<Split> {
    if !(hidden_fraction > 0.0
        && hidden_fraction < 1.0
        && val_fraction >= 0.0
        && val_fraction < 1.0 - hidden_fraction)
    {
        return Err(VerificationError::Integrity(
            "invalid split fractions".to_owned(),
        ));
    }
    let mut order = papers.to_vec();
    order.sort_by(|left, right| left.arxiv_id.cmp(&right.arxiv_id));
    PyRandom::from_seed_i64(seed).shuffle(&mut order);
    let count = i64::try_from(order.len())
        .map_err(|_| VerificationError::Integrity("too many papers".to_owned()))?;
    let hidden_float = count as f64 * hidden_fraction;
    let val_float = count as f64 * val_fraction;
    let hidden_count = python_round_int(hidden_float)
        .ok_or_else(|| VerificationError::Integrity("invalid split fractions".to_owned()))?
        .max(1);
    let val_count = python_round_int(val_float)
        .ok_or_else(|| VerificationError::Integrity("invalid split fractions".to_owned()))?;
    if count - hidden_count - val_count < 1 {
        return Err(VerificationError::Integrity(
            "not enough papers for a disjoint split".to_owned(),
        ));
    }
    let hidden_end = usize::try_from(hidden_count)
        .map_err(|_| VerificationError::Integrity("invalid split fractions".to_owned()))?;
    let val_end = usize::try_from(hidden_count + val_count)
        .map_err(|_| VerificationError::Integrity("invalid split fractions".to_owned()))?;
    let split = Split {
        hidden: order[..hidden_end].to_vec(),
        val: order[hidden_end..val_end].to_vec(),
        train: order[val_end..].to_vec(),
    };
    assert_disjoint(&split.groups())?;
    Ok(split)
}

/// Reject any paper identifier that appears in more than one group.
pub fn assert_disjoint(groups: &BTreeMap<String, Vec<String>>) -> Result<()> {
    let names: Vec<&String> = groups.keys().collect();
    for (position, left) in names.iter().enumerate() {
        let left_set: BTreeSet<&str> = groups[*left].iter().map(String::as_str).collect();
        for right in &names[position + 1..] {
            let right_set: BTreeSet<&str> = groups[*right].iter().map(String::as_str).collect();
            let shared: Vec<String> = left_set
                .intersection(&right_set)
                .map(|item| (*item).to_owned())
                .collect();
            if !shared.is_empty() {
                return Err(VerificationError::Integrity(format!(
                    "paper leakage between {left} and {right}: {}",
                    py_string_list_repr(&shared)
                )));
            }
        }
    }
    Ok(())
}

fn name_forms(name: &str) -> Result<Vec<String>> {
    let key = unicode::author_key(name);
    let parts: Vec<&str> = key.split(' ').filter(|part| !part.is_empty()).collect();
    if parts.len() < 2 {
        return Err(VerificationError::Integrity(
            "incomplete normalized first author".to_owned(),
        ));
    }
    let first = parts[0];
    let last = parts[parts.len() - 1];
    let initials: Vec<String> = parts[..parts.len() - 1]
        .iter()
        .filter_map(|part| part.chars().next().map(|character| character.to_string()))
        .collect();
    let first_initial = first
        .chars()
        .next()
        .map_or(String::new(), |c| c.to_string());
    Ok(vec![
        parts.join(" "),
        format!("{first} {last}"),
        format!("{first_initial} {last}"),
        format!("{} {last}", initials.join(" ")),
        format!("{last} {first}"),
    ])
}

fn mention(forms: &mut BTreeMap<String, Vec<String>>, name: &str, padded: &str) -> Result<bool> {
    if !forms.contains_key(name) {
        forms.insert(name.to_owned(), name_forms(name)?);
    }
    let Some(candidates) = forms.get(name) else {
        return Ok(false);
    };
    Ok(candidates
        .iter()
        .any(|form| padded.contains(&format!(" {form} "))))
}

fn hedge(correct: bool, others: &[String], what: &str, expected: &str) -> (f64, String) {
    if !correct {
        let found = if others.is_empty() {
            String::new()
        } else {
            format!(
                " (response named {})",
                py_string_list_repr(&others[..others.len().min(3)])
            )
        };
        return (
            0.0,
            format!(
                "wrong or missing {what}; expected {}{found}",
                py_string_repr(expected)
            ),
        );
    }
    if !others.is_empty() {
        return (
            0.0,
            format!(
                "correct {what} hedged with others {}",
                py_string_list_repr(&others[..others.len().min(3)])
            ),
        );
    }
    (1.0, format!("correct {what}"))
}

/// Grade one response, returning binary correctness and a diagnostic note.
pub fn grade(task: &Value, output: &str, universe: &[Paper]) -> Result<(f64, String)> {
    let mut forms = BTreeMap::new();
    grade_with_forms(task, output, universe, &mut forms)
}

pub(crate) fn grade_with_forms(
    task: &Value,
    output: &str,
    universe: &[Paper],
    forms: &mut BTreeMap<String, Vec<String>>,
) -> Result<(f64, String)> {
    if output.trim().is_empty() {
        return Ok((0.0, "empty response".to_owned()));
    }
    let object = task
        .as_object()
        .ok_or_else(|| VerificationError::Integrity("invalid task".to_owned()))?;
    let kind = object
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| VerificationError::Integrity("invalid task kind".to_owned()))?;
    let expected = object
        .get("answer")
        .and_then(Value::as_str)
        .ok_or_else(|| VerificationError::Integrity("invalid task answer".to_owned()))?;
    match kind {
        "arxiv-id" => {
            let ids = id_matches(output);
            let correct = ids.contains(expected);
            let mut others: Vec<String> = ids
                .into_iter()
                .filter(|item| item.as_str() != expected)
                .collect();
            others.sort();
            Ok(hedge(correct, &others, "arXiv id", expected))
        }
        "year" => {
            let years = year_matches(output);
            let correct = years.contains(expected);
            let mut others: Vec<String> = years
                .into_iter()
                .filter(|item| item.as_str() != expected)
                .collect();
            others.sort();
            Ok(hedge(correct, &others, "year", expected))
        }
        "title" => {
            let want = title_key(expected);
            let ok = !want.is_empty() && want == title_key(output);
            Ok(hedge(ok, &[], "title", expected))
        }
        "first-author" => {
            let padded = format!(" {} ", unicode::author_key(output));
            let paper_id = object
                .get("paper")
                .and_then(Value::as_str)
                .ok_or_else(|| VerificationError::Integrity("invalid task paper".to_owned()))?;
            let expected_key = unicode::author_key(expected);
            let mut extra = Vec::new();
            for paper in universe {
                if paper.arxiv_id == paper_id {
                    continue;
                }
                if mention(forms, &paper.first_author, &padded)?
                    && unicode::author_key(&paper.first_author) != expected_key
                {
                    extra.push(paper.first_author.clone());
                }
            }
            let correct = mention(forms, expected, &padded)?;
            Ok(hedge(correct, &extra, "first author", expected))
        }
        _ => Err(VerificationError::Integrity(format!(
            "unknown kind {}",
            py_string_repr(kind)
        ))),
    }
}

/// Convert papers into JSON objects.
pub fn papers_json(papers: &[Paper]) -> Vec<Value> {
    papers
        .iter()
        .map(|paper| {
            json!({
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "first_author": paper.first_author,
                "year": paper.year,
            })
        })
        .collect()
}

fn is_digit(byte: u8) -> bool {
    byte.is_ascii_digit()
}

fn lookahead_ok(bytes: &[u8], index: usize) -> bool {
    if bytes.get(index).is_some_and(|byte| is_digit(*byte)) {
        return false;
    }
    if bytes.get(index) == Some(&b'.') && bytes.get(index + 1).is_some_and(|byte| is_digit(*byte)) {
        return false;
    }
    true
}

struct IdMatch {
    capture: String,
    full_end: usize,
}

fn match_id_at(bytes: &[u8], start: usize) -> Option<IdMatch> {
    static FIVE_FRACTIONS: [usize; 2] = [5, 4];
    static FOUR_FRACTIONS: [usize; 1] = [4];
    if start > 0 && is_digit(bytes[start - 1]) {
        return None;
    }
    if start >= 2 && is_digit(bytes[start - 2]) && bytes[start - 1] == b'.' {
        return None;
    }
    if start + 6 > bytes.len() || !bytes[start..start + 4].iter().all(|b| is_digit(*b)) {
        return None;
    }
    if bytes[start + 4] != b'.' || !is_digit(bytes[start + 5]) {
        return None;
    }
    let digits_start = start + 5;
    let mut run = 0_usize;
    while bytes
        .get(digits_start + run)
        .is_some_and(|byte| is_digit(*byte))
    {
        run += 1;
    }
    if run < 4 {
        return None;
    }
    let fractions: &[usize] = if run >= 5 {
        &FIVE_FRACTIONS
    } else {
        &FOUR_FRACTIONS
    };
    for &fraction_len in fractions {
        let digits_end = digits_start + fraction_len;
        if bytes.get(digits_end) == Some(&b'v')
            && bytes
                .get(digits_end + 1)
                .is_some_and(|byte| is_digit(*byte))
        {
            let mut suffix_end = digits_end + 1;
            while bytes.get(suffix_end).is_some_and(|byte| is_digit(*byte)) {
                suffix_end += 1;
            }
            if lookahead_ok(bytes, suffix_end) {
                return Some(IdMatch {
                    capture: String::from_utf8_lossy(&bytes[start..digits_end]).into_owned(),
                    full_end: suffix_end,
                });
            }
        }
        if lookahead_ok(bytes, digits_end) {
            return Some(IdMatch {
                capture: String::from_utf8_lossy(&bytes[start..digits_end]).into_owned(),
                full_end: digits_end,
            });
        }
    }
    None
}

fn id_matches(output: &str) -> BTreeSet<String> {
    let bytes = output.as_bytes();
    let mut found = BTreeSet::new();
    let mut index = 0;
    while index < bytes.len() {
        if let Some(found_match) = match_id_at(bytes, index) {
            found.insert(found_match.capture);
            index = found_match.full_end.max(index + 1);
        } else {
            index += 1;
        }
    }
    found
}

fn replace_ids_with_space(output: &str) -> String {
    let bytes = output.as_bytes();
    let mut sanitized = String::with_capacity(output.len());
    let mut index = 0;
    let mut copied = 0;
    while index < bytes.len() {
        if let Some(found_match) = match_id_at(bytes, index) {
            sanitized.push_str(&output[copied..index]);
            sanitized.push(' ');
            index = found_match.full_end.max(index + 1);
            copied = index;
        } else {
            index += 1;
        }
    }
    sanitized.push_str(&output[copied..]);
    sanitized
}

fn year_matches(output: &str) -> BTreeSet<String> {
    let sanitized = replace_ids_with_space(output);
    let bytes = sanitized.as_bytes();
    let mut found = BTreeSet::new();
    let mut index = 0;
    while index + 4 <= bytes.len() {
        let preceding_digit = index > 0 && is_digit(bytes[index - 1]);
        let prefix_ok = bytes[index] == b'1' && bytes[index + 1] == b'9'
            || bytes[index] == b'2' && bytes[index + 1] == b'0';
        let digits_ok = bytes[index..index + 4].iter().all(|byte| is_digit(*byte));
        let trailing_ok = !bytes.get(index + 4).is_some_and(|byte| is_digit(*byte));
        if !preceding_digit && prefix_ok && digits_ok && trailing_ok {
            if let Some(year) = sanitized.get(index..index + 4) {
                found.insert(year.to_owned());
            }
            index += 4;
        } else {
            index += 1;
        }
    }
    found
}

#[derive(Debug)]
struct Element {
    ns: String,
    local: String,
    text: String,
    children: Vec<Element>,
}

impl Element {
    fn first_child(&self, ns: &str, local: &str) -> Option<&Element> {
        self.children
            .iter()
            .find(|child| child.ns == ns && child.local == local)
    }

    fn text_content(&self) -> String {
        self.text.clone()
    }
}

struct XmlParser<'a> {
    source: &'a str,
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn remaining(&self) -> &'a str {
        self.source.get(self.pos..).unwrap_or("")
    }

    fn parse_error<T>(message: &str) -> Result<T> {
        Err(VerificationError::Integrity(format!(
            "invalid Atom XML: {message}"
        )))
    }

    fn skip_ws(&mut self) {
        while self
            .remaining()
            .chars()
            .next()
            .is_some_and(char::is_whitespace)
        {
            if let Some(character) = self.remaining().chars().next() {
                self.pos += character.len_utf8();
            }
        }
    }

    fn skip_misc(&mut self) -> Result<()> {
        loop {
            self.skip_ws();
            if self.remaining().starts_with("<?") {
                self.skip_until("?>")?;
            } else if self.remaining().starts_with("<!--") {
                self.skip_until("-->")?;
            } else {
                return Ok(());
            }
        }
    }

    fn skip_until(&mut self, terminator: &str) -> Result<()> {
        let remaining = self.remaining();
        let Some(index) = remaining.find(terminator) else {
            return Self::parse_error("unterminated declaration");
        };
        self.pos += index + terminator.len();
        Ok(())
    }

    fn parse_name(&mut self) -> Result<String> {
        let mut length = 0;
        for character in self.remaining().chars() {
            let valid = if length == 0 {
                character.is_alphabetic() || matches!(character, '_' | ':')
            } else {
                character.is_alphanumeric() || matches!(character, '_' | ':' | '-' | '.')
            };
            if !valid {
                break;
            }
            length += character.len_utf8();
        }
        if length == 0 {
            return Self::parse_error("expected a name");
        }
        let name = self.remaining()[..length].to_owned();
        self.pos += length;
        Ok(name)
    }

    fn parse_element(&mut self, scope: &BTreeMap<String, String>, depth: usize) -> Result<Element> {
        if depth > MAX_XML_DEPTH {
            return Self::parse_error("nesting too deep");
        }
        if !self.remaining().starts_with('<') || self.remaining().starts_with("</") {
            return Self::parse_error("expected an element");
        }
        self.pos += 1;
        let raw_name = self.parse_name()?;
        let attributes = self.parse_attributes()?;
        let self_closing = self.remaining().starts_with("/>");
        if self_closing {
            self.pos += 2;
        } else if self.remaining().starts_with('>') {
            self.pos += 1;
        } else {
            return Self::parse_error("unterminated start tag");
        }
        let mut local_scope = scope.clone();
        for (name, value) in &attributes {
            if name == "xmlns" {
                local_scope.insert(String::new(), value.clone());
            } else if let Some(prefix) = name.strip_prefix("xmlns:") {
                local_scope.insert(prefix.to_owned(), value.clone());
            }
            if local_scope.len() > MAX_XML_NAMESPACE_BINDINGS {
                return Self::parse_error("too many namespace bindings");
            }
        }
        let (prefix, local) = split_qname(&raw_name)?;
        let ns = if prefix.is_empty() {
            local_scope.get("").cloned().unwrap_or_default()
        } else {
            local_scope.get(&prefix).cloned().ok_or_else(|| {
                VerificationError::Integrity("invalid Atom XML: unbound prefix".to_owned())
            })?
        };
        let mut element = Element {
            ns,
            local,
            text: String::new(),
            children: Vec::new(),
        };
        if self_closing {
            return Ok(element);
        }
        loop {
            if self.remaining().is_empty() {
                return Self::parse_error("unterminated element");
            }
            if self.remaining().starts_with("</") {
                self.pos += 2;
                let closing = self.parse_name()?;
                if closing != raw_name {
                    return Self::parse_error("mismatched closing tag");
                }
                self.skip_ws();
                if !self.remaining().starts_with('>') {
                    return Self::parse_error("unterminated closing tag");
                }
                self.pos += 1;
                return Ok(element);
            }
            if self.remaining().starts_with("<!--") {
                self.skip_until("-->")?;
                continue;
            }
            if self.remaining().starts_with("<![CDATA[") {
                self.pos += 9;
                let remaining = self.remaining();
                let Some(index) = remaining.find("]]>") else {
                    return Self::parse_error("unterminated CDATA");
                };
                if element.children.is_empty() {
                    element.text.push_str(&remaining[..index]);
                }
                self.pos += index + 3;
                continue;
            }
            if self.remaining().starts_with("<?") {
                self.skip_until("?>")?;
                continue;
            }
            if self.remaining().starts_with('<') {
                let child = self.parse_element(&local_scope, depth + 1)?;
                element.children.push(child);
                continue;
            }
            let remaining = self.remaining();
            let end = remaining.find('<').unwrap_or(remaining.len());
            let chunk = &remaining[..end];
            if element.children.is_empty() {
                element.text.push_str(&decode_entities(chunk)?);
            } else {
                let _ = decode_entities(chunk)?;
            }
            self.pos += end;
        }
    }

    fn parse_attributes(&mut self) -> Result<Vec<(String, String)>> {
        let mut attributes = Vec::new();
        let mut seen = BTreeSet::new();
        loop {
            self.skip_ws();
            if self.remaining().starts_with('>') || self.remaining().starts_with("/>") {
                return Ok(attributes);
            }
            if attributes.len() >= MAX_XML_ATTRIBUTES {
                return Self::parse_error("too many attributes");
            }
            let name = self.parse_name()?;
            self.skip_ws();
            if !self.remaining().starts_with('=') {
                return Self::parse_error("expected '='");
            }
            self.pos += 1;
            self.skip_ws();
            let Some(quote) = self.remaining().chars().next() else {
                return Self::parse_error("unterminated attribute");
            };
            if quote != '"' && quote != '\'' {
                return Self::parse_error("expected a quoted attribute");
            }
            self.pos += 1;
            let remaining = self.remaining();
            let Some(end) = remaining.find(quote) else {
                return Self::parse_error("unterminated attribute");
            };
            let raw_value = &remaining[..end];
            if raw_value.contains('<') {
                return Self::parse_error("invalid attribute");
            }
            let value = decode_entities(raw_value)?;
            self.pos += end + 1;
            if !seen.insert(name.clone()) {
                return Self::parse_error("duplicate attribute");
            }
            attributes.push((name, value));
        }
    }
}

fn decode_code_point(code: u32) -> Result<char> {
    let invalid = code == 0
        || (code < 0x20 && !matches!(code, 0x09 | 0x0a | 0x0d))
        || code == 0xfffe
        || code == 0xffff;
    if invalid {
        return Err(VerificationError::Integrity(
            "invalid Atom XML: bad character reference".to_owned(),
        ));
    }
    char::from_u32(code).ok_or_else(|| {
        VerificationError::Integrity("invalid Atom XML: bad character reference".to_owned())
    })
}

fn split_qname(name: &str) -> Result<(String, String)> {
    if let Some((prefix, local)) = name.split_once(':') {
        if prefix.is_empty() || local.is_empty() || local.contains(':') {
            return Err(VerificationError::Integrity(
                "invalid Atom XML: invalid qualified name".to_owned(),
            ));
        }
        Ok((prefix.to_owned(), local.to_owned()))
    } else {
        Ok((String::new(), name.to_owned()))
    }
}

fn decode_entities(text: &str) -> Result<String> {
    let mut output = String::with_capacity(text.len());
    let mut remaining = text;
    while let Some(index) = remaining.find('&') {
        output.push_str(&remaining[..index]);
        let after = &remaining[index + 1..];
        let Some(semicolon) = after.find(';') else {
            return Err(VerificationError::Integrity(
                "invalid Atom XML: unterminated entity".to_owned(),
            ));
        };
        let entity = &after[..semicolon];
        let decoded = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                let code = u32::from_str_radix(&entity[2..], 16).map_err(|_| {
                    VerificationError::Integrity(
                        "invalid Atom XML: bad character reference".to_owned(),
                    )
                })?;
                decode_code_point(code)?
            }
            _ if entity.starts_with('#') => {
                let code = entity[1..].parse::<u32>().map_err(|_| {
                    VerificationError::Integrity(
                        "invalid Atom XML: bad character reference".to_owned(),
                    )
                })?;
                decode_code_point(code)?
            }
            _ => {
                return Err(VerificationError::Integrity(
                    "invalid Atom XML: unknown entity".to_owned(),
                ));
            }
        };
        output.push(decoded);
        remaining = &after[semicolon + 1..];
    }
    output.push_str(remaining);
    Ok(output)
}
