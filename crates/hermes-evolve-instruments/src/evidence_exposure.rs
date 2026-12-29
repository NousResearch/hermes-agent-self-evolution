#![forbid(unsafe_code)]
//! Grade source rows exposed by first replies and later follow-up calls.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{InstrumentsError, Result};
use crate::value::{as_array, as_object, field, has_content, invalid, json_usize, keys_equal};

const MAX_REPLY_DEPTH: usize = 128;
const OUTCOMES: [Outcome; 6] = [
    Outcome::Right,
    Outcome::Partial,
    Outcome::Stale,
    Outcome::Missing,
    Outcome::Ambiguous,
    Outcome::Invalid,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    Right,
    Partial,
    Stale,
    Missing,
    Ambiguous,
    Invalid,
}

impl Outcome {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Right => "right",
            Self::Partial => "partial",
            Self::Stale => "stale",
            Self::Missing => "missing",
            Self::Ambiguous => "ambiguous",
            Self::Invalid => "invalid",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    First,
    Final,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Completion {
    First,
    Scroll,
    Other,
}

impl Completion {
    const fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Scroll => "scroll",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Debug)]
struct Source {
    session: String,
    text: String,
}

type Store = BTreeMap<String, Source>;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Span {
    source: String,
    text: String,
}

#[derive(Clone, Debug)]
struct Case {
    group: String,
    store: String,
    required: Vec<Vec<Span>>,
    stale: Vec<Span>,
    leakage: Vec<String>,
}

#[derive(Clone, Debug)]
struct Plan {
    stores: BTreeMap<String, Store>,
    cases: BTreeMap<String, Case>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Session {
    None,
    Text(String),
    Other(String),
}

#[derive(Clone, Debug)]
struct Found {
    session: Session,
    row: i128,
    text: String,
}

#[derive(Default)]
struct Walked {
    rows: Vec<Found>,
    snippets: Vec<Found>,
    loose: Vec<String>,
}

#[derive(Clone, Debug)]
struct CaseReport {
    first: Outcome,
    final_: Outcome,
    completed_by: Option<Completion>,
    conflicts: u64,
    failed_calls: u64,
    calls: u64,
    first_bytes: u64,
    total_bytes: u64,
}

impl CaseReport {
    fn stage(&self, stage: Stage) -> Outcome {
        match stage {
            Stage::First => self.first,
            Stage::Final => self.final_,
        }
    }

    fn to_value(&self) -> Value {
        let completed_by = self.completed_by.map_or(Value::Null, |completion| {
            Value::String(completion.as_str().to_owned())
        });
        json!({
            "first": self.first.as_str(),
            "final": self.final_.as_str(),
            "completed_by": completed_by,
            "conflicts": self.conflicts,
            "failed_calls": self.failed_calls,
            "calls": self.calls,
            "first_bytes": self.first_bytes,
            "total_bytes": self.total_bytes,
        })
    }
}

#[derive(Clone, Debug)]
struct ArmReport {
    cases: BTreeMap<String, CaseReport>,
    unstored: u64,
    first: BTreeMap<Outcome, u64>,
    final_: BTreeMap<Outcome, u64>,
    first_groups_right: u64,
    final_groups_right: u64,
    scroll_completed: u64,
    conflicts: u64,
    failed_calls: u64,
    calls: u64,
    first_bytes: u64,
    total_bytes: u64,
}

impl ArmReport {
    fn counts_to_value(counts: &BTreeMap<Outcome, u64>) -> Value {
        let mut output = Map::new();
        for outcome in OUTCOMES {
            output.insert(
                outcome.as_str().to_owned(),
                Value::from(counts.get(&outcome).copied().unwrap_or(0)),
            );
        }
        Value::Object(output)
    }

    fn to_value(&self) -> Value {
        let mut cases = Map::new();
        for (key, report) in &self.cases {
            cases.insert(key.clone(), report.to_value());
        }
        json!({
            "cases": Value::Object(cases),
            "unstored": self.unstored,
            "first": Self::counts_to_value(&self.first),
            "final": Self::counts_to_value(&self.final_),
            "first_groups_right": self.first_groups_right,
            "final_groups_right": self.final_groups_right,
            "scroll_completed": self.scroll_completed,
            "conflicts": self.conflicts,
            "failed_calls": self.failed_calls,
            "calls": self.calls,
            "first_bytes": self.first_bytes,
            "total_bytes": self.total_bytes,
        })
    }
}

fn exact_object<'a>(value: &'a Value, names: &[&str], why: &str) -> Result<&'a Map<String, Value>> {
    let object = as_object(value, why)?;
    if !keys_equal(object, names) {
        return invalid(why);
    }
    Ok(object)
}

fn count(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| {
        InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
    })
}

fn add(total: &mut u64, value: u64) -> Result<()> {
    *total = total.checked_add(value).ok_or_else(|| {
        InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
    })?;
    Ok(())
}

fn increment(total: &mut u64) -> Result<()> {
    add(total, 1)
}

fn python_int(value: &Value) -> Option<i128> {
    let Value::Number(number) = value else {
        return None;
    };
    number
        .as_i64()
        .map(i128::from)
        .or_else(|| number.as_u64().map(i128::from))
}

fn canonical_decomposition(character: char) -> Option<&'static str> {
    let tables = crate::unicode_tables::CANONICAL_DECOMPOSITIONS;
    let index = tables
        .binary_search_by_key(&character, |(source, _)| *source)
        .ok()?;
    tables.get(index).map(|(_, replacement)| *replacement)
}

fn decompose_character(character: char, output: &mut Vec<char>) {
    let code = u32::from(character);
    if (0xac00..0xd7a4).contains(&code) {
        let index = code - 0xac00;
        if let (Some(initial), Some(medial)) = (
            char::from_u32(0x1100 + index / 588),
            char::from_u32(0x1161 + (index % 588) / 28),
        ) {
            output.push(initial);
            output.push(medial);
        }
        let trailing = index % 28;
        if trailing != 0
            && let Some(character) = char::from_u32(0x11a7 + trailing)
        {
            output.push(character);
        }
    } else if let Some(replacement) = canonical_decomposition(character) {
        for character in replacement.chars() {
            decompose_character(character, output);
        }
    } else {
        output.push(character);
    }
}

fn combining_class(character: char) -> u8 {
    let code = u32::from(character);
    let ranges = crate::unicode_tables::COMBINING_CLASS_RANGES;
    let after = ranges.partition_point(|(start, _, _)| *start <= code);
    let Some(index) = after.checked_sub(1) else {
        return 0;
    };
    ranges
        .get(index)
        .filter(|(_, end, _)| code <= *end)
        .map_or(0, |(_, _, class)| *class)
}

fn compose_pair(starter: char, character: char) -> Option<char> {
    let first = u32::from(starter);
    let second = u32::from(character);
    if (0x1100..0x1113).contains(&first) && (0x1161..0x1176).contains(&second) {
        return char::from_u32(0xac00 + (first - 0x1100) * 588 + (second - 0x1161) * 28);
    }
    if (0xac00..0xd7a4).contains(&first)
        && (first - 0xac00).is_multiple_of(28)
        && (0x11a8..0x11c3).contains(&second)
    {
        return char::from_u32(first + second - 0x11a7);
    }
    let compositions = crate::unicode_tables::CANONICAL_COMPOSITIONS;
    let index = compositions
        .binary_search_by_key(&(starter, character), |(left, right, _)| (*left, *right))
        .ok()?;
    compositions.get(index).map(|(_, _, composed)| *composed)
}

fn nfc(text: &str) -> String {
    let mut decomposed = Vec::with_capacity(text.chars().count());
    for character in text.chars() {
        decompose_character(character, &mut decomposed);
    }
    for index in 1..decomposed.len() {
        let class = combining_class(decomposed[index]);
        if class == 0 {
            continue;
        }
        let mut cursor = index;
        while cursor > 0 {
            let previous = combining_class(decomposed[cursor - 1]);
            if previous == 0 || previous <= class {
                break;
            }
            decomposed.swap(cursor - 1, cursor);
            cursor -= 1;
        }
    }
    let mut output: Vec<char> = Vec::with_capacity(decomposed.len());
    let mut starter = 0_usize;
    let mut previous_class = 0_u8;
    for character in decomposed {
        let class = combining_class(character);
        if let Some(current_starter) = output.get(starter).copied()
            && (previous_class == 0 || previous_class < class)
            && let Some(composed) = compose_pair(current_starter, character)
        {
            output[starter] = composed;
            continue;
        }
        if class == 0 {
            starter = output.len();
        }
        output.push(character);
        previous_class = class;
    }
    output.into_iter().collect()
}

fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

fn norm(text: &str) -> String {
    nfc(text)
        .split(is_python_whitespace)
        .filter(|piece| !piece.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn casefold(text: &str) -> String {
    let mappings = crate::unicode_tables::CASE_FOLD_MAPPINGS;
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        if let Ok(index) = mappings.binary_search_by_key(&character, |(source, _)| *source)
            && let Some((_, replacement)) = mappings.get(index)
        {
            output.push_str(replacement);
        } else {
            output.push(character);
        }
    }
    output
}

fn is_unicode_decimal_digit(character: char) -> bool {
    let code = u32::from(character);
    let ranges = crate::unicode_tables::UNICODE_DECIMAL_DIGIT_RANGES;
    let after = ranges.partition_point(|(start, _)| *start <= code);
    after
        .checked_sub(1)
        .and_then(|index| ranges.get(index))
        .is_some_and(|(_, end)| code <= *end)
}

fn cut_marker(text: &str) -> Option<usize> {
    const PREFIX: &str = "[\u{2026} ";
    const SUFFIX: &str = " chars omitted \u{2026}]";
    let rest = text.strip_prefix(PREFIX)?;
    let digits = rest
        .char_indices()
        .find(|(_, character)| !is_unicode_decimal_digit(*character) && *character != ',')
        .map_or(rest.len(), |(index, _)| index);
    if digits == 0 {
        return None;
    }
    rest[digits..]
        .starts_with(SUFFIX)
        .then_some(PREFIX.len() + digits + SUFFIX.len())
}

fn split_pieces(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut start = 0_usize;
    let mut cursor = 0_usize;
    while cursor < text.len() {
        let tail = &text[cursor..];
        let cut = if tail.starts_with('[') {
            cut_marker(tail)
        } else if tail.starts_with("\u{2026}") {
            Some('\u{2026}'.len_utf8())
        } else if tail.starts_with("...") {
            Some(3)
        } else {
            None
        };
        if let Some(length) = cut {
            pieces.push(norm(&text[start..cursor]));
            cursor += length;
            start = cursor;
        } else {
            cursor += tail.chars().next().map_or(1, char::len_utf8);
        }
    }
    pieces.push(norm(&text[start..]));
    pieces
}

fn pieces(text: &str, source: &str) -> Option<Vec<String>> {
    let whole = norm(text);
    if whole == source {
        return Some(vec![whole]);
    }
    let parts = split_pieces(text);
    let first = parts.first()?;
    let last = parts.last()?;
    if parts.len() < 2 || !source.starts_with(first) || !source.ends_with(last) {
        return None;
    }
    let mut at = 0_usize;
    for part in &parts[..parts.len() - 1] {
        at = source.get(at..)?.find(part).map(|found| at + found)?;
        at += part.len();
    }
    let suffix = source.len().checked_sub(last.len())?;
    (suffix >= at).then(|| parts.into_iter().filter(|part| !part.is_empty()).collect())
}

fn is_word(character: char) -> bool {
    crate::unicode_tables::is_python_word(character)
}

fn cuts_word_or_number(text: &str, before: &str, after: &str) -> bool {
    let starts_alnum = text
        .chars()
        .next()
        .is_some_and(crate::unicode_tables::is_python_alnum);
    let ends_alnum = text
        .chars()
        .next_back()
        .is_some_and(crate::unicode_tables::is_python_alnum);
    let mut before_chars = before.chars().rev();
    let before_last = before_chars.next();
    let before_penultimate = before_chars.next();
    let bad_before = before_last.is_some_and(is_word)
        || matches!((before_penultimate, before_last), (Some(left), Some('.' | ',')) if is_unicode_decimal_digit(left));
    let mut after_chars = after.chars();
    let after_first = after_chars.next();
    let after_second = after_chars.next();
    let bad_after = after_first.is_some_and(is_word)
        || matches!((after_first, after_second), (Some('.' | ','), Some(right)) if is_unicode_decimal_digit(right));
    (starts_alnum && bad_before) || (ends_alnum && bad_after)
}

fn span(item: &Value, store: &Store) -> Result<Span> {
    let item = exact_object(
        item,
        &["source", "text"],
        "expected evidence source and text",
    )?;
    let source_key = field(item, "source", "unknown evidence source")?
        .as_str()
        .ok_or_else(|| InstrumentsError::Value("unknown evidence source".to_owned()))?;
    let Some(source) = store.get(source_key) else {
        return invalid("unknown evidence source");
    };
    let raw_text = field(item, "text", "unknown evidence source")?
        .as_str()
        .ok_or_else(|| InstrumentsError::Value("unknown evidence source".to_owned()))?;
    let text = norm(raw_text);
    if text.is_empty() {
        return invalid("evidence is not in its source");
    }
    let Some(at) = source.text.find(&text) else {
        return invalid("evidence is not in its source");
    };
    let next = at + text.chars().next().map_or(1, char::len_utf8);
    if source
        .text
        .get(next..)
        .is_some_and(|remaining| remaining.contains(&text))
    {
        return invalid("evidence repeats inside its source");
    }
    let after = at + text.len();
    let before = source.text.get(..at).unwrap_or_default();
    let after = source.text.get(after..).unwrap_or_default();
    if cuts_word_or_number(&text, before, after) {
        return invalid("evidence cuts a word or number");
    }
    Ok(Span {
        source: source_key.to_owned(),
        text,
    })
}

fn check_leakage_text(text: &str, phrases: &[String]) -> Result<()> {
    let text = casefold(&norm(text));
    if phrases.iter().any(|phrase| text.contains(phrase)) {
        return invalid("evidence appears in a question or call");
    }
    Ok(())
}

fn no_answer(value: &Value, phrases: &[String], depth: usize) -> Result<()> {
    if depth > MAX_REPLY_DEPTH {
        return invalid("input is nested too deeply");
    }
    match value {
        Value::String(text) => check_leakage_text(text, phrases),
        Value::Object(object) => {
            for (key, item) in object {
                check_leakage_text(key, phrases)?;
                no_answer(item, phrases, depth + 1)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                no_answer(item, phrases, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn load_plan(plan: &Value) -> Result<Plan> {
    let plan = exact_object(plan, &["stores", "cases"], "expected stores and cases")?;
    let cases_value = field(plan, "cases", "expected stores and cases")?;
    let case_values = cases_value.as_array().ok_or_else(|| {
        InstrumentsError::Value("expected stores and a nonempty case list".to_owned())
    })?;
    if case_values.is_empty() {
        return invalid("expected stores and a nonempty case list");
    }
    let mut stores = BTreeMap::new();
    let source_stores = field(plan, "stores", "expected stores and a nonempty case list")?
        .as_object()
        .ok_or_else(|| {
            InstrumentsError::Value("expected stores and a nonempty case list".to_owned())
        })?;
    for (name, sources) in source_stores {
        let Some(sources) = sources.as_object().filter(|sources| !sources.is_empty()) else {
            return invalid("expected a nonempty store");
        };
        let mut store = Store::new();
        for (key, row) in sources {
            let row = exact_object(
                row,
                &["session", "text"],
                "expected source session and text",
            )?;
            let session = field(row, "session", "expected source session and text")?
                .as_str()
                .ok_or_else(|| {
                    InstrumentsError::Value("expected source session and nonempty text".to_owned())
                })?;
            let text = field(row, "text", "expected source session and text")?
                .as_str()
                .filter(|text| has_content(text))
                .ok_or_else(|| {
                    InstrumentsError::Value("expected source session and nonempty text".to_owned())
                })?;
            store.insert(
                key.clone(),
                Source {
                    session: session.to_owned(),
                    text: norm(text),
                },
            );
        }
        stores.insert(name.clone(), store);
    }
    let mut cases = BTreeMap::new();
    for case in case_values {
        let case = exact_object(
            case,
            &["id", "group", "store", "question", "required", "stale"],
            "invalid case fields",
        )?;
        let mut strings = BTreeMap::new();
        for key in ["id", "group", "store", "question"] {
            let text = field(case, key, "invalid case fields")?
                .as_str()
                .filter(|text| !text.is_empty())
                .ok_or_else(|| {
                    InstrumentsError::Value("invalid, duplicate or unbound case".to_owned())
                })?;
            strings.insert(key, text);
        }
        let id = strings.get("id").copied().unwrap_or_default();
        let store_name = strings.get("store").copied().unwrap_or_default();
        let group = strings.get("group").copied().unwrap_or_default();
        if cases.contains_key(id) || !stores.contains_key(store_name) {
            return invalid("invalid, duplicate or unbound case");
        }
        let store = stores.get(store_name).ok_or_else(|| {
            InstrumentsError::Value("invalid, duplicate or unbound case".to_owned())
        })?;
        let required_values = as_array(
            field(case, "required", "expected nonempty evidence groups")?,
            "expected nonempty evidence groups and a stale list",
        )?;
        let stale_values = as_array(
            field(
                case,
                "stale",
                "expected nonempty evidence groups and a stale list",
            )?,
            "expected nonempty evidence groups and a stale list",
        )?;
        if required_values.is_empty()
            || required_values
                .iter()
                .any(|group| group.as_array().is_none_or(Vec::is_empty))
        {
            return invalid("expected nonempty evidence groups and a stale list");
        }
        let mut required = Vec::with_capacity(required_values.len());
        for group in required_values {
            let mut spans = Vec::new();
            for item in as_array(group, "expected nonempty evidence groups and a stale list")? {
                spans.push(span(item, store)?);
            }
            required.push(spans);
        }
        let mut stale = Vec::with_capacity(stale_values.len());
        for item in stale_values {
            stale.push(span(item, store)?);
        }
        let required_spans: BTreeSet<Span> = required.iter().flatten().cloned().collect();
        if stale.iter().any(|item| required_spans.contains(item)) {
            return invalid("evidence is both required and stale");
        }
        let leakage = required
            .iter()
            .flatten()
            .chain(stale.iter())
            .map(|item| casefold(&item.text))
            .collect();
        let loaded = Case {
            group: group.to_owned(),
            store: store_name.to_owned(),
            required,
            stale,
            leakage,
        };
        no_answer(
            field(case, "question", "invalid case fields")?,
            &loaded.leakage,
            0,
        )?;
        cases.insert(id.to_owned(), loaded);
    }
    Ok(Plan { stores, cases })
}

fn found_session(value: Option<&Value>, inherited: &Session) -> Result<Session> {
    match value {
        None => Ok(inherited.clone()),
        Some(Value::Null) => Ok(Session::None),
        Some(Value::String(text)) => Ok(Session::Text(text.clone())),
        Some(Value::Bool(_) | Value::Number(_)) => Ok(Session::Other(
            value.map_or_else(String::new, Value::to_string),
        )),
        Some(Value::Array(_) | Value::Object(_)) => invalid("expected scalar session identifiers"),
    }
}

fn walk(node: &Value, inherited: &Session, depth: usize, output: &mut Walked) -> Result<()> {
    if depth > MAX_REPLY_DEPTH {
        return invalid("reply is nested too deeply");
    }
    match node {
        Value::String(text) => output.loose.push(norm(text)),
        Value::Array(items) => {
            for item in items {
                walk(item, inherited, depth + 1, output)?;
            }
        }
        Value::Object(object) => {
            let session = found_session(object.get("session_id"), inherited)?;
            let mut own = BTreeSet::new();
            if let (Some(row), Some(content)) = (
                object.get("id").and_then(python_int),
                object.get("content").and_then(Value::as_str),
            ) {
                output.rows.push(Found {
                    session: session.clone(),
                    row,
                    text: content.to_owned(),
                });
                own.insert("content");
            }
            if let (Some(row), Some(snippet)) = (
                object.get("match_message_id").and_then(python_int),
                object.get("snippet").and_then(Value::as_str),
            ) {
                output.snippets.push(Found {
                    session: session.clone(),
                    row,
                    text: snippet.replace(">>>", "").replace("<<<", ""),
                });
                own.insert("snippet");
            }
            for (key, item) in object {
                if !own.contains(key.as_str()) {
                    walk(item, &session, depth + 1, output)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn credited(bound: &BTreeMap<String, Vec<String>>, item: &Span) -> bool {
    bound
        .get(&item.source)
        .is_some_and(|pieces| pieces.iter().any(|piece| piece.contains(&item.text)))
}

fn outcome(
    case: &Case,
    bound: &BTreeMap<String, Vec<String>>,
    loose: &[String],
    conflicts: u64,
) -> Outcome {
    if conflicts != 0 {
        return Outcome::Invalid;
    }
    let hits: Vec<bool> = case
        .required
        .iter()
        .map(|group| group.iter().any(|item| credited(bound, item)))
        .collect();
    if hits.iter().all(|hit| *hit) {
        return Outcome::Right;
    }
    let ambiguous = case.required.iter().zip(&hits).any(|(group, hit)| {
        !*hit
            && group.iter().any(|item| {
                loose
                    .iter()
                    .chain(bound.values().flatten())
                    .any(|shown| shown.contains(&item.text))
            })
    });
    if ambiguous {
        return Outcome::Ambiguous;
    }
    if hits.iter().any(|hit| *hit) {
        return Outcome::Partial;
    }
    if case.stale.iter().any(|item| credited(bound, item)) {
        Outcome::Stale
    } else {
        Outcome::Missing
    }
}

fn same_session(left: Option<&str>, right: &Session) -> bool {
    match (left, right) {
        (None, Session::None) => true,
        (Some(left), Session::Text(right)) => left == right,
        _ => false,
    }
}

fn grade_case(
    case: &Case,
    store: &Store,
    by_row: &BTreeMap<i128, String>,
    calls: &Value,
) -> Result<CaseReport> {
    let calls = as_array(calls, "expected at least one call per case")?;
    if calls.is_empty() {
        return invalid("expected at least one call per case");
    }
    let mut bound: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut loose = Vec::new();
    let mut conflicts = 0_u64;
    let mut failed = 0_u64;
    let mut sizes = Vec::with_capacity(calls.len());
    let mut stages = Vec::with_capacity(calls.len());
    let mut delivered = BTreeSet::new();
    let mut sessions = BTreeSet::new();
    for (number, call) in calls.iter().enumerate() {
        let call = exact_object(
            call,
            &["args", "reply"],
            "expected call arguments and raw reply",
        )?;
        let args = as_object(
            field(call, "args", "expected call arguments and raw reply")?,
            "expected call arguments and raw reply",
        )?;
        let raw = field(call, "reply", "expected call arguments and raw reply")?
            .as_str()
            .ok_or_else(|| {
                InstrumentsError::Value("expected call arguments and raw reply".to_owned())
            })?;
        no_answer(&Value::Object(args.clone()), &case.leakage, 0)?;
        let target_value = args.get("session_id");
        let anchor_value = args.get("around_message_id");
        let target_present = target_value.is_some_and(|value| !value.is_null());
        let anchor_present = anchor_value.is_some_and(|value| !value.is_null());
        if number == 0 && (target_present || anchor_present) {
            return invalid("first call names a session or row");
        }
        let target = match target_value {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.as_str()),
            Some(_) => return invalid("follow-up session was never delivered"),
        };
        if target.is_some_and(|target| !sessions.contains(&Session::Text(target.to_owned()))) {
            return invalid("follow-up session was never delivered");
        }
        if anchor_present {
            let anchor = anchor_value.and_then(python_int);
            let valid = anchor.is_some_and(|anchor| {
                delivered.iter().any(|(session, row): &(Session, i128)| {
                    *row == anchor && same_session(target, session)
                })
            });
            if !valid {
                return invalid("follow-up row was never delivered");
            }
        }
        sizes.push(count(raw.len())?);
        let reply: Value = serde_json::from_str(raw)
            .map_err(|_| InstrumentsError::Value("invalid JSON reply".to_owned()))?;
        let mut walked = Walked::default();
        walk(&reply, &Session::None, 0, &mut walked)?;
        let reply = as_object(&reply, "expected a JSON object reply")?;
        if reply.get("success").and_then(Value::as_bool) != Some(true) {
            increment(&mut failed)?;
        } else if reply.get("mode").and_then(Value::as_str) == Some("browse") {
            let results = match reply.get("results") {
                Some(results) => as_array(results, "expected browse results")?,
                None => &[],
            };
            for item in results {
                if let Some(session) = item
                    .as_object()
                    .and_then(|item| item.get("session_id"))
                    .and_then(Value::as_str)
                {
                    sessions.insert(Session::Text(session.to_owned()));
                }
            }
        }
        loose.append(&mut walked.loose);
        for (found, snippet) in [(&walked.rows, false), (&walked.snippets, true)] {
            for found in found {
                sessions.insert(found.session.clone());
                delivered.insert((found.session.clone(), found.row));
                let mut accepted = None;
                if let Some(source_key) = by_row.get(&found.row)
                    && let Some(source) = store.get(source_key)
                    && same_session(Some(&source.session), &found.session)
                {
                    accepted = pieces(&found.text, &source.text).map(|pieces| (source_key, pieces));
                }
                if let Some((source_key, accepted)) = accepted {
                    bound
                        .entry(source_key.to_owned())
                        .or_default()
                        .extend(accepted);
                } else if snippet {
                    loose.push(norm(&found.text));
                } else {
                    increment(&mut conflicts)?;
                }
            }
        }
        stages.push(outcome(case, &bound, &loose, conflicts));
    }
    let first = stages
        .first()
        .copied()
        .ok_or_else(|| InstrumentsError::Value("expected at least one call per case".to_owned()))?;
    let final_ = stages
        .last()
        .copied()
        .ok_or_else(|| InstrumentsError::Value("expected at least one call per case".to_owned()))?;
    let done = stages.iter().position(|stage| *stage == Outcome::Right);
    let completed_by = match done {
        None => None,
        Some(0) => Some(Completion::First),
        Some(index) => {
            let scroll = calls
                .get(index)
                .and_then(Value::as_object)
                .and_then(|call| call.get("args"))
                .and_then(Value::as_object)
                .and_then(|args| args.get("around_message_id"))
                .is_some_and(|anchor| !anchor.is_null());
            Some(if scroll {
                Completion::Scroll
            } else {
                Completion::Other
            })
        }
    };
    let total_bytes = sizes
        .iter()
        .try_fold(0_u64, |total, size| total.checked_add(*size))
        .ok_or_else(|| {
            InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
        })?;
    Ok(CaseReport {
        first,
        final_,
        completed_by,
        conflicts,
        failed_calls: failed,
        calls: count(calls.len())?,
        first_bytes: sizes.first().copied().ok_or_else(|| {
            InstrumentsError::Value("expected at least one call per case".to_owned())
        })?,
        total_bytes,
    })
}

fn groups_right(plan: &Plan, per: &BTreeMap<String, CaseReport>, stage: Stage) -> Result<u64> {
    let all: BTreeSet<&str> = plan
        .cases
        .values()
        .map(|case| case.group.as_str())
        .collect();
    let bad: BTreeSet<&str> = per
        .iter()
        .filter(|(_, report)| report.stage(stage) != Outcome::Right)
        .filter_map(|(key, _)| plan.cases.get(key).map(|case| case.group.as_str()))
        .collect();
    count(all.len().saturating_sub(bad.len()))
}

fn finish_arm(
    plan: &Plan,
    cases: BTreeMap<String, CaseReport>,
    unstored: u64,
) -> Result<ArmReport> {
    let mut first: BTreeMap<Outcome, u64> =
        OUTCOMES.iter().map(|outcome| (*outcome, 0_u64)).collect();
    let mut final_: BTreeMap<Outcome, u64> =
        OUTCOMES.iter().map(|outcome| (*outcome, 0_u64)).collect();
    let mut scroll_completed = 0_u64;
    let mut conflicts = 0_u64;
    let mut failed_calls = 0_u64;
    let mut calls = 0_u64;
    let mut first_bytes = 0_u64;
    let mut total_bytes = 0_u64;
    for report in cases.values() {
        let first_count = first.entry(report.first).or_insert(0);
        increment(first_count)?;
        let final_count = final_.entry(report.final_).or_insert(0);
        increment(final_count)?;
        if report.completed_by == Some(Completion::Scroll) {
            increment(&mut scroll_completed)?;
        }
        add(&mut conflicts, report.conflicts)?;
        add(&mut failed_calls, report.failed_calls)?;
        add(&mut calls, report.calls)?;
        add(&mut first_bytes, report.first_bytes)?;
        add(&mut total_bytes, report.total_bytes)?;
    }
    Ok(ArmReport {
        first_groups_right: groups_right(plan, &cases, Stage::First)?,
        final_groups_right: groups_right(plan, &cases, Stage::Final)?,
        cases,
        unstored,
        first,
        final_,
        scroll_completed,
        conflicts,
        failed_calls,
        calls,
        first_bytes,
        total_bytes,
    })
}

fn grade_arm(plan: &Plan, arm: &Value) -> Result<ArmReport> {
    let arm = exact_object(arm, &["rows", "calls"], "expected stored rows and calls")?;
    let rows = as_object(
        field(arm, "rows", "store roster mismatch")?,
        "store roster mismatch",
    )?;
    if rows.len() != plan.stores.len() || !rows.keys().all(|key| plan.stores.contains_key(key)) {
        return invalid("store roster mismatch");
    }
    let calls = as_object(
        field(arm, "calls", "case roster mismatch")?,
        "case roster mismatch",
    )?;
    let call_roster_matches =
        calls.len() == plan.cases.len() && calls.keys().all(|key| plan.cases.contains_key(key));
    if !call_roster_matches {
        return invalid("case roster mismatch");
    }
    let mut by_store = BTreeMap::new();
    let mut unstored = 0_u64;
    for (name, store) in &plan.stores {
        let ids = as_object(
            rows.get(name).unwrap_or(&Value::Null),
            "row IDs must be distinct integers for known sources",
        )?;
        let valid = ids.keys().all(|key| store.contains_key(key))
            && ids.values().all(|value| python_int(value).is_some());
        if !valid {
            return invalid("row IDs must be distinct integers for known sources");
        }
        let mut by_row = BTreeMap::new();
        let mut unique = BTreeSet::new();
        for (source, value) in ids {
            let row = python_int(value).ok_or_else(|| {
                InstrumentsError::Value(
                    "row IDs must be distinct integers for known sources".to_owned(),
                )
            })?;
            if !unique.insert(row) {
                return invalid("row IDs must be distinct integers for known sources");
            }
            by_row.insert(row, source.clone());
        }
        let missing = store.len().checked_sub(ids.len()).ok_or_else(|| {
            InstrumentsError::Value(
                "row IDs must be distinct integers for known sources".to_owned(),
            )
        })?;
        add(&mut unstored, count(missing)?)?;
        by_store.insert(name.clone(), by_row);
    }
    let mut per = BTreeMap::new();
    for (key, case) in &plan.cases {
        let store = plan.stores.get(&case.store).ok_or_else(|| {
            InstrumentsError::Value("invalid, duplicate or unbound case".to_owned())
        })?;
        let by_row = by_store.get(&case.store).ok_or_else(|| {
            InstrumentsError::Value("invalid, duplicate or unbound case".to_owned())
        })?;
        let report = grade_case(case, store, by_row, calls.get(key).unwrap_or(&Value::Null))?;
        per.insert(key.clone(), report);
    }
    finish_arm(plan, per, unstored)
}

fn first_reply<'a>(arm: &'a Value, key: &str, message: &str) -> Result<&'a str> {
    as_object(arm, message)?
        .get("calls")
        .and_then(Value::as_object)
        .and_then(|calls| calls.get(key))
        .and_then(Value::as_array)
        .and_then(|calls| calls.first())
        .and_then(Value::as_object)
        .and_then(|call| call.get("reply"))
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))
}

fn paired_stage(control: &ArmReport, candidate: &ArmReport, stage: Stage) -> (Value, bool) {
    let right = |arm: &ArmReport| {
        arm.cases
            .iter()
            .filter(|(_, report)| report.stage(stage) == Outcome::Right)
            .map(|(key, _)| key.clone())
            .collect::<BTreeSet<String>>()
    };
    let control_right = right(control);
    let candidate_right = right(candidate);
    let gained: Vec<String> = candidate_right
        .difference(&control_right)
        .cloned()
        .collect();
    let lost: Vec<String> = control_right
        .difference(&candidate_right)
        .cloned()
        .collect();
    let held = !lost.is_empty();
    (json!({"gained": gained, "lost": lost}), held)
}

/// Compare two receipt arms without exporting source or evidence text.
pub fn compare(plan: &Value, receipts: &Value) -> Result<Value> {
    let plan = load_plan(plan)?;
    let receipts = exact_object(
        receipts,
        &["control", "candidate"],
        "expected control and candidate receipts",
    )?;
    let control_value = field(
        receipts,
        "control",
        "expected control and candidate receipts",
    )?;
    let candidate_value = field(
        receipts,
        "candidate",
        "expected control and candidate receipts",
    )?;
    let control = grade_arm(&plan, control_value)?;
    let candidate = grade_arm(&plan, candidate_value)?;
    let (paired_first, first_lost) = paired_stage(&control, &candidate, Stage::First);
    let (paired_final, final_lost) = paired_stage(&control, &candidate, Stage::Final);
    let unsure = [&control, &candidate].into_iter().any(|arm| {
        arm.unstored != 0
            || arm.failed_calls != 0
            || [Stage::First, Stage::Final].into_iter().any(|stage| {
                let counts = match stage {
                    Stage::First => &arm.first,
                    Stage::Final => &arm.final_,
                };
                counts.get(&Outcome::Ambiguous).copied().unwrap_or(0) != 0
                    || counts.get(&Outcome::Invalid).copied().unwrap_or(0) != 0
            })
    });
    let mut identical = 0_u64;
    for key in plan.cases.keys() {
        let left = first_reply(
            control_value,
            key,
            "expected control and candidate receipts",
        )?;
        let right = first_reply(
            candidate_value,
            key,
            "expected control and candidate receipts",
        )?;
        if left == right {
            increment(&mut identical)?;
        }
    }
    let groups = plan
        .cases
        .values()
        .map(|case| case.group.as_str())
        .collect::<BTreeSet<_>>();
    Ok(json!({
        "decision": if first_lost || final_lost || unsure { "hold" } else { "evidence_only" },
        "n": json_usize(plan.cases.len())?,
        "groups": json_usize(groups.len())?,
        "identical_first_replies": identical,
        "paired": {
            "first": paired_first,
            "final": paired_final,
        },
        "control": control.to_value(),
        "candidate": candidate.to_value(),
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn plan_for(source: &str, evidence: &str) -> Value {
        json!({
            "stores": {"a": {
                "m": {"session": "s", "text": source},
            }},
            "cases": [{
                "id": "c",
                "group": "g",
                "store": "a",
                "question": "Which row?",
                "required": [[{"source": "m", "text": evidence}]],
                "stale": [],
            }]
        })
    }

    fn receipts_for(reply: &Value) -> Value {
        let reply = serde_json::to_string(reply)
            .unwrap_or_else(|error| panic!("test reply serialization failed: {error}"));
        let arm = json!({
            "rows": {"a": {"m": 1}},
            "calls": {"c": [{"args": {"query": "row"}, "reply": reply}]},
        });
        json!({"control": arm.clone(), "candidate": arm})
    }

    #[test]
    fn combining_marks_do_not_extend_python_words() {
        for (source, evidence) in [
            ("\u{05d0}\u{05b0}\u{05d1}", "\u{05d1}"),
            ("\u{0628}\u{064e}\u{062a}", "\u{062a}"),
            ("\u{0915}\u{093e}\u{0916}", "\u{0916}"),
        ] {
            let reply = json!({
                "success": true,
                "mode": "scroll",
                "session_id": "s",
                "messages": [{"id": 1, "role": "user", "content": source}],
            });
            let report = compare(&plan_for(source, evidence), &receipts_for(&reply))
                .unwrap_or_else(|error| panic!("combining-mark evidence was refused: {error}"));
            assert_eq!(report["decision"], json!("evidence_only"));
            for arm in ["control", "candidate"] {
                assert_eq!(report[arm]["cases"]["c"]["first"], json!("right"));
                assert_eq!(report[arm]["cases"]["c"]["final"], json!("right"));
            }
        }
    }

    #[test]
    fn browse_results_must_be_arrays_when_present() {
        let plan = plan_for("alpha", "alpha");
        for results in [Value::Null, json!(42), json!({}), json!("bad")] {
            let reply = json!({"success": true, "mode": "browse", "results": results});
            let error = compare(&plan, &receipts_for(&reply)).unwrap_err();
            assert_eq!(error.to_string(), "expected browse results");
        }

        let reply = json!({"success": true, "mode": "browse"});
        let report = compare(&plan, &receipts_for(&reply))
            .unwrap_or_else(|error| panic!("missing browse results were refused: {error}"));
        assert_eq!(report["decision"], json!("evidence_only"));
        assert_eq!(report["candidate"]["cases"]["c"]["first"], json!("missing"));
        assert_eq!(report["candidate"]["cases"]["c"]["final"], json!("missing"));
        assert_eq!(report["candidate"]["cases"]["c"]["calls"], json!(1));
    }

    #[test]
    fn generated_unicode_tables_have_expected_cardinality() {
        assert_eq!(crate::unicode_tables::CANONICAL_DECOMPOSITIONS.len(), 2_081);
        assert_eq!(crate::unicode_tables::CANONICAL_COMPOSITIONS.len(), 961);
        assert_eq!(crate::unicode_tables::COMBINING_CLASS_RANGES.len(), 393);
        assert_eq!(crate::unicode_tables::CASE_FOLD_MAPPINGS.len(), 1_557);
        assert_eq!(crate::unicode_tables::PYTHON_ALNUM_RANGES.len(), 770);
        assert_eq!(
            crate::unicode_tables::UNICODE_DECIMAL_DIGIT_RANGES.len(),
            76
        );
    }

    #[test]
    fn normalization_is_nfc_not_nfkc() {
        assert_eq!(
            norm("  Change\u{a0}of\nplan: caf e\u{301} "),
            "Change of plan: caf é"
        );
        assert_eq!(norm("cafe\u{301}"), "café");
        assert_ne!(norm("10\u{b2}"), norm("102"));
        assert_eq!(norm("10\u{b2}"), "10\u{b2}");
        assert_eq!(norm("\u{1c}one\u{1f} two\t"), "one two");
        assert_eq!(casefold("Straße and ς"), "strasse and σ");
    }

    #[test]
    fn nfc_covers_canonical_singletons_and_composition_exclusions() {
        assert_eq!(combining_class('\u{941}'), 0);
        assert_eq!(combining_class('\u{93c}'), 7);
        assert_eq!(nfc("\u{941}\u{315}\u{300}"), "\u{941}\u{300}\u{315}");
        assert_eq!(nfc("\u{2126}"), "\u{3a9}");
        assert_eq!(nfc("\u{1fbe}"), "\u{3b9}");
        assert_eq!(nfc("\u{fb2e}"), "\u{5d0}\u{5b7}");
        assert_eq!(nfc("\u{958}"), "\u{915}\u{93c}");
        assert_eq!(compose_pair('\u{915}', '\u{93c}'), None);
        assert_eq!(nfc("\u{f900}"), "\u{8c48}");
        assert_eq!(nfc("\u{b2}"), "\u{b2}");
        assert_eq!(nfc("\u{fb03}"), "\u{fb03}");
    }

    #[test]
    fn nfc_orders_combining_marks_and_composes_hangul_and_pairs() {
        assert_eq!(nfc("A\u{315}\u{327}\u{300}"), "\u{c0}\u{327}\u{315}");
        assert_eq!(nfc("A\u{30a}"), "\u{c5}");
        assert_eq!(nfc("C\u{327}"), "\u{c7}");
        assert_eq!(nfc("\u{1f00}\u{345}"), "\u{1f80}");
        assert_eq!(nfc("\u{1100}\u{1161}"), "\u{ac00}");
        assert_eq!(nfc("\u{1100}\u{1161}\u{11a8}"), "\u{ac01}");
        assert_eq!(nfc("\u{ac00}\u{11a8}"), "\u{ac01}");
        let mut decomposed = Vec::new();
        decompose_character('\u{ac01}', &mut decomposed);
        assert_eq!(
            decomposed.into_iter().collect::<String>(),
            "\u{1100}\u{1161}\u{11a8}"
        );
    }

    #[test]
    fn casefold_matches_python_special_cases() {
        assert_eq!(casefold("\u{1fb6}"), "\u{3b1}\u{342}");
        assert_eq!(casefold("\u{fb16}"), "\u{57e}\u{576}");
        assert_eq!(casefold("\u{df}"), "ss");
        assert_eq!(casefold("\u{130}"), "i\u{307}");
        assert_eq!(casefold("AZ"), "az");
    }

    #[test]
    fn elision_parsing_is_bounded_and_preserves_unclipped_pieces() {
        let source = "alpha beta gamma delta";
        assert_eq!(
            pieces("alpha...gamma delta", source),
            Some(vec!["alpha".to_owned(), "gamma delta".to_owned()])
        );
        for digits in ["1,234", "\u{661}\u{662}", ",\u{967}\u{968}"] {
            let clipped = format!("alpha [\u{2026} {digits} chars omitted \u{2026}] delta");
            assert_eq!(
                pieces(&clipped, source),
                Some(vec!["alpha".to_owned(), "delta".to_owned()])
            );
        }
        assert!(is_unicode_decimal_digit('\u{661}'));
        assert!(is_unicode_decimal_digit('\u{968}'));
        assert!(!is_unicode_decimal_digit('\u{b2}'));
        assert_eq!(
            pieces("alpha\u{2026}delta", source),
            Some(vec!["alpha".to_owned(), "delta".to_owned()])
        );
        assert_eq!(pieces("alpha beta gamma delt", source), None);
        assert_eq!(pieces("beta...delta", source), None);
        let hostile = format!("alpha{}", " [x".repeat(8_192));
        assert_eq!(split_pieces(&hostile).len(), 1);
    }

    #[test]
    fn spans_require_unique_whole_evidence() {
        let store = BTreeMap::from([(
            "m2".to_owned(),
            Source {
                session: "s1".to_owned(),
                text: norm("Change of plan: make that 9 people, please."),
            },
        )]);
        let item = |text: &str| json!({"source": "m2", "text": text});
        assert_eq!(
            span(&item("make that 9 people"), &store).map_or_default(|item| item.text),
            "make that 9 people"
        );
        assert_eq!(
            span(&item("9 peop"), &store).unwrap_err().to_string(),
            "evidence cuts a word or number"
        );
        assert_eq!(
            span(&item("e"), &store).unwrap_err().to_string(),
            "evidence repeats inside its source"
        );
        assert_eq!(
            span(&item(" "), &store).unwrap_err().to_string(),
            "evidence is not in its source"
        );
        let decimals = BTreeMap::from([(
            "m".to_owned(),
            Source {
                session: "s".to_owned(),
                text: "value 1,500 units".to_owned(),
            },
        )]);
        assert_eq!(
            span(&json!({"source": "m", "text": "500"}), &decimals)
                .unwrap_err()
                .to_string(),
            "evidence cuts a word or number"
        );
    }

    #[test]
    fn spans_detect_overlapping_matches_and_unicode_digit_boundaries() {
        let overlapping = BTreeMap::from([
            (
                "ascii".to_owned(),
                Source {
                    session: "s".to_owned(),
                    text: "-a-a-".to_owned(),
                },
            ),
            (
                "utf8".to_owned(),
                Source {
                    session: "s".to_owned(),
                    text: "-é-é-".to_owned(),
                },
            ),
        ]);
        for (source, text) in [("ascii", "-a-"), ("utf8", "-é-")] {
            assert_eq!(
                span(&json!({"source": source, "text": text}), &overlapping)
                    .unwrap_err()
                    .to_string(),
                "evidence repeats inside its source"
            );
        }

        let decimals = BTreeMap::from([
            (
                "before".to_owned(),
                Source {
                    session: "s".to_owned(),
                    text: "value \u{661},\u{662} units".to_owned(),
                },
            ),
            (
                "after".to_owned(),
                Source {
                    session: "s".to_owned(),
                    text: "value 1.\u{968} units".to_owned(),
                },
            ),
        ]);
        for (source, text) in [("before", "\u{662}"), ("after", "1")] {
            assert_eq!(
                span(&json!({"source": source, "text": text}), &decimals)
                    .unwrap_err()
                    .to_string(),
                "evidence cuts a word or number"
            );
        }
    }
}
