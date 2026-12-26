//! Opt-in surface coverage for routing replays.
//!
//! A raw catalog ([`crate::catalog::SkillCatalog::from_skills_dir`]) offers every `SKILL.md` to
//! the selector. A deployed Hermes session only shows some of them: platform,
//! environment, and session gates hide skills from the index or list, and some
//! cannot load at all. This module reads an externally captured roster of what
//! one Hermes surface actually indexed, listed, and loaded, and splits an
//! existing replay's requests by that status. It never reranks, drops, or
//! rescores a request; the replay's denominators and scores are unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hermes_evolve_core::digest::sha256_hex;
use serde::Serialize;
use serde_json::Value;

use crate::catalog::SkillCatalog;
use crate::dataset::RoutingExample;
use crate::error::{Result, RoutingError};
use crate::evaluate::is_correct;
use crate::selectors::Decision;
use crate::util::{parse_unique_json, read_bounded_text};

/// Required roster schema identifier.
pub const SCHEMA: &str = "hermes-skill-surface/1";
/// Maximum size of one captured surface roster.
const MAX_ROSTER_BYTES: usize = 8 * 1024 * 1024;
/// Every availability status reported by [`Roster::status`].
pub const STATUSES: &[&str] = &[
    "eligible",
    "not_indexed",
    "unlisted",
    "refused",
    "unknown",
    "abstain",
];

/// One skill's captured availability on a Hermes surface.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RosterEntry {
    /// Whether the skill appears in the session's prompt index.
    pub indexed: bool,
    /// Whether the skill list returned the skill.
    pub listed: bool,
    /// `success` only when viewing the name loads the intended skill.
    pub load: String,
}

/// A validated, externally captured skill-surface roster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Roster {
    /// Schema marker; always [`SCHEMA`].
    pub schema: String,
    /// Full 40-character lowercase Hermes commit.
    pub hermes_pin: String,
    /// Platform the roster was captured on.
    pub platform: String,
    /// Session type the roster was captured for.
    pub session: String,
    /// Catalog digest the roster was captured against.
    pub catalog_digest: String,
    /// Captured availability keyed by exact catalog name.
    pub skills: BTreeMap<String, RosterEntry>,
    /// SHA-256 digest of the raw roster bytes.
    pub sha256: String,
}

impl Roster {
    /// Returns the availability status for an expected skill name.
    pub fn status(&self, expected: Option<&str>) -> &'static str {
        let Some(expected) = expected else {
            return "abstain";
        };
        let Some(row) = self.skills.get(expected) else {
            return "unknown";
        };
        if row.load != "success" {
            return "refused";
        }
        if !row.listed {
            return "unlisted";
        }
        if row.indexed {
            "eligible"
        } else {
            "not_indexed"
        }
    }
}

/// Provenance carried into a coverage report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SurfaceProvenance {
    /// Full 40-character lowercase Hermes commit.
    pub hermes_pin: String,
    /// Platform the roster was captured on.
    pub platform: String,
    /// Session type the roster was captured for.
    pub session: String,
    /// Catalog digest the roster was captured against.
    pub catalog_digest: String,
    /// SHA-256 digest of the raw roster bytes.
    pub sha256: String,
}

/// Diagnostic split of replayed requests by expected-skill availability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SurfaceCoverage {
    /// Provenance of the roster used for the split.
    pub provenance: SurfaceProvenance,
    /// Number of grouped requests.
    pub requests: usize,
    /// Request count per availability status.
    pub counts: BTreeMap<String, usize>,
    /// Correct count per status and arm, only for statuses with requests.
    pub correct_by_status: BTreeMap<String, BTreeMap<String, usize>>,
    /// Requests passing all three checks plus no-skill abstentions.
    pub supported_requests: usize,
    /// Refused load reasons and their counts.
    pub refused_loads: BTreeMap<String, usize>,
    /// Requests whose expected skill did not pass all checks, by status.
    pub not_supported: BTreeMap<String, String>,
    /// Catalog names absent from the roster.
    pub catalog_names_missing: Vec<String>,
    /// Roster names absent from the catalog.
    pub roster_names_outside_catalog: Vec<String>,
}

/// Loads and validates a JSON surface roster for a replayed catalog.
pub fn load_roster(path: &Path, catalog: &SkillCatalog) -> Result<Roster> {
    let text = read_bounded_text(path, MAX_ROSTER_BYTES)?;
    let data = parse_unique_json(&text)
        .map_err(|error| RoutingError::Value(format!("surface roster is not JSON: {error}")))?;
    parse_roster(&data, text.as_bytes(), catalog)
}

/// Validates an already-parsed roster document.
fn parse_roster(data: &Value, raw: &[u8], catalog: &SkillCatalog) -> Result<Roster> {
    let Some(object) = data.as_object() else {
        return Err(RoutingError::Value(format!(
            "surface roster schema must be {SCHEMA:?}"
        )));
    };
    if object.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
        return Err(RoutingError::Value(format!(
            "surface roster schema must be {SCHEMA:?}"
        )));
    }
    let expected: BTreeSet<&str> = [
        "schema",
        "hermes_pin",
        "platform",
        "session",
        "catalog_digest",
        "skills",
    ]
    .into_iter()
    .collect();
    let present: BTreeSet<&str> = object.keys().map(String::as_str).collect();
    if present != expected {
        return Err(RoutingError::Value(
            "surface roster has missing or unexpected top-level fields".to_owned(),
        ));
    }
    let hermes_pin = object
        .get("hermes_pin")
        .and_then(Value::as_str)
        .filter(|pin| is_full_pin(pin))
        .ok_or_else(|| {
            RoutingError::Value("surface roster hermes_pin must be a full 40-hex commit".to_owned())
        })?;
    for key in ["platform", "session"] {
        let valid = object
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty());
        if !valid {
            return Err(RoutingError::Value(format!(
                "surface roster {key} must be a nonempty string"
            )));
        }
    }
    let catalog_digest = object
        .get("catalog_digest")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            RoutingError::Value(
                "surface roster catalog_digest must match the replayed catalog".to_owned(),
            )
        })?;
    check_catalog(catalog_digest, catalog)?;
    let Some(skills_value) = object.get("skills") else {
        return Err(RoutingError::Value(
            "surface roster skills must be a nonempty object".to_owned(),
        ));
    };
    let Some(skills_object) = skills_value.as_object() else {
        return Err(RoutingError::Value(
            "surface roster skills must be a nonempty object".to_owned(),
        ));
    };
    if skills_object.is_empty() {
        return Err(RoutingError::Value(
            "surface roster skills must be a nonempty object".to_owned(),
        ));
    }
    let mut skills = BTreeMap::new();
    for (name, row) in skills_object {
        let Some(entry) = row.as_object() else {
            return Err(invalid_entry(name));
        };
        let fields: BTreeSet<&str> = entry.keys().map(String::as_str).collect();
        let expected_fields: BTreeSet<&str> = ["indexed", "listed", "load"].into_iter().collect();
        if fields != expected_fields {
            return Err(invalid_entry(name));
        }
        let (Some(indexed), Some(listed), Some(load)) = (
            entry.get("indexed").and_then(Value::as_bool),
            entry.get("listed").and_then(Value::as_bool),
            entry
                .get("load")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty()),
        ) else {
            return Err(invalid_entry(name));
        };
        skills.insert(
            name.clone(),
            RosterEntry {
                indexed,
                listed,
                load: load.to_owned(),
            },
        );
    }
    Ok(Roster {
        schema: SCHEMA.to_owned(),
        hermes_pin: hermes_pin.to_owned(),
        platform: object
            .get("platform")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        session: object
            .get("session")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        catalog_digest: catalog_digest.to_owned(),
        skills,
        sha256: sha256_hex(raw),
    })
}

/// Builds the validation error for a malformed skill entry.
fn invalid_entry(name: &str) -> RoutingError {
    RoutingError::Value(format!(
        "surface roster entry {name:?} must be {{indexed: bool, listed: bool, load: str}}"
    ))
}

/// Reports whether a string is exactly 40 lowercase hexadecimal characters.
fn is_full_pin(pin: &str) -> bool {
    pin.len() == 40
        && pin
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Ensures the roster was captured for the replayed catalog.
fn check_catalog(catalog_digest: &str, catalog: &SkillCatalog) -> Result<()> {
    if catalog_digest != catalog.digest().as_str() {
        return Err(RoutingError::Value(format!(
            "surface roster was captured for catalog {catalog_digest:?}, not the replayed catalog {:?}",
            catalog.digest()
        )));
    }
    Ok(())
}

/// Groups the original decisions by availability of each expected skill.
pub fn coverage(
    examples: &[RoutingExample],
    decisions: &BTreeMap<String, BTreeMap<String, Decision>>,
    roster: &Roster,
    catalog: &SkillCatalog,
) -> Result<SurfaceCoverage> {
    check_catalog(&roster.catalog_digest, catalog)?;
    let mut counts: BTreeMap<String, usize> = STATUSES
        .iter()
        .map(|status| ((*status).to_owned(), 0))
        .collect();
    let mut hits: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut loads: BTreeMap<String, usize> = BTreeMap::new();
    let mut not_supported = BTreeMap::new();
    for example in examples {
        let status = roster.status(example.expected.as_deref());
        if let Some(count) = counts.get_mut(status) {
            *count += 1;
        }
        if let Some(arms) = decisions.get(&example.id) {
            let status_hits = hits.entry(status.to_owned()).or_default();
            for (arm, decision) in arms {
                let entry = status_hits.entry(arm.clone()).or_insert(0);
                if is_correct(example, decision) {
                    *entry += 1;
                }
            }
        }
        if status == "refused"
            && let Some(expected) = example.expected.as_deref()
            && let Some(row) = roster.skills.get(expected)
        {
            *loads.entry(row.load.clone()).or_insert(0) += 1;
        }
        if !matches!(status, "eligible" | "abstain") {
            not_supported.insert(example.id.clone(), status.to_owned());
        }
    }
    let correct_by_status = hits
        .into_iter()
        .filter(|(status, _)| counts.get(status).is_some_and(|count| *count > 0))
        .collect();
    let names: BTreeSet<String> = catalog.names();
    let roster_names: BTreeSet<String> = roster.skills.keys().cloned().collect();
    let supported_requests = counts.get("eligible").copied().unwrap_or_default()
        + counts.get("abstain").copied().unwrap_or_default();
    Ok(SurfaceCoverage {
        provenance: SurfaceProvenance {
            hermes_pin: roster.hermes_pin.clone(),
            platform: roster.platform.clone(),
            session: roster.session.clone(),
            catalog_digest: roster.catalog_digest.clone(),
            sha256: roster.sha256.clone(),
        },
        requests: examples.len(),
        counts,
        correct_by_status,
        supported_requests,
        refused_loads: loads,
        not_supported,
        catalog_names_missing: names.difference(&roster_names).cloned().collect(),
        roster_names_outside_catalog: roster_names.difference(&names).cloned().collect(),
    })
}
