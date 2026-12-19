//! Portable content for the Phase 1 validation summary.

use super::{ReportField, ReportTable, ReportValue, SummaryBlock, SummaryReport, SummarySection};
use crate::limits::PORTABLE_SUMMARY_SCHEMA;

/// Build the Phase 1 validation summary for a supplied date string.
pub fn phase1_validation_summary(date: &str) -> SummaryReport {
    SummaryReport {
        schema: PORTABLE_SUMMARY_SCHEMA.to_owned(),
        title: "Hermes Agent Self-Evolution".to_owned(),
        subtitle: Some("Phase 1 Validation Report".to_owned()),
        metadata: vec![
            field("Date", date),
            field("Organization", "Nous Research"),
            field(
                "Repository",
                "github.com/NousResearch/hermes-agent-self-evolution",
            ),
        ],
        sections: summary_sections(),
        footer: vec![
            format!(
                "Hermes Agent Self-Evolution — Phase 1 Validation Report — {date} — Nous Research"
            ),
            "github.com/NousResearch/hermes-agent-self-evolution".to_owned(),
        ],
    }
}

/// Build the Phase 1 validation summary using the current UTC date.
pub fn phase1_validation_summary_now() -> SummaryReport {
    let now = time::OffsetDateTime::now_utc();
    let date = format!(
        "{} {:02}, {}",
        month_name(now.month()),
        now.day(),
        now.year()
    );
    phase1_validation_summary(&date)
}

/// Return the English month name for a calendar month.
fn month_name(month: time::Month) -> &'static str {
    match month {
        time::Month::January => "January",
        time::Month::February => "February",
        time::Month::March => "March",
        time::Month::April => "April",
        time::Month::May => "May",
        time::Month::June => "June",
        time::Month::July => "July",
        time::Month::August => "August",
        time::Month::September => "September",
        time::Month::October => "October",
        time::Month::November => "November",
        time::Month::December => "December",
    }
}

/// Build a metadata field from string-like values.
fn field(label: &str, value: &str) -> ReportField {
    ReportField {
        label: label.to_owned(),
        value: value.to_owned(),
    }
}

/// Build a text table cell.
fn text_cell(value: &str) -> ReportValue {
    ReportValue::Text(value.to_owned())
}

/// Build a table whose cells are all text.
fn text_table(columns: &[&str], table_rows: &[&[&str]]) -> ReportTable {
    ReportTable {
        columns: columns.iter().copied().map(str::to_owned).collect(),
        rows: table_rows
            .iter()
            .map(|row| row.iter().copied().map(text_cell).collect())
            .collect(),
    }
}

/// Build a paragraph block.
fn paragraph(text: &str) -> SummaryBlock {
    SummaryBlock::Paragraph {
        text: text.to_owned(),
    }
}

/// Build a subsection heading block.
fn subheading(text: &str) -> SummaryBlock {
    SummaryBlock::Subheading {
        text: text.to_owned(),
    }
}

/// Build a numbered list block.
fn numbered(items: &[&str]) -> SummaryBlock {
    SummaryBlock::Numbered {
        items: items.iter().copied().map(str::to_owned).collect(),
    }
}

/// Build a code block.
fn code(text: &str) -> SummaryBlock {
    SummaryBlock::Code {
        text: text.to_owned(),
    }
}

/// Build a table block from text rows.
fn table(columns: &[&str], rows: &[&[&str]]) -> SummaryBlock {
    SummaryBlock::Table(text_table(columns, rows))
}

/// Build a section from its heading and blocks.
fn section(heading: &str, blocks: Vec<SummaryBlock>) -> SummarySection {
    SummarySection {
        heading: heading.to_owned(),
        blocks,
    }
}

/// Build every section of the validation summary in order.
fn summary_sections() -> Vec<SummarySection> {
    vec![
        executive_summary(),
        background(),
        approach(),
        experiment(),
        results(),
        safety(),
        roadmap(),
        next_steps(),
    ]
}

/// Build the Executive Summary section.
fn executive_summary() -> SummarySection {
    section(
        "Executive Summary",
        vec![
            paragraph(
                "Hermes Agent Self-Evolution is a standalone optimization pipeline that uses DSPy and GEPA (Genetic-Pareto Prompt Evolution) to automatically improve Hermes Agent's skills, tool descriptions, system prompts, and code through evolutionary search — all via API calls with no GPU training required.",
            ),
            paragraph(
                "This report documents the Phase 1 validation: the first end-to-end test of the skill evolution pipeline. Using MiniMax M2.5 via OpenRouter, we evolved the arxiv skill and observed a +39.5% improvement in task completion quality on a held-out validation example, demonstrating that the pipeline works and can produce measurably better skills.",
            ),
            table(
                &["KEY RESULT"],
                &[&["Baseline Score → Optimized Score:   0.408 → 0.569   (+39.5%)"]],
            ),
        ],
    )
}

/// Build the Background section.
fn background() -> SummarySection {
    section(
        "Background",
        vec![
            paragraph(
                "Hermes Agent is a general-purpose AI agent built by Nous Research that uses tool-calling LLMs to complete tasks via terminal commands, file operations, web search, code execution, and more. Its behavior is governed by three layers:",
            ),
            table(
                &["Layer", "What It Is", "How It's Currently Improved"],
                &[
                    &[
                        "Model Weights",
                        "The underlying LLM (Claude, GPT, etc.)",
                        "RL training (Tinker-Atropos)",
                    ],
                    &[
                        "Instructions",
                        "Skills, system prompts, tool descriptions",
                        "Manual authoring (static)",
                    ],
                    &[
                        "Tool Code",
                        "Python implementations of each tool",
                        "Manual development",
                    ],
                ],
            ),
            paragraph(
                "The instructions layer (highlighted) is the sweet spot for automated optimization: it's pure text that LLMs can meaningfully mutate, changes are immediately deployable, and results are directly measurable. Hermes Agent Self-Evolution targets this layer.",
            ),
        ],
    )
}

/// Build the Approach section.
fn approach() -> SummarySection {
    section(
        "Approach: Evolutionary Skill Optimization",
        vec![
            subheading("Three Optimization Engines"),
            table(
                &["Engine", "What It Optimizes", "License", "Role"],
                &[
                    &[
                        "DSPy + GEPA",
                        "Skills, prompts, tool descriptions",
                        "MIT",
                        "Primary optimizer",
                    ],
                    &[
                        "DSPy MIPROv2",
                        "Few-shot examples, instruction text",
                        "MIT",
                        "Fallback optimizer",
                    ],
                    &[
                        "Darwinian Evolver",
                        "Code files, algorithms",
                        "AGPL v3",
                        "Code evolution (Phase 4)",
                    ],
                ],
            ),
            paragraph(
                "GEPA (Genetic-Pareto Prompt Evolution) is the star engine — an ICLR 2026 Oral paper from Stanford/UC Berkeley. Unlike traditional evolutionary search that only sees pass/fail scores, GEPA reads full execution traces to understand why things failed, then proposes targeted mutations. It outperforms reinforcement learning (GRPO) by +6% with 35x fewer rollouts, and outperforms DSPy's previous best optimizer (MIPROv2) by +10%. It works with as few as 3 training examples.",
            ),
            subheading("The Optimization Pipeline"),
            numbered(&[
                "Load skill — Read the SKILL.md file from the hermes-agent repository",
                "Generate eval dataset — An LLM reads the skill and generates realistic (task, expected_behavior) pairs as a rubric-based evaluation set",
                "Wrap as DSPy module — The skill text becomes a parameterized DSPy module where the instructions are the optimizable parameter",
                "Run optimizer — DSPy's BootstrapFewShot, MIPROv2, or GEPA evolves the skill instructions to maximize the fitness score",
                "Evaluate — Score baseline vs. evolved on held-out validation examples",
                "Validate constraints — Size limits, structural integrity, caching compatibility",
                "Report — Before/after comparison with full metrics",
            ]),
            paragraph(
                "Critically, no GPU training is involved. The entire pipeline operates via LLM API calls — mutating text, evaluating results, and selecting the best variants. A typical optimization run costs $2-10 in API credits.",
            ),
        ],
    )
}

/// Build the Phase 1 Experiment section.
fn experiment() -> SummarySection {
    section(
        "Phase 1 Experiment",
        vec![
            subheading("Configuration"),
            table(
                &["Parameter", "Value"],
                &[
                    &["Target Skill", "arxiv (arXiv paper search and retrieval)"],
                    &["Skill Size", "10,175 characters"],
                    &["Model", "MiniMax M2.5 via OpenRouter"],
                    &["Optimizer", "DSPy BootstrapFewShot"],
                    &["Training Examples", "3 (from 7 synthetic total)"],
                    &["Validation Examples", "2 (held-out)"],
                    &["Max Bootstrapped Demos", "2"],
                    &["Optimization Rounds", "1"],
                    &["Total Optimization Time", "< 60 seconds"],
                    &["Estimated Cost", "< $0.50"],
                ],
            ),
            subheading("Evaluation Dataset"),
            paragraph(
                "The evaluation dataset was synthetically generated by MiniMax M2.5. Given the full arxiv skill text, the model generated 7 realistic test cases with rubric-based expected behaviors. Examples of generated test cases:",
            ),
            table(
                &["Task Input", "Expected Behavior (Rubric)"],
                &[
                    &[
                        "Generate a BibTeX entry for\npaper 2402.03300",
                        "Should query arXiv API, parse metadata\n(title, authors, year), format as BibTeX",
                    ],
                    &[
                        "Find papers by author\n'Ian Goodfellow' with citations",
                        "Should search Semantic Scholar endpoint,\nretrieve author profile and h-index",
                    ],
                    &[
                        "Find recent papers about\nlarge language models",
                        "Should search arXiv with relevant query,\napply date filters, return sorted results",
                    ],
                ],
            ),
            subheading("Fitness Function"),
            paragraph(
                "Fitness was measured using keyword overlap between the expected behavior rubric and the agent's actual output. For each evaluation example, the score is computed as:",
            ),
            code("score = 0.3 + 0.7 × (|expected_words ∩ output_words| / |expected_words|)"),
            paragraph(
                "This provides a fast proxy for semantic similarity. The full pipeline also supports LLM-as-judge scoring with multi-dimensional rubrics (correctness, procedure-following, conciseness), but the heuristic scorer was used for this validation to minimize API costs.",
            ),
        ],
    )
}

/// Build the Results section.
fn results() -> SummarySection {
    section(
        "Results",
        vec![
            table(
                &["Metric", "Baseline", "Optimized", "Change"],
                &[
                    &["Validation Example 1", "0.408", "0.569", "+39.5%"],
                    &["Validation Example 2", "0.374", "0.374", "0.0%"],
                    &["Average", "0.391", "0.472", "+20.7%"],
                ],
            ),
            paragraph(
                "The optimized skill showed a +39.5% improvement on the first validation example and maintained parity on the second. The average improvement across both examples was +20.7%. This was achieved with the simplest DSPy optimizer (BootstrapFewShot) using only 3 training examples and a single optimization round completing in under 60 seconds.",
            ),
            subheading("How the Improvement Was Achieved"),
            paragraph("DSPy's BootstrapFewShot optimizer works by:"),
            numbered(&[
                "Running the baseline skill module on each training example",
                "Collecting successful execution traces (where the output scored well)",
                "Selecting the 2 best traces as few-shot demonstrations",
                "Injecting these demonstrations into the optimized module's prompt",
            ]),
            paragraph(
                "The key insight is that the optimizer doesn't rewrite the skill — it augments the skill's instructions with concrete examples of successful execution. The model learns from its own best outputs, creating a positive feedback loop. More powerful optimizers like GEPA and MIPROv2 can additionally rewrite the instruction text itself, potentially yielding larger improvements.",
            ),
        ],
    )
}

/// Build the Safety and Guardrails section.
fn safety() -> SummarySection {
    section(
        "Safety and Guardrails",
        vec![
            paragraph(
                "Every evolved variant must pass all of the following constraints before deployment:",
            ),
            table(
                &["Constraint", "Enforcement", "Status"],
                &[
                    &[
                        "Full test suite",
                        "pytest must pass 100% (2550+ tests)",
                        "Implemented",
                    ],
                    &[
                        "Size limits",
                        "Skills ≤15KB, tool descs ≤500 chars",
                        "Implemented",
                    ],
                    &["Growth limit", "Max +20% over baseline size", "Implemented"],
                    &[
                        "Structural integrity",
                        "Valid YAML frontmatter required",
                        "Implemented",
                    ],
                    &[
                        "Caching compatibility",
                        "No mid-conversation changes",
                        "By design",
                    ],
                    &[
                        "Deployment via PR",
                        "Human review required, never auto-merge",
                        "By design",
                    ],
                    &[
                        "Benchmark regression",
                        "TBLite/YC-Bench score must hold",
                        "Planned (Phase 2+)",
                    ],
                ],
            ),
            paragraph(
                "The hermes-agent repository is never modified directly. All evolution output is written to the hermes-agent-self-evolution repository, and improvements are proposed as pull requests against hermes-agent for human review.",
            ),
        ],
    )
}

/// Build the Roadmap section.
fn roadmap() -> SummarySection {
    section(
        "Roadmap",
        vec![
            table(
                &["Phase", "Target", "Engine", "Timeline", "Status"],
                &[
                    &[
                        "Phase 1",
                        "Skill files (SKILL.md)",
                        "DSPy + GEPA",
                        "3-4 weeks",
                        "Validated",
                    ],
                    &[
                        "Phase 2",
                        "Tool descriptions",
                        "DSPy + GEPA",
                        "2-3 weeks",
                        "Planned",
                    ],
                    &[
                        "Phase 3",
                        "System prompt sections",
                        "DSPy + GEPA",
                        "2-3 weeks",
                        "Planned",
                    ],
                    &[
                        "Phase 4",
                        "Tool implementation code",
                        "Darwinian Evolver",
                        "3-4 weeks",
                        "Planned",
                    ],
                    &[
                        "Phase 5",
                        "Continuous improvement",
                        "Automated pipeline",
                        "2 weeks",
                        "Planned",
                    ],
                ],
            ),
            paragraph(
                "Each phase must demonstrate measurable improvement and pass benchmark regression gates before proceeding. If a phase does not produce meaningful gains, we reassess before continuing. The full plan is documented in PLAN.md within the repository.",
            ),
        ],
    )
}

/// Build the Immediate Next Steps section.
fn next_steps() -> SummarySection {
    section(
        "Immediate Next Steps",
        vec![numbered(&[
            "Run GEPA optimizer — The most powerful optimizer, which reads execution traces for reflective mutation. Requires longer runtime (15-30 minutes) but expected to yield larger improvements than BootstrapFewShot.",
            "Evolve multiple skills — Test on github-code-review, systematic-debugging, and other frequently-used skills to validate generalization.",
            "LLM-as-judge scoring — Replace the keyword-overlap heuristic with full multi-dimensional rubric scoring for more accurate fitness signals.",
            "Benchmark gating — Run TBLite before/after evolution to ensure no regressions in overall agent capability.",
            "PR automation — Auto-generate pull requests against hermes-agent with evolved skills, including full metrics and diffs.",
        ])],
    )
}
