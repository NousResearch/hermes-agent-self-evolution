# Parity Matrix

Status vocabulary: `todo` (not implemented), `ported` (some surfaces), `verified` (all
surfaces and their checks pass), `diverged` (intentional residual difference recorded
with its reason). Every row starts at `todo`. A row changes only after its check passes
and a second reviewer re-runs the same check; a row never moves because a change "looks
equivalent". A residual difference that will not be eliminated is recorded as `diverged`
instead of being silently accepted.

The legacy Python runtime and test tree has been removed: the repository tracks `0` `.py` files and builds the pure-Rust `evolve` binary from a 19-crate workspace.

| id | subsystem | capability | status |
|---|---|---|---|
| PAR-01 | workspace | build, lint, licence and advisory gates for every member | todo |
| PAR-02 | configuration | environment and checkout discovery for the target runtime | todo |
| PAR-03 | identifiers | stable slug and digest helpers shared by all writers | todo |
| PAR-04 | determinism | bit-compatible seeded streams for every randomised surface | todo |
| PAR-05 | serialisation | canonical compact and indented document writing | todo |
| PAR-06 | text | skill header parsing and skill root discovery | todo |
| PAR-07 | text | code span extraction and retention ratios | todo |
| PAR-08 | text | element tree reading for archived metadata | todo |
| PAR-09 | inference | role based endpoint validation and key handling | todo |
| PAR-10 | inference | call budget, retry policy and usage accounting | todo |
| PAR-11 | inference | loopback and remote route clients | todo |
| PAR-12 | statistics | paired permutation, sign flip and exact ratios | todo |
| PAR-13 | statistics | cost, usage and cache summaries | todo |
| PAR-14 | source analysis | lexical scanning and block spans | todo |
| PAR-15 | source analysis | restricted expression and statement parsing | diverged | Literal target extraction intentionally uses a bounded pure-Rust lexical parser rather than full standard `ast.parse`; source is never imported or executed. |
| PAR-16 | datasets | example records, splits, grouping and audit | todo |
| PAR-17 | datasets | literal answer labels and duplicate rejection | todo |
| PAR-18 | datasets | synthesised example generation | todo |
| PAR-19 | ingestion | local history importers and redaction | todo |
| PAR-20 | ingestion | schema store reading and provenance ranking | todo |
| PAR-21 | guardrails | size, growth, retention and structure gates | todo |
| PAR-22 | guardrails | scoring, literal targets and judging | todo |
| PAR-23 | search | constrained instruction search and repair | todo |
| PAR-24 | routing | catalogue snapshots and lexical selectors | todo |
| PAR-25 | routing | metrics, paired comparison and regression gate | todo |
| PAR-26 | routing | ablations, order stress and shortlist pilots | todo |
| PAR-27 | targets | suite contracts and decision policies | todo |
| PAR-28 | targets | selection gate and report writing | todo |
| PAR-29 | factory | bounded grammar search and catalogue benchmark | todo |
| PAR-30 | factory | single member archive protocol | todo |
| PAR-31 | continuation | frozen task fixtures and policy application | todo |
| PAR-32 | continuation | paired episode grid and reporting | todo |
| PAR-33 | verification | sealed hidden set, freeze, evaluation and replay | todo |
| PAR-34 | verification | archived metadata facts and grading | todo |
| PAR-35 | verification | shared instrument primitives | todo |
| PAR-36 | verification | panel and decision instruments | todo |
| PAR-37 | verification | repair and test evidence instruments | todo |
| PAR-38 | verification | command surface for every instrument | todo |
| PAR-39 | code search | counterexample guided synthesis and replay | todo |
| PAR-40 | code search | proof contract fingerprinting | todo |
| PAR-41 | code search | restricted source translation and equivalence audit | todo |
| PAR-42 | reports | run artefacts, diffs and metrics documents | todo |
| PAR-43 | reports | portable summary export | todo |
| PAR-44 | monitoring | library inventory and duplicate detection | todo |
| PAR-45 | monitoring | run inspection and snapshots | todo |
| PAR-46 | probes | lesson probes and gate integration | todo |
| PAR-47 | pipeline | end to end skill evolution flow | todo |
| PAR-48 | command surface | unified command line, flags and exit codes | todo |
| PAR-49 | packaging | single binary image contract | todo |
| PAR-50 | retirement | fixture manifest and legacy tree removal | todo |
