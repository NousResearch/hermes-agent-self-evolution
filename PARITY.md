# Parity Matrix

## Audit summary

| verified | ported | todo | diverged | audited rows |
|---:|---:|---:|---:|---:|
| 49 | 0 | 0 | 1 | 50 |

Scope: PAR-01 through PAR-50.

### Gate results

| gate | result |
|---|---|
| format | PASS — `cargo fmt --all -- --check` |
| lint | PASS — `cargo clippy --workspace --all-targets --locked -- -D warnings` (0 warnings across all 20 workspace packages) |
| tests | PASS — 600 passed, 0 failed, 0 ignored, 68 suites (`cargo test --workspace --locked`) |
| advisories | PASS — 0 vulnerabilities across 125 dependencies; 1 allowed unmaintained warning (`unsafe-libyaml 0.2.11`) (`cargo audit`) |
| policy | PASS — advisories ok, bans ok, licences ok, sources ok (`cargo deny check`) |

## Status vocabulary

`todo` means genuinely absent; `ported` means implemented without dedicated passing proof for that row; `verified` means implemented with dedicated passing test proof; `diverged` records an intentional residual difference and its reason. A row is raised only on direct workspace evidence, never because a change looks equivalent.

The legacy dynamic-language runtime and test tree has been removed: the repository tracks none of its source files and builds the pure-Rust `evolve` binary from a 19-crate workspace.

## Matrix

Evidence cells name the implementing module and the passing suite or test that exercises it.

| id | subsystem | capability | status | evidence (module; passing proof) |
|---|---|---|---|---|
| PAR-01 | workspace | build, lint, licence and advisory gates for every member | verified | root workspace manifest, `deny.toml`, `clippy.toml`, CI workflow; all five gates above pass across 19 members |
| PAR-02 | configuration | environment and checkout discovery for the target runtime | verified | `core::config`; `core_contracts`: `configuration_defaults_match_the_reference`, `repository_discovery_uses_priority_and_expands_home` |
| PAR-03 | identifiers | stable slug and digest helpers shared by all writers | verified | `core::digest`; `core_contracts`: `digest_and_slug_helpers_match` |
| PAR-04 | determinism | bit-compatible seeded streams for every randomised surface | verified | `core::pyrand`; `pyrand_stream`: `integer_magnitude_and_byte_seeding_match`, `long_keys_and_numeric_boundaries_are_stable` |
| PAR-05 | serialisation | canonical compact and indented document writing | verified | `core::digest`, `factory::json`, `report::pyjson`; `core_contracts`, `factory_contracts` and `report_contracts` cover sorted compact and two-space-indented output |
| PAR-06 | text | skill header parsing and skill root discovery | verified | `text::frontmatter`, `optimize::skill_module`; `split_lf_frontmatter`, `search_dirs_preserve_reference_order`, `find_skill_matches_paths_directory_names_and_frontmatter_names` |
| PAR-07 | text | code span extraction and retention ratios | verified | `text::constraints`; `extract_code_spans_finds_inline_fenced_and_double_backtick`, `retention_counts_reflowed_and_moved_spans` |
| PAR-08 | text | element tree reading for archived metadata | verified | `verification` archived-metadata reader (`parse_atom`, `validate_papers`); `verification_contracts` covers archived parse, split and grading |
| PAR-09 | inference | role based endpoint validation and key handling | verified | `lm::roles`; `endpoint_local_guard_and_key_variable_validation`, `role_selection_defaults_match_upstream_layout` |
| PAR-10 | inference | call budget, retry policy and usage accounting | verified | `lm::budget`; `call_budget_fails_closed_after_limit_and_tracks_failures`, `wall_clock_budget_and_retry_policy_are_bounded`, `budget_guard_fails_closed_on_tokens_and_wraps_mock_client` |
| PAR-11 | inference | loopback and remote route clients | verified | `lm::client`, `continuation::transport`; `transport_loopback_and_guard_contracts`, `endpoint_rejects_unsafe_urls_and_userinfo` |
| PAR-12 | statistics | paired permutation, sign flip and exact ratios | verified | `stats::permutation`, `stats::continuation`; `paired_permutation_golden`, `mcnemar_golden`, `wilson_golden` |
| PAR-13 | statistics | cost, usage and cache summaries | verified | `stats::economics`; `economics_receipts`, `economics_errors` |
| PAR-14 | source analysis | lexical scanning and block spans | verified | `lexer::scan`, `lexer::scan_blocks`; `blocks_report_def_class_and_async_spans`, `pseudo_random_char_slices_scan_deterministically` |
| PAR-15 | source analysis | restricted expression and statement parsing | diverged | `targets::source` bounded lexical parser; full abstract-syntax-tree parsing is not reproduced; source is never imported or executed; `source_extraction_reads_module_literals_only` |
| PAR-16 | datasets | example records, splits, grouping and audit | verified | `dataset::types`, `dataset::split`, `dataset::audit`; `split_keeps_groups_together_and_breaks_ties_in_order`, `audit_reports_summary_counts_and_label_coverage` |
| PAR-17 | datasets | literal answer labels and duplicate rejection | verified | `dataset::types::exact_target`, `dataset::audit`; `structured_rows_and_exact_labels_validate`, `duplicate_ids_are_rejected` |
| PAR-18 | datasets | synthesised example generation | verified | `ingest::dataset_builder`; `synthetic_builder_parses_dedupes_and_splits`, `synthetic_dataset_provider_generates_and_saves` |
| PAR-19 | ingestion | local history importers and redaction | verified | `ingest::external_importers`, `ingest::session_import`; `normalize_prompt_and_scrub_behave_like_reference`, `primary_and_extra_secret_formats_are_detected` |
| PAR-20 | ingestion | schema store reading and provenance ranking | verified | `ingest::external_importers` bounded store readers plus `ingest::session_import` provenance and ranker; `bounded_readers_reject_oversized_files_and_stream_transcripts`, `provenance_contains_no_raw_ids_paths_or_text`, `skill_vocabulary_and_ranker_prefer_strong_matches` |
| PAR-21 | guardrails | size, growth, retention and structure gates | verified | `gates::constraints`, `text::constraints`; `size_gate_matches_reference_limits_and_messages`, `growth_gate_tracks_fraction_and_empty_baseline`, `retention_ratio_boundary_and_lost_span_details`, `skill_structure_gate_accepts_valid_documents` |
| PAR-22 | guardrails | scoring, literal targets and judging | verified | `gates::fitness`, `gates::judge`, `gates::metric`; `exact_target_extracts_literals_and_canonical_objects`, `heuristic_score_matches_reference_keywords_and_feedback`, `judge_rejects_out_of_range_and_unparseable_dimensions` |
| PAR-23 | search | constrained instruction search and repair | verified | `optimize::proposer`; `proposer_repairs_rejected_proposal_with_violation_named`, `proposer_attempt_floor_and_multiple_components` |
| PAR-24 | routing | catalogue snapshots and lexical selectors | verified | `routing::catalog`, `routing::selectors`; `catalog_listing_digest_and_helpers`, `lexical_selector_ranks_and_updates_deterministically` |
| PAR-25 | routing | metrics, paired comparison and regression gate | verified | `routing::evaluate`; `metrics_and_wilson_match_reference_values`, `paired_compare_detects_capture_victims_and_deltas`, `regression_gate_accepts_identity_and_rejects_greedy_edits` |
| PAR-26 | routing | ablations, order stress and shortlist pilots | verified | `routing::benchmark`, `routing::formats`, `routing::order`, `routing::shortlist`; `benchmark_helpers_match_reference_values`, `order_plan_matches_seeded_shuffle`, `shortlist_ceiling_and_frontier_match_reference_values` |
| PAR-27 | targets | suite contracts and decision policies | verified | `targets::contract`, `targets::policy`; `parse_suite_applies_defaults_and_coerces_numbers`, `lexical_policy_depends_on_text_and_abstains_on_ties` |
| PAR-28 | targets | selection gate and report writing | verified | `targets::gate`, `targets::cli`; `gate_reproduces_a_real_win_with_exact_statistics`, `gate_constants_and_report_dict_shape` |
| PAR-29 | factory | bounded grammar search and catalogue benchmark | verified | `factory::search`, `factory::catalog`; `archive_budget_search_matches_reference`, `sparse_search_exhausts_only_legal_neighbors`, `catalog_edit_spans_apply_and_discover_build` |
| PAR-30 | factory | single member archive protocol | verified | `factory::envelope`, `factory::gzip`; `cases_exhaustive_properties_and_counts`, `gzip_compress_round_trips_and_writes_reference_headers` |
| PAR-31 | continuation | frozen task fixtures and policy application | verified | `continuation::tasks`, `continuation::policies`; `manifest_and_generation_contracts`, `policy_transcript_and_residual_contracts` |
| PAR-32 | continuation | paired episode grid and reporting | verified | `continuation::runner`, `continuation::stats`; `budget_and_grid_contracts`, `stats_contracts` |
| PAR-33 | verification | sealed hidden set, freeze, evaluation and replay | verified | `verification::harness`; `harness_seal_evaluate_replay_contract` |
| PAR-34 | verification | archived metadata facts and grading | verified | `verification` archived-metadata reader (`tasks_for`, `grade`); `verification_contracts` covers facts and grading |
| PAR-35 | verification | shared instrument primitives | verified | `instruments::bits`, `value`, `rational`, `pyjson`, `pysource`, `evidence`; covered directly by `primitives_contract` (12 passing deterministic tests covering round-trips, boundaries, and error paths) |
| PAR-36 | verification | panel and decision instruments | verified | `instruments::shared_decision`, `action_divergence`, `choice_transfer`, `paired_requests`, `placement`; `shared_decision_and_action_divergence_match_reference_panels`, `paired_requests_judge_repeats_crossover_and_batch_payback` |
| PAR-37 | verification | repair and test evidence instruments | verified | `instruments::patch_union`, `recombine`, `relay`, `dispatch`, `probe_preservation`, `scope_evidence` plus `verification::repair_checkpoint`, `repair_controller`, `repair_edits`, `repair_outcome`, `repair_resources`, `repair_sources`; `repair_edits_checkpoint_controller_and_resources_contracts`, `dispatch_preflight_and_relay_packet_contracts`, `choice_transfer_route_support_and_patch_union` |
| PAR-38 | verification | command surface for every instrument | verified | all 47/47 reference subcommands are wired in `verification::cli`; dispatch, exit-code, digest-pin, and field-allowlist contracts are exercised over representative subcommands by `cli_transport_and_exit_code_contracts`, `cli_instrument_batch1_contracts`, and `cli_instrument_batch2_contracts` |
| PAR-39 | code search | counterexample guided synthesis and replay | verified | `code::search`, `code::replay`; `search_synthesize_records_failure_dag_and_budget`, `replay_verifies_reports_and_matches_paired_goldens` |
| PAR-40 | code search | proof contract fingerprinting | verified | `code::int_bridge::proof`, `code::summary::contract_in`; `int_bridge_constants_challenge_and_proof_constants_match`, `summary_contracts_and_synthesis_match_reference`, `int_bridge_audit_reads_positioned_axioms` |
| PAR-41 | code search | restricted source translation and equivalence audit | verified | `code::int_bridge::translate`, `code::int_bridge::bridge`; `int_bridge_translation_matches_reference_goldens`, `int_bridge_check_reports_unsupported_and_bridge_errors` |
| PAR-42 | reports | run artefacts, diffs and metrics documents | verified | `pipeline::artifacts`, `pipeline::diff`, `report::library::runs`; `golden_exact_run_improves_and_writes_artifacts`, `unified_diff_contracts`, `inspect_run_checks_hashes_constraints_and_live_state` |
| PAR-43 | reports | portable summary export | verified | `report::portable`; `portable_write_and_phase1_summary`, `portable_html_escapes_markup_and_renders_structure` |
| PAR-44 | monitoring | library inventory and duplicate detection | verified | `report::library::inventory`, `report::library::duplicates`; `inventory_reports_frontmatter_issues_and_character_sizes`, `duplicate_report_finds_exact_names_and_near_bodies` |
| PAR-45 | monitoring | run inspection and snapshots | verified | `report::library::runs`, `report::library::snapshot`; `inspect_run_checks_hashes_constraints_and_live_state`, `snapshots_roundtrip_and_diff_by_root_and_relative_path` |
| PAR-46 | probes | lesson probes and gate integration | verified | `optimize::lesson_probes`, `pipeline::pipeline`; `enumerated_probe_gates_lesson_deletion`, `lesson_probe_regression_fails_constraints_and_writes_report` |
| PAR-47 | pipeline | end to end skill evolution flow | verified | `pipeline::pipeline`; `golden_exact_run_improves_and_writes_artifacts`, `apply_writes_evolved_skill_after_significant_judge_win` |
| PAR-48 | command surface | unified command line, flags and exit codes | verified | `cli::args`, `cli::commands`, binary entrypoint; `help_lists_the_command_surface`, `version_flag_and_subcommand_report_status`, `unknown_flags_return_exit_code_two` |
| PAR-49 | packaging | single binary image contract | verified | multi-stage root `Containerfile` (`rust:1.100-slim` -> `gcr.io/distroless/cc-debian12:nonroot`, `65532:65532`); clean `--locked --bin evolve` release build (53.45s) validates ELF `7f454c46` and zero `.py`/python3/pip/pip3 artifacts; container `--help` smoke test exits 0 |
| PAR-50 | retirement | fixture manifest and legacy tree removal | verified | `assets/MANIFEST.sha256` lists exactly 31 unique frozen fixtures at their retained paths; `manifest_contracts`: `manifest_entries_match_regular_files_inside_the_repository` verifies every digest, rejects duplicates and any non-31 count, excludes `evolution/code/` entries, confirms the retired `evolution/code` tree is absent, rejects symlinked path components, and enforces lexical and canonical repository containment with regular-file status; `no_python_sources_exist_anywhere` walks the entire repository (skipping only the root `.git` and root `target`) and rejects case-insensitive `.py` files and symlinks |
