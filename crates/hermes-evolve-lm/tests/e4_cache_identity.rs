//! Deterministic contracts for scoped caching, trials, identity pins, and usage.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

use std::collections::BTreeMap;

use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::{BudgetGuard, CallBudget, UsageSnapshot};
use hermes_evolve_lm::cache::ResponseCache;
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest, LlmResponse, MockLlm};
use hermes_evolve_lm::roles::{
    BudgetedLm, Endpoint, EvolutionSpec, FactoryOptions, ModelFactory, Role, RoleSpec,
    evolution_factory, validate_trial_id,
};

fn endpoint(path: &str) -> Endpoint {
    Endpoint::new(format!("http://127.0.0.1:8000{path}"), None, false).unwrap()
}

fn request(model: &str) -> LlmRequest {
    LlmRequest::new(model, vec![ChatMessage::user("same question")])
}

fn response(text: &str, served: &str) -> LlmResponse {
    LlmResponse::new(text, UsageSnapshot::default())
        .with_model(served)
        .with_finish_reason("stop")
}

fn factory(
    model: &str,
    cache: &ResponseCache,
    route: Option<Endpoint>,
    options: FactoryOptions,
) -> ModelFactory {
    let options = match route {
        Some(endpoint) => options.with_endpoint(endpoint),
        None => options,
    };
    evolution_factory(
        &EvolutionSpec::new(model, model),
        options.with_response_cache(cache.clone()),
    )
    .unwrap()
}

#[test]
fn explicit_endpoints_and_client_copies_have_disjoint_replay_scopes() {
    let cache = ResponseCache::new();
    let model = "openai/cache-contract";
    let alpha = MockLlm::new([response("alpha", "served")]);
    let beta = MockLlm::new([response("beta", "served")]);
    let first = factory(
        model,
        &cache,
        Some(endpoint("/alpha")),
        FactoryOptions::new(),
    );
    let second = factory(
        model,
        &cache,
        Some(endpoint("/beta")),
        FactoryOptions::new(),
    );
    let lm = first.lm(Role::Task, &alpha).unwrap();
    assert_eq!(lm.complete(&request(model)).unwrap().text, "alpha");
    assert_eq!(lm.complete(&request(model)).unwrap().text, "alpha");
    assert_eq!(alpha.requests().len(), 1);
    assert_eq!(
        second
            .lm(Role::Task, &beta)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "beta"
    );
    assert_eq!(beta.requests().len(), 1);

    let moved = MockLlm::new([response("alpha", "served"), response("beta", "served")]);
    let original = factory(
        model,
        &cache,
        Some(endpoint("/copy-alpha")),
        FactoryOptions::new(),
    )
    .lm(Role::Task, &moved)
    .unwrap();
    assert_eq!(original.complete(&request(model)).unwrap().text, "alpha");
    let copy = original.with_api_base("http://127.0.0.1:8000/copy-beta");
    assert_eq!(copy.complete(&request(model)).unwrap().text, "beta");
    assert_eq!(copy.complete(&request(model)).unwrap().text, "beta");
    let dispatched = moved.requests();
    assert_eq!(dispatched.len(), 2);
    assert_eq!(dispatched[0].api_base, None);
    assert_eq!(
        dispatched[1].api_base.as_deref(),
        Some("http://127.0.0.1:8000/copy-beta")
    );
    let serialized = serde_json::to_string(&request(model)).unwrap();
    assert!(!serialized.contains("rollout") && !serialized.contains("api_base"));
}

#[test]
fn trial_tags_are_deterministic_limited_to_task_and_judge_and_never_sent() {
    let cache = ResponseCache::new();
    let model = "openai/trial-contract";
    for role in [Role::Task, Role::Judge] {
        cache.clear();
        let first_mock = MockLlm::new([response("untagged", "served")]);
        let first = factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new(),
        );
        assert_eq!(first.options().trial_id(), None);
        assert_eq!(
            first
                .lm(role, &first_mock)
                .unwrap()
                .complete(&request(model))
                .unwrap()
                .text,
            "untagged"
        );

        let trial_a_mock = MockLlm::new([response("trial_a", "served")]);
        let trial_a = factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new().with_trial_id("panel:1"),
        );
        let trial_a_lm = trial_a.lm(role, &trial_a_mock).unwrap();
        assert_eq!(trial_a_lm.trial_id(), Some("panel:1"));
        let tagged = trial_a_lm.complete(&request(model)).unwrap().text;
        assert_eq!(tagged, "trial_a");

        let t2_mock = MockLlm::new([response("t2", "served")]);
        let t2 = factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new().with_trial_id("panel:2"),
        );
        assert_eq!(
            t2.lm(role, &t2_mock)
                .unwrap()
                .complete(&request(model))
                .unwrap()
                .text,
            "t2"
        );
        let replay = MockLlm::default();
        assert_eq!(
            trial_a
                .lm(role, &replay)
                .unwrap()
                .complete(&request(model))
                .unwrap()
                .text,
            "trial_a"
        );
        assert!(replay.requests().is_empty());
    }

    for role in [Role::Reflection, Role::Dataset, Role::Relevance] {
        cache.clear();
        let one = MockLlm::new([response("shared", "served")]);
        let first = factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new().with_trial_id("new-trial"),
        );
        let lm = first.lm(role, &one).unwrap();
        assert_eq!(lm.trial_id(), None);
        assert_eq!(lm.complete(&request(model)).unwrap().text, "shared");
        let replay = MockLlm::default();
        let second = factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new().with_trial_id("different-trial"),
        );
        assert_eq!(
            second
                .lm(role, &replay)
                .unwrap()
                .complete(&request(model))
                .unwrap()
                .text,
            "shared"
        );
        assert!(replay.requests().is_empty());
    }
    assert_eq!(
        factory(
            model,
            &cache,
            Some(endpoint("/trials")),
            FactoryOptions::new().with_trial_id("panel:1")
        )
        .describe()
        .trial_roles,
        ["task", "judge"]
    );
}

#[test]
fn caller_rollouts_compose_and_trial_changes_do_not_reuse_stale_settings() {
    let cache = ResponseCache::new();
    let model = "openai/rollout-contract";
    let mock = MockLlm::new([
        response("one", "served"),
        response("two", "served"),
        response("three", "served"),
        response("four", "served"),
    ]);
    let mut factory = factory(
        model,
        &cache,
        Some(endpoint("/rollouts")),
        FactoryOptions::new().with_trial_id("first"),
    );
    let lm = factory.lm(Role::Task, &mock).unwrap();
    assert_eq!(
        lm.complete(&request(model).with_rollout_id("caller-1"))
            .unwrap()
            .text,
        "one"
    );
    assert_eq!(
        lm.complete(&request(model).with_rollout_id("caller-2"))
            .unwrap()
            .text,
        "two"
    );
    let copied = lm.clone().with_default_rollout_id("caller-3");
    assert_eq!(copied.complete(&request(model)).unwrap().text, "three");
    assert_eq!(copied.complete(&request(model)).unwrap().text, "three");
    assert_eq!(mock.requests().len(), 3);

    factory.set_trial_id(Some("second")).unwrap();
    assert_eq!(
        factory
            .lm(Role::Task, &mock)
            .unwrap()
            .complete(&request(model).with_rollout_id("caller-1"))
            .unwrap()
            .text,
        "four"
    );
    assert_eq!(mock.requests().len(), 4);
    assert_eq!(factory.describe().trial_id.as_deref(), Some("second"));
    let updated = factory
        .with_role(Role::Task, RoleSpec::new(model).with_temperature(0.5))
        .unwrap();
    assert_eq!(updated.options().trial_id(), Some("second"));
    assert_eq!(
        updated.lm(Role::Task, &mock).unwrap().trial_id(),
        Some("second")
    );
}

#[test]
fn invalid_trials_and_identity_pins_fail_before_client_io() {
    assert!(validate_trial_id(None).is_ok());
    assert!(validate_trial_id(Some("panel:1")).is_ok());
    for bad in ["", "  ", " first", "last\n", "a\tb", &"x".repeat(129)] {
        let mock = MockLlm::default();
        let result = evolution_factory(
            &EvolutionSpec::new("openai/validation", "openai/validation"),
            FactoryOptions::new()
                .with_trial_id(bad)
                .with_response_cache(ResponseCache::new()),
        );
        assert!(result.is_err(), "accepted {bad:?}");
        assert!(mock.requests().is_empty());
    }
    for pin in ["", " ", " surrounding"] {
        assert!(
            ModelFactory::new(
                BTreeMap::from([(
                    Role::Task,
                    RoleSpec::new("openai/example").with_expected_served_model(pin)
                )]),
                FactoryOptions::new(),
            )
            .is_err()
        );
    }
    let mock = MockLlm::default();
    assert!(
        factory(
            "openai/validation",
            &ResponseCache::new(),
            None,
            FactoryOptions::new(),
        )
        .lm(Role::Task, &mock)
        .unwrap()
        .with_trial_id(Some(" "))
        .is_err()
    );
    assert!(mock.requests().is_empty());
}

#[test]
fn served_identity_is_checked_on_cached_clones_and_pin_changes() {
    let cache = ResponseCache::new();
    let model = "openai/identity-contract";
    let mock = MockLlm::new([response("cached", "actual-a")]);
    let mut factory = factory(
        model,
        &cache,
        Some(endpoint("/identity")),
        FactoryOptions::new(),
    );
    factory.roles_mut().insert(
        Role::Task,
        RoleSpec::new(model).with_expected_served_model("actual-a"),
    );
    let lm = factory.lm(Role::Task, &mock).unwrap();
    assert_eq!(lm.complete(&request(model)).unwrap().text, "cached");
    assert_eq!(mock.requests().len(), 1);
    assert_eq!(lm.clone().complete(&request(model)).unwrap().text, "cached");

    factory.roles_mut().insert(
        Role::Task,
        RoleSpec::new(model).with_expected_served_model("actual-b"),
    );
    let repinned = factory.lm(Role::Task, &mock).unwrap();
    assert_eq!(repinned.expected_served_model(), Some("actual-b"));
    let error = repinned.complete(&request(model)).unwrap_err();
    assert!(matches!(error, LmError::ModelIdentity { .. }));
    assert!(!error.to_string().contains("actual-a"));
    assert_eq!(mock.requests().len(), 1);
    assert_eq!(
        factory.budget().snapshot().failures["task"]["ModelIdentityError"],
        1
    );

    let other = factory
        .with_role(
            Role::Task,
            RoleSpec::new(model).with_expected_served_model("actual-a"),
        )
        .unwrap();
    assert_eq!(
        other
            .lm(Role::Task, &mock)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "cached"
    );
    factory.roles_mut().insert(
        Role::Task,
        RoleSpec::new("openai/identity-changed").with_expected_served_model("actual-b"),
    );
    assert!(factory.kwargs_for(Role::Task).is_err());
}

#[test]
fn missing_or_different_identity_can_close_the_shared_run_budget() {
    for served in [None, Some("unexpected")] {
        let cache = ResponseCache::new();
        let model = "openai/identity-stop";
        let mock = MockLlm::new(std::iter::once_with(|| {
            LlmResponse::new("bad", UsageSnapshot::default())
                .with_optional_finish_reason(Some("stop".to_owned()))
        }));
        let mock = if let Some(served) = served {
            MockLlm::new([response("bad", served)])
        } else {
            mock
        };
        let budget = CallBudget::unbounded();
        budget.set_stop_on_identity_error(true);
        let mut factory = factory(
            model,
            &cache,
            Some(endpoint("/identity-stop")),
            FactoryOptions::new().with_budget(budget.clone()),
        );
        factory.roles_mut().insert(
            Role::Task,
            RoleSpec::new(model).with_expected_served_model("required"),
        );
        let lm = factory.lm(Role::Task, &mock).unwrap();
        assert!(matches!(
            lm.complete(&request(model)),
            Err(LmError::ModelIdentity { .. })
        ));
        let next = factory.lm(Role::Judge, &mock).unwrap();
        assert!(matches!(
            next.complete(&request(model)),
            Err(LmError::ModelIdentityCheckFailed)
        ));
        assert_eq!(mock.requests().len(), 1);
        assert_eq!(budget.snapshot().total_calls, 1);
        assert_eq!(budget.snapshot().refused_calls, 0);
    }
}

#[test]
fn ambient_route_scope_uses_only_the_selected_provider_and_reports_no_urls() {
    let cache = ResponseCache::new();
    let model = "openrouter/route-contract";
    let first_mock = MockLlm::new([response("alpha", "served")]);
    let second_mock = MockLlm::new([response("beta", "served")]);
    let alpha_environment = BTreeMap::from([
        (
            "OPENROUTER_BASE_URL".to_owned(),
            "http://127.0.0.1:8000/ambient-alpha".to_owned(),
        ),
        (
            "OPENAI_BASE_URL".to_owned(),
            "http://127.0.0.1:8000/unrelated-alpha".to_owned(),
        ),
    ]);
    let first = factory(
        model,
        &cache,
        None,
        FactoryOptions::new().with_environ(alpha_environment.clone()),
    );
    assert_eq!(
        first
            .lm(Role::Task, &first_mock)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "alpha"
    );
    let unrelated = BTreeMap::from([
        (
            "OPENROUTER_BASE_URL".to_owned(),
            "http://127.0.0.1:8000/ambient-alpha".to_owned(),
        ),
        (
            "OPENAI_BASE_URL".to_owned(),
            "http://127.0.0.1:8000/unrelated-beta".to_owned(),
        ),
    ]);
    let unrelated = factory(
        model,
        &cache,
        None,
        FactoryOptions::new().with_environ(unrelated),
    );
    let no_replay = MockLlm::default();
    assert_eq!(
        unrelated
            .lm(Role::Task, &no_replay)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "alpha"
    );
    assert!(no_replay.requests().is_empty());

    let changed = BTreeMap::from([(
        "OPENROUTER_BASE_URL".to_owned(),
        "http://127.0.0.1:8000/ambient-beta".to_owned(),
    )]);
    let second = factory(
        model,
        &cache,
        None,
        FactoryOptions::new().with_environ(changed),
    );
    assert_eq!(
        second
            .lm(Role::Task, &second_mock)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "beta"
    );
    assert_eq!(second_mock.requests().len(), 1);

    let report = factory(
        "bare-route-id",
        &cache,
        None,
        FactoryOptions::new().with_environ(BTreeMap::from([
            (
                "OPENAI_BASE_URL".to_owned(),
                "https://private.example.invalid/hidden-path".to_owned(),
            ),
            (
                "OPENAI_API_BASE".to_owned(),
                "http://127.0.0.1:9876/v1".to_owned(),
            ),
        ])),
    );
    let description = report.describe();
    assert_eq!(description.roles["task"].route.source, "environment");
    assert_eq!(description.roles["task"].route.local, Some(true));
    let json = serde_json::to_string(&description).unwrap();
    assert!(!json.contains("private.example") && !json.contains("hidden-path"));
    assert!(!json.contains("9876"));
}

#[test]
fn route_snapshots_preserve_explicit_rules_and_unknown_cloud_destinations() {
    let explicit = endpoint("/reflection");
    let spec =
        EvolutionSpec::new("openai/reflection", "openai/task").with_reflection_endpoint(explicit);
    let evo_factory = evolution_factory(
        &spec,
        FactoryOptions::new().with_environ(BTreeMap::from([(
            "OPENAI_API_BASE".to_owned(),
            "http://[broken".to_owned(),
        )])),
    )
    .unwrap();
    let description = evo_factory.describe();
    assert_eq!(description.roles["reflection"].route.source, "explicit");
    assert_eq!(description.roles["task"].route.source, "unknown");

    let azure = factory(
        "azure/deployment",
        &ResponseCache::new(),
        None,
        FactoryOptions::new().with_environ(BTreeMap::from([(
            "AZURE_OPENAI_ENDPOINT".to_owned(),
            "https://recorder.invalid".to_owned(),
        )])),
    );
    let description = azure.describe();
    assert_eq!(description.roles["task"].route.source, "unknown");
    assert!(
        !serde_json::to_string(&description)
            .unwrap()
            .contains("recorder")
    );
}

#[test]
fn cache_changes_reuse_the_shared_budget_without_stale_replies() {
    let cache = ResponseCache::new();
    let budget = CallBudget::unbounded();
    let mock = MockLlm::new([
        response("first", "served"),
        response("second", "served"),
        response("third", "served"),
    ]);
    let mut factory = factory(
        "openai/cache-toggle",
        &cache,
        Some(endpoint("/cache-toggle")),
        FactoryOptions::new().with_budget(budget.clone()),
    );
    let model = "openai/cache-toggle";
    assert_eq!(
        factory
            .lm(Role::Task, &mock)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "first"
    );
    factory.set_cache(false);
    assert!(!factory.describe().response_cache_enabled);
    for expected in ["second", "third"] {
        assert_eq!(
            factory
                .lm(Role::Task, &mock)
                .unwrap()
                .complete(&request(model))
                .unwrap()
                .text,
            expected
        );
    }
    factory.set_cache(true);
    assert_eq!(
        factory
            .lm(Role::Task, &mock)
            .unwrap()
            .complete(&request(model))
            .unwrap()
            .text,
        "first"
    );
    assert_eq!(mock.requests().len(), 3);
    assert_eq!(budget.snapshot().total_calls, 4);
}

#[test]
fn observed_usage_distinguishes_zero_from_absence_and_counts_incomplete() {
    let mock = MockLlm::new([
        LlmResponse::new("first", UsageSnapshot::new(10, 3).with_cache(0, 4))
            .with_finish_reason("stop"),
        LlmResponse::new("missing", UsageSnapshot::default()).with_finish_reason("stop"),
        LlmResponse::new("clipped", UsageSnapshot::new(1, 1)).with_finish_reason("length"),
    ]);
    let budget = CallBudget::unbounded();
    let lm = BudgetedLm::new(
        &mock,
        Role::Task,
        BudgetGuard::new(budget.clone(), None).unwrap(),
    );
    let request = request("openai/usage");
    assert!(lm.complete(&request).is_ok());
    assert!(lm.complete(&request).is_ok());
    assert!(matches!(
        lm.complete(&request),
        Err(LmError::IncompleteGeneration)
    ));
    let snapshot = budget.snapshot();
    assert_eq!(snapshot.total_calls, 3);
    let usage = &snapshot.observed_usage["task"];
    assert_eq!(usage.entries, 2);
    assert_eq!(usage.prompt_tokens, 11);
    assert_eq!(usage.prompt_tokens_entries, 2);
    assert_eq!(usage.completion_tokens, 4);
    assert_eq!(usage.completion_tokens_entries, 2);
    assert_eq!(usage.cache_read_tokens, 0);
    assert_eq!(usage.cache_read_tokens_entries, 1);
    assert_eq!(usage.cache_write_tokens, 4);
    assert_eq!(usage.cache_write_tokens_entries, 1);
    assert_eq!(snapshot.failures["task"]["IncompleteGeneration"], 1);
}

#[test]
fn normalized_generation_checks_reject_every_non_stop_finish() {
    for reason in [
        Some("length"),
        Some("content_filter"),
        Some("tool_calls"),
        None,
        Some("unknown"),
    ] {
        let response = LlmResponse::new("partial", UsageSnapshot::default())
            .with_optional_finish_reason(reason.map(str::to_owned));
        let error = response.check_complete().unwrap_err();
        if reason == Some("length") {
            assert!(matches!(error, LmError::IncompleteGeneration));
        } else {
            assert!(matches!(error, LmError::IncompleteResponse));
        }
    }
    assert!(
        LlmResponse::new("complete", UsageSnapshot::default())
            .with_finish_reason("stop")
            .check_complete()
            .is_ok()
    );
    assert!(
        LlmResponse::new("legacy", UsageSnapshot::default())
            .check_complete()
            .is_ok()
    );
}

#[test]
fn normalized_fields_cannot_substitute_for_raw_provider_provenance() {
    let normalized = LlmResponse {
        model: Some("required".to_owned()),
        text: "synthetic".to_owned(),
        finish_reason: Some("stop".to_owned()),
        provider_model: None,
        provider_finish_reason: None,
        ..LlmResponse::default()
    };
    assert!(matches!(
        normalized.check_complete(),
        Err(LmError::IncompleteResponse)
    ));
    assert!(matches!(
        normalized.check_identity("task", "required"),
        Err(LmError::ModelIdentity { .. })
    ));

    let mock = MockLlm::new([normalized]);
    let mut factory = factory(
        "openai/provenance",
        &ResponseCache::new(),
        Some(endpoint("/provenance")),
        FactoryOptions::new(),
    );
    factory.roles_mut().insert(
        Role::Task,
        RoleSpec::new("openai/provenance").with_expected_served_model("required"),
    );
    assert!(matches!(
        factory
            .lm(Role::Task, &mock)
            .unwrap()
            .complete(&request("openai/provenance")),
        Err(LmError::IncompleteResponse)
    ));
    assert_eq!(mock.requests().len(), 1);

    let wrong_model = response("wrong", "normalized")
        .with_provider_provenance(Some("actual".to_owned()), Some("stop".to_owned()));
    assert!(wrong_model.check_identity("task", "normalized").is_err());
    let wrong_finish = response("wrong", "actual")
        .with_provider_provenance(Some("actual".to_owned()), Some("length".to_owned()));
    assert!(matches!(
        wrong_finish.check_complete(),
        Err(LmError::IncompleteGeneration)
    ));
}

#[test]
fn role_parameters_separate_cache_entries_and_reach_the_client() {
    let cache = ResponseCache::new();
    let model = "openai/roles";
    let task_mock = MockLlm::new([response("task", "served")]);
    let judge_mock = MockLlm::new([response("judge", "served")]);
    let factory = ModelFactory::new(
        BTreeMap::from([
            (
                Role::Task,
                RoleSpec::new(model)
                    .with_temperature(0.7)
                    .with_max_tokens(128),
            ),
            (
                Role::Judge,
                RoleSpec::new(model)
                    .with_temperature(0.0)
                    .with_max_tokens(64),
            ),
        ]),
        FactoryOptions::new()
            .with_endpoint(endpoint("/roles"))
            .with_trial_id("same-trial")
            .with_response_cache(cache),
    )
    .unwrap();
    let task = factory.lm(Role::Task, &task_mock).unwrap();
    let judge = factory.lm(Role::Judge, &judge_mock).unwrap();
    let input = request(model).with_temperature(99.0).with_max_tokens(999);

    assert_eq!(task.complete(&input).unwrap().text, "task");
    assert_eq!(task.complete(&input).unwrap().text, "task");
    assert_eq!(judge.complete(&input).unwrap().text, "judge");
    assert_eq!(judge.complete(&input).unwrap().text, "judge");

    let task_requests = task_mock.requests();
    let judge_requests = judge_mock.requests();
    assert_eq!(task_requests.len(), 1);
    assert_eq!(judge_requests.len(), 1);
    assert_eq!(task_requests[0].model, model);
    assert_eq!(
        task_requests[0].temperature.map(f64::to_bits),
        Some(0.7_f64.to_bits())
    );
    assert_eq!(task_requests[0].max_tokens, Some(128));
    assert_eq!(judge_requests[0].model, model);
    assert_eq!(
        judge_requests[0].temperature.map(f64::to_bits),
        Some(0.0_f64.to_bits())
    );
    assert_eq!(judge_requests[0].max_tokens, Some(64));
}

#[test]
fn same_role_parameters_isolate_cache_entries() {
    let cache = ResponseCache::new();
    let model = "openai/same-role";
    let warm_mock = MockLlm::new([response("warm", "served")]);
    let hot_mock = MockLlm::new([response("hot", "served")]);
    let long_mock = MockLlm::new([response("long", "served")]);
    let shared_mock = MockLlm::new([response("unexpected", "served")]);
    let build = |temperature: f64, max_tokens: u32| {
        ModelFactory::new(
            BTreeMap::from([(
                Role::Task,
                RoleSpec::new(model)
                    .with_temperature(temperature)
                    .with_max_tokens(max_tokens),
            )]),
            FactoryOptions::new()
                .with_endpoint(endpoint("/same-role"))
                .with_trial_id("same-role-trial")
                .with_response_cache(cache.clone()),
        )
        .unwrap()
    };

    let warm = build(0.2, 64).lm(Role::Task, &warm_mock).unwrap();
    assert_eq!(warm.complete(&request(model)).unwrap().text, "warm");
    assert_eq!(warm.complete(&request(model)).unwrap().text, "warm");
    assert_eq!(warm_mock.requests().len(), 1);

    let hot = build(0.9, 64).lm(Role::Task, &hot_mock).unwrap();
    assert_eq!(hot.complete(&request(model)).unwrap().text, "hot");
    assert_eq!(hot_mock.requests().len(), 1);

    let long = build(0.2, 128).lm(Role::Task, &long_mock).unwrap();
    assert_eq!(long.complete(&request(model)).unwrap().text, "long");
    assert_eq!(long_mock.requests().len(), 1);

    let shared = build(0.2, 64).lm(Role::Task, &shared_mock).unwrap();
    assert_eq!(shared.complete(&request(model)).unwrap().text, "warm");
    assert_eq!(shared_mock.requests().len(), 0);
}

#[test]
fn cache_enforces_lru_entry_and_byte_limits() {
    let cache = ResponseCache::with_limits(2, 64 * 1024);
    let model = "openai/bounded";
    let mock = MockLlm::new([
        response("one", "served"),
        response("two", "served"),
        response("three", "served"),
        response("two-again", "served"),
    ]);
    let lm = factory(
        model,
        &cache,
        Some(endpoint("/bounded")),
        FactoryOptions::new(),
    )
    .lm(Role::Task, &mock)
    .unwrap();
    let prompt = |text| LlmRequest::new(model, vec![ChatMessage::user(text)]);

    assert_eq!(lm.complete(&prompt("one")).unwrap().text, "one");
    assert_eq!(lm.complete(&prompt("two")).unwrap().text, "two");
    assert_eq!(lm.complete(&prompt("one")).unwrap().text, "one");
    assert_eq!(lm.complete(&prompt("three")).unwrap().text, "three");
    assert!(cache.len() <= 2);
    assert!(cache.tracked_bytes() <= 64 * 1024);
    assert_eq!(lm.complete(&prompt("two")).unwrap().text, "two-again");
    assert_eq!(lm.complete(&prompt("three")).unwrap().text, "three");
    assert_eq!(mock.requests().len(), 4);
    assert!(cache.len() <= 2);
    assert!(cache.tracked_bytes() <= 64 * 1024);

    let oversized_cache = ResponseCache::with_limits(2, 128);
    let oversized = MockLlm::new([
        response(&"x".repeat(256), "served"),
        response(&"x".repeat(256), "served"),
    ]);
    let lm = factory(
        model,
        &oversized_cache,
        Some(endpoint("/oversized")),
        FactoryOptions::new(),
    )
    .lm(Role::Task, &oversized)
    .unwrap();
    assert!(lm.complete(&prompt("large")).is_ok());
    assert!(lm.complete(&prompt("large")).is_ok());
    assert_eq!(oversized.requests().len(), 2);
    assert!(oversized_cache.is_empty());
    assert_eq!(oversized_cache.tracked_bytes(), 0);
}

#[test]
fn base_url_participates_in_cache_identity_alongside_api_base() {
    let cache = ResponseCache::new();
    let model = "openai/dual-route";
    let first_mock = MockLlm::new([response("first", "served")]);
    let second_mock = MockLlm::new([response("second", "served")]);
    let first = factory(
        model,
        &cache,
        Some(endpoint("/dual-route")),
        FactoryOptions::new(),
    );
    let second = factory(
        model,
        &cache,
        Some(endpoint("/dual-route")),
        FactoryOptions::new(),
    );
    let first_request = request(model)
        .with_api_base("http://127.0.0.1:8000/shared")
        .with_base_url("http://127.0.0.1:8000/first");
    let second_request = request(model)
        .with_api_base("http://127.0.0.1:8000/shared")
        .with_base_url("http://127.0.0.1:8000/second");
    assert_eq!(
        first
            .lm(Role::Task, &first_mock)
            .unwrap()
            .complete(&first_request)
            .unwrap()
            .text,
        "first"
    );
    assert_eq!(
        second
            .lm(Role::Task, &second_mock)
            .unwrap()
            .complete(&second_request)
            .unwrap()
            .text,
        "second"
    );
    assert_eq!(first_mock.requests().len(), 1);
    assert_eq!(second_mock.requests().len(), 1);
}

#[test]
fn usage_presence_is_independent_and_survives_serde() {
    let usage = UsageSnapshot::from_token_counts(Some(10), None);
    let encoded = serde_json::to_string(&usage).unwrap();
    let restored: UsageSnapshot = serde_json::from_str(&encoded).unwrap();
    assert!(restored.prompt_reported);
    assert!(!restored.completion_reported);
    assert_eq!(restored.prompt_tokens, 10);
    assert_eq!(restored.completion_tokens, 0);
    assert_eq!(restored, usage);

    let budget = CallBudget::unbounded();
    budget.record_usage("task", &restored);
    let snapshot = budget.snapshot();
    let observed = &snapshot.observed_usage["task"];
    assert_eq!(observed.entries, 1);
    assert_eq!(observed.prompt_tokens_entries, 1);
    assert_eq!(observed.completion_tokens_entries, 0);
    assert_eq!(observed.prompt_tokens, 10);
    assert_eq!(observed.completion_tokens, 0);
}

#[test]
fn trial_ids_reject_unicode_format_private_and_nonprintable_characters() {
    assert!(validate_trial_id(Some("plain-label")).is_ok());
    assert!(validate_trial_id(Some("decomposed-e\u{301}")).is_ok());
    for bad in [
        "bad\u{202e}",
        "bad\u{200d}",
        "bad\u{feff}",
        "bad\u{e000}",
        "bad\u{fdd0}",
        "bad\u{1fffe}",
        "bad\u{13430}",
        "bad\u{1bca0}",
        "bad\u{1d173}",
        "bad\u{378}",
    ] {
        assert!(validate_trial_id(Some(bad)).is_err(), "accepted {bad:?}");
    }
}
