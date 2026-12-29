//! Integration tests for endpoint validation, credential redaction, budgets, replay,
//! role selection, and route validation.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::{
    BudgetGuard, CallBudget, RetryPolicy, UsageSnapshot, validate_timeout_seconds,
};
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest, LlmResponse, MockLlm};
use hermes_evolve_lm::nous::{
    MODELS, NousRoute, assemble_stream, finish_completion, parse_record, receipt_hash,
    request_headers, resolve_nous_key_from, validate_local_probe_packet_from,
    validate_local_probe_response, validate_local_probe_status, validate_nous_status,
    validate_num_predict, verify_meter, verify_meter_jsonl,
};
use hermes_evolve_lm::roles::{
    BudgetedLm, DEFAULT_REFLECTION_MAX_TOKENS, Endpoint, EvolutionSpec, FactoryOptions,
    LOCAL_PLACEHOLDER_KEY, ModelFactory, ROLES, Role, RoleSpec, SecretKey, evolution_factory,
    resolve_endpoint_from, resolve_local_probe_from,
};
use serde_json::{Value, json};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "{actual} is not close to {expected}"
    );
}

fn assert_temperature(actual: Option<f64>, expected: f64) {
    assert_eq!(actual.map(f64::to_bits), Some(expected.to_bits()));
}

fn local_endpoint() -> Endpoint {
    Endpoint::new("http://127.0.0.1:8000/v1", None, false).unwrap()
}

fn chat_request() -> LlmRequest {
    LlmRequest::new("openai/task", vec![ChatMessage::user("hello")])
}

#[test]
fn endpoint_rejects_unsafe_urls_and_userinfo() {
    for (url, expected) in [
        ("http://api.example.com/v1", "loopback"),
        ("http://user:pw@127.0.0.1:8000/v1", "credentials"),
        ("http://127.0.0.1:8000/v1?key=abc", "query"),
        ("http://127.0.0.1:8000/v1#frag", "fragment"),
        ("ftp://127.0.0.1/v1", "http"),
        ("127.0.0.1:8000", "http"),
        ("http:///v1", "http"),
    ] {
        let error = Endpoint::new(url, None, false).unwrap_err();
        assert!(error.to_string().contains(expected), "{url}: {error}");
    }
    let remote_http = Endpoint::new("http://api.example.com/v1", None, true).unwrap_err();
    assert!(remote_http.to_string().contains("https"));
    let error = Endpoint::new("http://api.example.com/v1", None, false).unwrap_err();
    assert!(matches!(error, LmError::Config(_)));
}

#[test]
fn endpoint_local_guard_and_key_variable_validation() {
    for url in [
        "http://localhost:11434/v1",
        "http://localhost.localdomain:8000/v1",
        "http://worker.localhost:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://192.168.1.9:8000/v1",
        "http://[::1]:8000/v1",
        "http://[fd00::1]:8000/v1",
        "HTTP://LOCALHOST:11434/v1",
    ] {
        let endpoint = Endpoint::new(url, None, false).unwrap();
        assert!(endpoint.is_local(), "{url}");
    }
    // Link-local and metadata ranges are refused unconditionally, even with
    // explicit remote permission and HTTPS.
    for url in [
        "http://169.254.1.1:8000/v1",
        "http://169.254.169.254/v1",
        "https://169.254.169.254/v1",
        "http://[fe80::1]:8000/v1",
        "https://[fe80::1]:8000/v1",
    ] {
        let error = Endpoint::new(url, None, true).unwrap_err();
        assert!(
            error.to_string().contains("disallowed special-purpose"),
            "{url}: {error}"
        );
    }
    let remote = Endpoint::new("https://api.example.com/v1", Some("REMOTE_KEY"), true).unwrap();
    assert!(!remote.is_local());
    assert!(remote.allow_remote());
    let local =
        resolve_endpoint_from("http://127.0.0.1:8000/v1", Some("LOCAL_LLM_KEY"), false).unwrap();
    assert_eq!(local.api_base(), "http://127.0.0.1:8000/v1");
    assert_eq!(local.api_key_env(), Some("LOCAL_LLM_KEY"));
    for bad in ["sk-abc-123!", "", "_", "bad-name"] {
        let error = Endpoint::new("http://127.0.0.1/v1", Some(bad), false).unwrap_err();
        assert!(
            error.to_string().contains("variable name"),
            "{bad}: {error}"
        );
    }
    assert!(Endpoint::new("http://127.0.0.1/v1", Some("LOCAL_LLM_KEY"), false).is_ok());
    assert!(resolve_endpoint_from("https://api.example.com/v1", None, true).is_ok());
}

#[test]
fn endpoint_rejects_credential_shaped_key_variables_without_echo() {
    for secret in [
        "sk_live_fake_12345",
        "ghp_fakeTokenValue123456",
        "GHP_fakeTokenValue123456",
        "github_pat_fake_1234567890",
        "glpat_fake_1234567890abcdef",
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyA_fake_1234567890",
        "xoxb_fake_12345678901234",
        "sk_fake_12345",
    ] {
        let error = Endpoint::new("http://127.0.0.1:8000/v1", Some(secret), false).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("credential value"), "{secret}: {message}");
        assert!(!message.contains(secret), "{secret}: {message}");
    }
    for name in ["CI_JOB_TOKEN", "CI_JOB_JWT", "CI_REGISTRY_PASSWORD"] {
        let error = Endpoint::new("http://127.0.0.1:8000/v1", Some(name), false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ambient host, cloud, CI, or credential"),
            "{name}: {error}"
        );
    }
}

#[test]
fn local_probe_target_uses_allowlist_and_loopback_endpoint() {
    let target = resolve_local_probe_from(Some("qwen4:35b")).unwrap();
    assert_eq!(target.model, "qwen4:35b");
    assert_eq!(
        target.endpoint.api_base(),
        "http://127.0.0.1:11434/api/chat"
    );
    assert!(target.endpoint.is_local());
    let error = resolve_local_probe_from(Some("qwen2.5:3b-instruct")).unwrap_err();
    assert!(error.to_string().contains("EVOLUTION_LOCAL_MODEL"));
    assert!(resolve_local_probe_from(None).is_err());
}

#[test]
fn secret_key_debug_is_redacted_and_resolution_never_leaks() {
    let key = SecretKey::new("sk-secret-value");
    assert_eq!(format!("{key:?}"), "SecretKey([REDACTED])");
    assert!(!format!("{key:?}").contains("sk-secret-value"));
    assert_eq!(key.expose(), "sk-secret-value");
    assert_eq!(key.clone(), key);
    assert!(!key.is_empty());

    let placeholder = local_endpoint().resolve_key_from(|_| None).unwrap();
    assert_eq!(placeholder.expose(), LOCAL_PLACEHOLDER_KEY);
    let key_endpoint =
        Endpoint::new("http://127.0.0.1:8000/v1", Some("LOCAL_LLM_KEY"), false).unwrap();
    let resolved = key_endpoint
        .resolve_key_from(|name| (name == "LOCAL_LLM_KEY").then(|| "sk-secret-value".to_owned()))
        .unwrap();
    assert_eq!(resolved.expose(), "sk-secret-value");
    let missing = key_endpoint.resolve_key_from(|_| None).unwrap_err();
    assert!(missing.to_string().contains("LOCAL_LLM_KEY"));
    let empty = key_endpoint
        .resolve_key_from(|_| Some(String::new()))
        .unwrap_err();
    assert!(empty.to_string().contains("unset or empty"));

    let mut environ = BTreeMap::new();
    environ.insert("LOCAL_LLM_KEY".to_owned(), "sk-secret-value".to_owned());
    let options = FactoryOptions::new()
        .with_endpoint(key_endpoint)
        .with_environ(environ);
    let factory =
        evolution_factory(&EvolutionSpec::new("openai/refl", "openai/task"), options).unwrap();
    let binding = factory.kwargs_for(Role::Task).unwrap();
    assert_eq!(
        binding.api_key.as_ref().unwrap().expose(),
        "sk-secret-value"
    );
    let blob = format!(
        "{binding:?}{:?}{}",
        factory.options(),
        serde_json::to_string(&factory.describe()).unwrap()
    );
    assert!(!blob.contains("sk-secret-value"));
    let described = factory.describe();
    let endpoint = described.roles["task"].endpoint.as_ref().unwrap();
    assert_eq!(endpoint.api_key_env.as_deref(), Some("LOCAL_LLM_KEY"));
    assert!(endpoint.local);
}

#[test]
fn call_budget_fails_closed_after_limit_and_tracks_failures() {
    let budget = CallBudget::new(Some(2), None).unwrap();
    budget.charge("task").unwrap();
    budget.charge("task").unwrap();
    let error = budget.charge("judge").unwrap_err();
    match &error {
        LmError::BudgetExhausted { reason, role } => {
            assert_eq!(reason, "2 LM calls");
            assert_eq!(role, "judge");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        error.to_string(),
        "LM budget exhausted (2 LM calls) before a judge call"
    );
    let snapshot = budget.snapshot();
    assert_eq!(snapshot.calls.get("task"), Some(&2));
    assert_eq!(snapshot.total_calls, 2);
    assert_eq!(snapshot.refused_calls, 1);
    assert!(snapshot.exhausted);
    assert_eq!(snapshot.exhausted_reason.as_deref(), Some("2 LM calls"));
    budget.record_error("task", &LmError::IncompleteGeneration);
    budget.record_failure("task", "IncompleteGeneration");
    let snapshot = budget.snapshot();
    assert_eq!(snapshot.failures["task"]["IncompleteGeneration"], 2);
    assert!(CallBudget::new(Some(0), None).is_err());
    assert!(CallBudget::new(None, Some(0.0)).is_err());
    assert!(CallBudget::new(None, Some(f64::NAN)).is_err());
    assert!(CallBudget::new(None, Some(f64::INFINITY)).is_err());
}

#[test]
fn wall_clock_budget_and_retry_policy_are_bounded() {
    let ticks = Arc::new(AtomicU32::new(0));
    let clock = Arc::clone(&ticks);
    let budget = CallBudget::with_clock(Some(10), Some(10.0), move || {
        f64::from(clock.load(Ordering::SeqCst)) / 10.0
    })
    .unwrap();
    budget.charge("task").unwrap();
    ticks.store(110, Ordering::SeqCst);
    let error = budget.charge("task").unwrap_err();
    assert!(error.to_string().contains("wall clock 10s"));

    let policy = RetryPolicy::default();
    assert_eq!(policy.max_retries(), 2);
    assert_eq!(policy.max_attempts(), 3);
    assert_close(policy.delay_for_retry(0), 0.5);
    assert_close(policy.delay_for_retry(1), 1.0);
    assert_close(policy.delay_for_retry(2), 2.0);
    assert_close(policy.delay_for_retry(20), 30.0);
    assert!(RetryPolicy::is_retryable_status(500));
    assert!(RetryPolicy::is_retryable_status(503));
    assert!(RetryPolicy::is_retryable_status(429));
    assert!(!RetryPolicy::is_retryable_status(401));
    assert!(!RetryPolicy::is_retryable_status(403));
    assert!(RetryPolicy::from_retries(9).is_err());
    assert!(RetryPolicy::new(1, -1.0, 2.0, 30.0).is_err());
    assert_close(validate_timeout_seconds(120.0).unwrap(), 120.0);
    assert!(validate_timeout_seconds(0.0).is_err());
    assert!(validate_timeout_seconds(1800.1).is_err());
}

#[test]
fn budget_guard_fails_closed_on_tokens_and_wraps_mock_client() {
    let guard = BudgetGuard::new(CallBudget::new(Some(3), None).unwrap(), Some(100)).unwrap();
    guard.charge("task").unwrap();
    assert_eq!(guard.remaining_tokens(), Some(100));
    guard.record_usage(&UsageSnapshot::new(60, 40).with_cost(0.25));
    assert_eq!(guard.tokens_used(), 100);
    assert_eq!(guard.remaining_tokens(), Some(0));
    assert!(guard.exhausted());
    let error = guard.charge("task").unwrap_err();
    match &error {
        LmError::BudgetExhausted { reason, role } => {
            assert_eq!(reason, "100 tokens");
            assert_eq!(role, "task");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let snapshot = guard.snapshot();
    assert_eq!(snapshot.tokens_used, 100);
    assert_eq!(snapshot.refused_token_calls, 1);
    assert_eq!(snapshot.usage.prompt_tokens, 60);
    assert_eq!(snapshot.usage.completion_tokens, 40);
    assert_eq!(snapshot.budget.total_calls, 1);
    assert!(BudgetGuard::new(CallBudget::unbounded(), Some(0)).is_err());

    let mock = MockLlm::new([
        LlmResponse::new("first", UsageSnapshot::new(5, 2)),
        LlmResponse::new("second", UsageSnapshot::new(5, 2)),
    ]);
    let budget = CallBudget::new(Some(1), None).unwrap();
    let wrapped = BudgetedLm::new(
        &mock,
        Role::Task,
        BudgetGuard::new(budget.clone(), None).unwrap(),
    );
    let request = chat_request();
    assert_eq!(wrapped.complete(&request).unwrap().text, "first");
    let error = wrapped.complete(&request).unwrap_err();
    assert!(matches!(error, LmError::BudgetExhausted { .. }));
    assert_eq!(mock.requests().len(), 1);
    assert_eq!(budget.snapshot().total_calls, 1);
    assert_eq!(budget.snapshot().failures.get("task"), None);
}

#[test]
fn mock_llm_replays_fifo_records_requests_and_fails_closed() {
    let first = LlmResponse::new("one", UsageSnapshot::new(1, 2))
        .with_model("openai/task")
        .with_finish_reason("stop");
    let second = LlmResponse::new("two", UsageSnapshot::new(3, 4)).with_finish_reason("length");
    let mock = MockLlm::new([first.clone(), second.clone()]);
    assert_eq!(mock.remaining(), 2);
    let one = LlmRequest::new("openai/task", vec![ChatMessage::user("q1")]);
    let two = LlmRequest::new("openai/task", vec![ChatMessage::user("q2")])
        .with_max_tokens(64)
        .with_temperature(0.0);
    assert_eq!(mock.complete(&one).unwrap(), first);
    assert_eq!(mock.complete(&two).unwrap(), second);
    assert_eq!(mock.remaining(), 0);
    assert_eq!(mock.requests(), vec![one.clone(), two]);
    let error = mock.complete(&one).unwrap_err();
    assert!(matches!(error, LmError::MockExhausted));
    assert_eq!(mock.requests().len(), 3);
    assert_eq!(mock.remaining(), 0);
    let taken = mock.take_requests();
    assert_eq!(taken.len(), 3);
    assert!(mock.requests().is_empty());

    let scripted = MockLlm::from_outcomes([
        Ok(LlmResponse::new("ok", UsageSnapshot::default())),
        Err(LmError::Client("boom".to_owned())),
    ]);
    assert_eq!(scripted.complete(&one).unwrap().text, "ok");
    assert!(matches!(
        scripted.complete(&one).unwrap_err(),
        LmError::Client(_)
    ));
    assert_eq!(scripted.remaining(), 0);
    let checked =
        LlmResponse::new("partial", UsageSnapshot::default()).with_finish_reason("length");
    assert!(matches!(
        checked.check_complete().unwrap_err(),
        LmError::IncompleteGeneration
    ));
    assert!(
        LlmResponse::new("done", UsageSnapshot::default())
            .with_finish_reason("stop")
            .check_complete()
            .is_ok()
    );
}

#[test]
fn role_selection_defaults_match_upstream_layout() {
    let spec = EvolutionSpec::new("openai/refl", "openai/task");
    let roles = spec.role_specs();
    assert_eq!(roles.len(), 5);
    assert_eq!(roles[&Role::Task].model, "openai/task");
    assert!(roles[&Role::Task].temperature.is_none());
    assert_eq!(roles[&Role::Judge].model, "openai/task");
    assert_temperature(roles[&Role::Judge].temperature, 0.0);
    assert_eq!(roles[&Role::Reflection].model, "openai/refl");
    assert_temperature(roles[&Role::Reflection].temperature, 1.0);
    assert_eq!(
        roles[&Role::Reflection].max_tokens,
        Some(DEFAULT_REFLECTION_MAX_TOKENS)
    );
    assert_eq!(roles[&Role::Reflection].max_tokens, Some(32_000));
    assert_eq!(roles[&Role::Dataset].model, "openai/task");
    assert_eq!(roles[&Role::Relevance].model, "openai/task");
    assert_temperature(roles[&Role::Relevance].temperature, 0.0);
    assert_eq!(Role::ALL.map(Role::as_str), ROLES);

    let custom = EvolutionSpec::new("openai/refl", "openai/task")
        .with_judge_model("anthropic/judge")
        .with_dataset_model("openai/dataset")
        .with_reflection_max_tokens(1536);
    let roles = custom.role_specs();
    assert_eq!(roles[&Role::Judge].model, "anthropic/judge");
    assert_eq!(roles[&Role::Dataset].model, "openai/dataset");
    assert_eq!(roles[&Role::Task].model, "openai/task");
    assert_eq!(roles[&Role::Reflection].max_tokens, Some(1536));

    let fallback = EvolutionSpec::new("openai/refl", "openai/task")
        .with_judge_model("")
        .with_dataset_model("");
    let roles = fallback.role_specs();
    assert_eq!(roles[&Role::Judge].model, "openai/task");
    assert_eq!(roles[&Role::Dataset].model, "openai/task");

    let judge_only =
        EvolutionSpec::new("openai/refl", "openai/task").with_judge_model("anthropic/judge");
    let roles = judge_only.role_specs();
    assert_eq!(roles[&Role::Judge].model, "anthropic/judge");
    assert_eq!(roles[&Role::Dataset].model, "anthropic/judge");
    assert_eq!(roles[&Role::Relevance].model, "openai/task");

    let reflection_endpoint = Endpoint::new("http://127.0.0.1:11435/v1", None, false).unwrap();
    let roles = EvolutionSpec::new("openai/refl", "openai/task")
        .with_reflection_endpoint(reflection_endpoint)
        .role_specs();
    assert_eq!(
        roles[&Role::Reflection]
            .endpoint
            .as_ref()
            .unwrap()
            .api_base(),
        "http://127.0.0.1:11435/v1"
    );
    assert!(roles[&Role::Task].endpoint.is_none());
}

#[test]
fn factory_validates_roles_endpoints_and_shares_budget() {
    assert!(
        Role::parse("chef")
            .unwrap_err()
            .to_string()
            .contains("unknown")
    );
    assert_eq!(Role::parse("reflection").unwrap(), Role::Reflection);
    assert_eq!("task".parse::<Role>().unwrap(), Role::Task);
    assert_eq!(Role::Task.to_string(), "task");

    let endpoint = local_endpoint();
    let roles: BTreeMap<Role, RoleSpec> = BTreeMap::from([(Role::Task, RoleSpec::new("llama3"))]);
    let prefix_error = ModelFactory::new(
        roles.clone(),
        FactoryOptions::new().with_endpoint(endpoint.clone()),
    )
    .unwrap_err();
    assert!(prefix_error.to_string().contains("prefix"));
    let timeout_error = ModelFactory::new(
        roles.clone(),
        FactoryOptions::new()
            .with_endpoint(endpoint.clone())
            .with_timeout_seconds(0.0),
    )
    .unwrap_err();
    assert!(timeout_error.to_string().contains("timeout"));
    let retry_error = ModelFactory::new(
        roles.clone(),
        FactoryOptions::new()
            .with_endpoint(endpoint.clone())
            .with_num_retries(50),
    )
    .unwrap_err();
    assert!(retry_error.to_string().contains("retries"));
    let empty_error = ModelFactory::new(
        BTreeMap::from([(Role::Task, RoleSpec::new(""))]),
        FactoryOptions::new(),
    )
    .unwrap_err();
    assert!(empty_error.to_string().contains("non-empty"));
    let tokens_error = ModelFactory::new(
        BTreeMap::from([(Role::Task, RoleSpec::new("openai/x").with_max_tokens(0))]),
        FactoryOptions::new(),
    )
    .unwrap_err();
    assert!(tokens_error.to_string().contains("positive"));

    let spec = EvolutionSpec::new("openai/refl", "openai/task");
    let budget = CallBudget::new(Some(4), None).unwrap();
    let options = FactoryOptions::new()
        .with_endpoint(endpoint)
        .with_timeout_seconds(5.0)
        .with_num_retries(1)
        .with_budget(budget.clone())
        .with_cache(false);
    let factory = evolution_factory(&spec, options).unwrap();
    let binding = factory.kwargs_for(Role::Task).unwrap();
    assert_eq!(binding.model, "openai/task");
    assert_eq!(binding.model_type.as_deref(), Some("chat"));
    assert_eq!(binding.timeout_seconds.to_bits(), 5.0_f64.to_bits());
    assert_eq!(binding.num_retries, 1);
    assert!(!binding.cache);
    assert_eq!(
        binding.api_key.as_ref().unwrap().expose(),
        LOCAL_PLACEHOLDER_KEY
    );
    assert!(binding.endpoint.is_some());
    let description = factory.describe();
    assert_eq!(description.roles.len(), 5);
    assert_eq!(description.roles["reflection"].model, "openai/refl");
    assert_eq!(description.num_retries, 1);
    assert_eq!(description.timeout_seconds.to_bits(), 5.0_f64.to_bits());
    assert!(description.roles["task"].endpoint.as_ref().unwrap().local);

    let updated = factory
        .with_role(Role::Task, RoleSpec::new("openai/other"))
        .unwrap();
    assert_eq!(updated.roles()[&Role::Task].model, "openai/other");
    updated.budget().charge("task").unwrap();
    assert_eq!(budget.snapshot().total_calls, 1);
    assert_eq!(factory.budget().snapshot().total_calls, 1);

    let partial = ModelFactory::new(
        BTreeMap::from([(Role::Task, RoleSpec::new("openai/task"))]),
        FactoryOptions::new(),
    )
    .unwrap();
    let missing = partial.kwargs_for(Role::Reflection).unwrap_err();
    assert!(missing.to_string().contains("no model configured"));
    let plain = partial.kwargs_for(Role::Task).unwrap();
    assert!(plain.api_key.is_none());
    assert!(plain.model_type.is_none());
}

#[test]
fn nous_route_validates_selection_and_formats_requests() {
    assert_eq!(
        MODELS,
        ["anthropic/claude-opus-5.5", "openai/gpt-6.3-astra"]
    );
    assert_eq!(validate_num_predict(1).unwrap(), 1);
    assert_eq!(validate_num_predict(4096).unwrap(), 4096);
    assert!(
        validate_num_predict(0)
            .unwrap_err()
            .to_string()
            .contains("1 to 4096")
    );
    assert!(validate_num_predict(4097).is_err());
    assert!(
        NousRoute::new("qwen4:35b", 32)
            .unwrap_err()
            .to_string()
            .contains("supported Nous")
    );
    assert!(NousRoute::new(MODELS[0], 0).is_err());
    let route = NousRoute::new("openai/gpt-6.3-astra", 32).unwrap();
    assert_eq!(route.model(), "openai/gpt-6.3-astra");
    assert_eq!(route.num_predict(), 32);
    let messages = [ChatMessage::user("hello")];
    let expected_body = "{\"model\": \"openai/gpt-6.3-astra\", \"messages\": [{\"role\": \"user\", \"content\": \"hello\"}], \"max_tokens\": 32, \"reasoning_effort\": \"medium\", \"stream\": true, \"stream_options\": {\"include_usage\": true}}";
    let body = route.request_body(&messages);
    assert_eq!(body, expected_body);
    assert_eq!(
        route.request_sha256(&messages),
        "c13951aca0dc2ba3cd9f38ab270178663327450966773dbb163a55f54798da8a"
    );
    let (body_again, digest_again) = route.request_body_and_hash(&messages);
    assert_eq!(body_again, expected_body);
    assert_eq!(digest_again, sha256_str(expected_body));
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["model"], json!("openai/gpt-6.3-astra"));
    assert_eq!(
        parsed["messages"],
        json!([{"role": "user", "content": "hello"}])
    );
    assert_eq!(parsed["max_tokens"], json!(32));
    assert_eq!(parsed["reasoning_effort"], json!("medium"));
    assert_eq!(parsed["stream"], json!(true));
    assert_eq!(parsed["stream_options"], json!({"include_usage": true}));
}

#[test]
fn nous_key_headers_and_status_helpers() {
    let key = resolve_nous_key_from(Some("  offline-fixture  ")).unwrap();
    assert_eq!(key.expose(), "offline-fixture");
    assert!(!format!("{key:?}").contains("offline-fixture"));
    assert!(
        resolve_nous_key_from(None)
            .unwrap_err()
            .to_string()
            .contains("NOUS_API_KEY")
    );
    assert!(resolve_nous_key_from(Some("   ")).is_err());
    let headers = request_headers(&key);
    assert_eq!(headers["Authorization"], "Bearer offline-fixture");
    assert_eq!(headers["Content-Type"], "application/json");
    assert_eq!(
        headers["User-Agent"],
        "hermes-agent-self-evolution/continuation"
    );
    assert!(validate_nous_status(200).is_ok());
    assert_eq!(
        validate_nous_status(503).unwrap_err().to_string(),
        "Nous returned HTTP 503"
    );
    assert!(validate_local_probe_status(200).is_ok());
    assert_eq!(
        validate_local_probe_status(307).unwrap_err().to_string(),
        "local Ollama returned HTTP 307"
    );
}

#[test]
fn nous_stream_assembly_matches_reference_receipt_hash() {
    let route = NousRoute::new("openai/gpt-6.3-astra", 1536).unwrap();
    let events = [
        r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "ACTION"}}]}"#,
        r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": ": inspect"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 9, "cost": 0.001, "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 10}}}"#,
        "data: [DONE]",
    ];
    let completion = assemble_stream(events).unwrap();
    assert_eq!(completion.models, vec!["openai/gpt-6.3-astra".to_owned()]);
    assert_eq!(completion.text, "ACTION: inspect");
    assert_eq!(completion.finishes, vec!["stop".to_owned()]);
    let fixed_hash = "a".repeat(64);
    let (receipt, result) = finish_completion(&route, &completion, &fixed_hash, 1.23456).unwrap();
    assert_eq!(receipt.provider, "nous");
    assert_eq!(receipt.prompt, 50);
    assert_eq!(receipt.output, 9);
    assert_eq!(receipt.cost.to_bits(), 0.001_f64.to_bits());
    assert_eq!(
        receipt.cache,
        json!({"cached_tokens": 20, "cache_write_tokens": 10})
    );
    assert_eq!(receipt.finish, vec!["stop".to_owned()]);
    assert_eq!(receipt.num_predict, 1536);
    assert_eq!(receipt.request_sha256, fixed_hash);
    assert_eq!(result.text, "ACTION: inspect");
    assert!(result.incomplete.is_none());
    assert_eq!(
        result.receipt_sha256,
        receipt_hash(&receipt.to_value().unwrap())
    );
    assert_eq!(result.prompt_tokens, 50);
    assert_eq!(result.output_tokens, 9);
    assert_close(result.seconds, 1.235);
    assert_eq!(
        result.receipt_sha256,
        "d0ac43b166b21cd24a220a04a6f2804394f2142016b9d1046865298a7b48f7c6"
    );

    let length_events = [
        r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0}}"#,
    ];
    let (_, length_result) = route
        .complete_stream(length_events, &fixed_hash, 0.5)
        .unwrap();
    assert_eq!(length_result.text, "");
    assert_eq!(length_result.incomplete.as_deref(), Some("length"));
    assert_close(length_result.seconds, 0.5);

    let empty_events = [
        r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "   "}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0}}"#,
    ];
    let (_, empty_result) = route
        .complete_stream(empty_events, &fixed_hash, 0.5)
        .unwrap();
    assert_eq!(empty_result.text, "");
    assert_eq!(empty_result.incomplete.as_deref(), Some("empty"));
}

#[test]
fn nous_stream_rejects_invalid_responses() {
    let route = NousRoute::new("openai/gpt-6.3-astra", 1536).unwrap();
    let fixed_hash = "a".repeat(64);
    let cases = [
        (
            r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 1, "delta": {"content": "x"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}}"#,
            "expected one completion",
        ),
        (
            r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}"#,
            "missing Nous usage",
        ),
        (
            r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}}"#,
            "unsupported Nous finish status",
        ),
        (
            r#"data: {"model": "anthropic/claude-opus-5.5", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}}"#,
            "mismatched request model",
        ),
        (
            r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0, "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 6}}}"#,
            "invalid cache writes",
        ),
        (
            r#"data: {"model": "openai/gpt-6.3-astra", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": -1}}"#,
            "invalid reported cost",
        ),
        ("data: not-json", "expected ident"),
    ];
    for (line, expected) in cases {
        let error = route.complete_stream([line], &fixed_hash, 0.0).unwrap_err();
        assert!(error.to_string().contains(expected), "{line}: {error}");
    }
}

#[test]
fn local_probe_packet_and_response_validation() {
    let good_packet = json!({"model": "qwen4:35b", "messages": [], "stream": false});
    assert_eq!(
        validate_local_probe_packet_from(&good_packet, Some("qwen4:35b")).unwrap(),
        "qwen4:35b"
    );
    let mismatch = validate_local_probe_packet_from(&good_packet, Some("nemotron-3-super:latest"))
        .unwrap_err();
    assert!(
        mismatch
            .to_string()
            .contains("Expected the configured local model")
    );
    let bad_stream = json!({"model": "qwen4:35b", "messages": [], "stream": true});
    assert!(validate_local_probe_packet_from(&bad_stream, Some("qwen4:35b")).is_err());
    let missing_stream = json!({"model": "qwen4:35b", "messages": []});
    assert!(validate_local_probe_packet_from(&missing_stream, Some("qwen4:35b")).is_err());
    let unknown =
        validate_local_probe_packet_from(&good_packet, Some("qwen2.5:3b-instruct")).unwrap_err();
    assert!(unknown.to_string().contains("EVOLUTION_LOCAL_MODEL"));
    assert!(validate_local_probe_packet_from(&good_packet, None).is_err());

    let good = json!({
        "model": "qwen4:35b",
        "done": true,
        "done_reason": "stop",
        "message": {"content": "42"},
    });
    assert_eq!(
        validate_local_probe_response(&good, "qwen4:35b").unwrap(),
        "42"
    );
    let different = json!({
        "model": "other",
        "done": true,
        "done_reason": "stop",
        "message": {"content": "42"},
    });
    assert!(
        validate_local_probe_response(&different, "qwen4:35b")
            .unwrap_err()
            .to_string()
            .contains("different or missing model")
    );
    for bad in [
        json!({"model": "qwen4:35b", "done": false, "done_reason": "stop", "message": {"content": "42"}}),
        json!({"model": "qwen4:35b", "done": true, "done_reason": "length", "message": {"content": "42"}}),
        json!({"model": "qwen4:35b", "done": true, "done_reason": "stop", "message": {"content": "  "}}),
        json!({"model": "qwen4:35b", "done": true, "done_reason": "stop", "message": {"content": 42}}),
        json!({"model": "qwen4:35b", "done": 1, "done_reason": "stop", "message": {"content": "42"}}),
    ] {
        assert!(
            validate_local_probe_response(&bad, "qwen4:35b")
                .unwrap_err()
                .to_string()
                .contains("incomplete model decision")
        );
    }
}

#[test]
fn nous_receipt_hash_and_record_parsing_match_reference() {
    let receipt = json!({
        "provider": "nous",
        "models": ["openai/gpt-6.3-astra"],
        "prompt": 50,
        "output": 9,
        "cost": 0.001,
        "cache": {"cached_tokens": 20, "cache_write_tokens": 10},
        "finish": ["stop"],
        "num_predict": 1536,
        "request_sha256": "a".repeat(64),
    });
    assert_eq!(
        receipt_hash(&receipt),
        "d0ac43b166b21cd24a220a04a6f2804394f2142016b9d1046865298a7b48f7c6"
    );
    let parsed = parse_record(&receipt.to_string()).unwrap();
    assert_eq!(parsed, receipt);
    let duplicate = parse_record(r#"{"provider":"nous","provider":"other"}"#).unwrap_err();
    assert!(duplicate.to_string().contains("duplicate"));
    let not_object = parse_record("[1, 2]").unwrap_err();
    assert!(
        not_object
            .to_string()
            .contains("expected a continuation record")
    );
}

#[test]
fn verify_meter_reconciles_usage_and_bindings() {
    let model = "openai/gpt-6.3-astra";
    let receipt = json!({
        "provider": "nous",
        "models": [model],
        "prompt": 50,
        "output": 9,
        "cost": 0.001,
        "cache": {"cached_tokens": 20, "cache_write_tokens": 10},
        "finish": ["stop"],
        "num_predict": 1536,
    });
    let row = json!({
        "model": model,
        "calls": 1,
        "actions": ["inspect"],
        "prompt_tokens": 50,
        "output_tokens": 9,
        "prompt_tokens_reported_calls": 1,
        "num_predict": 1536,
    });
    let summary = verify_meter(std::slice::from_ref(&row), std::slice::from_ref(&receipt)).unwrap();
    assert_close(summary.cost, 0.001);
    assert_eq!(summary.requests, 1);
    assert!(!summary.bound);

    // Exact Python json.dumps exponent formatting in receipt_hash:
    assert_eq!(
        receipt_hash(&json!({"cost": 1e-7})),
        "b4ec1c51d2b55b15b93bb26cae95f5cfeba388b5f984f6b3c87855b9593041ec"
    );

    // Mismatched actions length must fail closed instead of silently zipping 0 times:
    let mut bad_actions = row.clone();
    bad_actions["actions"] = json!([]);
    assert!(
        verify_meter(
            std::slice::from_ref(&bad_actions),
            std::slice::from_ref(&receipt)
        )
        .is_err()
    );

    let mut bound_receipt = receipt.clone();
    bound_receipt["request_sha256"] = json!("a".repeat(64));
    let bound_digest = receipt_hash(&bound_receipt);
    let mut bound_row = row.clone();
    bound_row["receipt_sha256"] = json!([bound_digest]);
    let summary = verify_meter(
        std::slice::from_ref(&bound_row),
        std::slice::from_ref(&bound_receipt),
    )
    .unwrap();
    assert!(summary.bound);
    let jsonl =
        verify_meter_jsonl(&format!("{bound_row}\n"), &format!("{bound_receipt}\n")).unwrap();
    assert!(jsonl.bound);
    assert_eq!(jsonl.requests, 1);

    let row_without_digest = verify_meter(
        std::slice::from_ref(&row),
        std::slice::from_ref(&bound_receipt),
    )
    .unwrap_err();
    assert!(
        row_without_digest
            .to_string()
            .contains("ordered receipts differ")
    );
    let receipt_without_digest = verify_meter(
        std::slice::from_ref(&bound_row),
        std::slice::from_ref(&receipt),
    )
    .unwrap_err();
    assert!(
        receipt_without_digest
            .to_string()
            .contains("missing or malformed continuation request hash")
    );
    let extra = verify_meter(std::slice::from_ref(&row), &[]).unwrap_err();
    assert!(extra.to_string().contains("incomplete or extra"));

    for (field, replacement, expected) in [
        ("prompt", json!(51), "episode usage differs from receipts"),
        ("output", json!(8), "episode usage differs from receipts"),
        (
            "finish",
            json!(["length"]),
            "receipt route, limit or finish differs from episode",
        ),
        (
            "models",
            json!(["other"]),
            "missing or mismatched request model",
        ),
        (
            "provider",
            json!("local"),
            "receipt route, limit or finish differs from episode",
        ),
        (
            "num_predict",
            json!(32),
            "receipt route, limit or finish differs from episode",
        ),
        (
            "num_predict",
            json!(1536.0),
            "num_predict must be an integer",
        ),
        (
            "cache",
            json!({"cache_write_tokens": 51}),
            "invalid cache writes",
        ),
    ] {
        let mut changed = receipt.clone();
        let object = changed.as_object_mut().unwrap();
        *object.get_mut(field).unwrap() = replacement;
        let error =
            verify_meter(std::slice::from_ref(&row), std::slice::from_ref(&changed)).unwrap_err();
        assert!(error.to_string().contains(expected), "{field}: {error}");
    }
}
