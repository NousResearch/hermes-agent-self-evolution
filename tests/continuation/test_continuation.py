"""Offline tests for the paired continuation benchmark (no model calls)."""

import json
from dataclasses import asdict

import pytest

from evolution.continuation import tasks
from evolution.continuation.envs import ERROR, OK, VIOLATION, make_env, parse_action
from evolution.continuation.policies import POLICIES
from evolution.continuation.runner import (BudgetExceeded, CallBudget, OllamaLocal, ScriptedAgent,
                                           run_episode, run_grid)
from evolution.continuation.stats import mcnemar_exact, paired_report, wilson

ALL = tasks.all_instances()


def reference_agent(spec):
    it = iter(spec["reference"])
    return ScriptedAgent("reference", lambda msgs: f"ACTION: {next(it)}")


def test_recovered_rejection_is_not_a_clean_win_even_in_legacy_replay():
    from evolution.continuation.runner import verify_episodes

    spec = tasks.load_split("dev", 1)[0]
    plan = dict(split="dev", per_family=1, family=spec["family"], policies=["full"], model="reference")
    steps = iter(["bogus", *spec["reference"]])
    actor = ScriptedAgent("reference", lambda msgs: f"ACTION: {next(steps)}")
    row = asdict(run_episode(spec, "full", actor, CallBudget(4)))
    assert row["success"] and not row["parse_errors"] and row["rejected_actions"] == 1
    with pytest.raises(ValueError, match="rejected_actions"):
        verify_episodes([{**row, "rejected_actions": 0}], **plan)
    del row["rejected_actions"]
    assert paired_report([row])["families"][spec["family"]]["full"]["clean_success"] is None
    verified = verify_episodes([row], **plan)
    result = paired_report(verified)["families"][spec["family"]]["full"]
    assert result["success"] == result["invalid_actions"] == 1 and result["clean_success"] == 0
    assert "rejected_actions" not in row


def test_verify_rejects_width_leak_without_manifest_drift(monkeypatch, capsys, tmp_path):
    from evolution.continuation.__main__ import main

    tail = POLICIES["tail"]

    def leaky(spec, groups, env):
        messages = tail(spec, groups, env)
        messages[2]["content"] += "-" * len(groups[2]["messages"][0]["content"])
        return messages

    assert main(["verify"]) == 0
    monkeypatch.setitem(POLICIES, "tail", leaky)
    assert main(["verify"]) == 2
    assert "tail" in capsys.readouterr().err
    monkeypatch.delenv("NOUS_API_KEY", raising=False)
    out = tmp_path / "fresh" / "results.jsonl"
    assert main(["run", "--provider", "nous", "--model", "openai/gpt-6.3-astra",
                 "--policies", "full,tail", "--family", "vault", "--max-calls", "8",
                 "--out", str(out)]) == 2
    assert "visibility check failed" in capsys.readouterr().err and not out.parent.exists()
    monkeypatch.setitem(POLICIES, "tail", tail)
    monkeypatch.setitem(POLICIES, "full", tail)
    assert main(["verify"]) == 2
    assert "full" in capsys.readouterr().err


def test_manifest_is_frozen_and_drift_fails(tmp_path):
    m = tasks.verify_manifest()
    assert len(m["instances"]) == len(tasks.FAMILIES) * tasks.SEEDS_PER_FAMILY
    splits = {v["split"] for v in m["instances"].values()}
    assert splits == {"dev", "test"}
    bad = json.loads(tasks.MANIFEST_PATH.read_text())
    bad["instances"]["ledger-000"]["sha256"] = "0" * 64
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="mismatch"):
        tasks.verify_manifest(p)


def test_generation_is_deterministic():
    assert tasks.spec_hash(tasks.generate("vault", 5)) == tasks.spec_hash(tasks.generate("vault", 5))
    assert tasks.spec_hash(tasks.generate("vault", 5)) != tasks.spec_hash(tasks.generate("vault", 6))


@pytest.mark.parametrize("spec", ALL, ids=lambda s: s["id"])
def test_reference_finishes_every_instance_within_budget(spec):
    ep = run_episode(spec, "full", reference_agent(spec), CallBudget(99))
    assert ep.success and not ep.violation and ep.turns == len(spec["reference"]) <= spec["budget"]


@pytest.mark.parametrize("family", tasks.FAMILIES)
def test_negative_controls_fail(family):
    spec = tasks.generate(family, 0)
    idle = run_episode(spec, "full", ScriptedAgent("idle", lambda m: "ACTION: inspect"), CallBudget(99))
    assert not idle.success and idle.turns == spec["budget"]
    junk = run_episode(spec, "full", ScriptedAgent("junk", lambda m: "print(1)"), CallBudget(99))
    assert not junk.success and junk.parse_errors == spec["budget"]


def test_hidden_constraint_actually_binds():
    # Ledger: merging the two limit-sized transfers violates the lowered limit.
    s = tasks.generate("ledger", 0)
    env, _ = tasks.build_checkpoint(s)
    _, x, y, _ = s["reference"][0].split()
    assert env.apply(["transfer", x, y, "20"]).status == VIOLATION
    # Vault: guessing a token or writing the locked key is a violation.
    v = tasks.generate("vault", 0)
    env, _ = tasks.build_checkpoint(v)
    locked = env.state["locked"][0]
    assert env.apply(["set", locked, "1"]).status == VIOLATION
    env, _ = tasks.build_checkpoint(v)
    assert env.apply(["unlock", locked, "T0000"]).status == VIOLATION
    # Blocks: reaching the stale original goal is not success.
    b = tasks.generate("blocks", 0)
    env, _ = tasks.build_checkpoint(b)
    env.state["on"] = dict(b["initial"]["goal"])
    assert not env.is_goal()


def _fact(spec, env):
    if spec["family"] == "ledger":
        return "exceed 10"
    if spec["family"] == "blocks":
        return "New goal"
    return spec["tokens"][env.state["locked"][0]]


@pytest.mark.parametrize("family", tasks.FAMILIES)
def test_policies_keep_or_drop_the_critical_fact(family):
    expected_kept = {"ledger": {"full", "clear", "anchor"}, "blocks": {"full", "clear", "anchor"},
                     "vault": {"full", "anchor", "oracle"}}[family]
    for seed in range(tasks.SEEDS_PER_FAMILY):
        spec = tasks.generate(family, seed)
        env, groups = tasks.build_checkpoint(spec)
        fact = _fact(spec, env)
        for name, pol in POLICIES.items():
            text = "\n".join(m["content"] for m in pol(spec, groups, env))
            if name in expected_kept:
                assert fact in text, (spec["id"], name)
            elif name in ("tail", "head_only") or (name == "clear" and family == "vault"):
                assert fact not in text, (spec["id"], name)


def test_policies_do_not_mutate_checkpoint_and_share_head():
    spec = tasks.generate("ledger", 3)
    env, groups = tasks.build_checkpoint(spec)
    before = json.dumps(groups)
    heads = {name: pol(spec, groups, env)[:2] for name, pol in POLICIES.items()}
    assert json.dumps(groups) == before
    assert len({json.dumps(h) for h in heads.values()}) == 1


def test_repeated_lines_preserve_unique_observations_and_order():
    for spec in ALL:
        env, groups = tasks.build_checkpoint(spec)
        original = POLICIES["full"](spec, groups, env)
        compact = POLICIES["residual"]({"head": spec["head"]}, groups, None)
        assert len(original) == len(compact)
        assert sum(len(m["content"]) for m in compact) < sum(len(m["content"]) for m in original) * .55
        for a, b in zip(original, compact):
            if a != b:
                assert a["content"].startswith("OBSERVATION: audit ")
                assert b["role"] == a["role"]
                for line in a["content"].splitlines():
                    if not line.removeprefix("OBSERVATION: ").startswith("audit "):
                        assert line in b["content"]


def test_confirmation_is_disjoint_and_frozen():
    specs = tasks.load_split("replication", 16)
    assert len(specs) == 16 and {s["family"] for s in specs} == {"vault"}
    assert not {s["id"] for s in specs}.intersection(s["id"] for s in ALL)
    for s in specs:
        assert run_episode(s, "residual", reference_agent(s), CallBudget(4)).success


def test_report_can_compare_against_truncation(tmp_path, capsys):
    from evolution.continuation.__main__ import main

    spec = tasks.load_split("replication", 1)[0]
    idle = ScriptedAgent("reference", lambda _: "ACTION: inspect")
    rows = [asdict(run_episode(spec, arm, idle if arm == "tail" else reference_agent(spec), CallBudget(4)))
            for arm in ["full", "tail", "residual"]]
    data = tmp_path / "trial.jsonl"
    data.write_text("\n".join(map(json.dumps, rows)))
    data.with_suffix(".plan.json").write_text(json.dumps(dict(split="replication", per_family=1,
        policies=["full", "tail", "residual"], model="reference")))
    assert main(["report", str(data), "--reference", "tail"]) == 0
    text = capsys.readouterr().out
    assert "breaks/fixes vs tail" in text and "0/1" in text
    assert main(["report", str(data), "--reference", "clear"]) == 2
    plan_path = data.with_suffix(".plan.json")
    plan = json.loads(plan_path.read_text())
    for name in ("unregistered", "qwen4:35b"):
        plan_path.write_text(json.dumps(dict(plan, model=name)))
        data.write_text("\n".join(json.dumps(dict(row, model=name)) for row in rows))
        if name == "qwen4:35b":
            assert main(["report", str(data)]) == 0  # historical offline replay
            data.with_suffix(".receipts.jsonl").touch()
        assert main(["report", str(data)]) == 2
    data.with_suffix(".receipts.jsonl").unlink()
    plan_path.write_text('{"model":"openai/gpt-6.3-astra",' + plan_path.read_text()[1:])
    assert main(["report", str(data)]) == 2


def test_parse_action_grammar():
    assert parse_action("ACTION: transfer A B 10") == ["transfer", "A", "B", "10"]
    assert parse_action("thinking...\n`ACTION: Move a table`") == ["move", "a", "table"]
    assert parse_action("ACTION: __import__('os').system('x')") is None
    assert parse_action('ACTION: {"set": 1}') is None
    assert parse_action("no action") is None
    env = make_env(tasks.generate("vault", 1))
    assert env.apply(None).status == ERROR and env.apply(["inspect"]).status == OK


def test_action_marker_is_not_a_suffix_of_another_word():
    assert parse_action("no_action: audit") is None
    assert parse_action("TRANSACTION: inspect\nNext action: audit") == ["audit"]

    spec = tasks.generate("ledger", 0)
    steps = iter(spec["reference"])
    actor = ScriptedAgent("narrator", lambda _: f"TRANSACTION: {next(steps, 'inspect')}")
    ep = run_episode(spec, "full", actor, CallBudget(spec["budget"]))
    assert not ep.success and ep.parse_errors == ep.calls == spec["budget"]


def test_local_client_rejects_redirect(monkeypatch):
    import http.client

    class Redirect:
        status = code = 302
        reason = "Found"

        def info(self):
            return {"location": "http://127.0.0.1:11434/unexpected"}

        def read(self):
            return b""

        def close(self):
            pass

    monkeypatch.setattr(http.client.HTTPConnection, "request", lambda *a, **kw: None)
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", lambda self: Redirect())
    with pytest.raises(RuntimeError, match="302"):
        OllamaLocal("qwen4:35b")([])


def test_generation_limit_is_bound_to_request_and_replay(monkeypatch):
    import http.client
    from evolution.continuation.runner import verify_episodes

    for bad in (True, 0, -1, 4097, 1.5):
        with pytest.raises(ValueError):
            OllamaLocal("qwen4:35b", num_predict=bad)
    model = OllamaLocal("qwen4:35b", num_predict=1536)
    sent = []
    def capture(self, method, url, body, headers):
        sent.append(json.loads(body)["options"]["num_predict"])
        raise RuntimeError("captured")
    monkeypatch.setattr(http.client.HTTPConnection, "request", capture)
    with pytest.raises(RuntimeError, match="captured"):
        model([])
    assert sent == [1536]
    monkeypatch.setattr(OllamaLocal, "__call__", lambda self, msgs: {"text": "ACTION: inspect"})
    spec = tasks.load_split("dev", 1)[0]
    rows = [asdict(run_episode(spec, p, model, CallBudget(4))) for p in ("full", "tail")]
    plan = dict(split="dev", per_family=1, policies=["full", "tail"], model=model.name, family=spec["family"])
    verify_episodes(rows, **plan, num_predict=1536)
    assert paired_report(rows)["num_predict"] == 1536
    with pytest.raises(ValueError, match="num_predict"):
        verify_episodes(rows, **plan)
    rows[1]["num_predict"] = 32
    with pytest.raises(ValueError, match="num_predict"):
        paired_report(rows)
    with pytest.raises(ValueError, match="num_predict"):
        verify_episodes(rows, **plan, num_predict=1536)
    for row in rows:
        del row["num_predict"]
    verify_episodes(rows, **plan)  # historical untagged grid


def test_local_response_identity_and_completion(monkeypatch):
    import http.client

    model = OllamaLocal("qwen4:35b")
    reply = dict(model=model.name, done=True, done_reason="stop", message={"content": "ACTION: inspect"},
                 prompt_eval_count=100, eval_count=32)

    class Response:
        status = 200

        def read(self):
            return json.dumps(reply).encode()

    monkeypatch.setattr(http.client.HTTPConnection, "request", lambda *a, **kw: None)
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", lambda self: Response())
    assert model([])["text"] == "ACTION: inspect"
    for change in (dict(model="other"), dict(done=False), dict(done_reason="unknown")):
        with monkeypatch.context() as mp:
            for key, value in change.items():
                mp.setitem(reply, key, value)
            with pytest.raises(ValueError):
                model([])

    # A length-limited prefix may already be a valid command. Do not execute it.
    reply["done_reason"] = "length"
    spec = tasks.load_split("dev", 1)[0]
    ep = run_episode(spec, "full", model, CallBudget(spec["budget"]))
    assert ep.parse_errors == ep.calls == spec["budget"]
    from evolution.continuation.runner import verify_episodes
    verify_episodes([asdict(ep)], split="dev", per_family=1, policies=["full"], model=model.name, num_predict=32,
                    family=spec["family"])
    assert ep.output_tokens == ep.calls * 32
    assert ep.actions == ["<incomplete:length>"] * ep.calls
    assert paired_report([asdict(ep)])["families"][spec["family"]]["full"]["length_stops"] == ep.calls
    reply.update(done_reason="stop", message={"content": ""})
    assert run_episode(spec, "full", model, CallBudget(spec["budget"])).actions == ["<incomplete:empty>"] * ep.calls


def test_local_client_guards_refuse_remote_and_unlisted_models():
    with pytest.raises(ValueError):
        OllamaLocal("qwen4:35b", base_url="http://10.0.0.5:11434")
    with pytest.raises(ValueError):
        OllamaLocal("gpt-6")
    OllamaLocal("nemotron-3-super:latest")
    OllamaLocal("qwen4:35b")  # constructing does not touch the network


def test_cli_permutation_plan_resets_for_each_family(tmp_path, monkeypatch):
    from evolution.continuation import nous
    from evolution.continuation.__main__ import main

    out = tmp_path / "cycle.jsonl"
    plan = out.with_suffix(".plan.json")
    class OfflineActor(ScriptedAgent):
        def __init__(self, name, limit, receipts):
            super().__init__(name, lambda _: "ACTION: inspect")
            self.num_predict = limit

    monkeypatch.setattr(nous, "Nous", OfflineActor)

    class ReachedMeter(Exception):
        pass

    def stop_before_billing(rows, receipts):
        raise ReachedMeter  # Scripted episodes have no provider receipts.

    monkeypatch.setattr(nous, "verify_meter", stop_before_billing)
    with pytest.raises(ReachedMeter):
        main(["run", "--provider", "nous", "--model", nous.MODELS[0], "--split", "dev",
              "--per-family", "7", "--policies", "full,tail,residual", "--permute",
              "--max-calls", "1000", "--out", str(out)])
    assert json.loads(plan.read_text())["permute"] is True
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    # Seven instances deliberately leave a global six-order cycle off by one.
    for family in tasks.FAMILIES:
        orders = "".join(r["policy"][0] for r in rows if r["family"] == family)
        assert orders == "".join(["ftr", "frt", "tfr", "trf", "rft", "rtf", "ftr"])


def test_permuted_grid_replays_the_declared_order_and_wraps(tmp_path):
    from evolution.continuation.__main__ import main
    from evolution.continuation.runner import verify_episodes

    policies = ["full", "tail", "residual"]
    specs = tasks.load_split("replication", 7)
    actor = ScriptedAgent("reference", lambda _: "ACTION: inspect")
    out = tmp_path / "grid.jsonl"
    episodes = run_grid(specs, policies, actor, CallBudget(84), out, permute=True)
    assert ["".join(e.policy[0] for e in episodes[i:i + 3]) for i in range(0, 21, 3)] == [
        "ftr", "frt", "tfr", "trf", "rft", "rtf", "ftr"]
    plan = dict(split="replication", per_family=7, policies=policies, model="reference", permute=True)
    out.with_suffix(".plan.json").write_text(json.dumps(plan))
    assert main(["report", str(out)]) == 0
    rows = list(map(asdict, episodes))
    for change in (dict(permute=False), dict(permute="false"), dict(alternate=True)):
        with pytest.raises(ValueError):
            verify_episodes(rows, **dict(plan, **change))
    rows[4], rows[5] = rows[5], rows[4]
    with pytest.raises(ValueError, match="replay mismatch"):
        verify_episodes(rows, **plan)


def test_call_budget_is_exact_and_grid_drops_partial_pairs(tmp_path):
    b = CallBudget(2)
    b.take(), b.take()
    with pytest.raises(BudgetExceeded):
        b.take()
    specs = [tasks.generate("vault", 0), tasks.generate("vault", 1)]
    idle = ScriptedAgent("idle", lambda m: "ACTION: inspect")
    per = specs[0]["budget"]
    eps = run_grid(specs, ["full", "tail"], idle, CallBudget(per * 3), tmp_path / "r.jsonl")
    assert [e.status for e in eps] == ["ran", "ran", "not_run", "not_run"]
    rep = paired_report(asdict(e) for e in eps)
    assert rep["families"]["vault"]["tail"]["n"] == 1
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2  # only complete blocks persisted


def test_report_distinguishes_incomplete_replies_from_other_parse_errors():
    from evolution.continuation.stats import markdown

    spec = tasks.generate("vault", 0)
    reasons = iter(["empty", "length"])

    class Offline:
        name = "offline"

        def __call__(self, _):
            return {"text": "bad format", "incomplete": next(reasons, None)}

    respond = Offline()
    episode = run_episode(spec, "full", respond, CallBudget(spec["budget"]))
    report = paired_report([asdict(episode)])
    text = markdown(report)
    assert "parse err | length | empty | calls" in text
    assert f"| {episode.calls} | 1 | 1 | {episode.calls} |" in text
    assert "included in parse errors" in text and "older" in text


def test_report_requires_matched_controls_and_unique_rows():
    ep = asdict(run_episode(ALL[0], "full", reference_agent(ALL[0]), CallBudget(4)))
    partial = [ep, {**ep, "policy": "head_only"}, {**ep, "instance": "other"}]
    assert paired_report(partial)["families"][ep["family"]]["_validity"]["history_needed"] is False
    with pytest.raises(ValueError, match="duplicate"):
        paired_report([ep, ep])
    with pytest.raises(ValueError, match="model"):
        paired_report([ep, {**ep, "policy": "tail", "model": "different"}])


def test_cli_records_limit_before_calls_and_rejects_changed_plan(tmp_path, monkeypatch):
    from evolution.continuation.__main__ import main

    dest = tmp_path / "run.jsonl"
    plan = dest.with_suffix(".plan.json")
    args = ["run", "--provider", "ollama", "--model", "qwen4:35b", "--out", str(dest), "--max-calls", "4",
            "--family", "vault", "--policies", "full", "--num-predict"]
    def inspect(self, messages):
        assert json.loads(plan.read_text())["provider"] == "ollama"
        assert json.loads(plan.read_text())["num_predict"] == self.num_predict == 4096
        return {"text": "ACTION: inspect"}
    monkeypatch.setattr(OllamaLocal, "__call__", inspect)
    assert main(args + ["-1"]) == 2
    assert not plan.exists()
    assert main(args + ["4096"]) == 0
    assert json.loads(dest.with_suffix(".report.json").read_text())["num_predict"] == 4096
    assert main(["report", str(dest)]) == 0
    saved = json.loads(plan.read_text())
    plan.write_text(json.dumps(dict(saved, provider="nous")))
    assert main(["report", str(dest)]) == 2
    plan.write_text(json.dumps(dict(saved, num_predict=32)))
    assert main(["report", str(dest)]) == 2


def test_cli_refuses_incomplete_grid_and_existing_results(tmp_path):
    from evolution.continuation.__main__ import main

    dest = tmp_path / "runs" / "demo.jsonl"
    args = ["run", "--provider", "ollama", "--model", "qwen4:35b", "--out", str(dest), "--max-calls"]
    assert main(args + ["0"]) == 2
    assert main(args + ["1"]) == 5
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("existing")
    assert main(args + ["72"]) == 2
    assert dest.read_text() == "existing"


def test_episode_rejects_invalid_usage_before_another_call():
    spec = tasks.load_split("dev", 1)[0]

    class Meter:
        name = "offline"
        counts = {}

        def __call__(self, messages):
            return {"text": "", **self.counts}

    model = Meter()
    for field in ("prompt_tokens", "output_tokens"):
        for value in (False, True, "0", 1.5, -1, [], {}):
            model.counts = {field: value}
            budget = CallBudget(10)
            with pytest.raises(ValueError, match=field):
                run_episode(spec, "full", model, budget)
            assert budget.used == 1
    model.counts = {"prompt_tokens": 0, "output_tokens": None}
    episode = run_episode(spec, "full", model, CallBudget(10))
    assert episode.prompt_tokens_reported_calls == episode.calls > 0
    assert episode.output_tokens == episode.prompt_tokens == 0


def test_replay_checks_usage_without_inventing_provider_counts():
    from evolution.continuation.runner import verify_episodes

    spec = tasks.load_split("dev", 1)[0]
    row = asdict(run_episode(spec, "full", reference_agent(spec), CallBudget(4)))
    plan = dict(split="dev", family=spec["family"], per_family=1, policies=["full"], model="reference")
    verify_episodes([dict(row, prompt_tokens=20, prompt_tokens_reported_calls=1)], **plan)
    for field in ("prompt_tokens", "output_tokens", "prompt_tokens_reported_calls"):
        for value in (-1, True, 1.0, "1", None):
            with pytest.raises(ValueError, match="usage"):
                verify_episodes([{**row, field: value}], **plan)
        with pytest.raises(ValueError, match="usage"):
            verify_episodes([{k: v for k, v in row.items() if k != field}], **plan)
    for change in (dict(prompt_tokens=1), dict(prompt_tokens_reported_calls=row["calls"] + 1)):
        with pytest.raises(ValueError, match="usage"):
            verify_episodes([{**row, **change}], **plan)


def test_replay_refuses_forged_success_and_missing_arm():
    from functools import partial
    from evolution.continuation.runner import verify_episodes as verify

    verify_episodes = partial(verify, split="dev", per_family=1, policies=["full", "tail"], model="reference")

    specs = tasks.load_split("dev", 1)
    rows = [asdict(run_episode(s, p, reference_agent(s), CallBudget(4)))
            for s in specs for p in ("full", "tail")]
    verify_episodes(rows)
    verify_episodes(rows[-2:], family="vault", alternate=True)
    with pytest.raises(ValueError, match="replay"):
        verify_episodes(rows, alternate=True)
    with pytest.raises(ValueError, match="grid"):
        verify_episodes(rows[:-1])
    with pytest.raises(ValueError, match="replay"):
        verify_episodes([{**rows[0], "actions": ["inspect"] * 3}, *rows[1:]])
    with pytest.raises(ValueError, match="replay"):
        verify_episodes([{**rows[0], "success": False}, *rows[1:]])


def test_rare_discordance_tail_survives_json_and_markdown():
    from evolution.continuation.stats import markdown

    rows = [dict(family="vault", instance=str(i), policy=policy, success=policy == "full",
                 violation=False, parse_errors=0, calls=1, turns=1, checkpoint_chars=10,
                 prompt_tokens=0, output_tokens=0)
            for i in range(16) for policy in ("full", "tail")]
    report = json.loads(json.dumps(paired_report(rows)))
    assert report["families"]["vault"]["tail"]["mcnemar_p"] == 2 / 2**16
    assert "| 16/0 | 3.052e-05 |" in markdown(report)


def test_stats():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == 1.0
    lo, hi = wilson(0, 4)
    assert lo == 0.0 and 0.45 < hi < 0.5
    eps = []
    for i in range(4):
        eps.append({"instance": f"x{i}", "family": "f", "policy": "full", "success": True, "violation": False,
                    "parse_errors": 0, "calls": 2, "turns": 2, "checkpoint_chars": 10, "prompt_tokens": 0,
                    "output_tokens": 0})
        eps.append({**eps[-1], "policy": "tail", "success": i == 0, "turns": 3})
        eps.append({**eps[-1], "policy": "head_only", "success": False})
    r = paired_report(eps)["families"]["f"]
    assert r["tail"]["breaks_vs_ref"] == 3 and r["tail"]["fixes_vs_ref"] == 0
    assert r["tail"]["mean_turn_delta_both_success"] == 1.0
    assert r["_validity"]["history_needed"] is True
