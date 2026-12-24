import gzip
import hashlib
import json

import pytest

from evolution.verification.cli import main

STOCK = [(100, 0), (200, 100), (300, 200), (80, 20)]
MATCHED = [(90, 0), (170, 90), (250, 170), (70, 20)]
SOONER = [(90, 0), (170, 90), (250, 170), (60, 20)]
BASE = {"read": 0.1, "new": 1, "summary": 1}


def calls(pairs):
    return [dict(k="main", q=i, inp=n, cached=c, out=5) for i, (n, c) in enumerate(pairs)]


def pair(family="mixed", seed=1, window=1000, stock=STOCK, matched=MATCHED, natural=SOONER,
         stock_sums=(250,), sums=(200,)):
    head = dict(family=family, seed=seed, rep=0, window=window, trigger=window // 2, T=len(stock) - 1, asked=2,
                ok=True, failed=0)
    summary = lambda sizes: [dict(k="sum", q=3, inp=n, cached=0, out=7) for n in sizes]
    return [dict(head, arm="raw", requests_sent=len(stock), summaries_sent=len(stock_sums), cuts=[[3, 9, 2]] * len(stock_sums), sums=summary(stock_sums),
                 led={"raw": calls(stock), "small": calls(matched)}),
            dict(head, arm="small", requests_sent=len(natural), summaries_sent=len(sums), cuts=[[3, 9, 2]] * len(sums), sums=summary(sums),
                 led={"small": calls(natural)})]


@pytest.mark.parametrize("loss", ["final", "summary", "retry", "round", "counter"])
def test_missing_charges_are_not_savings(tmp_path, capsys, loss):
    rows = pair()
    own = rows[1]
    calls = own["led"]["small"]
    if loss == "final":
        calls.pop()
    elif loss == "summary":
        own["sums"].clear()
    elif loss == "retry":
        own["requests_sent"] += 1
    elif loss == "round":
        calls[2]["q"] = 1
    else:
        del own["summaries_sent"]
    assert run(tmp_path, capsys, rows)[0] == 2


def test_retry_and_extra_summary_need_not_match_stock(tmp_path, capsys):
    rows = pair()
    own = rows[1]
    own["led"]["small"].append(dict(k="re", q=3, inp=60, cached=60, out=4))
    own["requests_sent"] += 1
    own["sums"].append(dict(k="sum", q=2, inp=5, cached=0, out=2))
    own["summaries_sent"] += 1
    assert run(tmp_path, capsys, rows)[0] == 0


def run(tmp_path, capsys, rows, *, zipped=False, sha=None, **changes):
    sessions = sorted({(r["window"], r["family"], r["seed"], r["rep"]) for r in rows})
    plan = dict(stock="raw", candidate="small", prices={"base": BASE}, minimum_saving=0.05,
                sessions=[list(s) for s in sessions])
    plan.update(changes)
    raw = json.dumps(plan).encode()
    (tmp_path / "plan.json").write_bytes(raw)
    paths = []
    for i, part in enumerate((rows[::2], rows[1::2])):  # arms may arrive in separate files
        data = "".join(json.dumps(r) + "\n" for r in part).encode()
        path = tmp_path / (f"{i}.jsonl.gz" if zipped else f"{i}.jsonl")
        path.write_bytes(gzip.compress(data) if zipped else data)
        paths.append(str(path))
    code = main(["compaction-cost", str(tmp_path / "plan.json"), *paths,
                 "--sha256", sha or hashlib.sha256(raw).hexdigest()])
    out = capsys.readouterr()
    return code, json.loads(out.out) if code < 2 else out.err


@pytest.mark.parametrize("zipped", [False, True])
def test_net_input_cost_splits_into_smaller_requests_and_moved_compaction(tmp_path, capsys, zipped):
    code, result = run(tmp_path, capsys, pair(), zipped=zipped)
    # stock 32 + 360 + 250 = 642; repriced 28 + 300 + 250; own run 28 + 290 + 200
    assert code == 0 and result["decision"] == "cheaper_in_model"
    window = result["prices"]["base"]["1000"]
    assert window["change"] == pytest.approx(-124 / 642)
    assert window["matched_change"] == pytest.approx(-64 / 642)
    assert window["shift_change"] == pytest.approx(-60 / 642)
    parts = {k: v * 642 for k, v in window["parts"].items()}
    assert parts == pytest.approx(dict(matched_reads=-4, matched_new=-60, shift_reads=0,
                                       shift_new=-10, shift_summary=-50))
    assert result["windows"]["1000"]["compactions"] == dict(stock=1, candidate=1)


def test_delayed_compaction_can_cost_more_than_smaller_requests_save(tmp_path, capsys):
    rows = pair(stock=STOCK + [(80, 80)] * 40, matched=MATCHED + [(70, 70)] * 40,
                natural=SOONER[:3] + [(250, 250)] * 41, sums=())
    code, result = run(tmp_path, capsys, rows)
    window = result["prices"]["base"]["1000"]
    assert code == 1 and result["decision"] == "hold"
    assert window["matched_change"] == pytest.approx(-104 / 962)  # the tempting figure
    assert window["change"] == pytest.approx((1301 - 962) / 962)


def test_a_large_family_gain_cannot_hide_another_family_loss(tmp_path, capsys):
    dear = [(100, 0), (200, 100), (300, 200), (100, 20)]
    rows = pair("research", 1) + pair("research", 2) + pair("research", 3) + pair(
        "coding", natural=dear, sums=(250,))
    code, result = run(tmp_path, capsys, rows)
    window = result["prices"]["base"]["1000"]
    assert code == 1
    assert window["families"]["coding"]["change"] == pytest.approx(20 / 642)
    assert window["families"]["research"]["sessions"] == 3
    assert window["change"] == pytest.approx((20 - 124) / 2 / 642)  # families equal, not sessions
    assert window["change"] < -0.05 and "coding" in " ".join(result["reasons"])


def test_windows_are_separate_and_reused_sessions_count_once(tmp_path, capsys):
    code, result = run(tmp_path, capsys, pair() + pair(window=2000, natural=STOCK, sums=(250,)))
    assert code == 1 and result["distinct_sessions"] == 1 and result["session_window_pairs"] == 2
    assert result["prices"]["base"]["1000"]["change"] < -0.05
    assert result["prices"]["base"]["2000"]["change"] == 0


def test_stock_against_itself_is_zero_and_holds(tmp_path, capsys):
    code, result = run(tmp_path, capsys, pair(matched=STOCK, natural=STOCK, sums=(250,)))
    window = result["prices"]["base"]["1000"]
    assert code == 1 and window["change"] == 0 and not any(window["parts"].values())


def test_every_price_set_must_clear(tmp_path, capsys):
    rows = pair(natural=STOCK, sums=(200,))
    cheap = dict(BASE, summary=0)
    assert run(tmp_path, capsys, rows)[0] == 0
    code, result = run(tmp_path, capsys, rows, prices={"base": BASE, "free_summary": cheap})
    assert code == 1 and all("free_summary" in reason for reason in result["reasons"])


def damage(name, rows):
    stock, own = rows[0], rows[1]
    if name == "missing run":
        rows.pop()
    elif name == "duplicate run":
        rows += [json.loads(json.dumps(r)) for r in rows]
    elif name == "failed run":
        own["ok"] = False
    elif name == "lost facts":
        own["failed"] = 1
    elif name == "other work":
        own["T"] = 5
    elif name == "other trigger":
        own["trigger"] = 1
    elif name == "no repriced ledger":
        del stock["led"]["small"]
    elif name == "misaligned repriced ledger":
        stock["led"]["small"].pop()
    elif name == "warm start":
        own["led"]["small"][0]["cached"] = 1
    elif name == "reads above previous request":
        own["led"]["small"][1]["cached"] = 91
    elif name == "reads above request":
        own["led"]["small"][3].update(inp=60, cached=61)
    elif name == "boolean count":
        own["led"]["small"][0]["inp"] = True
    elif name == "missing counter":
        del own["led"]["small"][1]["cached"]
    elif name == "empty ledger":
        own["led"]["small"] = []
    return rows


@pytest.mark.parametrize("name", [
    "missing run", "duplicate run", "failed run", "lost facts", "other work", "other trigger",
    "no repriced ledger", "misaligned repriced ledger", "warm start", "reads above previous request",
    "reads above request", "boolean count", "missing counter", "empty ledger"])
def test_incomparable_ledgers_are_refused(tmp_path, capsys, name):
    code, error = run(tmp_path, capsys, damage(name, pair()))
    assert code == 2 and "integrity failure" in error


@pytest.mark.parametrize("change", [
    dict(sessions=[]), dict(sessions=[[1000, "mixed", 1, 0]] * 2), dict(sessions=[[1000, "mixed", 9, 0]]),
    dict(prices={}), dict(prices={"base": dict(BASE, read=-1)}), dict(prices={"base": {"read": 1}}),
    dict(prices={"base": dict(BASE, new=float("nan"))}), dict(candidate="raw"), dict(minimum_saving=-1),
    dict(extra=1), dict(sha="0" * 64)])
def test_invalid_plans_are_refused(tmp_path, capsys, change):
    assert run(tmp_path, capsys, pair(), **change)[0] == 2


def test_cut_files_are_refused_not_scored(tmp_path, capsys):
    run(tmp_path, capsys, pair(), zipped=True)
    plan = tmp_path / "plan.json"
    sha = hashlib.sha256(plan.read_bytes()).hexdigest()
    whole = (tmp_path / "1.jsonl.gz").read_bytes()
    text = gzip.decompress(whole)
    for bad in (whole[:-20], text[:-20], b"", whole[:12] + b"\xff" * 20):
        path = tmp_path / "bad"
        path.write_bytes(bad)
        assert main(["compaction-cost", str(plan), str(tmp_path / "0.jsonl.gz"), str(path),
                     "--sha256", sha]) == 2
        assert "integrity failure" in capsys.readouterr().err
