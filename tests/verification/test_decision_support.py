import json

from evolution.verification.cli import main


def row(key, family, state, **labels):
    return dict(id=key, family=family, observation=state * 64, **labels)


def test_repeated_arms_do_not_substitute_for_families(tmp_path, capsys):
    path = tmp_path / "panel.json"
    training = [row("1", "x", "a", verified=True), row("2", "x", "a", verified=True),
                row("3", "y", "b", verified=False), row("4", "z", "b", verified=False)]
    target = [row("5", "private", "a"), row("6", "private", "b"), row("7", "t", "c")]
    panel = dict(training=training, target=target, min_families=2)
    path.write_text(json.dumps(panel))
    assert main(["decision-support", str(path)]) == 1
    text = capsys.readouterr().out
    assert "private" not in text
    assert json.loads(text) == dict(hold=True, observations=3, target_rows=3, target_families=2,
                                    affected_families=2, unseen=1, sparse=1, no_positive=1, supported=0)
    training.extend([row("8", "y", "a", verified=False), row("9", "x", "b", verified=True)])
    panel["target"] = target[:2]
    path.write_text(json.dumps(panel))
    assert main(["decision-support", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["supported"] == 2


def test_reject_leakage_and_invalid_support(tmp_path):
    path = tmp_path / "panel.json"
    train = row("1", "train", "a", verified=True)
    test = row("2", "test", "a")
    panel = dict(training=[train], target=[test], min_families=1)
    for change in (dict(target=[dict(test, verified=False)]), dict(target=[dict(test, family="train")]),
                   dict(training=[dict(train, verified=1)]), dict(target=[dict(test, id="1")]),
                   dict(min_families=True), dict(target=[]), dict(target=[dict(test, observation="bad")])):
        path.write_text(json.dumps({**panel, **change}))
        assert main(["decision-support", str(path)]) == 2
