from evolution.routing import RoutingDataset, RoutingExample, check_integrity
from evolution.routing import dataset


def test_cross_split_tokenization_is_linear(monkeypatch):
    rows = [RoutingExample(str(i), f"common words for query {i}", None,
                           "train" if i < 20 else "dev", "no_skill") for i in range(40)]
    rows.append(RoutingExample("border", "common words for query", None, "test", "no_skill"))
    calls = []
    original = dataset._tokens

    def count(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(dataset, "_tokens", count)
    report = check_integrity(RoutingDataset(rows))
    assert len(report.errors) == 40  # exactly 4/5 overlap, including ties
    assert len(calls) <= len(rows)
