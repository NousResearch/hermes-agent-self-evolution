from evolution.routing.catalog import SkillCatalog, SkillEntry
from evolution.routing.selectors import LexicalSelector


def test_repeated_queries_skip_catalog_hash_and_respect_edits(monkeypatch):
    catalog = SkillCatalog((SkillEntry("zed", "map map"), SkillEntry("abc", "")))
    router = LexicalSelector()
    score = router.scores("map", catalog)[0][1]
    with monkeypatch.context() as patch:
        patch.setattr(SkillCatalog, "__hash__", None)
        assert router.scores("map map", catalog) == [("zed", 2 * score), ("abc", 0.0)]
    router.fields = ("name",)
    assert router("map", catalog).abstained
    router.fields = ("description",)
    assert router("map", catalog.with_descriptions({"zed": "", "abc": "map"})).selected == "abc"
    assert router("map", catalog).selected == "zed"

def test_sparse_mutation_reuses_only_unchanged_text(monkeypatch):
    from evolution.routing import selectors
    calls = []
    tokenize = selectors.tokenize

    def counted(text):
        calls.append(text)
        return tokenize(text)

    monkeypatch.setattr(selectors, 'tokenize', counted)
    cat = SkillCatalog(tuple(SkillEntry(str(i), 'same text') for i in range(50)))
    router = LexicalSelector()
    router('same same', cat)
    calls.clear()
    changed = cat.with_descriptions({'0': 'different'})
    got = router('same same', changed)
    assert calls == ['0 different']
    reference = router.decide(router.scores('same same', changed))
    assert got == reference and got.scores == reference.scores
