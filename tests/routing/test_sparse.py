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
