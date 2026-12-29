"""Opt-in incremental BM25 decision cache for ``catalog.develop`` search graders.

Every candidate catalog built by ``catalog.build`` differs from the frozen base
catalog in a few descriptions. A ``QueryCache`` keeps the base BM25 index and
scores a candidate by patching only the changed documents. Routing *decisions*
are memoized under a key that captures everything the BM25 decision for one
query can depend on:

  * the exact query text (not its tokens: near-duplicate requests stay apart),
  * the total corpus length (fixes the average document length),
  * for every changed document whose new *or* base text shares a query term:
    its index, new length and new count of each query term.

Unchanged documents contribute identical postings, lengths and document
frequencies, so equal keys give bit-identical scores and decisions.

What is cached is a ``Decision``; losses are always recomputed with
``routing.is_correct`` against the example's own label, so a cache entry can
never carry a label from one example to another.

Scope and lifetime: one cache per selector and base catalog, created by
``develop`` and discarded when it returns. Only search graders share it;
``replay`` always runs the public ``make_grader`` so its verification stays
independent of the cache. Unsupported selectors are refused by
``supports`` and ``develop`` then falls back to the public grader.
Offline, deterministic, no model or network calls.
"""

from __future__ import annotations

import importlib
import math
from collections import Counter

FIELDS = ('name', 'description')


def supports(selector) -> bool:
    """Only the stock lexical router whose ranking this module reproduces."""
    sel = importlib.import_module('evolution.routing.selectors')
    return (type(selector) is sel.LexicalSelector and selector.k1 == 1.2 and selector.b == 0.75
            and tuple(selector.fields) == FIELDS)


class QueryCache:
    """Incremental BM25 over one base catalog plus a decision memo (bounded lifetime)."""

    def __init__(self, catalog, selector, max_entries=1_000_000):
        if not supports(selector):
            raise ValueError('query cache supports only the default LexicalSelector')
        self._tokenize = importlib.import_module('evolution.routing.selectors').tokenize
        self.catalog, self.selector = catalog, selector
        # Freeze the selector parameters the decisions depend on; a changed
        # threshold or margin invalidates every entry (checked on each grade).
        self.frozen = (selector.threshold, selector.margin, selector.k1, selector.b, tuple(selector.fields))
        self.k1, self.b = selector.k1, selector.b
        self.names = [e.name for e in catalog.entries]
        self.pos = {n: i for i, n in enumerate(self.names)}
        self.desc = [e.description for e in catalog.entries]
        self.cnt, self.len, self.post = [], [], {}
        for i, e in enumerate(catalog.entries):
            c, n = self._doc(e.name, e.description)
            self.cnt.append(c)
            self.len.append(n)
            for t, f in c.items():
                self.post.setdefault(t, []).append((i, f))
        self.n = len(self.names)
        self.total = sum(self.len)
        self.first = sorted(self.names)[:3]
        self.qtok, self.memo = {}, {}
        self.max_entries = max_entries
        self.hits = self.misses = 0

    def _doc(self, name, desc):
        toks = self._tokenize(' '.join([name.replace('-', ' '), desc]))
        return Counter(toks), len(toks)

    def check(self):
        s = self.selector
        if (s.threshold, s.margin, s.k1, s.b, tuple(s.fields)) != self.frozen:
            raise ValueError('selector changed during a cached benchmark')

    def view(self, cand):
        """Changed documents of ``cand`` relative to the base catalog."""
        if [e.name for e in cand.entries] != self.names:
            raise ValueError('candidate does not share the cached base catalog names')
        ch = {}
        for i, e in enumerate(cand.entries):
            if e.description != self.desc[i]:
                ch[i] = self._doc(e.name, e.description)
        total = self.total - sum(self.len[i] for i in ch) + sum(n for _, n in ch.values())
        return ch, total / max(1, self.n), {}, total

    def toks(self, q):
        t = self.qtok.get(q)
        if t is None:
            t = self.qtok[q] = self._tokenize(q)
        return t

    def key(self, v, query):
        terms = sorted(set(self.toks(query)))
        ch = v[0]
        rel = tuple((i, n, tuple(c.get(t, 0) for t in terms)) for i, (c, n) in sorted(ch.items())
                    if any(t in c or t in self.cnt[i] for t in terms))
        return query, v[3], rel

    def _term(self, v, t):
        ch, _, memo = v[:3]
        r = memo.get(t)
        if r is None:
            rows = [(i, f, self.len[i]) for i, f in self.post.get(t, ()) if i not in ch]
            rows += [(i, c[t], n) for i, (c, n) in ch.items() if t in c]
            rows.sort()
            df = len(rows)
            r = memo[t] = (math.log(1 + (self.n - df + 0.5) / (df + 0.5)) if rows else 0.0, rows)
        return r

    def rank(self, v, query):
        """Same arithmetic and order as ``LexicalSelector._rank(partial=True)``."""
        avg, k1, b = v[1], self.k1, self.b
        term_data = [self._term(v, t) for t in self.toks(query)]
        n_posts = sum(len(rows) for _, rows in term_data)
        scores = None
        if n_posts >= 64:
            import os

            if os.environ.get("HERMES_DISABLE_NYTRO") != "1":
                try:
                    from nytro.stdlib.stats import bm25_score_csr_f64

                    term_idf = []
                    term_ptr = [0]
                    doc_ids = []
                    tfs = []
                    doc_lens = [float(x) if x else 1.0 for x in self.len]
                    doc_map = {}
                    for idf, rows in term_data:
                        term_idf.append(float(idf))
                        for i, f, dl in rows:
                            doc_ids.append(i)
                            tfs.append(float(f))
                            if dl != doc_lens[i]:
                                doc_lens[i] = float(dl)
                            doc_map[i] = True
                        term_ptr.append(len(doc_ids))
                    if doc_ids:
                        arr = bm25_score_csr_f64(term_idf, term_ptr, doc_ids, tfs, doc_lens, float(avg), float(k1), float(b))
                        scores = {i: float(arr[i]) for i in doc_map}
                except Exception:
                    scores = None
        if scores is None:
            scores = {}
            for idf, rows in term_data:
                for i, f, dl in rows:
                    if i not in scores:
                        scores[i] = 0.0
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avg))
        out = [(self.names[i], s) for i, s in scores.items()]
        if len(out) < 3:
            seen = {n for n, _ in out}
            out.extend((n, 0.0) for n in self.first if n not in seen)
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def decide(self, v, query):
        self.check()
        k = self.key(v, query)
        d = self.memo.get(k)
        if d is None:
            self.misses += 1
            d = self.selector.decide(self.rank(v, query))
            if len(self.memo) >= self.max_entries:
                self.memo.clear()
            self.memo[k] = d
        else:
            self.hits += 1
        return d

    def close(self):
        self.memo.clear()
        self.qtok.clear()
