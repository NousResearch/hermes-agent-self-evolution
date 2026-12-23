"""Opt-in reuse of whole candidate grades across the searches of one ``develop`` call.

``search`` never grades the same genes twice, but separate seeds and methods
start from the same baseline and often revisit the same sparse edits. Within
one frozen (catalog, slots, train examples, selector) context those losses are
deterministic, so later searches may read them instead of rebuilding and
rerouting the candidate.

Only complete, returned losses (including ``None`` for a contract violation)
are kept; an exception stores nothing. ``check`` compares the full context at
every search boundary and aborts on any change. Only the stock deterministic
lexical router qualifies: stochastic, external or customised selectors are
refused. Replay must never be given a wrapped grader.
"""

from __future__ import annotations

from evolution.factory.query_cache import supports as _stock

_SELECTOR_STATE = {'fields', 'threshold', 'margin', 'k1', 'b', '_cache', '_last', '_terms'}


def supports(selector) -> bool:
    return _stock(selector) and set(vars(selector)) == _SELECTOR_STATE


class GradeReuse:
    """Losses by (genes, example) for one frozen context, bounded by candidates."""

    def __init__(self, catalog, slots, dataset, selector, max_candidates=10_000):
        if not supports(selector):
            raise ValueError('grade reuse supports only the default LexicalSelector')
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError('max_candidates must be a positive integer')
        self._inputs = catalog, slots, dataset, selector
        self._context = self._snapshot()
        self._rows = {}
        self.max_candidates = max_candidates
        self.hits = self.misses = 0

    def _snapshot(self):
        catalog, slots, dataset, s = self._inputs
        # Values, not identities: slots and examples are mutable in place.
        return repr((catalog.entries, slots, dataset.examples,
                     sorted(set(vars(s)) - {'_cache', '_last', '_terms'}),
                     s.fields, s.threshold, s.margin, s.k1, s.b))

    def check(self):
        if not supports(self._inputs[3]) or self._snapshot() != self._context:
            raise ValueError('evaluation context changed during grade reuse')

    def wrap(self, grade):
        """Reuse losses around ``grade``, which must be built from this context."""
        self.check()
        rows = self._rows

        def reused(policy, task):
            row = rows.get(policy)
            if row is not None and task in row:
                self.hits += 1
                return row[task]
            loss = grade(policy, task)
            self.misses += 1
            if row is None:
                if len(rows) >= self.max_candidates:
                    return loss  # full: keep grading, stop storing
                row = rows[policy] = {}
            row[task] = loss
            return loss
        return reused

    def close(self):
        self._rows.clear()
