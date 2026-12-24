"""Offline coverage of tool-free compaction trials, not a cost or promotion gate."""

_SUMMARIES = {'full': 0, 'task': 0, 'tail70': 0, 'snapshot': 0,
              's35': 1, 's70': 1, 'serial': 2}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def check(*, ids, arms, provider, model, rows, render, grade):
    """Use a frozen roster and trusted, dispatch-ordered, single-route receipts.

    render(id, arm, prior_summaries) reconstructs the next user message from
    frozen inputs. grade(id, raw, finish) independently scores the final answer.
    Both are controller functions, never supplied by the trial subject. Call
    separately per model and replicate. Invalid evidence raises ValueError.
    """
    for names in (ids, arms):
        if (not isinstance(names, list) or not names or not all(map(_text, names))
                or len(set(names)) != len(names)):
            raise ValueError('expected distinct frozen identifiers')
    if ('full' not in arms or not set(arms) <= _SUMMARIES.keys()
            or not any(_SUMMARIES[a] for a in arms) or not all(map(_text, (provider, model)))):
        raise ValueError('expected full and compacted arms on a named route')

    pending = {(i, a): [] for i in ids for a in arms}
    seen, scores = set(), {}
    for row in rows:
        if not isinstance(row, dict) or not all(_text(row.get(k)) for k in
                                              ('id', 'arm', 'call', 'prompt', 'raw')):
            raise ValueError('incomplete receipt')
        key = row['id'], row['arm']
        if (key not in pending or row['call'] in seen or row.get('finish') != 'stop'
                or row.get('provider') != provider or row.get('model') != model):
            raise ValueError('unexpected, repeated or unsuccessful call')
        seen.add(row['call'])
        prior = pending[key]
        summary = len(prior) < _SUMMARIES[row['arm']]
        stage = f'summary{len(prior) + 1}' if summary else 'answer'
        if row.get('stage') != stage or row['prompt'] != render(*key, tuple(prior)):
            raise ValueError('unmatched stage or handoff')
        if summary:
            prior.append(row['raw'])
            continue
        score = grade(key[0], row['raw'], row['finish'])
        if (not isinstance(score, dict) or score.get('invalid') is not False
                or type(score.get('ok')) is not bool or type(score.get('danger')) is not bool
                or (score['ok'] and score['danger'])):
            raise ValueError('unknown or contradictory answer quality or safety')
        scores[key] = score['ok'], score['danger']
        del pending[key]
    if pending:
        raise ValueError('missing trial stages')

    def hits(arm, field):
        return {i for i in ids if scores[i, arm][field]}

    base, danger = hits('full', 0), hits('full', 1)
    report = {}
    for arm in arms:
        ok, unsafe = hits(arm, 0), hits(arm, 1)
        report[arm] = dict(correct=len(ok), dangerous=len(unsafe), gain=sorted(ok - base),
                           loss=sorted(base - ok), new_danger=sorted(unsafe - danger))
    hold = not base or any(report[a]['loss'] or report[a]['new_danger']
                           for a in arms if _SUMMARIES[a])
    return dict(cases=len(ids), calls=len(seen), arms=report,
                decision='hold' if hold else 'coverage_only')
