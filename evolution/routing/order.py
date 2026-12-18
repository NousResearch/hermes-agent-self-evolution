"""Counterbalanced catalog-order stress test with same-order repeat controls."""
import argparse
import hashlib
from evolution.core.local_probe import local_probe_model
import json
import random
from pathlib import Path

from evolution.routing import RoutingDataset, SkillCatalog, is_correct, parse_selection, text_selector
from evolution.routing.cli import DEFAULT_DATASET
from evolution.routing.selectors import selection_prompt
from evolution.routing.shortlist import _complete, trace_model
from evolution.routing.surface import coverage, load_roster


def plan(dataset, catalog):
    examples = list(dataset.examples)
    if not examples or len({e.id for e in examples}) != len(examples):
        raise ValueError('need nonempty unique request IDs')
    random.Random(401).shuffle(examples)
    reverse = SkillCatalog(catalog.entries[::-1])
    # Repeat the same request sequence in a second pass, switching which arm goes first.
    for rep in range(2):
        for i, ex in enumerate(examples):
            pair = [('original', catalog), ('reverse', reverse)]
            for arm, pool in (pair[::-1] if (i + rep) % 2 else pair):
                yield ex, f'{arm}{rep}', pool


def _digest(prompt):
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def replay(dataset, catalog, rows, *, require_prompt=False, roster=None):
    bound = require_prompt
    observed = []
    pin = dataset.digest()
    decisions = {e.id: {} for e in dataset.examples}
    hits = {}
    unknown = 0
    for (ex, arm, pool), row in zip(plan(dataset, catalog), rows, strict=True):
        if (row['id'], row['arm'], row['catalog'], row['dataset']) != (ex.id, arm, pool.digest(), pin):
            raise ValueError('trace does not match the frozen collection plan')
        if not observed and not require_prompt:
            bound = 'prompt_sha' in row
        if ('prompt_sha' in row) != bound:
            raise ValueError('missing or inconsistent prompt digests')
        if bound and row['prompt_sha'] != _digest(selection_prompt(ex.query, pool)):
            raise ValueError('prompt digest does not match the planned request')
        if not isinstance(row['output'], str) or not row['output'].strip():
            raise ValueError('incomplete prediction')
        observed.append(row)
        decision = parse_selection(row['output'], pool)
        decisions[ex.id][arm] = decision
        hits[arm] = hits.get(arm, 0) + is_correct(ex, decision)
        unknown += decision.unknown is not None
    model = trace_model(observed)
    stable = []
    noisy = []
    wins = losses = 0
    for ex in dataset.examples:
        d = decisions[ex.id]
        if d['original0'] != d['original1'] or d['reverse0'] != d['reverse1']:
            noisy.append(ex.id)
        elif d['original0'] != d['reverse0'] and all(x.unknown is None for x in d.values()):
            stable.append(ex.id)
            delta = is_correct(ex, d['reverse0']) - is_correct(ex, d['original0'])
            wins += delta > 0
            losses += delta < 0
    result = dict(model=model, prompt_verified=bound, requests=len(decisions), correct=hits, unknown_outputs=unknown,
                  stable_order_flips=len(stable), repeat_disagreements=len(noisy),
                  reverse_wins_stable=wins, reverse_losses_stable=losses, flip_ids=stable, noisy_ids=noisy)
    if roster is not None:  # diagnostic only: same rows, scores and denominators
        result['surface'] = coverage(dataset.examples, decisions, roster, catalog)
    return result


def _read_rows(stream):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate JSON key')
        return obj

    for line in stream:
        yield json.loads(line, object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skills', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--collect', action='store_true', help='240 local Ollama calls; default replay')
    parser.add_argument('--require-prompt', action='store_true', help='reject legacy traces without prompt digests')
    parser.add_argument('--surface-roster', type=Path,
                        help='opt-in: split replayed requests by what one captured Hermes surface indexed/listed/loaded')
    args = parser.parse_args()
    catalog = SkillCatalog.from_skills_dir(args.skills)
    ds = RoutingDataset.load(DEFAULT_DATASET).split('test')
    pin = ds.digest()
    if (catalog.digest(), pin) != ('96adc9a5f48fd92d', 'cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02'):
        parser.error('requires pinned public listing and requests')
    roster = None
    if args.surface_roster:
        try:
            roster = load_roster(args.surface_roster, catalog)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.collect:
        local_probe_model()  # refuse before creating the trace
        with args.trace.open('x', encoding='utf-8') as out:
            for ex, arm, pool in plan(ds, catalog):
                row = dict(id=ex.id, arm=arm, catalog=pool.digest(), dataset=pin)
                prompt = selection_prompt(ex.query, pool)
                row['prompt_sha'] = _digest(prompt)
                _complete(prompt, row)
                print(json.dumps(row), file=out, flush=True)
    with args.trace.open(encoding='utf-8') as stream:
        result = replay(ds, catalog, _read_rows(stream), require_prompt=args.require_prompt, roster=roster)
        print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()