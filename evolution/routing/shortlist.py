"""Paired public routing pilot, not an agent prompt modification or a promotion gate."""
from evolution.core.local_probe import local_probe_model
import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path

from evolution.routing.catalog import SkillCatalog
from evolution.routing.cli import DEFAULT_DATASET
from evolution.routing.dataset import RoutingDataset
from evolution.routing.evaluate import is_correct, mcnemar_p
from evolution.routing.selectors import LexicalSelector, parse_selection, text_selector


def _pool(lex, query, catalog, k):
    if k == len(catalog.entries):
        return catalog
    return catalog.restrict(name for name, _ in lex.scores(query, catalog)[:k])


def ceiling(dataset, catalog, k):
    """Best possible score for a strict selector without a recovery path."""
    if not dataset.examples or not 1 <= k <= len(catalog.entries):
        raise ValueError('need a nonempty dataset and valid shortlist width')
    lex = LexicalSelector()
    names = catalog.names
    labelled = excluded = 0
    for ex in dataset.examples:
        if ex.expected is None:
            continue  # NONE is always available
        if ex.expected not in names:
            raise ValueError('expected skill missing from full catalog')
        labelled += 1
        excluded += ex.expected not in _pool(lex, ex.query, catalog, k).names
    n = len(dataset.examples)
    return dict(n=n, k=k, labelled=labelled, excluded=excluded, max_correct=n - excluded)


def summarize(dataset, catalog, rows, k):
    full = len(catalog.entries)
    if not 0 < k < full or not dataset.examples:
        raise ValueError('need a nonempty dataset and a strict shortlist')
    index = {(r['id'], r['k']): r for r in rows}
    expected = {(e.id, width) for e in dataset.examples for width in (full, k)}
    if len(index) != len(rows) or set(index) != expected or len(index) != 2 * len(dataset.examples):
        raise ValueError('duplicate, missing or extra predictions')
    lex = LexicalSelector()
    report = dict(dataset=dataset.digest(), catalog=catalog.digest(), n=len(dataset.examples), k=k)
    outcomes = {}
    for arm, width in [('full', full), ('short', k)]:
        stats = dict(correct=0, unknown=0, excluded=0, missed=0, false_load=0, wrong_skill=0,
                     labelled=0, input_tokens=0, output_tokens=0, prefill_ns=0, seconds=0.)
        outcomes[arm] = []
        for ex in dataset.examples:
            row = index[ex.id, width]
            if not isinstance(row['output'], str) or not row['output'].strip():
                raise ValueError('incomplete output')
            for key in ('input_tokens', 'output_tokens', 'prefill_ns', 'seconds'):
                value = row[key]
                if (type(value) is not int and not (key == 'seconds' and type(value) is float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f'invalid {key}')
                stats[key] += value
            pool = _pool(lex, ex.query, catalog, width)
            d = parse_selection(row['output'], pool)
            correct = is_correct(ex, d)
            outcomes[arm].append(correct)
            stats['correct'] += correct
            stats['unknown'] += d.unknown is not None
            if ex.expected is not None:
                stats['labelled'] += 1
                stats['excluded'] += ex.expected not in pool.names
                stats['missed'] += d.abstained
                stats['wrong_skill'] += d.selected is not None and not correct
            else:
                stats['false_load'] += d.selected is not None
        report[arm] = stats
    pairs = list(zip(outcomes['full'], outcomes['short']))
    wins, losses = pairs.count((False, True)), pairs.count((True, False))
    report.update(wins=wins, losses=losses, mcnemar_p=mcnemar_p(wins, losses))
    return report


def _complete(prompt, row, choices=None):
    packet = dict(model=local_probe_model(), messages=[dict(role='user', content=prompt)],
                  stream=False, options=dict(seed=125, temperature=0, num_ctx=8192, num_predict=36))
    if choices is not None:
        packet['format'] = {'type': 'string', 'enum': choices}
    request = urllib.request.Request('http://127.0.0.1:11434/api/chat', data=json.dumps(packet).encode(),
                                     headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.load(response)
    if data.get('model') != packet['model']:
        raise ValueError('local probe returned a different model')
    row['model'] = packet['model']
    if not data['done'] or data['done_reason'] != 'stop' or not data['message']['content'].strip():
        raise ValueError('incomplete model decision')
    row.update(output=data['message']['content'], seconds=time.monotonic()-start,
               input_tokens=data['prompt_eval_count'], output_tokens=data['eval_count'],
               prefill_ns=data['prompt_eval_duration'])
    return row['output']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skills', type=Path)
    parser.add_argument('trace', type=Path, nargs='?')
    parser.add_argument('--ceiling', type=int, metavar='K', help='offline best possible correct count at width K')
    parser.add_argument('--collect', action='store_true', help='120 local Ollama decisions; default replay')
    parser.add_argument('--order', choices=('paired', 'full-first', 'short-first'), default='paired')
    args = parser.parse_args()
    catalog = SkillCatalog.from_skills_dir(args.skills)
    dataset = RoutingDataset.load(DEFAULT_DATASET).split('test')
    if (catalog.digest(), dataset.digest()) != ('96adc9a5f48fd92d', 'cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02'):
        parser.error('pilot requires the frozen public listing and test split')
    if args.ceiling is not None:
        if args.trace or args.collect:
            parser.error('--ceiling is offline; omit trace and --collect')
        try:
            result = ceiling(dataset, catalog, args.ceiling)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(dict(result, catalog=catalog.digest(), dataset=dataset.digest())))
        return
    if not args.trace:
        parser.error('provide a trace path or --ceiling K')
    if args.collect:
        local_probe_model()  # refuse before creating the trace
        lex = LexicalSelector()
        examples = list(dataset.examples)
        random.Random(297).shuffle(examples)
        if args.order == 'paired':
            plan = [(ex, width) for i, ex in enumerate(examples)
                    for width in ([8, 43] if i % 2 else [43, 8])]
        else:
            widths = (43, 8) if args.order == 'full-first' else (8, 43)
            plan = [(ex, width) for width in widths for ex in examples]
        with args.trace.open('x', encoding='utf-8') as out:
            for ex, width in plan:
                row = dict(id=ex.id, k=width)
                select = text_selector(lambda prompt: _complete(prompt, row))
                select(ex.query, _pool(lex, ex.query, catalog, width))
                print(json.dumps(row), file=out, flush=True)
    rows = [json.loads(line) for line in args.trace.read_text(encoding='utf-8').splitlines()]
    print(json.dumps(summarize(dataset, catalog, rows, 8), indent=2))


if __name__ == '__main__':
    main()