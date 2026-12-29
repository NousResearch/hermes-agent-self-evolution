"""Fixed public routing ablations. No candidate promotion or source edits."""
import argparse
from evolution.core.local_probe import local_probe_model
import json
import random
from pathlib import Path

from evolution.routing.catalog import SkillCatalog
from evolution.routing.cli import DEFAULT_DATASET
from evolution.routing.dataset import RoutingDataset
from evolution.routing.evaluate import is_correct, mcnemar_p, score
from evolution.routing.selectors import Decision, parse_prediction_row, parse_selection, text_selector
from evolution.routing.shortlist import _complete, trace_model

ARMS = {'format': ('name', 'index', 'enum'), 'intent': ('name', 'example', 'cue'),
        'replicate': ('name', 'cue'), 'json': ('name', 'quoted', 'guided')}
CUE = ('Match the intent, even when the request uses synonyms or omits the product name. '
       'Choose the most relevant skill. Only answer NONE for unrelated tasks.')


def decode(arm, raw, catalog):
    if arm == 'index':
        mapping = {str(i): e.name for i, e in enumerate(catalog.entries, 1)}
        if raw.strip() == '0':
            return Decision(None, abstained=True)
        if raw.strip() not in mapping:
            return Decision(None, unknown=raw)
        return Decision(mapping[raw.strip()])
    if arm in ('enum', 'quoted', 'guided'):
        try:
            value = json.loads(raw)
        except ValueError:
            return Decision(None, unknown=raw)
        if not isinstance(value, str) or value not in catalog.names | {'NONE'}:
            return Decision(None, unknown=raw)
        raw = value
    return parse_selection(raw, catalog)


def collect(path, arms, catalog, data, train):
    prompts = list(data.examples)
    random.Random(297).shuffle(prompts)
    examples = {e.expected: e.query for e in train.examples if e.kind == 'positive'}
    augmented = catalog.with_descriptions({e.name: e.description + ' Example: ' + examples[e.name]
                                           for e in catalog.entries})
    numbered = '\n'.join(f'{i}: {e.name}: {e.description}' for i, e in enumerate(catalog.entries, 1))
    choices = ['NONE'] + [e.name for e in catalog.entries]
    with path.open('x', encoding='utf-8') as out:
        for arm in arms:
            for ex in prompts:
                row = dict(id=ex.id, arm=arm)

                def complete(prompt):
                    if arm == 'cue':
                        prompt = CUE + ' Reply with the exact skill name only.\n\n' + prompt.split('\n\n', 1)[1]
                    if arm in ('quoted', 'guided'):
                        prompt = prompt.replace('Reply with the exact skill name only.',
                                                'Reply with a JSON string, e.g. "NONE" or a double-quoted skill name.')
                    return _complete(prompt, row, choices if arm in ('enum', 'guided') else None)

                if arm == 'index':
                    complete('Pick the single skill whose description best matches the request, or answer 0 '
                             'if no skill applies. Reply with the exact skill number only.\n\n'
                             f'Skills:\n{numbered}\n\nRequest: {ex.query}\nSkill:')
                else:
                    text_selector(complete)(ex.query, augmented if arm == 'example' else catalog)
                print(json.dumps(row), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skills', type=Path)
    parser.add_argument('study', choices=ARMS)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--collect', action='store_true', help='invoke local Ollama instead of just replay')
    args = parser.parse_args()
    catalog = SkillCatalog.from_skills_dir(args.skills)
    ds = RoutingDataset.load(DEFAULT_DATASET)
    if (catalog.digest(), ds.digest()) != ('96adc9a5f48fd92d', '330e8a110e4cec1141da037bacee4a68822d5a81ccc771bc520233bc8de16ad5'):
        parser.error('expected pinned public catalog and requests')
    data = ds.split('test' if args.study == 'replicate' else 'dev')
    arms = ARMS[args.study]
    if args.collect:
        local_probe_model()  # refuse before creating the trace
        collect(args.trace, arms, catalog, data, ds.split('train'))
    rows = [parse_prediction_row(line) for line in args.trace.read_text(encoding='utf-8').splitlines()]
    index = {(r['arm'], r['id']): r for r in rows}
    if len(rows) != len(index) or set(index) != {(a, e.id) for a in arms for e in data.examples}:
        parser.error('duplicate, missing or extra predictions')
    if any(not isinstance(r['output'], str) or not r['output'].strip() for r in rows):
        parser.error('incomplete prediction')
    try:
        model = trace_model(rows)
    except ValueError as exc:
        parser.error(str(exc))
    report = {}
    for arm in arms:
        observations = [index[arm, e.id] for e in data.examples]
        pred = [decode(arm, r['output'], catalog) for r in observations]
        metrics = score(data, catalog, pred)
        correct = [is_correct(e, d) for e, d in zip(data.examples, pred)]
        if arm == 'name':
            base = correct
        pairs = list(zip(base, correct))
        wins, losses = pairs.count((False, True)), pairs.count((True, False))
        report[arm] = dict(model=model, correct=sum(correct), n=len(correct), wins=wins, losses=losses,
                           p=mcnemar_p(wins, losses), false_load=metrics.false_load_rate,
                           unknown=metrics.unknown_rate, per_kind=metrics.per_kind,
                           input_tokens=sum(r['input_tokens'] for r in observations),
                           output_tokens=sum(r['output_tokens'] for r in observations))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()