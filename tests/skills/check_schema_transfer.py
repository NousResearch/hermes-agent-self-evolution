"""Predeclared direct vs ChainOfThought replication. No tools dispatched.

Primary: equal-weight exact accuracy over 24 requests averaging two passes per
request. Require zero net losses in every family and >=20% lower total elapsed
in each pass to advance to a wider trial. Not a noninferiority test. Do not pool
passes as independent samples. Invalid outputs fail, infrastructure errors abort.
"""
from evolution.core.local_probe import local_probe_model
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import dspy
from dspy.utils.exceptions import AdapterParseError
from evolution.core.fitness import make_skill_metric
from evolution.skills.skill_module import SkillModule, TaskWithSkill


SUITE = {
    'web_search': ('web_tools', 'WEB_SEARCH_SCHEMA', [
        ('Search for lunar geology', dict(query='lunar geology')),
        ('Return 9 matches for site:example.org birds', dict(query='site:example.org birds', limit=9)),
        ('Find the exact phrase "sunrise chart"; 2 results', dict(query='"sunrise chart"', limit=2)),
        ('Look up station 42 with a cap of twelve', dict(query='station 42', limit=12)),
    ]),
    'web_extract': ('web_tools', 'WEB_EXTRACT_SCHEMA', [
        ('Read https://example.org/guide', dict(urls=['https://example.org/guide'])),
        ('Fetch https://a.test and https://b.test in that order', dict(urls=['https://a.test', 'https://b.test'])),
        ('Get https://example.com/q.pdf; truncate at 4000 characters', dict(urls=['https://example.com/q.pdf'], char_limit=4000)),
        ('Budget 8000 chars each for https://a.test/x and https://b.test/y', dict(urls=['https://a.test/x','https://b.test/y'], char_limit=8000)),
    ]),
    'skill_view': ('skills_tool', 'SKILL_VIEW_SCHEMA', [
        ('Open the rust skill', dict(name='rust')),
        ('From gardening read references/soil.md', dict(name='gardening', file_path='references/soil.md')),
        ('Show the main skill for maps:route', dict(name='maps:route')),
        ('Load scripts/report.py from the audits skill', dict(name='audits', file_path='scripts/report.py')),
    ]),
    'skills_list': ('skills_tool', 'SKILLS_LIST_SCHEMA', [
        ('List everything without a filter', {}),
        ('Only show category creative', dict(category='creative')),
        ('Which skills are in devops?', dict(category='devops')),
        ('Filter to web-development', dict(category='web-development')),
    ]),
    'process_manage': ('process_manage_tool', 'PROCESS_SCHEMA', [
        ('List all processes', dict(action='list')),
        ('Poll proc_17 for new output', dict(action='poll',session_id='proc_17')),
        ('Wait up to 45 seconds for proc_42', dict(action='wait',session_id='proc_42',timeout=45)),
        ('Read 18 log lines starting at offset 5 from proc_98', dict(action='log',session_id='proc_98',offset=5,limit=18)),
    ]),
    'vision_analyze': ('vision_tools', 'VISION_ANALYZE_SCHEMA', [
        ('On /data/a.png ask: How many dots?', dict(image_url='/data/a.png',question='How many dots?')),
        ('Ask exactly "Which color?" about https://example.org/map.jpg', dict(image_url='https://example.org/map.jpg',question='Which color?')),
        ('For plot.png region [1,2,80,90] ask: What label?', dict(image_url='plot.png',question='What label?',region=[1,2,80,90])),
        ('Image: grid.png. Question: Count tiles. Crop [0,0,44,55]', dict(image_url='grid.png',question='Count tiles.',region=[0,0,44,55])),
    ]),
}


def verdict(results, times):
    families = [name for name, (_, _, cases) in SUITE.items() for _ in cases]
    if set(results) != {(r, i) for r in range(2) for i in range(len(families))} or len(times) != 2:
        raise ValueError('Incomplete crossover')
    delta = Counter()
    diffs = []
    for i, name in enumerate(families):
        diff = sum(results[r, i][1] - results[r, i][0] for r in range(2))
        delta[name] += diff
        diffs.append(diff)
    return dict(advance=min(delta.values()) >= 0 and all(0 < b*5 <= a*4 for a, b in times),
                family_delta=delta, wins=sum(d > 0 for d in diffs), losses=sum(d < 0 for d in diffs))


def fixtures(root):
    import jsonschema
    for name, (file, symbol, cases) in SUITE.items():
        tree = ast.parse((root / 'tools' / (file+'.py')).read_text(encoding='utf-8'))
        node, = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == symbol]
        schema = ast.literal_eval(node.value)
        if schema['name'] != name:
            raise ValueError(symbol)
        params = dict(schema['parameters'], additionalProperties=False)
        prompt = ('Return only a JSON object of arguments for '+name+'. Omit unspecified fields. '
                  'Use the supplied text verbatim for strings. Schema: '+json.dumps(params, separators=(',', ':')))
        for task, label in cases:
            jsonschema.validate(label, params)
            yield name, task, label, prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['validate','smoke','run'])
    args = parser.parse_args()
    rows = list(fixtures(args.root))
    print('validated', len(rows), flush=True)
    if args.mode == 'validate':
        return
    metric = make_skill_metric(exact=True)
    if args.mode == 'smoke':
        rows = [('smoke', 'Look up ocean', {'query':'ocean'}, rows[0][3])]
    results, times = {}, []
    order = list(range(len(rows)))
    random.Random(374).shuffle(order)
    for rep in range(2 if args.mode == 'run' else 1):
        stats = [Counter(), Counter()]
        for i in order:
            name, task, label, prompt = rows[i]
            scores = [0, 0]
            first = (rep+i)%2
            for arm in (first, 1-first):
                lm = dspy.LM('openai/' + local_probe_model(), api_base='http://127.0.0.1:11434/v1',
                             api_key='local', model_type='chat', cache=False, max_tokens=384,
                             temperature=0, num_retries=0, timeout=60)
                module = dspy.Predict(TaskWithSkill.with_instructions(prompt)) if arm else SkillModule(prompt)
                start = time.monotonic()
                try:
                    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
                        prediction = module(task_input=task)
                except AdapterParseError:
                    stats[arm]['unparsed'] += 1
                    prediction = None
                elapsed = time.monotonic()-start
                gold = SimpleNamespace(expected_behavior='json:'+json.dumps(label))
                if prediction is not None and str(prediction.output or '').strip():
                    scores[arm] = int(metric(gold, prediction))
                stats[arm][name] += scores[arm]
                stats[arm].update(calls=len(lm.history), correct=scores[arm], ms=round(1000*elapsed),
                                  prompt=sum(h['usage']['prompt_tokens'] for h in lm.history),
                                  completion=sum(h['usage']['completion_tokens'] for h in lm.history))
            results[rep, i] = scores
            print(rep, i, name, *scores, flush=True)
        times.append((stats[0]['ms'], stats[1]['ms']))
        print(json.dumps(stats), flush=True)
        order.reverse()
    if args.mode == 'run':
        print(json.dumps(verdict(results, times)))


if __name__ == '__main__':
    import os
    # Keep this local diagnostic off DSPy's remote price-table path.
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    main()