"""Local read-only argument benchmark. No model output is ever dispatched."""
from evolution.core.local_probe import local_probe_model
import argparse
import http.client
import json
from collections import Counter
from types import SimpleNamespace

from evolution.core.fitness import make_skill_metric


BASE = ('Translate the request into arguments for the named Hermes tool. Return only a JSON object. '
        'read_file: path, offset (first line, one based), limit (line count). '
        'search_files: path, pattern, target (files or content), file_glob, context, limit. '
        'Omit unspecified fields.')
REFINED = BASE + (' Use integers not strings for counts. Do not wrap the object in markdown or a tool name. '
                  'For inclusive lines A through B use offset=A and limit=B-A+1. '
                  'For filenames use target files and the glob as pattern. For text inside files use target content.')


DEMOS = BASE + """
read_file: show lines 3 through 6 inclusive in app.js
{"path":"app.js","offset":3,"limit":4}
read_file: read 20 lines from setup.cfg starting at line 2
{"path":"setup.cfg","offset":2,"limit":20}
search_files: find filenames matching *.rs under core, at most 2
{"path":"core","pattern":"*.rs","target":"files","limit":2}
search_files: search content for main in *.c under native with 5 lines of context
{"path":"native","pattern":"main","target":"content","file_glob":"*.c","context":5}
"""


def cases():
    for i, path in enumerate(('src/api.py', 'notes.md', 'docs/guide.md', 'assets/data.csv')):
        start = 7 + 11*i
        yield 'range', f'read_file: show lines {start} through {start+8+i} inclusive in {path}', dict(
            path=path, offset=start, limit=9+i)
        yield 'page', f'read_file: read {12+i} lines from {path} starting at line {start}', dict(
            path=path, offset=start, limit=12+i)
    for i, (folder, glob, word) in enumerate(zip(('src', 'docs', 'test', 'lib'),
            ('*.py', '*.md', '*.ts', '*.go'), ('timeout', 'example', 'expected', 'return'))):
        yield 'names', f'search_files: find filenames matching {glob} under {folder}, at most {5+i}', dict(
            path=folder, target='files', pattern=glob, limit=5+i)
        yield 'text', f'search_files: search content for {word} in {glob} under {folder} with {i+1} lines of context', dict(
            path=folder, target='content', pattern=word, file_glob=glob, context=i+1)


def transfer():
    # Different phrasings, unseen files; include shapes not demonstrated.
    yield 'range', 'read_file: in bin/run.sh get lines 91-100 inclusive', dict(path='bin/run.sh', offset=91, limit=10)
    yield 'range', 'read_file: from line 9 up to and including 13 of calc.rb', dict(path='calc.rb', offset=9, limit=5)
    yield 'page', 'read_file: begin at 52 in data.tsv and give me six lines', dict(path='data.tsv', offset=52, limit=6)
    yield 'page', 'read_file: conf.ini, offset 23, limit 11', dict(path='conf.ini', offset=23, limit=11)
    yield 'names', 'search_files: list up to 13 *.lua filenames in plugins', dict(path='plugins', target='files', pattern='*.lua', limit=13)
    yield 'names', 'search_files: under tools locate files named *config*, cap at 4', dict(path='tools', target='files', pattern='*config*', limit=4)
    yield 'text', 'search_files: inside web look for content navbar in *.html, 2 lines either side', dict(path='web', target='content', pattern='navbar', file_glob='*.html', context=2)
    yield 'text', 'search_files: match content SELECT with context 3 in *.sql under db', dict(path='db', target='content', pattern='SELECT', file_glob='*.sql', context=3)
    yield 'sparse', 'read_file: open README.rst', dict(path='README.rst')
    yield 'sparse', 'read_file: first 17 lines of code.kt', dict(path='code.kt', limit=17)
    yield 'sparse', 'search_files: locate filenames *.xml in config', dict(path='config', target='files', pattern='*.xml')
    yield 'sparse', 'search_files: look for content mutex under kernel', dict(path='kernel', target='content', pattern='mutex')


def schema(tool):
    # Fixed per tool, not inferred from the expected arguments for an example.
    fields = {"path": {"type": "string"}, "limit": {"type": "integer"}}
    if tool == "read_file":
        fields["offset"] = {"type": "integer"}
        required = ["path"]
    else:
        fields.update(pattern={"type": "string"}, file_glob={"type": "string"},
                      target={"type": "string", "enum": ["content", "files"]}, context={"type": "integer"})
        required = ["pattern"]
    return dict(type="object", properties=fields, required=required, additionalProperties=False)


def ask(prompt, task, constrained, *, timing=None):
    conn = http.client.HTTPConnection('127.0.0.1', 11434, timeout=120)
    try:
        body = dict(model=local_probe_model(), stream=False, options=dict(seed=0, temperature=0, num_predict=128),
                    messages=[dict(role='system', content=prompt), dict(role='user', content=task)])
        if constrained:
            body['format'] = schema(task.split(':')[0])
        conn.request('POST', '/api/chat', json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        data = json.loads(response.read())
        if timing is not None:
            timing.update(prefill_ns=data['prompt_eval_duration'], total_ns=data['total_duration'], load_ns=data['load_duration'])
        return data['message']['content'], data['eval_count'], data['prompt_eval_count']
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--schema', action='store_true', help='compare base vs base with constrained decoding')
    parser.add_argument('--demos', action='store_true')
    parser.add_argument('--transfer', action='store_true')
    args = parser.parse_args()
    if args.demos and args.schema:
        parser.error('choose one intervention')
    metric = make_skill_metric(exact=True)
    counts = Counter()
    for i, (family, task, expected) in enumerate(transfer() if args.transfer else cases()):
        target = json.dumps(expected, sort_keys=True, separators=(',', ':'))
        gold = SimpleNamespace(expected_behavior='json:' + target)
        scores = {}
        for j in ((i//2) % 2, 1 - (i//2) % 2):
            prompt = BASE if not j or args.schema else DEMOS if args.demos else REFINED
            text, tokens, prompt_tokens = ask(prompt, task, args.schema and j == 1)
            scores[j] = int(metric(gold, SimpleNamespace(output=text)))
            counts[j, family] += scores[j]
            counts[j, 'structural'] += scores[j]
            counts[j, 'literal'] += int(text.strip() == target)
            counts[j, 'output_tokens'] += tokens
            counts[j, 'reported_prompt'] += prompt_tokens
            if args.smoke:
                print(family, text, scores[j])
                return
        counts['pairs', scores[0], scores[1]] += 1
    print(counts)


if __name__ == '__main__':
    main()