"""Offline labels, local inference only. Never dispatch tool calls."""
from collections import Counter
from itertools import permutations
from math import comb
from types import SimpleNamespace
import json
import random
import re

from tests.skills.check_file_contract import BASE, DEMOS, ask, make_skill_metric


def shape(request):
    tool, text = request.split(':', 1)
    if tool == 'read_file':
        second = not re.search(r'\d+\s*(?:-|to|through|until|\.\.)\s*\d+|inclusive', text)
    else:
        second = bool(re.search(r'\b(?:context|containing|content|occurrences|inside|mentions|text|surrounding)\b', text))
    return tool, second


def select(request):
    tool, second = shape(request)
    lines = DEMOS[len(BASE):].strip().splitlines()
    pairs = [a+'\n'+b+'\n' for a, b in zip(lines[::2], lines[1::2]) if a.startswith(tool+':')]
    return (DEMOS, BASE+'\n'+''.join(pairs), BASE+'\n'+pairs[int(second)])


def frozen():
    return [
        ('read_file: extract lines 14 to 27 inclusive of dev.env', dict(path='dev.env', offset=14, limit=14)),
        ('read_file: lines 108-110 in queue.ts please', dict(path='queue.ts', offset=108, limit=3)),
        ('read_file: dump build.gradle from 34 through 51', dict(path='build.gradle', offset=34, limit=18)),
        ('read_file: return the single line 73 of a.log', dict(path='a.log', offset=73, limit=1)),
        ('read_file: in tools/x.py give line 8 up to line 12 inclusive', dict(path='tools/x.py', offset=8, limit=5)),
        ('read_file: workers.rs lines 62..81 inclusive', dict(path='workers.rs', offset=62, limit=20)),
        ('read_file: sample 7 lines starting with line 14 of routes.yml', dict(path='routes.yml', offset=14, limit=7)),
        ('read_file: give 21 lines beginning at 112 in debug.log', dict(path='debug.log', offset=112, limit=21)),
        ('read_file: print the first 9 lines in deps.txt', dict(path='deps.txt', limit=9)),
        ('read_file: offset 51 and count 8 for metrics.csv', dict(path='metrics.csv', offset=51, limit=8)),
        ('read_file: fetch CHANGELOG', dict(path='CHANGELOG')),
        ('read_file: from line 88 of notes.org show another 10 lines including that line', dict(path='notes.org', offset=88, limit=10)),
        ('search_files: get 7 filenames matching *.toml below pkg', dict(path='pkg', pattern='*.toml', target='files', limit=7)),
        ('search_files: filenames ending in .css within ui', dict(path='ui', pattern='*.css', target='files')),
        ('search_files: in vendor list files matching Dockerfile*; max 9', dict(path='vendor', pattern='Dockerfile*', target='files', limit=9)),
        ('search_files: find by name *.avif in public', dict(path='public', pattern='*.avif', target='files')),
        ('search_files: give at most 16 matching filenames *spec* from suites', dict(path='suites', pattern='*spec*', target='files', limit=16)),
        ('search_files: directory themes, filename glob *.scss, limit 12', dict(path='themes', pattern='*.scss', target='files', limit=12)),
        ('search_files: find occurrences of retry in *.rb within jobs with context 4', dict(path='jobs', target='content', pattern='retry', file_glob='*.rb', context=4)),
        ('search_files: search for text FATAL in logs', dict(path='logs', pattern='FATAL', target='content')),
        ('search_files: show matches for memo inside *.js in cache plus 2 surrounding lines', dict(path='cache', target='content', pattern='memo', file_glob='*.js', context=2)),
        ('search_files: find mentions of BATCH in ci, cap at 8', dict(path='ci', pattern='BATCH', target='content', limit=8)),
        ('search_files: grep TODO in *.java under android with 3 context lines', dict(path='android', pattern='TODO', target='content', file_glob='*.java', context=3)),
        ('search_files: in examples search content for alpha within *.sh files', dict(path='examples', pattern='alpha', target='content', file_glob='*.sh')),
    ]


def main():
    orders = list(permutations(range(3))) * 4
    random.Random(314).shuffle(orders)
    metric = make_skill_metric(exact=True)
    results, stats = [], [Counter() for _ in range(3)]
    for (request, label), order in zip(frozen(), orders, strict=True):
        prompts = select(request)
        scores = [0]*3
        for arm in order:
            text, output, reported = ask(prompts[arm], request, False, timing=stats[arm])
            gold = SimpleNamespace(expected_behavior='json:'+json.dumps(label))
            scores[arm] = int(metric(gold, SimpleNamespace(output=text)))
            stats[arm].update(correct=scores[arm], system_chars=len(prompts[arm]), output=output, reported_prompt=reported)
        results.append(scores)
    print(stats, results)
    for arm in (1, 2):
        w = sum(row[arm] > row[0] for row in results)
        l = sum(row[arm] < row[0] for row in results)
        n = w+l
        print(arm, w, l, 'two-sided', min(1, 2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n))


def blocked():
    # Equal exposure to early/late blocks. Discard a same-policy warmup per block.
    from statistics import median
    from tests.skills.check_file_contract import cases
    metric = make_skill_metric(exact=True)
    warm = next(cases())[1]
    for rep, arms in enumerate(((0, 2), (2, 0))):
        rows = frozen()
        random.Random(700+rep).shuffle(rows)
        for arm in arms:
            ask(select(warm)[arm], warm, False)
            stats, durations, passed = Counter(), [], []
            for request, label in rows:
                before = stats['total_ns']
                text, output, reported = ask(select(request)[arm], request, False, timing=stats)
                gold = SimpleNamespace(expected_behavior='json:'+json.dumps(label))
                passed.append(int(metric(gold, SimpleNamespace(output=text))))
                stats.update(output=output, reported_prompt=reported)
                durations.append(stats['total_ns'] - before)
            print(rep, arm, sum(passed), median(durations)/1e6, stats, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--blocked', action='store_true')
    blocked() if parser.parse_args().blocked else main()
