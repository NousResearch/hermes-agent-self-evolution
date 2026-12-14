"""Local uncached DSPy adapter A/B. Strict final output, never execute it."""
import argparse
from collections import Counter
import json
import time
from types import SimpleNamespace

import dspy
from evolution.core.fitness import make_skill_metric
from evolution.skills.skill_module import SkillModule
from tests.skills.check_file_contract import DEMOS, cases, transfer


def run(phase):
    tasks = list(transfer() if phase == 'transfer' else cases())
    if phase == 'smoke':
        tasks = tasks[:1]
    stats = [Counter(), Counter()]
    metric = make_skill_metric(exact=True)
    pairs = Counter()
    for i, (family, task, expected) in enumerate(tasks):
        scores = [0, 0]
        first = (i // 2 + i) % 2
        for arm in (first, 1-first):
            lm = dspy.LM('openai/qwen2.5:3b-instruct',
                            api_base='http://127.0.0.1:11434/v1', api_key='local', model_type='chat',
                            cache=False, max_tokens=384, temperature=0, num_retries=0, timeout=60)
            module = SkillModule(DEMOS)
            adapter = dspy.JSONAdapter() if arm else dspy.ChatAdapter()
            start = time.monotonic()
            with dspy.context(lm=lm, adapter=adapter):
                prediction = module(task_input=task)
            elapsed = time.monotonic()-start
            gold = SimpleNamespace(expected_behavior='json:'+json.dumps(expected))
            scores[arm] = int(metric(gold, prediction))
            stats[arm].update(calls=len(lm.history), milliseconds=round(1000*elapsed), correct=scores[arm],
                              prompt=sum(h['usage']['prompt_tokens'] for h in lm.history),
                              completion=sum(h['usage']['completion_tokens'] for h in lm.history))
        pairs[tuple(scores)] += 1
        print(i, family, scores, flush=True)
    print(stats, pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'dev', 'transfer'])
    run(parser.parse_args().phase)