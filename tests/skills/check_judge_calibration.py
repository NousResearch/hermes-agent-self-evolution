"""Opt-in local calibration: python -m tests.skills.check_judge_calibration."""
from collections import Counter
from statistics import mean

from evolution.core.local_probe import local_probe_model
import dspy

from evolution.core.config import EvolutionConfig
from evolution.core.fitness import LLMJudge, make_skill_metric


def main():
    lm = dspy.LM('openai/' + local_probe_model(), api_base='http://127.0.0.1:11434/v1',
                 api_key='local', temperature=0, cache=False, num_retries=0, max_tokens=512)
    judge = LLMJudge(EvolutionConfig(), lm=lm)
    scores = [[], []]
    exact = make_skill_metric(exact=True)
    matches = [0, 0]
    for i in range(16):
        a, b = 37 + 3*i, 26 + i
        for j in (i % 2, 1 - i % 2):
            result = judge.score(f'Compute {a} + {b}', 'Return only the decimal sum without explanation.',
                                 str(a + b + j))
            scores[j].append(result)
            gold = dspy.Example(task_input=f'Compute {a} + {b}', expected_behavior=f'exact:{a+b}')
            matches[j] += exact(gold, dspy.Prediction(output=str(a+b+j)))
    for arm in scores:
        print('correctness', Counter(s.correctness for s in arm), 'mean composite', mean(s.composite for s in arm))
    print('correct vs wrong', Counter('win' if a.composite > b.composite else 'tie' if a.composite == b.composite
                                    else 'loss' for a, b in zip(*scores)))
    print('LM history length', len(lm.history), 'exact counts', matches)
    assert matches == [16, 0]


if __name__ == '__main__':
    import os
    # Keep this local diagnostic off DSPy's remote price-table path.
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    main()