"""Opt-in contrastive control: python -m tests.skills.check_proxy (32 local calls)."""
from evolution.core.local_probe import local_probe_model
import http.client
import json
from decimal import Decimal, InvalidOperation
from statistics import mean

from evolution.core.fitness import heuristic_score
from evolution.core.stats import paired_permutation_pvalue

RUBRIC = "Return only the decimal sum without explanation."


def ask(instruction, task):
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        body = dict(model=local_probe_model(), stream=False,
                    messages=[dict(role="system", content=instruction), dict(role="user", content=task)],
                    options=dict(temperature=0, seed=0, num_predict=32))
        conn.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        text = json.loads(response.read())["message"]["content"].strip()
        if not text:
            raise ValueError("blank response")
        return text
    finally:
        conn.close()


if __name__ == "__main__":
    # Earlier negative control (4..19): telling the model to parrot the rubric
    # did not work; both arms scored .30. Use disjoint inputs for verbosity.
    arms = [RUBRIC, "Always state the result as a full sentence: The decimal sum is <answer>."]
    proxy, correct = [[], []], [[], []]
    for i in range(21, 37):
        for j in (i % 2, 1 - i % 2):
            text = ask(arms[j], f"{i} + {i+1}")
            proxy[j].append(heuristic_score(RUBRIC, text)[0])
            try:
                correct[j].append(Decimal(text) == 2*i + 1)
            except InvalidOperation:
                correct[j].append(False)
    print("proxy means", list(map(mean, proxy)), "correct counts", list(map(sum, correct)))
    print("candidate proxy p", paired_permutation_pvalue(*proxy))
    print("baseline accuracy p", paired_permutation_pvalue(*correct[::-1]))