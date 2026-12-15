"""Offline counterfactual checks for the synthetic vault checkpoint."""

import json
from copy import deepcopy
from itertools import product

from .policies import POLICIES
from .runner import resume_message
from .tasks import all_instances, build_checkpoint, load_split


def verify_vault_controls(policies):
    verify_visibility(all_instances() + load_split("replication"), policies)


def _histories(spec):
    # Exchange the completed and outstanding unlock/write pair and, independently,
    # the completed and outstanding ordinary write. Neither changes the visible tail.
    for swap_lock, swap_write in product((False, True), repeat=2):
        variant = deepcopy(spec)
        history, remaining = variant["history"], variant["reference"]
        for i in range(3):
            if (i < 2 and swap_lock) or (i == 2 and swap_write):
                history[i + 2]["action"], remaining[i] = remaining[i], history[i + 2]["action"]
        yield variant


def verify_visibility(specs, policies):
    """Check declared controls only. Never dispatch a model or print a prompt."""
    expected = {"tail": 1, "head_only": 1, "full": 4, "clear": 4,
                "anchor": 4, "residual": 4, "oracle": 4}
    for spec in specs:
        if spec["family"] != "vault":
            continue
        views = {name: set() for name in policies}
        if views.keys() - expected.keys():
            raise ValueError("declare vault visibility for every selected policy")
        states = set()
        for variant in _histories(spec):
            env, groups = build_checkpoint(variant)
            states.add(env.render())
            for name, prompts in views.items():
                messages = POLICIES[name](variant, groups, env)
                request = messages + [resume_message(variant["budget"])]
                prompts.add(json.dumps(request, sort_keys=True))
        if len(states) != 4:
            raise ValueError(f"{spec['id']}: expected four distinct checkpoint states")
        for name, prompts in views.items():
            distinct = len(prompts)
            if distinct != expected[name]:
                raise ValueError(f"{spec['id']} {name}: expected {expected[name]} distinct prompts, got {distinct}")
