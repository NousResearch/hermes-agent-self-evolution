"""Constraint-aware instruction proposer for GEPA skill evolution.

GEPA's stock proposer asks the reflection LM for a brand-new instruction with
no notion of the skill's size budget or of which content is load-bearing. In
practice that produces candidates that double the skill and drop most of its
commands — candidates the constraint gate then rejects at the very end, after
the whole budget was spent on them.

``SkillEditProposer`` asks for a *revision* of the skill document, tells the
reflection LM the size budget, checks each proposal against the same
growth, retention and nested header checks the final gate enforces, re-asks once with the
specific violation, and otherwise keeps the parent text for that round.
"""

import re
from typing import Any, Optional

import dspy
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from rich.console import Console

from evolution.core.constraints import code_span_retention, has_nested_frontmatter, prose_retention_failure
from evolution.core.models import BudgetedLM

console = Console()

_SKILL_TAGS = re.compile(r"<skill>\s*(.*?)\s*</skill>", re.DOTALL)

PROMPT_TEMPLATE = """I provided an AI agent with the following skill document as its instructions for a task:
<skill>
<curr_param>
</skill>

The following are examples of task inputs given to the agent, the agent's response for each, and feedback on how the response could be better:
```
<side_info>
```

Your task is to revise the skill document so the agent does better on tasks like these.

- Read the feedback carefully and change the document to address the recurring failures. Add niche, domain-specific facts the agent was missing.
- Revise, don't rewrite: keep the document's markdown structure, and keep every command, flag, file path and code snippet unless the feedback shows it is wrong. These details are expensive to rediscover.
- Prefer tightening and clarifying existing text over adding new sections.
- The revised document must be at most {max_chars} characters long (the current one is {cur_chars}).

Return the complete revised skill document between <skill> and </skill> tags, and nothing after the closing tag."""

RETRY_TEMPLATE = """Your revision of an AI agent's skill document was rejected because {issues}.

Here is the rejected revision:
<skill>
<curr_param>
</skill>

For reference, here is the original document it was revised from:
<original>
{original}
</original>

And the task feedback that motivated the revision:
```
<side_info>
```

Fix the problems above with minimal edits to the rejected revision: restore any dropped commands/code snippets from the original verbatim, and cut redundant or wordy text until the document is at most {max_chars} characters.

Return the complete fixed skill document between <skill> and </skill> tags, and nothing after the closing tag."""


def _lm_text(response: Any) -> str:
    if isinstance(response, list):
        response = response[0] if response else ""
    if isinstance(response, dict):
        response = response.get("text") or ""
    return str(response or "")


def _extract_skill(lm_out: str) -> str:
    match = _SKILL_TAGS.search(lm_out)
    if match:
        return match.group(1).strip()
    # Fall back to GEPA's own ``` block extraction.
    return InstructionProposalSignature.output_extractor(lm_out)["new_instruction"].strip()


class SkillEditProposer:
    """GEPA ``instruction_proposer`` that keeps proposals within the skill's limits."""

    def __init__(
        self,
        baseline_body: str,
        max_chars: int,
        min_retention: float,
        max_attempts: int = 2,
    ):
        self.baseline_body = baseline_body
        self.max_chars = max_chars
        self.min_retention = min_retention
        self.max_attempts = max(1, max_attempts)
        self.rejected = 0

    def problems(self, text: str) -> list[str]:
        """Constraint violations for a proposed skill body (empty = acceptable)."""
        found = []
        if not text.strip():
            found.append("the document was empty")
        if len(text) > self.max_chars:
            found.append(f"it was {len(text)} characters, over the {self.max_chars}-character limit")
        # Match the line normalization of split_frontmatter on the assembled file.
        body = "\n".join(text.splitlines()).strip()
        if has_nested_frontmatter(body):
            found.append("remove the nested skill frontmatter; return only the body")
        failure = prose_retention_failure(body, self.baseline_body.strip())
        if failure:
            found.append(failure.message)
        retention, lost = code_span_retention(text, self.baseline_body)
        if retention < self.min_retention:
            sample = "; ".join(lost[:8])
            found.append(
                f"it dropped {len(lost)} commands/code snippets from the original skill "
                f"(kept {retention:.0%}, need {self.min_retention:.0%}), e.g.: {sample}"
            )
        return found

    def _ask(self, lm, doc: str, dataset: list[dict], template: str) -> str:
        prompt = InstructionProposalSignature.prompt_renderer({
            "current_instruction_doc": doc,
            "dataset_with_feedback": dataset,
            "prompt_template": template,
        })
        if isinstance(lm, BudgetedLM) and isinstance(prompt, str):
            # The string shortcut discards finish_reason. Use DSPy's own builder
            # to preserve the reflection model's generation settings.
            from dspy.clients.requests import build_request

            return _extract_skill(lm(build_request(lm, prompt)).text)
        response = lm(messages=prompt) if isinstance(prompt, list) else lm(prompt)
        return _extract_skill(_lm_text(response))

    def _propose_one(self, lm, current: str, dataset: list[dict]) -> Optional[str]:
        template = PROMPT_TEMPLATE.format(max_chars=self.max_chars, cur_chars=len(current))
        proposal = self._ask(lm, current, dataset, template)
        for attempt in range(self.max_attempts):
            issues = self.problems(proposal)
            if not issues:
                return proposal
            console.print(f"  [dim]proposal rejected: {'; '.join(issues)[:300]}[/dim]")
            if attempt + 1 == self.max_attempts:
                break
            # Repair the rejected revision rather than starting over: a
            # trim/restore edit converges far more reliably than a fresh draft.
            retry = RETRY_TEMPLATE.format(
                issues="; and ".join(issues),
                original=current,
                max_chars=self.max_chars,
            )
            proposal = self._ask(lm, proposal, dataset, retry)
        return None

    def __call__(
        self,
        candidate: dict[str, str],
        reflective_dataset: dict[str, list[dict[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        lm = dspy.settings.lm  # GEPA runs proposers under the reflection LM
        updates = {}
        for name in components_to_update:
            current = candidate[name]
            proposal = self._propose_one(lm, current, list(reflective_dataset.get(name, [])))
            if proposal is None:
                self.rejected += 1
                proposal = current  # keep the parent; GEPA will skip it as no-improvement
            updates[name] = proposal
        return updates
