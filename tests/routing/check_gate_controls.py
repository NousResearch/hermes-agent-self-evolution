"""Fixed negative controls on the previously exposed public split, never for tuning."""
import sys
from collections import Counter
from pathlib import Path

from evolution.routing import LexicalSelector, RoutingDataset, SkillCatalog, regression_gate


def main(skills):
    base = SkillCatalog.from_skills_dir(skills)
    data = RoutingDataset.load(Path('evolution/routing/data/hermes_public_v1.jsonl'))
    pin = 'cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02'
    if data.split('test').digest() != pin:
        raise ValueError('unexpected public dataset')
    for label, router in [('silent', LexicalSelector(threshold=1e9)), ('default', LexicalSelector())]:
        identity = regression_gate(data, base, base, router, pinned_digest=pin)
        if not identity.accepted:
            raise AssertionError(identity.reasons)
        outcomes = Counter()
        for entry in base.entries:
            # Destroy a single description; skill names remain available.
            candidate = base.with_descriptions({entry.name: 'x'})
            result = regression_gate(data, base, candidate, router, pinned_digest=pin)
            if not result.checks:
                raise AssertionError(result.reasons)
            outcomes['accepted' if result.accepted else 'rejected'] += 1
            outcomes['zero_hit_reason'] += any('zero correct' in r for r in result.reasons)
        print(label, len(base.entries), dict(outcomes))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
