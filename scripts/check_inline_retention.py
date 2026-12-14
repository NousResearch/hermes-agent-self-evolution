"""Mutation audit: python -m scripts.check_inline_retention /path/to/skills"""
import re
import sys
from collections import Counter
from pathlib import Path

from evolution.core.constraints import code_span_retention


def audit(root: Path):
    counts = Counter(skills=0, pairs=0, missed_deletion=0, false_alarm=0)
    files = set()
    for path in sorted(root.rglob('SKILL.md')):
        if path.is_symlink():
            continue
        counts['skills'] += 1
        for line in path.read_text(encoding='utf-8').splitlines():
            m = re.fullmatch(r'[^`]*`([^`\s]{1,2})`([^`]{3,})`([^`\n]{3,})`[^`]*', line)
            if not m or not m[3].strip() or m[3] != m[3].strip():
                continue
            deleted = line[:m.start(3)-1] + line[m.end(3)+1:]
            if m[3] in deleted:
                continue
            reworded = line[:m.start(2)] + ' instead ' + line[m.end(2):]
            counts['pairs'] += 1
            files.add(path)
            counts['missed_deletion'] += not bool(code_span_retention(deleted, line)[1])
            counts['false_alarm'] += bool(code_span_retention(reworded, line)[1])
    return dict(counts, affected_files=len(files))


if __name__ == '__main__':
    print(audit(Path(sys.argv[1])))
