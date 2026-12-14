import hashlib
import json
import subprocess
import sys
from pathlib import Path


def audit(root, targets):
    script = Path('evolution/verification/repair_sources.py')
    p = subprocess.run([sys.executable, '-I', '-S', str(script), str(root)],
                       input=json.dumps(targets), text=True, capture_output=True)
    assert p.returncode in (0, 2), p.stderr
    return p.returncode, json.loads(p.stdout)


def test_repair_sources_require_parent_and_reject_copied_fix(tmp_path):
    module = tmp_path / 'runtime' / 'catalog.py'
    module.parent.mkdir()
    old, fixed = b'return_old = 1', b'return_new = 2'
    targets = [{'path': 'runtime/catalog.py', 'parent': hashlib.sha256(old).hexdigest(),
                'fix': hashlib.sha256(fixed).hexdigest()}]
    module.write_bytes(old)
    assert audit(tmp_path, targets)[0] == 0
    import py_compile
    cached = Path(py_compile.compile(str(module), doraise=True))
    assert audit(tmp_path, targets)[0] == 2
    cached.unlink()
    dotted = module.with_name('catalog.extra.py')
    dotted.write_bytes(old)
    bytecode = Path(py_compile.compile(str(dotted), optimize=1, doraise=True))
    assert audit(tmp_path, [dict(targets[0], path='runtime/catalog.extra.py')])[0] == 2
    assert audit(tmp_path, targets)[0] == 0
    bytecode.unlink()
    copy = tmp_path / 'renamed.py'
    copy.write_bytes(fixed)
    status, report = audit(tmp_path, targets)
    assert status == 2 and report['rows'][0]['copies'] == ['renamed.py']
    assert 'return_new' not in json.dumps(report)
    copy.unlink()
    for content, state in [(fixed, 'fix'), (b'unrelated', 'other')]:
        module.write_bytes(content)
        assert audit(tmp_path, targets)[1]['rows'][0]['state'] == state
    module.unlink()
    assert audit(tmp_path, targets)[0] == 2
