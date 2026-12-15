import hashlib
import json
import subprocess
import sys
from pathlib import Path


def audit(root, targets, *options):
    script = Path('evolution/verification/repair_sources.py')
    p = subprocess.run([sys.executable, '-I', '-S', '-B', *options, str(script), str(root)],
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


def test_redirected_cache_can_supply_the_fix_despite_parent_source(tmp_path):
    root = tmp_path / 'runtime'
    root.mkdir()
    module = root / 'catalog.py'
    parent, fix = b'value = 1', b'value = 2'
    targets = [dict(path=module.name, parent=hashlib.sha256(parent).hexdigest(),
                    fix=hashlib.sha256(fix).hexdigest())]
    opts = ['-X', f'pycache_prefix={tmp_path / "redirected"}']
    module.write_bytes(parent)
    assert audit(root, targets, *opts)[0] == 2  # unmounted prefix
    (tmp_path / 'redirected').mkdir()
    assert audit(root, targets, *opts)[0] == 0
    module.write_bytes(fix)
    cmd = [sys.executable, '-I', '-S', '-B', *opts, '-c']
    subprocess.run([*cmd, 'import py_compile, sys; py_compile.compile(sys.argv[1], '
                    'invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH, '
                    'optimize=1, doraise=True)', str(module)], check=True)
    module.write_bytes(parent)
    output = subprocess.check_output([sys.executable, '-O', *cmd[1:], 'import sys; sys.path.insert(0, sys.argv[1]); '
                    'import catalog; print(catalog.value)', str(root)])
    assert output.strip() == b'2'
    assert audit(root, targets)[0] == 0
    status, report = audit(root, targets, *opts)
    assert status == 2 and report['rows'][0]['state'] == 'parent'
    assert len(report['rows'][0]['bytecode']) == 1
