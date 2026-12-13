import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.core.dataset_builder import GoldenDatasetLoader
from evolution.skills.evolve_skill import _holdout_units


@pytest.mark.skipif(os.name == 'nt', reason='POSIX shell launcher')
def test_checkout_launcher(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = GoldenDatasetLoader.load(root / 'examples/golden-datasets/demo-skill')
    assert len(set(_holdout_units(data))) == 6
    folder = tmp_path / 'with spaces'
    folder.mkdir()
    (folder / 'SKILL.md').write_text('---\nname: smoke\ndescription: example\n---\n\nBody.')
    result = subprocess.run([str(root / 'evolve.sh'), folder.name, '--dry-run'],
                            cwd=tmp_path, env={**os.environ, 'PYTHON': sys.executable},
                            text=True, capture_output=True, timeout=60, check=True)
    assert 'DRY RUN' in result.stdout
