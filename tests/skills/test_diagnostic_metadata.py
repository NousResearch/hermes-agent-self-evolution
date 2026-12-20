"""Exercise diagnostic startup without constructing a model."""
import os
from pathlib import Path
import runpy
import sys

import pytest


def test_diagnostic_clis_use_bundled_metadata_only_when_launched(monkeypatch):
    key = "LITELLM_LOCAL_MODEL_COST_MAP"
    monkeypatch.delenv("EVOLUTION_LOCAL_MODEL", raising=False)
    for script in ("check_adapter_cost", "check_judge_calibration", "check_schema_transfer"):
        path = str(Path(__file__).with_name(script + ".py"))
        monkeypatch.setenv(key, "False")
        runpy.run_path(path)
        assert os.environ[key] == "False"
        monkeypatch.setattr(sys, "argv", [path, "--help"])
        if script == "check_judge_calibration":  # No argument parser; opt-in is required.
            with pytest.raises(ValueError, match="EVOLUTION_LOCAL_MODEL"):
                runpy.run_path(path, run_name="__main__")
        else:
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(path, run_name="__main__")
            assert exit_info.value.code == 0
        assert os.environ[key] == "True"
