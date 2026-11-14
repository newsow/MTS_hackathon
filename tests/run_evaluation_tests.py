"""Run evaluation tests without unrelated globally installed pytest plugins."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main(["-q", str(ROOT / "tests/test_analyze_errors.py"),
                                 str(ROOT / "tests/test_compare_models.py")]))
