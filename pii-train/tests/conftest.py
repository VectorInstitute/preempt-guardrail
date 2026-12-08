"""Put ``pii-train/`` on the path; skip these tests without the pii-train group."""

import importlib.util
import sys
from pathlib import Path


if importlib.util.find_spec("faker") is None:
    collect_ignore_glob = ["test_*.py"]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
