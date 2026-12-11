"""Shared test setup: the study folder (one level up) is put on the import path, so that the
tests import the study's modules (e.g. _physical_model) exactly as the scripts do.

Run all tests from the study folder:   uv run pytest
"""

import sys
from pathlib import Path

STUDY_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY_FOLDER))
