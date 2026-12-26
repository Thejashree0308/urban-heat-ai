"""Compatibility shim: legacy Phase 9 route -> canonical Model Evaluation page.

Kept so old links or scripts that reference ``views/2_Model_Performance.py``
still render the canonical page.  The canonical page owns all content; this
file must not duplicate it.
"""

from __future__ import annotations

import runpy
from pathlib import Path

_CANONICAL = Path(__file__).resolve().with_name("5_Model_Evaluation.py")
runpy.run_path(str(_CANONICAL), run_name="__main__")
