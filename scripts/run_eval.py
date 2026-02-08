#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import runpy


if __name__ == "__main__":
    target = Path(__file__).with_name("eval_from_npy.py")
    runpy.run_path(str(target), run_name="__main__")
