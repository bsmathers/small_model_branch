#!/usr/bin/env python3
"""Concrete simulator contracts; CPU only, no model checkpoint or GPU required.

Requires Zig 0.16, engine source, feature tables, and team pools. Runs every case
and exits nonzero if any fail. Probability checks use fixed seeds and broad
six-standard-deviation tolerances; invariance checks require exact equality.
"""
from pathlib import Path
from test_hidden_sleep import main

if __name__ == "__main__":
    main(Path(__file__).with_suffix(".zig"), description=__doc__)
