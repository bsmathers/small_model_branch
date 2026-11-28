#!/usr/bin/env python3
"""Native check (CPU, Zig 0.16): in real random-action games, the true remaining hidden durations given their public
tick counts follow exactly the posterior env.zig's resampleDurations draws from (test_duration_posterior.zig)."""
from pathlib import Path
from test_hidden_sleep import main

if __name__ == "__main__":
    main(Path(__file__).with_suffix(".zig"), description=__doc__)
