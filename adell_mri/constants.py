"""
Shared constants used across the library.
"""

import os

DEFAULT_SEED = 42
PREFETCH_FACTOR = int(os.environ.get("PREFETCH_FACTOR", 4))
