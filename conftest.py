"""Make the project root importable during tests regardless of the invocation dir,
so `from stability.temporal_filter import ...` works under `pytest` from anywhere.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
