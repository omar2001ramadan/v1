"""Backward-compatible import shim.

Training code now lives under training.
"""

from training.pipeline import *  # noqa: F401,F403
