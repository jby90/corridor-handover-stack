"""Separate retry artifacts; initial initialization failures remain untouched."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE/'runs_retry2'
PREFLIGHT=HERE/'preflight_retry2'
SOURCE_LOCK=HERE/'source_lock_retry2.json'
EVALUATION=HERE/'evaluation_retry2'
