"""Separate retry artifacts; initial initialization failures remain untouched."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE/'runs_retry3'
PREFLIGHT=HERE/'preflight_retry3_final'
SOURCE_LOCK=HERE/'source_lock_retry3_final.json'
EVALUATION=HERE/'evaluation_retry3'
