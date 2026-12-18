"""A single ordinary baseline parameter change, not an original controller."""
from dataclasses import replace

CLEARANCE=.008


def buffered_config(config):
    return replace(config,clearance=CLEARANCE)
