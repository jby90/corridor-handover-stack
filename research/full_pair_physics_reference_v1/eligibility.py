"""Scoped conservative broad-phase reference; narrow phase remains native."""
from contextlib import contextmanager
from vmas.simulator.core import World


def full_pair_collides(world, left, right):
    if not left.collides(right) or not right.collides(left) or left is right:
        return False
    if not left.movable and not left.rotatable and not right.movable and not right.rotatable:
        return False
    if {left.shape.__class__, right.shape.__class__} not in world._collidable_pairs:
        return False
    return True


@contextmanager
def installed():
    original = World.collides
    World.collides = full_pair_collides
    try:
        yield
    finally:
        World.collides = original
