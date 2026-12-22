"""Root-only hook before the real channel, safe for copied bound methods."""
import numpy as np
import torch
from tcfm_mappo.heterogeneous_execution import HeterogeneousActuationChannel as Channel

_ACTIVE = None


class RootHook:
    def __init__(self, callback=None, observer=None):
        self.callback, self.observer = callback, observer
        self.root, self.rows, self.foreign_calls = None, [], 0

    def register(self, channel):
        if self.root is not None:
            raise ValueError('One actual root channel only')
        self.root = channel

    def __enter__(self):
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError('Nested execution hooks are not supported')
        _ACTIVE = self
        self.original = Channel.apply
        owner = self

        def wrapped(channel, intended):
            if channel is not owner.root:
                owner.foreign_calls += 1
                return owner.original(channel, intended)
            frame = len(owner.rows)
            before = intended.detach().cpu().numpy().copy()
            observed = {} if owner.observer is None else owner.observer(frame)
            if owner.callback is not None:
                owner.callback(frame, intended, observed)
            if not torch.isfinite(intended).all():
                raise ValueError('Nonfinite transmitted command')
            after = intended.detach().cpu().numpy().copy()
            if before.shape!=after.shape:
                raise ValueError('Command shape changed')
            owner.rows.append(dict(before=before, after=after, **observed))
            return owner.original(channel, intended)

        self.wrapped = wrapped
        Channel.apply = wrapped
        return self

    def __exit__(self, *unused):
        global _ACTIVE
        try:
            if Channel.apply is not self.wrapped:
                raise RuntimeError('Channel method changed by another owner')
            Channel.apply = self.original
        finally:
            _ACTIVE = None

    def arrays(self):
        assert self.rows
        return {key: np.stack([r[key] for r in self.rows], axis=1) for key in self.rows[0]}
