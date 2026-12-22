"""Ordered channel and free-motion identities, not a new control theorem."""
import numpy as np


def chosen(command, queue, delays):
    command, queue, delays = np.asarray(command), np.asarray(queue), np.asarray(delays)
    if np.any((delays<0) | (delays>3)):
        raise ValueError('Delay outside original model')
    return np.stack([command[r] if d==0 else queue[r, 3-int(d)] for r, d in enumerate(delays)])


def force_terms(command, queue, estimated_gains, estimated_delays,
                actual_gains, actual_delayed, noise, held, previous):
    qhat = chosen(command, queue, estimated_delays).astype(float)
    gh, gt = np.asarray(estimated_gains, float)[:, None], np.asarray(actual_gains, float)[:, None]
    qa, noise = np.asarray(actual_delayed, float), np.asarray(noise, float)
    fresh_double = gt*qa+noise
    fresh_float = (np.asarray(actual_gains, np.float32)[:, None]*np.asarray(actual_delayed, np.float32)
                   +np.asarray(noise, np.float32)).astype(float)
    preclip = np.where(np.asarray(held)[:, None], previous, fresh_float)
    terms = dict(delay=gh*(qa-qhat), gain=(gt-gh)*qa, noise=noise,
                 arithmetic=fresh_float-fresh_double,
                 hold=np.where(np.asarray(held)[:, None], np.asarray(previous)-fresh_float, 0.),
                 clipping=np.clip(preclip, -1., 1.)-preclip)
    nominal = gh*qhat
    reconstructed = np.clip(preclip, -1., 1.)
    residual = reconstructed-nominal-sum(terms.values())
    return dict(nominal=nominal, reconstructed=reconstructed, terms=terms, residual=residual)


def affine_next(p, v, force):
    return np.asarray(p, float)+.075*np.asarray(v, float)+np.asarray(force, float)/150., .75*np.asarray(v, float)+.1*np.asarray(force, float)


def gap_label(index):
    labels = [f'robot{i}-robot{j}' for i in range(5) for j in range(i+1, 5)]
    labels += [f'robot{i}-wall{j}' for i in range(5) for j in range(4)]
    return labels[index]
