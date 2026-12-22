"""Private root-program fork; leave hypothetical CMR deepcopy semantics unchanged."""
import copy
import hashlib
import numpy as np
import torch
from research.public_model_validation_native_v1 import controller as public


def storage_arrays(root, prefix=''):
    found, seen = {}, set()
    def visit(x, path):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, (np.ndarray, torch.Tensor)):
            found[path] = x
        elif isinstance(x, dict):
            for k, v in x.items():
                visit(v, path+'/'+str(k))
        elif isinstance(x, (tuple, list)):
            for k, v in enumerate(x):
                visit(v, path+'/'+str(k))
        elif hasattr(x, '__dict__') and not callable(x):
            for k, v in vars(x).items():
                visit(v, path+'/'+k)
    visit(root, prefix)
    return found


def disjoint(a, b):
    left, right = storage_arrays(a), storage_arrays(b)
    assert set(left) == set(right)
    for key in left:
        x, y = left[key], right[key]
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y), key
            assert not x.numel() or x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr(), key
        else:
            np.testing.assert_array_equal(x, y, err_msg=key)
            assert not np.shares_memory(x, y), key
    return len(left)


def signature(env, wrapper):
    sc, channel = env.scenario, env.scenario.heterogeneous_channel
    values = dict(positions=[a.state.pos for a in env.agents],
        velocities=[a.state.vel for a in env.agents], stage=sc.stage,
        completed=sc.episode_completed, delivered=channel.previous_delivered,
        queue=channel.command_history, U=wrapper.controller.optimizer.U,
        rng=wrapper.controller.rng, signal=vars(wrapper.signal), bridge=vars(wrapper.bridge))
    h = hashlib.sha256()
    for key, x in sorted(storage_arrays(values).items()):
        x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        h.update(key.encode()); h.update(str(x.dtype).encode())
        h.update(str(x.shape).encode()); h.update(x.tobytes())
    h.update(str((wrapper.calls, channel.step_index, wrapper.controller.started,
                  wrapper.controller.model_inputs_verified, wrapper.signal.calls)).encode())
    return h.hexdigest()


def fork(env, wrapper, policy):
    owned = type(wrapper).__new__(type(wrapper))
    memo = {id(wrapper): owned}
    # These custom deepcopy hooks intentionally drop actual-root control layers.
    delegates, node = [], wrapper.delegate
    while 'delegate' in vars(node):
        delegates.append(node)
        memo[id(node)] = type(node).__new__(type(node))
        node = node.delegate
    chain, node = [], env.scenario.heterogeneous_channel.apply
    while node is not wrapper:
        assert hasattr(node, 'original') and len(chain) < 6
        chain.append(node)
        memo[id(node)] = type(node).__new__(type(node))
        node = node.original
    signal = copy.deepcopy(wrapper.signal)
    memo[id(wrapper.signal)] = signal
    current = public.Controller(wrapper.E, signal=signal, owner=owned,
                                validation=wrapper.controller.validation)
    memo[id(wrapper.controller)] = current
    for name in ('model', 'optimizer', 'engine'):
        memo[id(getattr(wrapper.controller, name))] = getattr(current, name)
    wrappers = []
    for root in [env]+[getattr(x, 'env', env) for x in chain]:
        while '_base_env' in vars(root):
            if not any(root is x for x in wrappers):
                wrappers.append(root)
                memo[id(root)] = type(root).__new__(type(root))
            root = vars(root)['_base_env']
    raw = env
    while '_base_env' in vars(raw):
        raw = vars(raw)['_base_env']
    raw_child = copy.deepcopy(raw, memo)
    for x in reversed(wrappers):
        memo[id(x)].__dict__.update(copy.deepcopy(vars(x), memo))
    child = memo.get(id(env), raw_child)
    for x in reversed(chain+delegates):
        memo[id(x)].__dict__.update(copy.deepcopy(vars(x), memo))
    owned.__dict__.update(copy.deepcopy(vars(wrapper), memo))
    excluded = {'model', 'optimizer', 'engine', 'signal', 'owner'}
    for name, value in vars(wrapper.controller).items():
        if name not in excluded:
            setattr(current, name, copy.deepcopy(value, memo))
    current.model.__dict__.update(copy.deepcopy(vars(wrapper.controller.model), memo))
    # Keep constructor-bound dynamics, cost and passive instrumentation closures.
    for name, value in vars(wrapper.controller.optimizer).items():
        if not callable(value):
            setattr(current.optimizer, name, copy.deepcopy(value, memo))
    assert owned.controller is current and current.owner is owned
    assert owned.signal is current.signal is signal
    assert owned.scenario is child.scenario and child.world is child.scenario.world
    assert owned.delegate.signal is signal
    assert current.optimizer._dynamics_fn.__self__ is current.model
    assert current.engine is not wrapper.controller.engine and not current.engine.runners
    assert torch.equal(current.rng, wrapper.controller.rng)
    checks = disjoint(vars(wrapper.signal), vars(signal))
    checks += disjoint(vars(wrapper.bridge), vars(owned.bridge))
    checks += disjoint({'U': wrapper.controller.optimizer.U, 'rng': wrapper.controller.rng},
                       {'U': current.optimizer.U, 'rng': current.rng})
    checks += disjoint([a.state.pos for a in env.agents]+[a.state.vel for a in env.agents],
                       [a.state.pos for a in child.agents]+[a.state.vel for a in child.agents])
    old_ch, ch = env.scenario.heterogeneous_channel, child.scenario.heterogeneous_channel
    keys = ('previous_delivered', 'gains', 'delays', 'force_noise', 'hold_table', 'command_history')
    checks += disjoint({k: getattr(old_ch, k) for k in keys}, {k: getattr(ch, k) for k in keys})
    assert signature(env, wrapper) == signature(child, owned)
    return child, owned, copy.deepcopy(policy, memo), memo, checks
