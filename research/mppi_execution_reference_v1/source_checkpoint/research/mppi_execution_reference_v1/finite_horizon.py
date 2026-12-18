"""Finite-task CMR branches cannot consume faults beyond the real task end."""
from functools import wraps
from inspect import signature


def cap_branch(delegate,records,task_horizon=600):
    sig=signature(delegate)

    @wraps(delegate)
    def bounded(*args,**kwargs):
        call=sig.bind(*args,**kwargs)
        current=int(call.arguments['env'].scenario.heterogeneous_channel.step_index)
        remaining=task_horizon-current
        if remaining<=0:
            raise RuntimeError('No hypothetical branch after finite task end')
        requested=int(call.arguments['steps'])
        if requested<=0:raise ValueError('Positive branch length required')
        used=min(requested,remaining)
        call.arguments['steps']=used
        records.append(dict(current_step=current,requested_steps=requested,used_steps=used))
        return delegate(*call.args,**call.kwargs)

    return bounded
