"""Lightweight, prespecified calibration grid without legacy simulator imports."""
def jobs():
    arms=[dict(arm='pd',samples=128,temperature=1.)]
    arms += [dict(arm=f'mppi_l{temperature:g}_k{samples}',samples=samples,temperature=temperature)
             for temperature in (1.,.1,.01) for samples in (128,1024)]
    return [dict(condition=condition,**arm) for condition in ('healthy','dual_mixed') for arm in arms]
