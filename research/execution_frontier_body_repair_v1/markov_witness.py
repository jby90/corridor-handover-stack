"""Exact free-predictor witness to insufficient current-state memory, not novelty."""
from fractions import Fraction as F


def step(position,velocity,gain,command):
    force=gain*command
    assert abs(command)<=1 and abs(force)<=1
    velocity*=F(3,4)
    for _ in range(3):
        velocity+=force/F(30)
        position+=velocity/F(30)
        assert abs(velocity)<F(4,5) and abs(position)<3
    return position,velocity


def history(gain):
    commands=[F(1,2),-F(7,8),F(3,8),F(0),F(0),F(0)]
    p,v=F(0),F(0);rows=[]
    for u in commands:
        p,v=step(p,v,gain,u);rows.append((p,v,u))
    return dict(gain=gain,rows=rows,visible=(p,v,tuple(commands[-3:]),F(0)))


def witness():
    a,b=history(F(1,2)),history(F(1))
    assert a['visible']==b['visible']
    # The first observed velocity identifies the gain in this noiseless submodel.
    assert a['rows'][0][1]/F(1,20)==a['gain']
    assert b['rows'][0][1]/F(1,20)==b['gain']
    next_a=step(F(0),F(0),a['gain'],F(1))
    next_b=step(F(0),F(0),b['gain'],F(1))
    assert next_a!=next_b
    return a,b,next_a,next_b
