"""Diagnostic stricter terminal guard: do not deliberately spend pair buffer."""
from .terminal_heading_guard import govern_terminal_heading
import math


def govern_terminal_buffer(team, commands, wall_frames, *, terminal_margin_m=0., **settings):
    if not math.isfinite(terminal_margin_m) or terminal_margin_m<0:
        raise ValueError('Nonnegative finite terminal margin required')
    terminal=bool(commands) and all(c.get('terminal_capture',False) for c in commands)
    chosen=dict(settings)
    if terminal and chosen.get('pair_distance_floor') is not None:
        chosen['pair_distance_floor'] += terminal_margin_m
        chosen['hard_pair_distance_floor']=chosen['pair_distance_floor']
    output=govern_terminal_heading(team,commands,wall_frames,**chosen)
    if terminal:
        for command in output:
            command['terminal_buffer_relaxation_disabled']=True
            command['terminal_engineering_margin_m']=terminal_margin_m
    return output
