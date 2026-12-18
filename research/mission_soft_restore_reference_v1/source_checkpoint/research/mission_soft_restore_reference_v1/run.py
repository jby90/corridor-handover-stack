"""Reuse unchanged native runner with an explicitly scoped projection wrapper."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.mission_no_dasr_reference_v1 import run as parent
from research.mission_soft_restore_reference_v1.solver import project_with_restoration
from research.probabilistic_hold_reference_v1.run import read,digest

if __name__=='__main__':
    for key,h in read(ROOT/'research/mission_no_dasr_reference_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==h,key
    assert read(HERE/'preflight_retry3/results.json')['passed']
    old_here,old_project,old_read=parent.HERE,parent.base.project_substep_jump,parent.read
    def routed_read(path):
        if Path(path)==HERE/'preflight_retry2/results.json':
            return old_read(HERE/'preflight_retry3/results.json')
        return old_read(path)
    try:
        parent.HERE=HERE
        parent.read=routed_read
        parent.base.project_substep_jump=project_with_restoration
        parent.main()
    finally:
        parent.HERE=old_here
        parent.read=old_read
        parent.base.project_substep_jump=old_project
