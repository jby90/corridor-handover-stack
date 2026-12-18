"""Clean legacy dependency bootstrap, followed by warning-strict execution."""
from pathlib import Path
import sys
import warnings
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
# The frozen TorchRL import deprecations are retained in the caller's log.
from research.mppi_open_calibration_v1.native import run_job


if __name__=='__main__':
    warnings.simplefilter('error')
    out=Path(sys.argv[1])
    for condition,arm in (('healthy','pd'),('dual_mixed','mppi_smoke')):
        result=run_job(dict(condition=condition,arm=arm,samples=8,temperature=.01),out/condition,max_steps=2)
        assert result['frames']==2 and not result['completed_A']
        assert result['waypoint_radius']==.16 and result['formation_tolerance']==.16
    print('two native execution smokes passed; import warnings retained',flush=True)
