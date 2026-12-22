"""Bind a new proposal/output to the immutable complete-mission runner."""
from pathlib import Path
from dataclasses import asdict
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.mppi_transfer_reference_v1.common import history,source_gate,selected_config,write


def main():
    result,lock=source_gate();history()
    arm=sys.argv[1];assert arm in ('identity','mppi')
    from research.mppi_execution_reference_v1 import run_job as frozen
    from research.mppi_execution_reference_v1 import adapter as factory
    from research.mppi_transfer_reference_v1.adapter import CalibratedProposal,CREATED
    saved=(frozen.HERE,frozen.RUNS,frozen.PREFLIGHT,frozen.SOURCE_LOCK,factory.MppiProposal)
    CREATED.clear()
    frozen.HERE=HERE;frozen.RUNS=HERE/'runs';frozen.PREFLIGHT=result.parent;frozen.SOURCE_LOCK=lock
    factory.MppiProposal=CalibratedProposal
    try:
        frozen.main()
        assert len(CREATED)==1 and CREATED[0].calls==600
    finally:
        frozen.HERE,frozen.RUNS,frozen.PREFLIGHT,frozen.SOURCE_LOCK,factory.MppiProposal=saved
        folder=HERE/'runs'/arm
        if folder.exists():
            controller=CREATED[0].controller if CREATED else None
            write(folder/'actual_controller.json',dict(config=asdict(selected_config()),
                enabled=arm=='mppi',full_plant='dual_mixed',known_healthy_model_prior=False,
                nominal='frozen_actor22_with_original_CMR',calibration_source='mppi_open_calibration_v1',
                original_theory=False,independent_confirmation=False))
            write(folder/'sampling_diagnostics.json',dict(rows=controller.diagnostics if controller is not None else [],
                passive=True,not_safety_probability=True))
    history();source_gate()


if __name__=='__main__':main()
