"""Process-local binding to the frozen complete-mission runner."""
from pathlib import Path
import shutil
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import ARMS,history,source_gate,write


def main():
    arm=sys.argv[1];assert arm in ARMS
    history();source_gate()
    from research.mppi_transfer_reference_v1 import job as frozen
    from research.mppi_transfer_reference_v1 import adapter as factory
    from research.gradient_mpc_reference_v1 import adapter
    folder=HERE/'runs'/arm;folder.mkdir(parents=True,exist_ok=False)
    shutil.copy2(HERE/'PROTOCOL.md',folder/'PROTOCOL.md')
    saved=frozen.HERE,frozen.source_gate,frozen.history,factory.CalibratedProposal,adapter.PRIOR,sys.argv
    frozen.HERE=folder;frozen.source_gate=source_gate;frozen.history=history
    factory.CalibratedProposal=adapter.RefinedProposal;adapter.PRIOR=ARMS[arm]
    sys.argv=[sys.argv[0],'mppi']
    try:
        frozen.main()
    finally:
        frozen.HERE,frozen.source_gate,frozen.history,factory.CalibratedProposal,adapter.PRIOR,sys.argv=saved
        controller=factory.CREATED[0].controller if factory.CREATED else None
        rows=controller.refinements if controller is not None else []
        if rows:
            np.savez_compressed(folder/'refinement.npz',**{key:np.stack([r[key] for r in rows]) for key in rows[0]})
        write(folder/'refinement_metadata.json',dict(arm=arm,prior=ARMS[arm],steps=8,lr=.05,
            rows=len(rows),gradient_steps_fixed_per_world=True,loss_reduction='sum of separable world objectives',
            proposal_sampling_diagnostics_scope='pre-refinement MPPI update',
            refined_plan_warms_next_MPPI=True,original_theory=False,actor_trained=False,
            objective_guard_is_not_native_safety_or_progress_guarantee=True))
    history();source_gate()


if __name__=='__main__':main()
