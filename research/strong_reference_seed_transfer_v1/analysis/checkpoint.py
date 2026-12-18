from pathlib import Path
from datetime import datetime,timezone
import argparse
import json

HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[1]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('state');p.add_argument('--session',type=int)
    args=p.parse_args()
    live=args.session is not None
    cell=dict(root=str(HERE),state=args.state,updated_utc=datetime.now(timezone.utc).isoformat(),
        tool_session_id=args.session,required_exec_sessions_running=live,
        previous_goal_turn_classification='progress',this_goal_turn_classification='progress',
        original_theory=False,independent_superiority=False,goal_achieved=False,
        research_scope='original_task_theory_and_method_reframe_no_residual_retuning')
    (HERE/'continuation.json').write_text(json.dumps(cell,indent=2),encoding='utf-8')
    target=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status=json.loads(target.read_text(encoding='utf-8'))
    status.update(goal_status='active',goal_achieved=False,original_theory=False,
        previous_goal_turn_classification='progress',this_goal_turn_classification='progress',
        required_exec_sessions_running=live,active_execution=cell,strong_seed_transfer_checkpoint=cell)
    target.write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(cell)
