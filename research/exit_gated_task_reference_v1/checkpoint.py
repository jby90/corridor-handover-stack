from pathlib import Path
import argparse
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
p=argparse.ArgumentParser();p.add_argument('state');p.add_argument('--session',type=int)
a=p.parse_args()
cell=dict(root=str(HERE),state=a.state,tool_session_id=a.session,agent_id=None,
    required_sessions_running=a.session is not None,original_theory=False,goal_achieved=False)
(HERE/'continuation.json').write_text(json.dumps(cell,indent=2),encoding='utf-8')
path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
state=json.loads(path.read_text(encoding='utf-8'))
state.update(goal_status='active',goal_achieved=False,original_theory=False,
    previous_goal_turn_classification='progress',this_goal_turn_classification='progress',
    required_exec_sessions_running=a.session is not None)
state['exit_gated_task_reference_checkpoint']=cell;state['active_execution']=cell
path.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
print(cell)
