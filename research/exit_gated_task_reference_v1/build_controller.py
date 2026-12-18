"""Mechanical AST copy: redirect one cost import, preserve the algorithm AST."""
from pathlib import Path
import ast
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
source=ROOT/'research/task_terminal_reference_v1/controller.py'
target=HERE/'controller.py'
if target.exists():
    raise FileExistsError(target)
tree=ast.parse(source.read_text(encoding='utf-8'))
changed=0
for node in tree.body:
    if isinstance(node,ast.ImportFrom) and node.module=='research.task_terminal_reference_v1.cost':
        node.module='research.exit_gated_task_reference_v1.cost'
        changed+=1
assert changed==1
target.write_text(ast.unparse(tree)+'\n',encoding='utf-8')
def command(t):
    cls=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name=='Controller')
    return next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='command')
assert ast.dump(command(tree),include_attributes=False)==ast.dump(command(ast.parse(target.read_text())),include_attributes=False)
(HERE/'controller_derivation.json').write_text(json.dumps(dict(
    source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    generated_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    changed_imports=1,command_AST_unchanged=True),indent=2),encoding='utf-8')
print('Generated controller with exactly one cost-import redirection; command AST unchanged.')
