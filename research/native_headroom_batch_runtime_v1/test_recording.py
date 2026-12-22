import ast
import inspect
from pathlib import Path
from types import ModuleType
import pytest
from research.native_headroom_batch_runtime_v1.recording import transform,compile_main

path=Path(__file__).resolve().parents[1]/'mission_clearance_reference_v1/run.py'
node=next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
          if isinstance(n,ast.FunctionDef) and n.name=='main')
legacy=ModuleType('recording_fixture')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),legacy.__dict__)


def source():
    return ast.parse(inspect.getsource(legacy.main))


def test_reverse_five_changes_is_exact_original_ast():
    original=source()
    transformed,counts=transform(original,6)
    assert counts==dict(arrays=3,trace=1,result=1)
    for node in ast.walk(transformed):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            if node.targets[0].id in ('centers','angles','velocities'):
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='empty':
                    assert node.value.args[0].elts[0].value==6
                    node.value.args[0].elts[0].value=48
            if node.targets[0].id=='result' and isinstance(node.value,ast.Call):
                for k in node.value.keywords:
                    if k.arg=='episodes':
                        assert k.value.value==6
                        k.value.value=48
        if isinstance(node,ast.Assert) and isinstance(node.test,ast.Compare):
            if len(node.test.comparators)==1 and isinstance(node.test.comparators[0],ast.Constant) and node.test.comparators[0].value==3600:
                node.test.comparators[0].value=28800
    assert ast.dump(transformed,include_attributes=False)==ast.dump(original,include_attributes=False)


def test_spec_template_remains_48_and_runtime_globals_are_original():
    tree,_=transform(source(),6)
    spec=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='spec' for x in n.targets))
    assert next(k.value.value for k in spec.value.keywords if k.arg=='episodes')==48
    function,_=compile_main(legacy)
    assert function.__globals__ is legacy.__dict__


def test_unknown_allocation_structure_is_rejected():
    tree=source()
    assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='centers' for x in n.targets))
    assignment.value.args[0].elts[0].value=47
    with pytest.raises(AssertionError):
        transform(tree,6)
