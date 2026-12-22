import ast
import copy
import inspect
from types import FunctionType


def transform(tree,batch):
    result=copy.deepcopy(tree)
    counts=dict(arrays=0,trace=0,result=0)
    for node in ast.walk(result):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('centers','angles','velocities'):
                call=node.value
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='empty':
                    shape=call.args[0]
                    assert isinstance(shape,ast.Tuple) and isinstance(shape.elts[0],ast.Constant) and shape.elts[0].value==48
                    shape.elts[0].value=batch
                    counts['arrays']+=1
        if isinstance(node,ast.Assert) and isinstance(node.test,ast.Compare):
            compare=node.test
            if len(compare.comparators)==1 and isinstance(compare.comparators[0],ast.Constant) and compare.comparators[0].value==28800:
                assert ast.unparse(compare.left)=='len(sc.joint_adapter.trace)'
                compare.comparators[0].value=batch*600
                counts['trace']+=1
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='result' for x in node.targets):
            if isinstance(node.value,ast.Call):
                for keyword in node.value.keywords:
                    if keyword.arg=='episodes':
                        assert isinstance(keyword.value,ast.Constant) and keyword.value.value==48
                        keyword.value.value=batch
                        counts['result']+=1
    assert counts==dict(arrays=3,trace=1,result=1),counts
    return ast.fix_missing_locations(result),counts


def compile_main(module,batch=6):
    tree=ast.parse(inspect.getsource(module.main))
    tree,counts=transform(tree,batch)
    namespace={}
    exec(compile(tree,inspect.getsourcefile(module.main),'exec'),namespace)
    generated=namespace['main']
    return FunctionType(generated.__code__,module.__dict__,name='main'),counts
