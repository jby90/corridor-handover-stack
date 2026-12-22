"""Scoped exact-source copy with float64 evaluation of native logaddexp."""
import ast
from contextlib import contextmanager
import inspect
import textwrap
import torch
from vmas.simulator import core


def promoted_logaddexp(left, right):
    if left.device.type != 'cpu' or right.device.type != 'cpu':
        raise ValueError('CPU numerical reference only')
    dtype = torch.promote_types(left.dtype, right.dtype)
    return torch.logaddexp(left.double(), right.double()).to(dtype)


def build(original):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))

    class Replace(ast.NodeTransformer):
        count = 0

        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'torch' and node.func.attr == 'logaddexp'):
                self.count += 1
                node.func = ast.Name(id='_reference_logaddexp', ctx=ast.Load())
            return node

    transform = Replace()
    tree = transform.visit(tree)
    assert transform.count == 1
    ast.fix_missing_locations(tree)
    namespace = dict(vars(core), _reference_logaddexp=promoted_logaddexp)
    exec(compile(tree, '<native_contact_float64_logaddexp>', 'exec'), namespace)
    return namespace['_get_constraint_forces']


@contextmanager
def installed():
    original = core.World._get_constraint_forces
    core.World._get_constraint_forces = build(original)
    try:
        yield
    finally:
        core.World._get_constraint_forces = original
