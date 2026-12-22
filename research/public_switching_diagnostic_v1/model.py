"""Finite periodic-word spectral diagnostics and exact rational sign witnesses."""
from fractions import Fraction as F
import numpy as np


def words(matrices, maximum_length=4):
    matrices = np.asarray(matrices)
    dimension = matrices.shape[-1]
    products = np.eye(dimension)[None]
    records = []
    for length in range(1, maximum_length+1):
        products = np.einsum('mij,bjk->bmik', matrices, products).reshape(-1, dimension, dimension)
        radii = np.abs(np.linalg.eigvals(products)).max(axis=1)
        index = int(np.argmax(radii))
        word, counter = [], index
        for _ in range(length):
            word.append(counter % len(matrices))
            counter //= len(matrices)
        word = word[::-1]
        independent = np.eye(dimension)
        for mode in word:
            independent = matrices[mode]@independent
        np.testing.assert_allclose(independent, products[index], atol=1e-11, rtol=1e-11)
        records.append(dict(length=length, products=len(products), word=word,
            product_radius=float(radii[index]), per_macro_root=float(radii[index]**(1/length))))
    return records


def determinant(matrix):
    a = [list(row) for row in matrix]
    total = F(1)
    for col in range(len(a)):
        pivot = next((r for r in range(col, len(a)) if a[r][col]), None)
        if pivot is None:
            return F(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            total = -total
        value = a[col][col]
        total *= value
        for row in range(col+1, len(a)):
            ratio = a[row][col]/value
            for j in range(col+1, len(a)):
                a[row][j] -= ratio*a[col][j]
    return total


def matmul(a, b):
    return [[sum(x*y for x, y in zip(row, column)) for column in zip(*b)] for row in a]


def exact_maps(k):
    k = [F(float(value)) for value in k]
    identity = [[F(int(i == j)) for j in range(6)] for i in range(6)]

    def native(gain, hold):
        columns = []
        for z in identity:
            force = z[5] if hold else gain*z[2]
            command = -sum(x*y for x, y in zip(k, z))
            columns.append([z[0]+F(3, 40)*z[1]+force/150,
                F(3, 4)*z[1]+force/10, z[3], z[4], command, force])
        return list(map(list, zip(*columns)))

    held = native(F(0), True)
    result = []
    for gain in (F(1, 5), F(1)):
        fresh, power = native(gain, False), identity
        for age in range(7):
            result.append(matmul(fresh, power))
            power = matmul(held, power)
    return result


def exact_witness(k, word):
    matrices = exact_maps(k)
    value = [[F(int(i == j)) for j in range(6)] for i in range(6)]
    for mode in word:
        value = matmul(matrices[mode], value)
    minus = determinant([[F(int(i == j))-value[i][j] for j in range(6)] for i in range(6)])
    plus = determinant([[F(int(i == j))+value[i][j] for j in range(6)] for i in range(6)])

    def encode(x):
        return dict(numerator_hex=hex(x.numerator), denominator_hex=hex(x.denominator),
                    sign=(x > 0)-(x < 0), approximate=float(x))

    return dict(exact_real_eigenvalue_outside_unit_disk=bool(minus < 0 or plus < 0),
        determinant_I_minus=encode(minus), determinant_I_plus=encode(plus),
        exact_rational_ideal_dynamics=True, not_native_float32_dynamics=True)
