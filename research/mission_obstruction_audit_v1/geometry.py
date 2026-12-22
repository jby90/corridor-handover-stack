"""Explicit distinction between literal shape gaps and native wall padding."""
import numpy as np
from research.physical_clearance_audit_v1.geometry import gaps


def padded_gaps(positions,centers,angles,padding=4/600):
    literal=gaps(positions,centers,angles)
    pads=np.r_[np.zeros(10),np.full(20,padding)]
    return literal,literal-pads


def wall_motion(centers,angles):
    result=np.zeros(centers.shape[:2],bool)
    result[:,1:]=(centers[:,1:]!=centers[:,:-1]).any((-1,-2))|(angles[:,1:]!=angles[:,:-1]).any(-1)
    return result


def pair_label(index):
    return ([f'robot{i}-robot{j}' for i in range(5) for j in range(i+1,5)]+
            [f'robot{i}-wall{j}' for i in range(5) for j in range(4)])[index]
