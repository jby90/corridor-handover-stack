from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
from kernels import evaluate

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"density_gradient_v1"),str(HERE.parent/"cooperative_feedback_v1")]
import gradient
from renewal import RenewalLaw


def kernel(law,command,theta,coefficients,gain,delay,p,want_gradient):
    return evaluate(np.asarray(command),float(theta),np.asarray(coefficients),float(gain),int(delay),float(p),
        np.asarray(law.robot.history),np.asarray(law.robot.previous_force),np.asarray(law.radii),
        np.asarray(law.weights),np.asarray(law.q),np.asarray(law.prefix),float(law.sigma),want_gradient)


def mode_gradient(law,command,theta,coefficients,gain,delay,p):
    if law.sigma<=0:raise ValueError("Positive refresh noise required")
    return kernel(law,command,theta,coefficients,gain,delay,p,True)


def tagged_mode(law,command,theta,coefficients,gain,delay,p):
    pv,zv,_=kernel(law,command,theta,coefficients,gain,delay,p,False)
    return pv,zv


@contextmanager
def installed():
    originals=gradient.mode_gradient,gradient.base.tagged_mode,RenewalLaw._mode
    def renewal(law,command,theta,gain,delay,p,want_gradient):
        if law.sigma<=0:return originals[2](law,command,theta,gain,delay,p,want_gradient)
        pv,zv,g=kernel(law,command,theta,np.array([.5*theta**2]),gain,delay,p,want_gradient)
        total=float(np.logaddexp(pv[0],zv[0]))
        derivative=np.exp(pv[0]-total)*g[0] if want_gradient else np.zeros_like(command)
        return total,derivative
    gradient.mode_gradient=mode_gradient
    gradient.base.tagged_mode=tagged_mode
    RenewalLaw._mode=renewal
    try:yield
    finally:
        gradient.mode_gradient,gradient.base.tagged_mode,RenewalLaw._mode=originals
