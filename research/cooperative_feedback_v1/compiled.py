"""H8 vectorized path oracle; independently checked by polynomial renewal DP."""

import numpy as np
from scipy.special import logsumexp
from risk_projection import paths,log_probabilities


class CompiledLaw:
    def __init__(self,law):
        self.original = law
        self.families = []
        robot,h = law.robot,law.h
        _,sources = paths(h)
        qs = [(sources == refresh).astype(float)@law.weights for refresh in range(-1,h)]
        for gain in sorted({min(robot.gains),max(robot.gains)}):
            for delay in robot.delays:
                coeff = np.zeros((len(sources),h,2))
                constant = qs[0]@robot.previous_force
                variance = np.zeros(len(sources))
                for refresh in range(h):
                    q = qs[refresh+1]
                    source = refresh-delay
                    if source>=0:
                        coeff[:,source] += gain*q
                        constant -= gain*np.sum(np.abs(q)*law.radii[source],axis=1)
                    elif len(robot.history)+source>=0:
                        constant += gain*(q@robot.history[len(robot.history)+source])
                    variance += law.sigma**2*np.sum(q*q,axis=1)
                for probability in (0.,.15):
                    lp = log_probabilities(h,probability)
                    keep = np.isfinite(lp)
                    self.families.append((coeff[keep].reshape(keep.sum(),-1),constant[keep],variance[keep],lp[keep]))

    def evaluate(self,command,theta,gradient=True):
        best = None
        for coeff,constant,variance,lp in self.families:
            terms = lp-theta*(coeff@command.ravel()+constant)+.5*theta**2*variance
            value = float(logsumexp(terms))
            derivative = -theta*(np.exp(terms-value)@coeff) if gradient else None
            if best is None or value>best[0]:
                best = value,derivative
        return best
