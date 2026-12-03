"""Mass-action SRNs and separable terminal rare-event observables."""

from __future__ import annotations

import numpy as np
from numba import njit
from numba import int64, float64, boolean, void, types
from numba.experimental import jitclass 

spec = [
    ("name", types.unicode_type),
    ("V", int64[:, :]),                
    ("rates", float64[:]),
    ("reactant_orders", int64[:, :]),  
    ("x0", int64[:]),
    ("T", float64),
    ("is_sirs", boolean),
]

@jitclass(spec)
class SRN:
    """Stochastic Reaction Network with mass-action propensities."""

    def __init__(self, name, V, rates, reactant_orders, x0, T, is_sirs=False):
        self.name = name
        self.V = V
        self.rates = rates
        self.reactant_orders = reactant_orders
        self.x0 = x0
        self.T = T
        self.is_sirs = is_sirs

    @property
    def dim(self):
        return self.V.shape[0]

    @property
    def n_reactions(self):
        return self.V.shape[1]

    def propensities(self,x) -> np.array:
        if np.any(x < 0):
            raise ValueError("state must be a non-negative vector matching species")
        if self.is_sirs:
            return self._propensities_sirs(x)
        else:
            return self._propensities_mass_action(x)
    
    def _propensities_mass_action(self, x) -> np.array:
        """Evaluate the mass-action propensities at an integer state."""
        a = self.rates.copy()
        for k in range(self.n_reactions):
            for i, order in enumerate(self.reactant_orders[:,k]):
                if x[i] < order:
                    a[k] = 0.0
                    break
                for offset in range(order):
                    a[k] *= (x[i] - offset)
        return a

    def _propensities_sirs(self, x) -> np.array:
        """Evaluate SIRS propensities at an integer state."""

        a = np.zeros(self.n_reactions)
        for i in range(self.dim):
            # --- recovery I_i -> R_i ---
            k = i  
            a[k] = self.rates[0] * (x[i] == 1)

            # --- infection from left: S_i + I_{i-1} -> I_i + I_{i-1} ---
            if i > 0:
                k = self.dim + i - 1
                a[k] = self.rates[1] * (x[i] == 0) * (x[i-1] == 1)

            # --- infection from right: S_i + I_{i+1} -> I_i + I_{i+1} ---
            if i < self.dim-1:
                k = 2*self.dim + i - 1
                a[k] = self.rates[1] * (x[i] == 0) * (x[i+1] == 1)

            # --- waning immunity: R_i -> S_i ---
            k = 3*self.dim - 2 + i
            a[k] = self.rates[2] * (x[i] == 2)

        return a





# ---------------------------------------------------------------
# Workaround to force the compilation of SRN 
# (and its methods) on import
# ---------------------------------------------------------------
@njit(void(types.unicode_type, int64[:,:], float64[:], int64[:,:], int64[:], float64, boolean))
def srn_compile_helper(name, V, rates, reactant_orders, x0, T, is_sirs):
    model = SRN(name, V, rates, reactant_orders, x0, T, is_sirs)
    model.propensities(x0)
    model.dim
    model.n_reactions


