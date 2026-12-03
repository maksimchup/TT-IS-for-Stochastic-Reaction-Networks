import numpy as np

from numba import njit 
from numba import int64, float64, void
from numba.core.types import ListType
from numba.typed import List
from numba.experimental import jitclass

core_type = float64[:,:,::1]     # 3D cores
cores_type = ListType(core_type) # list (w.r.t. dimension) of 3D cores
cores_t_type = ListType(cores_type) # list (w.r.t. time) of lists of 3D cores


def pack_cores(u):
    # converts Python list of lists to Numba's type
    #   cores_t[it] is list of cores of u(, t[it])
    cores_t = List.empty_list(cores_type)
    for u_i in u:
        cores = List.empty_list(core_type)
        for core in u_i.cores:
            # transpose to (n,r,r) to make slices w.r.t. 'n' contiguous 
            cores.append(np.ascontiguousarray(core.transpose(1, 0, 2)))
        cores_t.append(cores)
    return cores_t




spec = [('V', int64[:, :]), ('cores_t', cores_t_type), ('u_min', float64), ('u_max', float64), ('n', int64[:])]
@jitclass(spec)
class TTControlPolicy:
    """Near-optimal IS constrols from a TT-KBE solution."""

    def __init__(self, V, cores_t, u_min, u_max):
        self.V = V
        self.cores_t = cores_t
        self.u_min, self.u_max = u_min, u_max
        self.n = np.array([core.shape[0] for core in cores_t[0]], dtype=np.int64)


    def _get_u(self, x, it):
        # compute u(x,t[it]) from TT via matrix products
        u = np.ones((1,1))
        for i, core in enumerate(self.cores_t[it]):
            u = u @ core[x[i]]

        u = np.clip(u, self.u_min, self.u_max).item()
        return u
            
    def get_control(self, a, x, it):

        delta = a.copy()
        
        if np.any(x < 0) or np.any(x >= self.n):
            # no control outside the kbe bounds
            return delta
        
        # compute u(x, t)
        u = self._get_u(x, it)
        
        for k, vk in enumerate(self.V.T):
            if a[k] == 0:
                continue
            
            # compute u(x+nu_k, t)
            y = x + vk
            if np.any(y < 0) or np.any(y >= self.n):
                # no control for 'k' if x+nu_k outsided the kbe bounds
                continue
            uk = self._get_u(y, it)
            delta[k] *= uk / u

        return delta




# ---------------------------------------------------------------
# Workaround to force the compilation of TTControlPolicy 
# (and its methods) on import
# ---------------------------------------------------------------
@njit(void(int64[:,:], cores_t_type, float64, float64, float64[:], int64[:], int64))
def policy_compile_helper(V, cores_t, u_min, u_max, a, x, it):
    policy = TTControlPolicy(V, cores_t, u_min, u_max)
    policy._get_u(x, it)
    policy.get_control(a, x, it)
