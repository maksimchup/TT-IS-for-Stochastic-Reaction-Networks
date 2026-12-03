"""Standard Monte Carlo and tensor-train importance-sampling estimators."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import time
from scipy.stats import kurtosis

from .tt_kbe import solve_kbe
from .tt_policy import TTControlPolicy, pack_cores
from .simulation import simulate_mc, simulate_is


_NORMAL_975 = 1.959963984540054


@dataclass
class EstimatorResult:
    """Sample estimate and normal-approximation confidence interval."""
    mean: float
    var: float
    kurt: float
    confidence_interval: tuple[float, float]
    abs_error: float
    samples: np.array
    X_samples: np.array
    time_fw: float
    time_bw: float
    L_samples: np.array
    kbe_estimate: float


def _result(samples, X_samples, time_fw, time_bw=0.0, L_samples=None, kbe_estimate=None):
    
    M = len(samples)

    mean = float(np.mean(samples))
    var = float(np.var(samples, ddof=1))
    kurt = float(kurtosis(samples, fisher=False))

    abs_error = _NORMAL_975 * np.sqrt(var / M)
    CI = (float(mean - abs_error), float(mean + abs_error))

    return EstimatorResult(mean=mean, var=var, kurt=kurt, confidence_interval=CI, abs_error=abs_error, samples=samples, X_samples=X_samples, L_samples=L_samples, time_fw=time_fw, time_bw=time_bw, kbe_estimate=kbe_estimate)


class MonteCarloEstimator:
    """Estimate an event probability with exact SSA trajectories."""

    def __init__(self, model, g):
        self.model = model
        self.g = g


    def _simulate_one_path(self, seed):
        # for illustration purposes only, not optimized
        from .simulation import simulate_mc_path
        
        t_path, X_path = simulate_mc_path(self.model, seed=seed)
        return t_path, X_path

    
    def run(self, M, seed=None) -> EstimatorResult:
        t0 = time.perf_counter()
        X_samples = simulate_mc(self.model, M, seed=seed)
        samples = np.fromiter((self.g(x) for x in X_samples), dtype=np.float64, count=M)
        time_fw = time.perf_counter() - t0

        return _result(samples, X_samples, time_fw)


class TTImportanceSamplingEstimator:
    """TT-KBE controls + SSA with likelihood-ratio weighting."""

    def __init__(self, model, g, g_tt, g_min, g_max, shift=0.0, Nt=64, tt_tol=1e-12, max_rank=20):

        self.model = model
        self.g = g
        self.g_tt = g_tt
        self.g_min, self.g_max = g_min, g_max
        self.shift = shift
        self.tt_tol = tt_tol
        self.max_rank = max_rank

        self.u = []
        self.tspan = np.linspace(0.0, model.T, Nt+1)
        self.policy = None


    def _backward(self, seed):
        """ Backward run: solve TT-KBE """

        g_tt_shifted = self.g_tt + self.shift
        g_min_shifted = self.g_min + self.shift
        g_max_shifted = self.g_max + self.shift
        
        self.u, kbe_est = solve_kbe(self.model, g_tt_shifted, self.tspan, tt_tol=self.tt_tol, max_rank=self.max_rank, seed=seed)
        kbe_est-self.shift # shift back

        cores_t = pack_cores(self.u)
        self.policy = TTControlPolicy(self.model.V, cores_t, u_min=g_min_shifted, u_max=g_max_shifted)

        return kbe_est


    def _forward(self, M, seed):
        """ Forward run: IS sampling """

        X_samples, L_samples = simulate_is(self.model, M, self.tspan, policy=self.policy, seed=seed)

        g_samples = np.fromiter((self.g(x) for x in X_samples), dtype=np.float64, count=M)
        samples = (g_samples+self.shift) * L_samples - self.shift

        return samples, X_samples, L_samples


    def _simulate_one_path(self, seed):
        # for illustration purposes only, not optimized
        from .simulation import simulate_is_path
        
        t_path, X_path, L_path = simulate_is_path(self.model, self.tspan, self.policy, seed=seed)
        return t_path, X_path, L_path 


    def run(self, M, seed=None) -> EstimatorResult:
        
        t0 = time.perf_counter()
        kbe_est = self._backward(seed)
        time_bw = time.perf_counter() - t0
        
        t0 = time.perf_counter()
        samples, X_samples, L_samples = self._forward(M, seed)
        time_fw = time.perf_counter() - t0

        return _result(samples, X_samples, time_fw, time_bw, L_samples, kbe_est)