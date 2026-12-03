"""Exact SSA sampling under the original or a piecewise-constant measure."""

import numpy as np
from tqdm import tqdm
from numba import njit, prange
from numba import types, float64, int64

from .models import SRN
from .tt_policy import TTControlPolicy

policy_type = TTControlPolicy.class_type.instance_type
srn_type = SRN.class_type.instance_type


# ---------------------------------------------------------------
# IS Simulation
# ---------------------------------------------------------------

sig = types.Tuple((int64[:], float64))(srn_type, float64[:], policy_type, int64)
@njit(sig)
def _simulate_is_one(model, tspan, policy, seed):

    np.random.seed(seed)
    x = model.x0.copy()
    log_likelihood = 0.0
    d, K = model.V.shape

    for it in range(tspan.size - 1):
        # simulate from tspan[it] to tspan[it+1]
        t = tspan[it]
        while t < tspan[it + 1]:
            a  = model.propensities(x)
            a0 = a.sum()

            delta = policy.get_control(a, x, it).copy()
            delta0 = delta.sum()

            if delta0 <= 0:
                break

            # sample waiting time
            dt = np.random.exponential(1.0 / delta0)
            if t + dt >= tspan[it + 1]:
                log_likelihood += (delta0 - a0) * (tspan[it + 1] - t) # waiting update
                break

            # sample reaction
            threshold = np.random.random() * delta0
            cumulative = 0.0
            k_sample = K - 1
            for k in range(K):
                cumulative += delta[k]
                if threshold < cumulative:
                    k_sample = k
                    break

            # update state, time, likelihood
            x += model.V[:, k_sample]
            t += dt
            log_likelihood += (delta0 - a0) * dt # waiting update
            log_likelihood += np.log(a[k_sample] / delta[k_sample]) # jump update

    return x, np.exp(log_likelihood)


sig = types.Tuple((int64[:, :], float64[:]))(srn_type, float64[:], policy_type, int64[:])
@njit(sig, parallel=True)
def _simulate_is_batch(model, tspan, policy, seeds):
    M = seeds.size
    X_samples = np.empty((M, model.dim), dtype=np.int64)
    L_samples = np.empty(M)

    for m in prange(M):
        X_samples[m], L_samples[m] = _simulate_is_one(model, tspan, policy, seeds[m])

    return X_samples, L_samples


def simulate_is(model, M, tspan, policy, seed=None):
    """
        Simulate IS with SSA (parallelized with Numba).
        Returns samples of X(T) and L(T).
    """

    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.int32).max, size=M, dtype=np.int64)

    X_samples = np.empty((M, model.dim), dtype=np.int64)
    L_samples = np.empty(M)

    batch_size = M // 100 if M >= 1000 else M
    progress = tqdm(total=M, desc="IS Sampling", unit="sample")
    for start in range(0, M, batch_size):
        stop = min(start + batch_size, M)

        X_samples[start:stop], L_samples[start:stop] = _simulate_is_batch(model, tspan, policy, seeds[start:stop])

        progress.update(stop - start)
    progress.close()

    return X_samples, L_samples


def simulate_is_path(model, tspan, policy, seed=None):
    """
        Simulate one IS paths with SSA (for illustration purposes only, not optimized).
        returns 
        - t_path: time of jumps
        - X_path: state at times 't_samples'
        - L_path: likelihood at times 't_samples'
    """

    np.random.seed(seed)
    x = model.x0.copy()
    log_likelihood = 0.0
    d, K = model.V.shape

    t_path, X_path, L_path = [0.0], [x.copy()], [1.0]

    for it in range(tspan.size - 1):
        # simulate from tspan[it] to tspan[it+1]
        t = tspan[it]
        while t < tspan[it + 1]:
            a  = model.propensities(x)
            a0 = a.sum()

            delta = policy.get_control(a, x, it).copy()
            delta0 = delta.sum()

            if delta0 <= 0:
                break

            # sample waiting time
            dt = np.random.exponential(1.0 / delta0)
            if t + dt >= tspan[it + 1]:
                log_likelihood += (delta0 - a0) * (tspan[it + 1] - t) # waiting update
                break

            # sample reaction
            threshold = np.random.random() * delta0
            cumulative = 0.0
            k_sample = K - 1
            for k in range(K):
                cumulative += delta[k]
                if threshold < cumulative:
                    k_sample = k
                    break

            # update state, time, likelihood
            x += model.V[:, k_sample]
            t += dt
            log_likelihood += (delta0 - a0) * dt # waiting update
            log_likelihood += np.log(a[k_sample] / delta[k_sample]) # jump update

            t_path.append(t)
            X_path.append(x.copy())
            L_path.append(np.exp(log_likelihood))

    t_path.append(model.T)
    X_path.append(x.copy())
    L_path.append(np.exp(log_likelihood))

    return t_path, X_path, L_path



# ---------------------------------------------------------------
# MC Simulation
# ---------------------------------------------------------------

sig = int64[:](srn_type, int64)
@njit(sig)
def _simulate_mc_one(model, seed):
    np.random.seed(seed)
    K = model.n_reactions
    
    x = model.x0.copy()
    t = 0.0
    while t < model.T:
        a = model.propensities(x)
        a0 = a.sum()
        if a0 <= 0.0:
            break

        # sample waiting time
        dt = np.random.exponential(1.0 / a0)
        if t + dt >= model.T:
            break # no reactions until T

        # sample reaction 
        threshold = np.random.random() * a0
        cumulative = 0.0
        k_sample = K - 1
        for k in range(K):
            cumulative += a[k]
            if threshold < cumulative:
                k_sample = k
                break

        # update state & time
        x += model.V[:, k_sample]
        t += dt

    return x


sig = int64[:,:](srn_type, int64[:])
@njit(sig, parallel=True)
def _simulate_mc_batch(model, seeds):
    X_samples = np.empty((seeds.size, model.dim), dtype=np.int64)
    for m in prange(seeds.size):
        X_samples[m] = _simulate_mc_one(model, seeds[m])

    return X_samples


def simulate_mc(model, M, seed=None):
    """Simulate with standard SSA (parallelized with Numba)."""

    # generate seed for each sample from given seed
    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.int32).max, size=M, dtype=np.int64)
    
    X_samples = np.empty((M, model.dim), dtype=np.int64)

    batch_size = M // 100 if M >= 1000 else M
    progress = tqdm(total=M, desc="MC Sampling", unit="sample")
    for start in range(0, M, batch_size):
        stop = min(start + batch_size, M)
        X_samples[start:stop] = _simulate_mc_batch(model, seeds[start:stop])

        progress.update(stop - start)    
    progress.close()
    
    return X_samples



def simulate_mc_path(model, seed=None):
    """
        Simulate one MC paths with SSA (for illustration purposes only, not optimized).
        returns 
        - t_path: time of jumps
        - X_path: state at times 't_samples'
    """
    np.random.seed(seed)
    K = model.n_reactions
    
    x = model.x0.copy()
    t = 0.0

    t_path, X_path = [0.0], [x.copy()]
    while t < model.T:
        a = model.propensities(x)
        a0 = a.sum()
        if a0 <= 0.0:
            break

        # sample waiting time
        dt = np.random.exponential(1.0 / a0)
        if t + dt >= model.T:
            break # no reactions until T

        # sample reaction 
        threshold = np.random.random() * a0
        cumulative = 0.0
        k_sample = K - 1
        for k in range(K):
            cumulative += a[k]
            if threshold < cumulative:
                k_sample = k
                break

        # update state & time
        x += model.V[:, k_sample]
        t += dt

        t_path.append(t)
        X_path.append(x.copy())

    t_path.append(model.T)
    X_path.append(x.copy())

    return t_path, X_path