"""Tensor-train Kolmogorov backward equation (KBE) solver."""

import tt
import numpy as np

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="amen_solve did NOT reach", category=UserWarning)

def _tt_propensities_mass_action(model, n):
    """Creates exact rank-one mass action tt-propensities on a truncated box."""
        
    a_tt = [] # list of tt tensors
    for k in range(model.n_reactions):
        cores = [] # rank 1 cores of reaction 'k'
        v_k = model.V[:,k]
        for i, n_i in enumerate(n): # create i-th core
            order = int(model.reactant_orders[i,k])    
            x_i = np.arange(n_i)
            
            core = np.ones(n_i)
            for offset in range(order): # mass action
                core *= (x_i - offset)
            core[x_i < order] = 0.0
                
            y_i = x_i + v_k[i]
            core[(y_i < 0) | (y_i >= n_i)] = 0.0 # KBE truncation
                
            cores.append(core.reshape((1,n_i,1)))

        a_tt_k = model.rates[k] * tt.vector.from_list(cores)
        a_tt.append(a_tt_k)

    return a_tt

def _tt_propensities_sirs(model, n):
    """Creates exact rank-one SIRS tt-propensities on a truncated box."""
        
    a_tt = [tt.ones(n) for _ in range(model.n_reactions)] 

    for i in range(model.dim):
        # recovery I_i -> R_i 
        k = i  
        a_tt[k].cores[i][0,:,0] = model.rates[0] * np.array([0, 1, 0]) # X_i = 1 (I)

         # infection from left: S_i + I_{i-1} -> I_i + I_{i-1} 
        if i > 0:
            k = model.dim + i - 1
            a_tt[k].cores[i][0,:,0] = np.array([1, 0, 0]) # X_i = 0 (S)
            a_tt[k].cores[i-1][0,:,0] = model.rates[1] * np.array([0, 1, 0]) # X_{i-1} = 1 (I)

        # infection from right: S_i + I_{i+1} -> I_i + I_{i+1} 
        if i < model.dim - 1:
            k = 2*model.dim + i - 1
            a_tt[k].cores[i][0,:,0] = np.array([1, 0, 0]) # X_i = 0 (S)
            a_tt[k].cores[i+1][0,:,0] = model.rates[1] * np.array([0, 1, 0]) # X_{i+1} = 1 (I)

        # waning immunity: R_i -> S_i 
        k = 3*model.dim - 2 + i
        a_tt[k].cores[i][0,:,0] = model.rates[2] * np.array([0, 0, 1]) # X_i == 2 (R)


    return a_tt




def _build_kbe_operator(model, n, tt_tol=1e-14):
    """Build operator A: ``A f(x) = sum_k a_k(x) (f(x+nu_k)-f(x))`` in TT format."""

    I = tt.eye(n)
    if model.is_sirs:
        a_tt = _tt_propensities_sirs(model, n) 
    else:
        a_tt = _tt_propensities_mass_action(model, n) 

    A = None
    for k in range(model.n_reactions):
        S_cores = []
        for n_i, v_ik in zip(n, model.V[:,k]):
            # S_i = shift matrix in mode 'i'
            S_i = np.diag(np.ones(n_i-np.abs(v_ik)), v_ik)
            S_cores.append(S_i.reshape((1, n_i, n_i, 1)))

        S = tt.matrix.from_list(S_cores) #kron product of S_i
        
        A += tt.diag(a_tt[k]) @ (S - I) # sum over reactions
        
        A = A.round(tt_tol)

    return A



def solve_kbe(model, g_tt, tspan, tt_tol=1e-14, max_rank=20, seed=None):
    """Solve the finite-box KBE by implicit Euler and TT AMEn solves."""
    
    n = g_tt.n
    A = _build_kbe_operator(model, n) # tol=1e-14
    I = tt.eye(n)
    

    u = [None] * tspan.size
    u[-1] = g_tt

    for it in tqdm(range(tspan.size-2, -1, -1), desc="Solving KBE", unit="iter"):
        dt = tspan[it+1] - tspan[it]

        # initial guess: explicit Euler step
        guess = tt.matvec(I + dt*A, u[it+1]).round(rmax=2)

        # solve implicit Euler system
        u[it] = tt.amen_solve(I - dt*A, u[it+1], 
                              guess, 
                              tt_tol, 
                              nswp=max(10, max_rank//2), 
                              kickrank=4, 
                              rmax=max_rank,
                              local_prec='n', 
                              seed=seed,
                              verb=0,
                              )
        u[it] = u[it].round(tt_tol, max_rank)

    # get u(x0, 0) 
    if np.all(model.x0 < n): 
        estimate = u[0][model.x0] 
    else:
        warnings.warn("x0 is not in the truncated state space, settings TT-KBE estimate to 0.", UserWarning)
        estimate = 0.0

    return u, estimate

