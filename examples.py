import numpy as np
import tt

from tt_is_srn import SRN


def michaelis_menten():
    """
    Michaelis-Menten model (dim=4, n_reactions=3).
    Species order: E, S, C, P
    """

    # Stoichiometry matrix
    V = np.array([[-1, 1, 1], 
                  [-1, 1, 0], 
                  [1, -1, -1], 
                  [0, 0, 1]], dtype=np.int64)

    # Reactant orders
    orders = np.array([[1, 0, 0], 
                       [1, 0, 0], 
                       [0, 1, 1], 
                       [0, 0, 0]], dtype=np.int64)
    # reaction rates
    rates = np.array([0.001, 0.005, 0.01]) 
    x0 = np.array([100, 100, 0, 0], dtype=np.int64) # initial state
    T = 1.0    
    model = SRN(name="michaelis_menten", V=V, rates=rates, reactant_orders=orders, x0=x0, T=T)


    # state truncation: X_i \in [0, n_i)
    n = np.array([101,101,101,101], dtype=np.int64)


    # Rare event: {Complex(T) > threshold}
    threshold = 22.5
    g = lambda x: float(x[2] > threshold) 
    g_tt = tt.ones(n)
    g_tt.cores[2][0,:,0] = np.arange(n[2]) > threshold
    
    return model, g, g_tt



def goutsias_transcription():
    """
    Goutsias model of regulated transcription (dim=6, n_reactions=10).
    Species order: M, D, RNA, DNA, DNA·D, DNA·2D
    """
    
    # Stoichiometry matrix
    V = np.array([
        [+1,  0,  0,  0,  0,  0],   #  RNA -> RNA + M
        [-1,  0,  0,  0,  0,  0],   #  M -> 0
        [ 0,  0, +1,  0,  0,  0],   #  DNA-D -> RNA + DNA-D
        [ 0,  0, -1,  0,  0,  0],   #  RNA -> 0
        [ 0, -1,  0, -1, +1,  0],   #  DNA + D -> DNA-A
        [ 0, +1,  0, +1, -1,  0],   #  DNA-D -> DNA + D
        [ 0, -1,  0,  0, -1, +1],   #  DNA-D + D -> DNA-2D
        [ 0, +1,  0,  0, +1, -1],   #  DNA-2D -> DNA-D + D
        [-2, +1,  0,  0,  0,  0],   #  2M -> D
        [+2, -1,  0,  0,  0,  0],   #  D -> 2M  
    ], dtype=np.int64).T

    # Reactant orders
    orders = np.array([
        #M, D, RNA, DNA, DNA·D, DNA·2D
        [0, 0, 1, 0, 0, 0],   #  RNA -> RNA + M
        [1, 0, 0, 0, 0, 0],   #  M -> 0
        [0, 0, 0, 0, 1, 0],   #  DNA-D -> RNA + DNA-D
        [0, 0, 1, 0, 0, 0],   #  RNA -> 0
        [0, 1, 0, 1, 0, 0],   #  DNA + D -> DNA-A
        [0, 0, 0, 0, 1, 0],   #  DNA-D -> DNA + D
        [0, 1, 0, 0, 1, 0],   #  DNA-D + D -> DNA-2D
        [0, 0, 0, 0, 0, 1],   #  DNA-2D -> DNA-D + D
        [2, 0, 0, 0, 0, 0],   #  2M -> D
        [0, 1, 0, 0, 0, 0],   #  D -> 2M  
    ], dtype=np.int64).T

    # Rate constants 
    rates = np.array([0.043,0.0007,0.0715,0.0039,0.0199,0.479,0.000199,8.77e-12,0.083,0.5])

    x0 = np.array([2, 6, 0, 0, 2, 0], dtype=np.int64) # Initial state
    T = 1.0

    model = SRN(name="goutsias_regulated_transcription", V=V,rates=rates, reactant_orders=orders, x0=x0, T=T)

    # state truncation: X_i \in [0, n_i)
    n = np.array([31, 21, 21, 3, 3, 3], dtype=np.int64)

    # Rare event: {D(T) = 0}
    g = lambda x: float(x[1] == 0) 
    g_tt = tt.ones(n)
    g_tt.cores[1][0,:,0] = (np.arange(n[1]) == 0)

    return model, g, g_tt



def sirs(N=15):
    """
    SIRS model for on 1d lattice, i can infects neighbors (dim=N, n_reactions=4N-2).
    # species: X_1, ..., X_N
    # each X_i encodes state of i-th individual:
    # Susceptible: 0
    # Infected : 1
    # Recovered: 2
    """

    theta_rec=0.5
    theta_inf=1.0
    theta_wan=5.0

    K = 4*N-2
    V = np.zeros((N, K), dtype=np.int64)

    for i in range(N):
        # recovery I_i -> R_i 
        k = i # columns 0 .. N-1
        V[i,k] = + 1

        # infection from left: S_i + I_{i-1} -> I_i + I_{i-1} 
        if i > 0:
            k = N + i - 1 # columns N .. 2N-2
            V[i,k] = +1

        # infection from right: S_i + I_{i+1} -> I_i + I_{i+1} 
        if i < N-1:
            k = 2*N + i - 1 # columns 2N-1 .. 3N-3
            V[i,k] = +1

        # waning immunity: R_i -> S_i 
        k = 3*N - 2 + i # columns 3N-2 .. 4N-3
        V[i,k] = -2

    
    orders = np.zeros((N, K), dtype=np.int64) # not used for SIRS
    rates = np.array([theta_rec, theta_inf, theta_wan])

    T = 1.0
            
    x0 = np.array([1]*N, dtype=np.int64) # all infected

    model = SRN(name=f"SIRS ({N} individuals)", V=V, rates=rates, reactant_orders=orders, x0=x0, T=T, is_sirs=True)

    # state truncation: X_i \in [0,1,2]
    n = np.array([3]*N, dtype=np.int64)

    g = lambda x: all(x != 1) # no infected
    g_tt = tt.ones(n)
    for i in range(N):
        g_tt.cores[i][0,:,0] = [1, 0, 1]

    return model, g, g_tt


