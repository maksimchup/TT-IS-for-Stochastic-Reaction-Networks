"""Test TT-IS CPU time for different ranks."""
# For each rank it runs TT-IS estimator and computes mean/variance/time_fw for truncated samples. 
# Same for MC.

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import numpy as np


print("Compiling Numba... ", end="", flush=True)
from examples import michaelis_menten, goutsias_transcription, sirs
from tt_is_srn import MonteCarloEstimator, TTImportanceSamplingEstimator
print("Done")




def main(args):
    seed = 42
    tt_tol = 1e-14
    match args.model: 
        case "michaelis_menten":
            model, g, g_tt = michaelis_menten()
            shift = 1e-8
            Nt = 128

            M_mc_vals = [2**i for i in range(22, 27)]
            M_is_vals = [2**i for i in range(4, 23, 2)]
            rank_vals = [5, 10, 15]

        case "goutsias_transcription":
            model, g, g_tt = goutsias_transcription() 
            shift = 1e-4
            Nt = 64

            M_mc_vals = [2**i for i in range(20, 27)]
            M_is_vals = [2**i for i in range(4, 21, 2)]
            rank_vals = [3, 5, 10]
        
        case "sirs":
            model, g, g_tt = sirs(N=15)
            shift = 1e-8
            Nt = 64

            M_mc_vals = [2**i for i in range(24, 27)]
            M_is_vals = [2**i for i in range(4, 21, 2)]
            rank_vals = [3, 10, 15]
            

    

    print(f"Starting simulation for {model.name} model...\n")

    ## ==== Standard MC ====
    M_mc = M_mc_vals[-1]
    mc_result = MonteCarloEstimator(model, g).run(M_mc, seed=seed)

    # print results
    print("="*15, "MC restuls", "="*15)
    print(f"mean = {mc_result.mean}")
    print(f"rel. error (95% confidence) = {mc_result.abs_error/mc_result.mean}")
    print(f"var = {mc_result.var}")
    print("="*40 + "\n")  

    times_mc = [mc_result.time_fw/M_mc*M for M in M_mc_vals]
    vars_mc = [mc_result.samples[:M].var(ddof=1) for M in M_mc_vals]


    ## ==== TT-IS ====
    M_is = M_is_vals[-1]

    # results for TT-IS
    means_is = np.full((len(rank_vals), len(M_is_vals)), np.nan)
    vars_is = np.full((len(rank_vals), len(M_is_vals)), np.nan)
    times_bw = np.full((len(rank_vals)), np.nan)
    times_fw = np.full((len(rank_vals), len(M_is_vals)), np.nan)
    
    for ir, rank in enumerate(rank_vals):
        print("="*40)
        print(f"Running TT-IS with Nt = {Nt}, rank = {rank}...")
        
        # run estimator
        result = TTImportanceSamplingEstimator(model, g, g_tt, g_min=0.0, g_max=1.0, shift=shift, Nt=Nt, tt_tol=tt_tol, max_rank=rank).run(M_is, seed=seed)

        # print result
        print("TT-IS restuls:")
        print(f"mean = {result.mean}") 
        print(f"rel. error (95% confidence) = {result.abs_error/(result.mean)}")
        print(f"var = {result.var}")
        print(f"kurt = {result.kurt}")
        print(f"tt-kbe estimation = {result.kbe_estimate}")
        print("="*40 + "\n\n")   

        # record the result
        means_is[ir,:] = [result.samples[:M].mean() for M in M_is_vals]
        vars_is[ir,:] = [result.samples[:M].var(ddof=1) for M in M_is_vals]
        times_fw[ir,:] = [result.time_fw/M_is*M for M in M_is_vals]
        times_bw[ir] = result.time_bw

            
    
    
    # save all data
    results = {"model": model.name, "dim": model.dim, "n": g_tt.n, "shift": shift, "M_is_vals": M_is_vals, "ranks_vals": rank_vals, "Nt": Nt, "means_is": means_is, "vars_is": vars_is, "times_fw": times_fw, "times_bw": times_bw, "M_mc_vals": M_mc_vals, "times_mc": times_mc, "vars_mc": vars_mc}

    output_path = Path("results/data") / f"test_cpu_time_{model.name}.pkl".replace(' ', '_').lower()
    with output_path.open("wb") as result_file:
        pickle.dump(results, result_file)
    print(f"Results saved: {output_path}")





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="michaelis_menten", choices=("michaelis_menten", "goutsias_transcription", "sirs"))
    args = parser.parse_args()

    main(args)
