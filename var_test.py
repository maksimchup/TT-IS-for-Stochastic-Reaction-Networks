"""Test TT-IS variance for different ranks and time steps."""
# For each (rank, Nt) value it runs TT-IS estimator and computes mean/variance/kurtosis/kbe_estimate

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import numpy as np


print("Compiling Numba... ", end="", flush=True)
from examples import michaelis_menten, goutsias_transcription, sirs
from tt_is_srn import TTImportanceSamplingEstimator
print("Done")




def main(args):
    seed = 42
    tt_tol = 1e-14
    match args.model: 
        case "michaelis_menten":
            model, g, g_tt = michaelis_menten()
            M_is = 100_000 
            shift = 1e-8

            Nt_vals = [2**n for n in range(4, 12)]
            rank_vals = [5, 10, 15]

        case "goutsias_transcription":
            model, g, g_tt = goutsias_transcription() 
            M_is = 100_000
            shift = 1e-4

            Nt_vals = [2**n for n in range(2, 14)]
            rank_vals = [3, 5, 10]
        
        case "sirs":
            model, g, g_tt = sirs(N=15)
            M_is = 100_000
            shift = 1e-8

            Nt_vals = [2**n for n in range(2, 10)]
            rank_vals = [3, 10, 15]
            

    mean = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    var = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    kurt = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    time_fw = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    time_bw = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    kbe_values = np.full((len(Nt_vals), len(rank_vals)), np.nan)
    

    print(f"Starting simulation for {model.name} model...\n")

    for it, Nt in enumerate(Nt_vals):
        for ir, rank in enumerate(rank_vals):
            print("="*40)
            print(f"Running TT-IS with Nt = {Nt}, rank = {rank}...")

            # run estimator
            result = TTImportanceSamplingEstimator(model, g, g_tt, g_min=0.0, g_max=1.0, shift=shift, Nt=Nt, tt_tol=tt_tol, max_rank=rank).run(M_is, seed=seed)


            # print result
            print("TT-IS restuls:")
            print(f"mean = {result.mean}") # shift back
            print(f"rel. error (95% confidence) = {result.abs_error/(result.mean)}")
            print(f"var = {result.var}")
            print(f"kurt = {result.kurt}")
            print(f"tt-kbe estimation = {result.kbe_estimate}")
            print("="*40 + "\n\n")   

            # record the result
            mean[it, ir] = result.mean 
            var[it, ir] = result.var
            kurt[it, ir] = result.kurt
            time_fw[it, ir] = result.time_fw
            time_bw[it, ir] = result.time_bw
            kbe_values[it, ir] = result.kbe_estimate
            
    
    
        # save all data
        results = {"model": model.name, "dim": model.dim, "n": g_tt.n, "M_is": M_is, "shift": shift, "ranks_vals": rank_vals, "Nt_vals": Nt_vals, "mean": mean, "var": var, "kurtosis": kurt, "time_fw_seconds": time_fw, "time_bw_seconds": time_bw, "kbe_estimates": kbe_values,}

        output_path = Path("results/data") / f"test_var_{model.name}.pkl".replace(' ', '_').lower()
        with output_path.open("wb") as result_file:
            pickle.dump(results, result_file)
        print(f"Results saved: {output_path}")





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="michaelis_menten", choices=("michaelis_menten", "goutsias_transcription", "sirs"))
    args = parser.parse_args()

    main(args)