"""Rare event estimation with MC and TT-IS."""

import argparse
import pickle
from pathlib import Path

print("\nCompiling Numba... ", end="", flush=True)
from examples import  michaelis_menten, goutsias_transcription, sirs
from tt_is_srn import MonteCarloEstimator, TTImportanceSamplingEstimator
print("Done\n")


def main(args):

    M_mc = args.samples_mc 
    M_is = args.samples_is
    Nt = args.time_steps
    rank = args.rank 
    tt_tol = args.tt_tol
    shift = args.shift
    seed = args.seed

    match args.model: 
        case "michaelis_menten":
            model, g, g_tt = michaelis_menten()

        case "goutsias_transcription":
            model, g, g_tt = goutsias_transcription()

        case "sirs":
            model, g, g_tt = sirs(15) # dim = 15
            
    

    print(f"Starting simulation for {model.name} model...\n")
    print(f"Parameters: M_mc={M_mc}, M_is={M_is}, Nt={Nt}, rank={rank}, tt_tol={tt_tol}, shift={shift}, n={g_tt.n}, seed={seed}\n")


    ## ==== Standard MC ====
    mc_estimator = MonteCarloEstimator(model, g)
    mc_result = mc_estimator.run(M_mc, seed=seed)

    # print results
    print("="*15, "MC restuls", "="*15)
    print(f"mean = {mc_result.mean}")
    print(f"rel. error (95% confidence) = {mc_result.abs_error/mc_result.mean}")
    print(f"var = {mc_result.var}")
    print("="*40 + "\n")   






    ## ==== TT-IS ====
    tt_is_estimator = TTImportanceSamplingEstimator(model, g, g_tt, g_min=0.0, g_max=1.0, shift=shift, Nt=Nt, tt_tol=tt_tol, max_rank=rank)
    tt_is_result = tt_is_estimator.run(M_is, seed=seed)

    # print results
    print("="*15, "TT-IS restuls", "="*15)
    print(f"mean = {tt_is_result.mean}")
    print(f"red. error (95% confidence) = {tt_is_result.abs_error/(tt_is_result.mean)}")
    print(f"var = {tt_is_result.var}")
    print(f"kurt = {tt_is_result.kurt}")
    print(f"tt-kbe estimation = {tt_is_result.kbe_estimate}") 
    print("="*40 + "\n\n")   



    # ==== Simulate paths for plot ====
    M_paths = 1_000
    # MC
    mc_paths = {"t": [], "X": []}
    for m in range(M_paths):
        t_path, X_path = mc_estimator._simulate_one_path(seed+m)
        mc_paths["t"].append(t_path)
        mc_paths["X"].append(X_path)

    # TT-IS
    tt_is_paths = {"t": [], "X": [], "L": []}
    for m in range(M_paths):
        t_path, X_path, L_path = tt_is_estimator._simulate_one_path(seed+m)
        tt_is_paths["t"].append(t_path)
        tt_is_paths["X"].append(X_path)
        tt_is_paths["L"].append(L_path)




    ## ==== Save Results ====
    results = {"model": model.name, "dim": model.dim, "n": g_tt.n, "mc_result": mc_result, "tt_is_result": tt_is_result, "M_mc": M_mc, "M_is":M_is, "Nt": Nt, "rank": rank, "tt_tol": tt_tol, "shift": shift, "seed": seed, "mc_paths": mc_paths, "tt_is_paths": tt_is_paths}

    output_path = Path("results/data") / f"main_{model.name}.pkl".replace(" ", "_").lower()
    with output_path.open("wb") as result_file:
        pickle.dump(results, result_file)
    print(f"Results saved: {output_path}")




if __name__ == "__main__":

    # default parameters for each example
    DEFAULTS = {
    "michaelis_menten": dict(
        samples_mc=100_000_000, 
        samples_is=10_000_000, 
        time_steps=128,
        rank=10,
        tt_tol=1e-14, 
        shift=1e-8, 
    ),
    "goutsias_transcription": dict(
        samples_mc=10_000_000, 
        samples_is=1_000_000, 
        time_steps=64,
        rank=5, 
        tt_tol=1e-14, 
        shift=1e-4, 
    ),
    "sirs": dict(
        samples_mc=100_000_000, 
        samples_is=1_000_000, 
        time_steps=64,
        rank=10, 
        tt_tol=1e-14, 
        shift=1e-8, 
    ),
    }
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=DEFAULTS, default="michaelis_menten", help="SRN model")
    parser.add_argument("--samples-mc", type=int, help="Sample size for standard MC")
    parser.add_argument("--samples-is", type=int, help="Sample size for standard IS")
    parser.add_argument("--time-steps", type=int, help="Number of time steps")
    parser.add_argument("--rank", type=int, help="Maximal TT rank")
    parser.add_argument("--shift", type=float, help="Positive shift for indicator function")
    parser.add_argument("--tt-tol", type=float, help="Tolerance for TT solver")
    parser.add_argument("--seed", type=int, default=42, help="Simulation seeed")
    args = parser.parse_args()
    
    # resolve defaults
    for key, value in DEFAULTS[args.model].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    main(args)