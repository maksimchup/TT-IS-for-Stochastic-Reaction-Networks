# TT-IS-for-Stochastic-Reaction-Networks
This repository contains implementation of Tensor Train Importance Sampling (TT-IS) algorithm described in 

> Ben Hammouda, C., Chupin, M., Tempone, R. Tensor Train Importance Sampling for Unbiased Estimation of Rare Event Probabilities for Stochastic Reaction Networks. arXiv preprint, 2026.

## Installation

Requires Python 3.10 or later. From the repository root, install the package and
its dependencies with:

```bash
python3 -m pip install -e .
```

## Quick start

Run the Michaelis-Menten example with smaller sample counts for a quick test:

```bash
python3 main.py --model michaelis_menten \
  --samples-mc 1000 \
  --samples-is 1000 \
  --time-steps 16 \
  --rank 5
```

The script runs standard Monte Carlo and TT-IS, prints the estimates, and saves the results to `results/data/`. Other available models are `goutsias_transcription` and `sirs`; select one with `--model`. 

You can control the number of threads used in the simulation by setting the NUMBA_NUM_THREADS environment variable. For example, to use 10 threads, run:
```bash
export NUMBA_NUM_THREADS=10
```

## Reproducing the paper's results
To run the full experiment suite, execute:

```bash
bash run_all.sh
```
Alternatively, you can execute each script included in run_all.sh individually and adjust number of threads.

This runs the main simulations, CPU-time tests, and variance tests for all
three models. To visualize results run `plots_paper.ipynb`.
