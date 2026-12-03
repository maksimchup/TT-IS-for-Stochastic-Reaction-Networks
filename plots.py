"""Plotting utilities for TT-IS results."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_histograms(data, axes=None):
    tt_is_result = data['tt_is_result']
    mc_result = data['mc_result']
    samples_mc = mc_result.samples 
    samples_is = tt_is_result.samples
    
    if axes is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        ax1 = plt.subplot(1, 2, 1)
        ax2 = plt.subplot(1, 2, 2)
    else:
        fig = None
        ax1 = axes[0]
        ax2 = axes[1]
        
    sns.histplot(samples_mc,  bins=10, stat="probability", color="red", label="Standard MC", ax=ax1)
    ax1.set_xlabel("Sample values")
    ax1.set_ylabel("Probability (log scale)")
    ax1.set_yscale("log")
    ax1.grid()
    ax1.legend()
    ax1.text(0.5, 0.5, rf"$\widehat{{\sigma}}^2$ = {mc_result.var:.2e}", transform=ax1.transAxes, ha="center", va="center", fontsize=14, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    sns.histplot(samples_is,  bins=60, stat="probability", color="blue", label="TT-IS", ax=ax2)
    ax2.set_ylim(bottom=-0.02 * ax2.get_ylim()[1]) # make small bins visiable
    ax2.set_ylabel("Probability")
    ax2.set_xlabel("Sample values")
    ax2.grid()
    ax2.legend()
    ax2.text(0.5, 0.5, rf"$\widehat{{\sigma}}^2$ = {tt_is_result.var:.2e}", transform=ax2.transAxes, ha="center", va="center", fontsize=14, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))


    return fig, (ax1, ax2)


def plot_estimates(data, ax=None):
    mc_result = data['mc_result']
    M_mc_max = mc_result.X_samples.shape[0]
    M_mc_vals = 2**np.array([n for n in range(1, np.int64(np.log2(M_mc_max)))])
    M_mc_vals = np.append(M_mc_vals, M_mc_max)
    Means_mc = [mc_result.samples[:M].mean() for M in M_mc_vals]
    Errors_mc = [mc_result.samples[:M].std(ddof=1)/np.sqrt(M)*1.96 for M in M_mc_vals]

    tt_is_result = data['tt_is_result']
    M_is_max = tt_is_result.X_samples.shape[0]
    M_is_vals = 2**np.array([n for n in range(1, np.int64(np.log2(M_is_max)))])
    M_is_vals = np.append(M_is_vals, M_is_max)
    Means_is = [(tt_is_result.samples[:M]).mean() for M in M_is_vals] 
    Errors_is = [tt_is_result.samples[:M].std(ddof=1)/np.sqrt(M)*1.96 for M in M_is_vals]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    ax.plot(M_mc_vals, Means_mc, color='red', label="Standard MC")
    ax.fill_between(M_mc_vals, np.asarray(Means_mc) - np.asarray(Errors_mc), np.asarray(Means_mc) + np.asarray(Errors_mc), color='red', alpha=0.3, linewidth=0)
    
    ax.plot(M_is_vals, Means_is, color='blue', label="TT-IS")
    ax.fill_between(M_is_vals, np.asarray(Means_is) - np.asarray(Errors_is), np.asarray(Means_is) + np.asarray(Errors_is), color='blue', alpha=0.3, linewidth=0)

    kbe_est = tt_is_result.kbe_estimate
    ax.plot([0, M_mc_max], [kbe_est, kbe_est], '--', color="C0", label="TT-KBE estimate")

    ax.set_xlabel("Sample size (log scale)")
    ax.set_ylabel("Estimate")
    ax.set_xscale('log')
    ax.grid()
    ax.legend()

    return fig, ax



def plot_cpu_times(data, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    p = data['means_is'][-1,-1]
    
    # MC line
    M_mc_vals = data['M_mc_vals']
    times_mc = data['times_mc']
    vars_mc = data['vars_mc']
    
    rel_tols = []
    for i, M_mc in enumerate(M_mc_vals):
        time = times_mc[i]
        var = vars_mc[i]
        if var == 0:
            rel_tol = np.nan #can use also use var = p*(1-p), p known from IS
        else:
            rel_tol = 1.96 * np.sqrt(var/M_mc) / p

        rel_tols.append(rel_tol)

    ax.plot(rel_tols, times_mc, '-s', color="red", label="Standard MC")

    # extrapolate to tol = 1e-4
    rel_tol = 1e-4
    ax.plot([rel_tols[-1], rel_tol], [times_mc[-1], times_mc[-1]*rel_tols[-1]**2/rel_tol**2], '--', color="red", label=None)


    # IS lines
    M_is_vals = data['M_is_vals']
    
    for ir, rank in enumerate(data['ranks_vals']):
        times_fw = data['times_fw'][ir,:]
        time_bw = data['times_bw'][ir]
        vars_is = data['vars_is'][ir,:]
        rel_tols = []
        times = []
        for i, M_is in enumerate(M_is_vals):
            var = vars_is[i]
            rel_tol = 1.96 * np.sqrt(var/M_is) / p
            time = time_bw + times_fw[i]
            rel_tols.append(rel_tol)
            times.append(time)
        ax.plot(rel_tols, times, '-', color=f"C{ir}", label=f"TT-IS, rank {rank}")

        # extrapolate to tol = 1e-4
        rel_tol = 1e-4
        ax.plot([rel_tols[-1], rel_tol], [times[-1], time_bw + times_fw[-1]*rel_tols[-1]**2/rel_tol**2], '--', color=f"C{ir}", label=None)

    ax.legend()
    ax.set_xlabel('Relative error (95\\% confidence)')
    ax.set_ylabel('CPU time (sec.)')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.grid()

    return fig, ax


def plot_variance_test(data, ax=None):
    var = data['var']
    rank_vals = data['ranks_vals']
    Nt_vals = data['Nt_vals']
    dt_vals = 1.0/ np.array(Nt_vals)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    for i, rank in enumerate(rank_vals):
        ax.plot(dt_vals, var[:,i], '-o', label=f"TT-IS, rank {rank}")

    ax.set_ylabel("Variance")
    ax.set_xlabel("Time step, $\\Delta t$")
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.legend()
    ax.grid()

    return fig, ax


def plot_kurtosis_test(data, with_legend=True, ax=None):
    kurt = data['kurtosis']
    rank_vals = data['ranks_vals']
    Nt_vals = data['Nt_vals']
    dt_vals = 1.0/ np.array(Nt_vals)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    for i, rank in enumerate(rank_vals):
        ax.plot(dt_vals, kurt[:,i], '-o', label=f"TT-IS, rank {rank}")

    ax.set_ylabel("Kurtosis")
    ax.set_xlabel("Time step, $\\Delta t$")
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.grid()
    
    if with_legend:
        ax.legend()

    return fig, ax


def plot_all(data_main, data_test_time, data_test_var):
    fig, axes = plt.subplot_mosaic([["a", "b", "c"], ["d", "e", "f"]], figsize=(12, 7), layout="constrained")

    for key, ax in axes.items():
        ax.set_title(rf"$\mathbf{{({key})}}$", loc="center")

    # Histograms
    plot_histograms(data_main, (axes['a'], axes['b']))

    # Estimate vs Sample size
    plot_estimates(data_main, axes['c'])

    # CPU time 
    plot_cpu_times(data_test_time, axes['d'])

    # Variance
    plot_variance_test(data_test_var, ax=axes['e'])

    # Kurtosis
    plot_kurtosis_test(data_test_var, with_legend=False, ax=axes['f'])

    return fig, axes


def plot_paths(data, ind):
    # plot MC and TT-IS paths of X_{ind} (enumareting from 1)
    fig = plt.figure(figsize=(8,4))
    gs = fig.add_gridspec(1, 2, width_ratios=[4, 0.7], wspace=0.05)

    # Left: trajectories
    ax0 = fig.add_subplot(gs[0, 0])
    mc_paths = data["mc_paths"]
    for i, (t_path, X_path) in enumerate(zip(mc_paths["t"], mc_paths["X"])):
        x_path = np.array([x[ind-1] for x in X_path])
        ax0.step(t_path, x_path, where='post', color='red', alpha=0.1, linewidth=1, label="MC paths" if i == 0 else "_nolegend_")
    tt_is_paths = data["tt_is_paths"]
    for i, (t_path, X_path) in enumerate(zip(tt_is_paths["t"], tt_is_paths["X"])):
        x_path = np.array([x[ind-1] for x in X_path])
        ax0.step(t_path, x_path, where='post', color='blue', alpha=0.1, linewidth=1, label="TT-IS paths" if i == 0 else "_nolegend_")
    ax0.set_xlim([0, tt_is_paths["t"][-1][-1]])
    ax0.set_xlabel("Time")
    ax0.set_ylabel(rf"State of $X_{ind}$")
    ax0.grid()


    from matplotlib.lines import Line2D
    ax0.legend(handles=[
        Line2D([0], [0], color='red', linewidth=2, alpha=1, label='MC paths'),
        Line2D([0], [0], color='blue', linewidth=2, alpha=1, label='TT-IS paths'),
        Line2D([0], [0], linestyle='--', color='black', linewidth=2, alpha=1, label='threshold')
    ])


    # Right: histogram (horizontal)
    ax1 = fig.add_subplot(gs[0, 1])
    X3_mc = [x[-1][ind-1] for x in mc_paths["X"]]
    sns.histplot(y=X3_mc,discrete=True,color='red',stat='probability',ax=ax1,kde=False,line_kws={'linewidth': 3})

    X3_tt_is = [x[-1][ind-1] for x in tt_is_paths["X"]]
    sns.histplot(y=X3_tt_is,discrete=True,color='blue',stat='probability',ax=ax1,kde=False,line_kws={'linewidth': 3})

    ax1.set_xlabel("")
    ax1.set_ylabel("")
    ax1.xaxis.set_ticks_position('none')
    ax1.yaxis.set_ticks_position('none')
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.95)

    return fig, (ax0, ax1)
