import logging

import torch 

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from sklearn.decomposition import PCA

from utility import create_dir, savefig

c_vals = [
    "firebrick",
    "darkgreen",
    "blue",
    "darkorange",
    "m",
    "deeppink",
    "r",
    "gray",
    "g",
    "navy",
    "y",
    "purple",
    "cyan",
    "olive",
    "skyblue",
    "pink",
    "tan",
]

c_vals_dl = [
    "#c53030",
    "#2b6cb0",
    "#2f855a",
    "#6b46c1",
    "#c05621",
    "#2c7a7b",
    "#4a5568",
    "#b83280",
    "#b7791f",
]

task_names = {
    "ContextDecisionMaking-v0": "Context DM",
    "DelayComparison-v0": "Delay Comparison",
    "DelayMatchSample-v0": "Delay Match Sample",
    "DelayMatchSampleDistractor1D-v0": "Delay Match Sample Dist.",
    "DelayPairedAssociation-v0": "Delay Paired Association",
    "DualDelayMatchSample-v0": "Dual Delay Match Sample",
    "GoNogo-v0": "Go No-go",
    "IntervalDiscrimination-v0": "Interval Discrimination",
    "MotorTiming-v0": "Motor Timing",
    "MultiSensoryIntegration-v0": "Multi-Sensory Integration",
    "OneTwoThreeGo-v0": "One Two Three Go",
    "PerceptualDecisionMaking-v0": "Perceptual DM",
    "PerceptualDecisionMakingDelayResponse-v0": "Perc. DM Delay Response",
    "ProbabilisticReasoning-v0": "Probabilistic Reasoning",
    "ReadySetGo-v0": "Ready-Set-Go",
    "SingleContextDecisionMaking-v0": "Single Context DM",
}


def plot_acc(load_idx_names, tasks, accs, n_trials):
    """
    accs shape expected: (n_load, n_tasks, n_trials)
    """
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "axes.linewidth": 1.2,
    })

    n_load = len(load_idx_names)
    n_tasks = len(tasks)

    # Mean over trials
    mean_acc = np.mean(accs, axis=-1)  # (n_load, n_tasks)

    # SEM over trials (if n_trials>1)
    if n_trials is None:
        n_trials = accs.shape[-1]
    if n_trials > 1:
        sem_acc = np.std(accs, axis=-1, ddof=1) / np.sqrt(n_trials)
    else:
        sem_acc = np.zeros_like(mean_acc)

    fig, ax = plt.subplots(1, 1, figsize=(max(10, 1.6 * n_tasks), 6.5))

    x = np.arange(n_tasks)

    # Make grouped bars with reasonable spacing
    group_width = 0.82
    bar_width = group_width / n_load
    offsets = (np.arange(n_load) - (n_load - 1) / 2.0) * bar_width

    # Use an automatic colormap (colorblind-friendly)
    cmap = plt.get_cmap("tab10" if n_load <= 10 else "tab20")
    colors = [cmap(i % cmap.N) for i in range(n_load)]

    for i in range(n_load):
        ax.bar(
            x + offsets[i],
            mean_acc[i] * 100,
            width=bar_width * 0.95,
            yerr=sem_acc[i] if n_trials > 1 else None,
            capsize=3 if n_trials > 1 else 0,
            linewidth=0.8,
            edgecolor=(0, 0, 0, 0.25),
            color=colors[i],
            label=load_idx_names[i],
            zorder=3,
        )

    # X labels
    ax.set_xticks(x)
    # task_names must exist in your module; fall back to raw task if not
    try:
        labels = [task_names[t] for t in tasks]
    except NameError:
        labels = list(tasks)

    ax.set_xticklabels(labels, rotation=35, ha="right")

    # Y axis formatting: accuracy is naturally [0,1]
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05 * 100)
    ax.set_yticks(np.linspace(0, 100, 6))

    # Subtle gridlines (much cleaner than vertical dividers)
    ax.grid(axis="y", alpha=0.25, linewidth=1.0, zorder=0)
    ax.grid(axis="x", visible=False)

    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend: put outside if many entries
    if n_load <= 4:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    else:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1)

    # Optional: annotate n_trials
    if n_trials > 1:
        ax.set_title(f"NeuroGym accuracy (mean ± SEM over {n_trials} trials)")
    else:
        ax.set_title("NeuroGym accuracy")

    fig.tight_layout()
    savefig("./figures", "ngym_accs", "pdf")


"""
Plot the patterns in the FreeNet model for decision making task.
Parameters:
    - batch: input data
"""


def plot_norm_dm(net_type, db, batch, save_dir, save_name, task,
                 n_batch=2,
                 jitter_std=0.00,
                 seed=0,
                 max_points=5000):
    """
    PCA visualization of modulation patterns at cue times for ContextDecisionMaking-v0.

    db["M"] expected shape: [B, T, Nh, Nx] (for FreeNet)
    batch[1] is assumed to be label-like tensor where non-zero indicates cue times.

    Args:
        n_batch: number of batches (B) to plot from the front.
        jitter_std: std of Gaussian jitter applied in PCA space (0 disables).
        seed: RNG seed for jitter/subsampling reproducibility.
        max_points: if too many points, subsample for readability/perf.
    """
    assert task in ["ContextDecisionMaking-v0"]

    plt.rcParams["font.family"] = "DejaVu Sans"

    if net_type != "FreeNet":
        raise NotImplementedError(f"plot_norm_dm not implemented for net_type={net_type}")

    # Extract M history
    M_hist = db["M"][:n_batch]  # [B, T, Nh, Nx]

    # Cue times: where label != 0 (assumes batch[1] is [B, T, ...] or [B, T])
    # You used batch[1][:n_batch, :] so we keep the same convention.
    cue_idx = torch.nonzero(batch[1][:n_batch, :] != 0, as_tuple=False)
    # cue_idx columns: [batch_index, time_index]
    cue_idx = cue_idx[:, :2].cpu().numpy()

    if cue_idx.shape[0] == 0:
        # Nothing to plot; still create an empty figure for debugging consistency.
        fig, ax = plt.subplots(figsize=(7.5, 6))
        ax.text(0.5, 0.5, "No cue events found (label != 0).",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        fig.tight_layout()
        savefig(save_dir, save_name, "png")
        plt.close(fig)
        return

    # Build patterns: for each cue (b,t), take M[b,t,:,:] -> [Nh, Nx]
    # Stack across cues => [n_cues*Nh, Nx]
    patterns_list = []
    cluster_list = []
    for k, (b, t) in enumerate(cue_idx):
        pat = M_hist[b, t, :, :].reshape(M_hist.shape[2], M_hist.shape[3])  # [Nh, Nx]
        patterns_list.append(pat)
        cluster_list.append(np.full((pat.shape[0],), k, dtype=int))  # one cluster per cue event

    patterns = np.vstack(patterns_list)           # [N, Nx]
    cluster = np.concatenate(cluster_list)        # [N]

    # Optional subsampling for readability
    rng = np.random.default_rng(seed)
    if patterns.shape[0] > max_points:
        idx = rng.choice(patterns.shape[0], size=max_points, replace=False)
        patterns = patterns[idx]
        cluster = cluster[idx]

    # PCA
    pca = PCA(n_components=2, random_state=seed)
    patterns_pca = pca.fit_transform(patterns)

    # Optional jitter in PCA space (deterministic)
    if jitter_std and jitter_std > 0:
        patterns_pca = patterns_pca + rng.normal(0, jitter_std, size=patterns_pca.shape)

    # Plot
    fig, ax = plt.subplots(figsize=(8.0, 6.5), dpi=120)

    sc = ax.scatter(
        patterns_pca[:, 0],
        patterns_pca[:, 1],
        s=45,
        c=cluster,
        cmap="tab20",      # better for many discrete clusters than Set1
        alpha=0.65,
        linewidths=0,
        marker="o",
        rasterized=True,   # makes large scatters lighter in vector backends
    )

    # Labels with explained variance
    evr = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")

    # Title that encodes context
    ax.set_title(f"{task}: cue-time M patterns (n_batch={n_batch}, cues={cue_idx.shape[0]})")

    # Clean styling
    ax.grid(alpha=0.25, linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Colorbar (cluster = cue index)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label("Cue event index", rotation=90)

    fig.tight_layout()
    savefig(save_dir, save_name, "png")
    plt.close(fig)


def plot_norm_readysetgo(net_type, db, batch, raw_input, save_dir, save_name):
    plt.clf()
    plt.rcParams["font.family"] = "DejaVu Sans"
    n_batch = 1
    raw_input = raw_input[:n_batch]
    if net_type == "FreeNet":
        M_hist = db["M"][:n_batch].cpu().numpy()  # shape: [B, T, Nhidden, Ninput]
    elif net_type in ["HebbNet_M", "GRU"]:
        raise NotImplementedError("plot norm not implemented for HebbNet_M")
    # breakpoint()
    # raw_input shape: [B, T, 3]
    ready_time = np.nonzero(raw_input[:n_batch, :, 1])[1]
    set_time = np.nonzero(raw_input[:n_batch, :, 2])[1]
    go_time = (
        (np.nonzero(batch[1][:n_batch, :, 0])[:, 1]).cpu().numpy()
    )  # when label is non-zero, it is a cue time
    t = np.arange(M_hist.shape[1])
    norms = np.linalg.norm(M_hist, axis=-1)
    # breakpoint()
    plt.plot(t, norms.mean(-1).flatten(), label="norm")
    plt.vlines(
        ready_time,
        *plt.ylim(),
        color="red",
        label="ready time",
    )
    plt.vlines(
        set_time,
        *plt.ylim(),
        color="blue",
        label="set time",
    )
    plt.vlines(
        go_time,
        *plt.ylim(),
        color="green",
        label="go time",
    )
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Norm")
    savefig(save_dir, save_name, "png")


def plot_pattern_gif(net_type, db, batch, save_dir, save_name):
    plt.rcParams["font.family"] = "DejaVu Sans"
    if net_type in ["GRU"]:
        return
    n_batch = 1
    if net_type == "FreeNet":
        M_hist = db["M"][:n_batch]  # shape: [B, T, Nh, Nx]
    elif net_type == "HebbNet_M":
        raise NotImplementedError("plot pattern gif not implemented for HebbNet_M")
    T = M_hist.shape[1]
    fig = plt.figure()

    def update(frame):
        plt.clf()
        patterns = M_hist[:, frame, :, :].squeeze().reshape(-1, M_hist.shape[-1])
        pca = PCA(n_components=2)
        pca.fit(patterns)
        patterns_pca = pca.transform(patterns)
        # patterns_pca = patterns_pca + np.random.normal(0, 0.05, patterns_pca.shape)
        plt.scatter(
            patterns_pca[:, 0],
            patterns_pca[:, 1],
        )

    ani = FuncAnimation(fig, update, frames=range(T), repeat=False, interval=100)
    create_dir(save_dir)
    ani.save(f"{save_dir}/{save_name}.gif", writer="imagemagick", fps=3)
    logging.info(f"Saved gif to {save_dir}/{save_name}.gif")
    # plt.scatter(patterns_pca[:, 0], patterns_pca[:, 1], c=cluster.flatten(), cmap="viridis")
    # savefig(save_dir, save_name, "png")
