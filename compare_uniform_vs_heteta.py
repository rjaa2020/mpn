"""
Compare three conditions on contextdelaydm to isolate the effect of heterogeneous eta:

    1. HPN  uniform λ / uniform η   (scalar/scalar)
    2. HPN  uniform λ / hetero  η   (scalar/matrix)
    3. MPN  uniform λ / uniform η   (scalar/scalar)

With --n_seeds > 1, runs each condition across multiple random seeds and reports
mean ± std per condition plus pairwise significance tests.

Usage:
    python compare_uniform_vs_heteta.py
    python compare_uniform_vs_heteta.py --n_seeds 5
    python compare_uniform_vs_heteta.py --rule contextdelaydm2 --n_seeds 5
    python compare_uniform_vs_heteta.py --save --save_path ./saved_nets/
"""
import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from main_contextdelaydm import (
    build_hp,
    build_net_params,
    evaluate_all,
    train_one,
)
from utility import setup_logger, use_gpu

CONDITIONS = [
    ("HPN", "scalar", "scalar",  "HPN uniform"),
    ("HPN", "scalar", "matrix",  "HPN het-η"),
    ("MPN", "scalar", "scalar",  "MPN uniform"),
]

COLORS = {
    "HPN uniform": "#4C72B0",
    "HPN het-η":   "#DD8452",
    "MPN uniform": "#55A868",
}


def run_one_seed(rule, seed, lr, save, save_path, device):
    hp = build_hp(seed, rule)
    nets = {}
    n = len(CONDITIONS)
    for i, (net_type, lam_type, eta_type, label) in enumerate(CONDITIONS, 1):
        logging.info(f"\n[{i}/{n}] Condition: {label}  seed={seed}  (lam={lam_type}, eta={eta_type})")
        net_params = build_net_params(
            hp["n_input"], hp["n_output"], seed, lam_type, eta_type, lr
        )
        param_tag = f"lam_{lam_type}_eta_{eta_type}"
        save_root = os.path.join(save_path, param_tag, net_type, f"seed_{seed}") if save else ""
        net = train_one(net_type, net_params, hp, rule, device, save, save_root)
        logging.info(f"[{i}/{n}] Done: {label}  seed={seed}")
        nets[label] = net

    return evaluate_all(nets, hp, rule, device)


def run_comparison(rule, seeds, lr, save, save_path, device):
    """Returns dict: label -> list of accuracies (one per seed)."""
    all_accs = {label: [] for _, _, _, label in CONDITIONS}
    for s_idx, seed in enumerate(seeds, 1):
        logging.info(f"\n{'='*50}\nSeed {seed}  ({s_idx}/{len(seeds)})\n{'='*50}")
        accs = run_one_seed(rule, seed, lr, save, save_path, device)
        for label, acc in accs.items():
            all_accs[label].append(acc)
        _log_interim(all_accs, s_idx, len(seeds))
    return all_accs


def _log_interim(all_accs, done, total):
    logging.info(f"\n--- Results after {done}/{total} seeds ---")
    for label, accs in all_accs.items():
        if accs:
            logging.info(f"  {label}: mean={np.mean(accs):.3f}  std={np.std(accs):.3f}  runs={accs}")


def significance_tests(all_accs):
    """Pairwise Welch t-tests between all condition pairs."""
    labels = list(all_accs.keys())
    results = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            if len(all_accs[a]) < 2 or len(all_accs[b]) < 2:
                continue
            t, p = stats.ttest_ind(all_accs[a], all_accs[b], equal_var=False)
            results[(a, b)] = (t, p)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            logging.info(f"  {a} vs {b}: t={t:.3f}, p={p:.4f} {sig}")
    return results


def plot_comparison(all_accs, rule, save_dir="./figures/"):
    os.makedirs(save_dir, exist_ok=True)
    labels = list(all_accs.keys())
    means = [np.mean(all_accs[k]) for k in labels]
    stds  = [np.std(all_accs[k])  for k in labels]
    colors = [COLORS[k] for k in labels]
    n_seeds = len(all_accs[labels[0]])

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, means, color=colors, width=0.5, yerr=stds if n_seeds > 1 else None,
                  capsize=4, error_kw={"linewidth": 1.2})

    if n_seeds > 1:
        for k in labels:
            x_pos = labels.index(k)
            ax.scatter([x_pos] * len(all_accs[k]), all_accs[k],
                       color="black", s=20, zorder=3, alpha=0.6)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    title = f"Uniform vs het-η HPN on {rule}"
    if n_seeds > 1:
        title += f"  (n={n_seeds} seeds)"
    ax.set_title(title)
    ax.axhline(0.75, color="gray", linestyle="--", linewidth=1, label="Chance (ignore context)")
    ax.legend(fontsize=8)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + (max(stds) if n_seeds > 1 else 0) + 0.02,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig_path = os.path.join(save_dir, f"compare_uniform_heteta_{rule}.png")
    plt.savefig(fig_path, dpi=150)
    logging.info(f"Saved figure to {fig_path}")
    plt.show()


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", default="contextdelaydm1",
                        choices=["contextdelaydm1", "contextdelaydm2"])
    parser.add_argument("--seed", type=int, default=1003,
                        help="Base seed. With --n_seeds>1, uses seed, seed+1, seed+2, ...")
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Number of random seeds to run per condition")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--save_path", default="./saved_nets/")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    setup_logger(args.save_path)
    device = use_gpu()

    seeds = [args.seed + i for i in range(args.n_seeds)]
    logging.info(f"Task: {args.rule}  |  seeds: {seeds}")

    all_accs = run_comparison(args.rule, seeds, args.lr, args.save, args.save_path, device)

    logging.info("\n--- Final Results ---")
    _log_interim(all_accs, len(seeds), len(seeds))

    if len(seeds) > 1:
        logging.info("\n--- Significance Tests (Welch t-test) ---")
        sig_results = significance_tests(all_accs)
    else:
        sig_results = None

    plot_comparison(all_accs, args.rule)
