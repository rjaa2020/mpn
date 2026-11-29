import argparse
import logging
import os

import matplotlib.pyplot as plt
import neurogym as ngym
import numpy as np
import torch
from scipy import stats

from .support import (
    convert_mpntask_dataset,
    convert_ngym_dataset,
    init_net,
    load_net,
    plot_acc,
    plot_norm_dm,
    plot_norm_readysetgo,
    plot_pattern_gif,
    save_net,
    setup_logger,
    use_gpu,
)


# Context-delay experiment

NET_TYPES = ["HPN", "MPN", "HebbFF"]
RULE = "contextdelaydm1"


def build_hp(seed, rule):
    n_eachring = 32
    rules = [rule]
    n_rule = len(rules)
    n_fixate = 1       # fixate_off=False
    num_ring = 2       # two sensory modalities
    n_input = n_fixate + num_ring * n_eachring + n_rule   # 66
    n_output = 1 + n_eachring                              # 33
    rule_start = n_input - n_rule                          # 65

    return {
        "dt": 20,
        "rng": np.random.RandomState(seed),
        "n_eachring": n_eachring,
        "rules": rules,
        "rule_start": rule_start,
        "n_input": n_input,
        "n_output": n_output,
        "loss_type": "xe",
        "sigma_x": 0.01,
        "in_out_mode": "high_dim",
        "fixate_off": False,
        "task_info": True,
        "get_meta": False,
        "tau": 200,
        "alpha": 1 - 20 / 200,   # 0.9
        "easy_task": False,
    }


def build_net_params(n_input, n_output, seed, lam_type, eta_type, lr):
    return {
        "n_inputs": n_input,
        "n_hidden": 100,
        "n_outputs": n_output,
        "f_act": "tanh",
        "f0_act": "linear",
        "output_layer": "single",
        "A_act": None,
        "lam_type": lam_type,
        "lam_clamp": 1,
        "layer_bias": False,
        "eta_type": eta_type,
        "eta_force": None,
        "hebb_type": "inputOutput",
        "modulation_bounds": False,
        "mod_bound_val": 0.1,
        "trainable_state0": False,
        "mp_type": "free",
        "winp_rank": 1,
        "train_mode": "seq_inf",
        "weight_reg": "L1",
        "reg_lambda": 1e-8,
        "learning_rate": lr,
        "hidden_bias": False,
        "ro_bias": True,
        "gradient_clip": 10,
        "freeze_inputs": False,
        "sparsification": 0.0,
        "noise_type": "input",
        "noise_scale": 0.1,
        "validEarlyStop": True,
        "accEarlyStop": 0.99,
        "minMaxIter": (0, 10000),
        "seed": seed,
        "train_set_size": 3200,
        "valid_set_size": 250,
        "batch_size": 32,
        "epochs": 40,
    }


def train_one(net_type, net_params, hp, rule, device, save, save_root):
    net_params = dict(net_params)
    net_params["netType"] = net_type
    net_params["epochs"] = 0

    logging.info("\n=== Training %s on %s ===", net_type, rule)
    net = init_net(net_params, verbose=True, device=device)

    validData, validMask, _ = convert_mpntask_dataset(
        rule, hp, net_params["valid_set_size"], device
    )

    early_stop = False
    new_thresh = True
    while not early_stop:
        net_params["epochs"] += 10
        trainData, trainMask, _ = convert_mpntask_dataset(
            rule, hp, net_params["train_set_size"], device
        )
        early_stop = net.fit(
            "sequence",
            epochs=net_params["epochs"],
            trainData=trainData,
            batchSize=net_params["batch_size"],
            validBatch=validData[:],
            learningRate=net_params["learning_rate"],
            newThresh=new_thresh,
            monitorFreq=50,
            trainOutputMask=trainMask,
            validOutputMask=validMask,
            validStopThres=net_params["accEarlyStop"],
            weightReg=net_params["weight_reg"],
            regLambda=net_params["reg_lambda"],
            gradientClip=net_params["gradient_clip"],
            earlyStopValid=net_params["validEarlyStop"],
            minMaxIter=net_params["minMaxIter"],
        )
        new_thresh = False

    if save:
        dataset_details = {
            "rule": rule,
            "n_input": hp["n_input"],
            "n_output": hp["n_output"],
            "dt": hp["dt"],
        }
        save_net(net, net_params, dataset_details, save_root, overwrite=False, verbose=True)

    return net


def evaluate_all(nets, hp, rule, device, n_test=1000):
    testData, testMask, _ = convert_mpntask_dataset(rule, hp, n_test, device)
    accs = {}
    for net_type, net in nets.items():
        db = net.evaluate_debug(testData[:], batchMask=testMask)
        accs[net_type] = float(db["acc"])
        logging.info("%s: acc=%.3f", net_type, accs[net_type])
    return accs


def plot_acc_simple(accs, rule, save_dir="./figures/"):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    net_types = list(accs.keys())
    values = [accs[k] for k in net_types]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax.bar(net_types, values, color=colors[:len(net_types)], width=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Final accuracy on {rule}")
    ax.axhline(0.75, color="gray", linestyle="--", linewidth=1, label="Chance (ignore context)")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig_path = os.path.join(save_dir, f"acc_{rule}.png")
    plt.savefig(fig_path, dpi=150)
    logging.info("Saved accuracy plot to %s", fig_path)
    plt.show()


def get_context_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--save_path", default="./saved_nets/")
    parser.add_argument("--rule", default=RULE,
                        choices=["contextdelaydm1", "contextdelaydm2"])
    parser.add_argument("--param_type", default="scalar",
                        choices=["scalar", "matrix", "eta_scalar_lam_mat", "eta_mat_lam_scalar"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--plot_acc", action="store_true")
    parser.add_argument("--seed", type=int, default=1003)
    return parser.parse_args()


def run_contextdelaydm():
    args = get_context_args()
    setup_logger(os.path.join("log", "context"))
    logging.info("Starting context-delay experiment")
    device = use_gpu()

    param_type_map = {
        "scalar":           ("scalar", "scalar"),
        "matrix":           ("matrix", "matrix"),
        "eta_scalar_lam_mat": ("matrix", "scalar"),
        "eta_mat_lam_scalar": ("scalar", "matrix"),
    }
    lam_type, eta_type = param_type_map[args.param_type]

    hp = build_hp(args.seed, args.rule)
    logging.info(
        "Task: %s  |  n_input=%s  n_output=%s",
        args.rule,
        hp["n_input"],
        hp["n_output"],
    )

    net_params = build_net_params(
        hp["n_input"], hp["n_output"], args.seed, lam_type, eta_type, args.lr
    )

    nets = {}
    if args.train:
        for net_type in NET_TYPES:
            save_root = os.path.join(args.save_path, args.param_type, net_type) if args.save else ""
            nets[net_type] = train_one(
                net_type, net_params, hp, args.rule, device, args.save, save_root
            )

    if args.plot_acc and nets:
        accs = evaluate_all(nets, hp, args.rule, device)
        plot_acc_simple(accs, args.rule)


# Eta comparison experiment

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
        logging.info(
            "\n[%s/%s] Condition: %s  seed=%s  (lam=%s, eta=%s)",
            i,
            n,
            label,
            seed,
            lam_type,
            eta_type,
        )
        net_params = build_net_params(
            hp["n_input"], hp["n_output"], seed, lam_type, eta_type, lr
        )
        param_tag = f"lam_{lam_type}_eta_{eta_type}"
        save_root = os.path.join(save_path, param_tag, net_type, f"seed_{seed}") if save else ""
        net = train_one(net_type, net_params, hp, rule, device, save, save_root)
        logging.info("[%s/%s] Done: %s  seed=%s", i, n, label, seed)
        nets[label] = net

    return evaluate_all(nets, hp, rule, device)


def run_comparison(rule, seeds, lr, save, save_path, device):
    """Returns dict: label -> list of accuracies (one per seed)."""
    all_accs = {label: [] for _, _, _, label in CONDITIONS}
    for s_idx, seed in enumerate(seeds, 1):
        logging.info("\n%s\nSeed %s  (%s/%s)\n%s", "=" * 50, seed, s_idx, len(seeds), "=" * 50)
        accs = run_one_seed(rule, seed, lr, save, save_path, device)
        for label, acc in accs.items():
            all_accs[label].append(acc)
        _log_interim(all_accs, s_idx, len(seeds))
    return all_accs


def _log_interim(all_accs, done, total):
    logging.info("\n--- Results after %s/%s seeds ---", done, total)
    for label, accs in all_accs.items():
        if accs:
            logging.info(
                "  %s: mean=%.3f  std=%.3f  runs=%s",
                label,
                np.mean(accs),
                np.std(accs),
                accs,
            )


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
            logging.info("  %s vs %s: t=%.3f, p=%.4f %s", a, b, t, p, sig)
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
    logging.info("Saved figure to %s", fig_path)
    plt.show()


def get_compare_args():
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


def run_eta_comparison():
    args = get_compare_args()
    setup_logger(os.path.join("log", "compare"))
    logging.info("Starting uniform-versus-heterogeneous eta comparison")
    device = use_gpu()

    seeds = [args.seed + i for i in range(args.n_seeds)]
    logging.info("Task: %s  |  seeds: %s", args.rule, seeds)

    all_accs = run_comparison(args.rule, seeds, args.lr, args.save, args.save_path, device)

    logging.info("\n--- Final Results ---")
    _log_interim(all_accs, len(seeds), len(seeds))

    if len(seeds) > 1:
        logging.info("\n--- Significance Tests (Welch t-test) ---")
        sig_results = significance_tests(all_accs)
    else:
        sig_results = None

    plot_comparison(all_accs, args.rule)


# NeuroGym experiment

PARAM_TYPE = ["scalar", "matrix", "eta_scalar_lam_mat", "eta_mat_lam_scalar"]


def train_network_ngym(
    net_params,
    dataset_params,
    current_net=None,
    save=False,
    save_root="",
    set_seed=True,
    verbose=True,
    tasks_masks=None,
    device="cpu",
):
    """
    Code to train a single network using a neuroGym dataset

    OUTPUTS:
    net: the trained network

    """

    # Sets the random seed for reproducibility (this affects both data generation and network)
    if "seed" in net_params and set_seed:
        if net_params["seed"] is not None:
            np.random.seed(seed=net_params["seed"])
            torch.manual_seed(net_params["seed"])

    # Intitializes network and puts it on device
    if verbose:
        logging.info("Using %s...", device)

    if current_net is None:  # Creates a new network
        net = init_net(net_params, verbose=verbose, device=device)
        # print('w1:', net.w1.detach().numpy()[:2,:2])
        # print('b1:', net.b1.detach().numpy()[:2])
        # print('wr:', net.wr.detach().numpy()[:2,:2])
        # print('wri:', net.wri.detach().numpy()[:2,:2])
        net.to(device)
    else:
        net = current_net

    # Creats the data and trains the network, this is done different for different training setups
    if (
        net_params["train_mode"] == "seq_inf"
    ):  # Continually generates new data to train on
        # This will iterate in loop so that it only sees each type of data a set amount of times
        net_params["epochs"] = 0 if current_net is None else net.hist["epoch"]

        validData, validOutputMask, dataset_params = convert_ngym_dataset(
            dataset_params,
            set_size=net_params["valid_set_size"],
            device=device,
            mask_type=tasks_masks[dataset_params["dataset_name"]],
        )

        early_stop = False
        new_thresh = True  # Triggers threshold setting for first call of .fit, but turns off after first call

        while not early_stop:
            net_params["epochs"] += 10  # Number of times it sees each example
            trainData, trainOutputMask, dataset_params = convert_ngym_dataset(
                dataset_params,
                set_size=net_params["train_set_size"],
                device=device,
                mask_type=tasks_masks[dataset_params["dataset_name"]],
            )
            early_stop = net.fit(
                "sequence",
                epochs=net_params["epochs"],
                trainData=trainData,
                batchSize=net_params["batch_size"],
                validBatch=validData[:, :, :],
                learningRate=net_params["learning_rate"],
                newThresh=new_thresh,
                monitorFreq=50,
                trainOutputMask=trainOutputMask,
                validOutputMask=validOutputMask,
                validStopThres=net_params["accEarlyStop"],
                weightReg=net_params["weight_reg"],
                regLambda=net_params["reg_lambda"],
                gradientClip=net_params["gradient_clip"],
                earlyStopValid=net_params["validEarlyStop"],
                minMaxIter=net_params["minMaxIter"],
            )
            new_thresh = False
    else:
        raise ValueError

    if save:
        save_net(
            net, net_params, dataset_params, save_root, overwrite=False, verbose=verbose
        )
    else:
        logging.info("Not saving network.")

    return net, net_params


# All supervised tasks:
tasks = (
    "ContextDecisionMaking-v0",
    # "DelayComparison-v0",
    # ## "DelayMatchCategory-v0",
    # "DelayMatchSample-v0",
    # "DelayMatchSampleDistractor1D-v0",
    # "DelayPairedAssociation-v0",
    # "DualDelayMatchSample-v0",
    # "GoNogo-v0",
    # ## "HierarchicalReasoning-v0",
    # "IntervalDiscrimination-v0",
    # "MotorTiming-v0",
    # "MultiSensoryIntegration-v0",
    # "OneTwoThreeGo-v0",
    # "PerceptualDecisionMaking-v0",
    # "PerceptualDecisionMakingDelayResponse-v0",
    # "ProbabilisticReasoning-v0",
    ## "PulseDecisionMaking-v0",
    # "ReadySetGo-v0",
    # "SingleContextDecisionMaking-v0",
)

tasks_masks = {
    "ContextDecisionMaking-v0": "label",  # (no_fix too)
    "DelayComparison-v0": "label",  # (no_fix too)
    "DelayMatchCategory-v0": "label",  # (no_fix too)
    "DelayMatchSample-v0": "label",  # (no_fix too)
    "DelayMatchSampleDistractor1D-v0": "no_fix",
    "DelayPairedAssociation-v0": "no_fix",  # Long non-fixation period, could be improved
    "DualDelayMatchSample-v0": "label",  # Always fixates, a bug?
    "GoNogo-v0": "no_fix",  # (timing task, could improve)
    "HierarchicalReasoning-v0": None,
    "IntervalDiscrimination-v0": "label",  # (no_fix too)
    "MotorTiming-v0": "no_fix",  # (timing task, could improve)
    "MultiSensoryIntegration-v0": "label",  # (no_fix too)
    "OneTwoThreeGo-v0": None,
    "PerceptualDecisionMaking-v0": "label",  # (no_fix too)
    "PerceptualDecisionMakingDelayResponse-v0": "label",  # (no_fix too)
    "ProbabilisticReasoning-v0": "label",  # (no_fix too)
    "PulseDecisionMaking-v0": "label",  # (no_fix too)
    "ReadySetGo-v0": "no_fix",  # (timing task, could improve)
    "SingleContextDecisionMaking-v0": "label",  # (no_fix too)
}


def get_neurogym_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", action="store_true", help="whether to train the network."
    )
    parser.add_argument(
        "--save", action="store_true", help="whether to save the network."
    )
    parser.add_argument(
        "--save_path", type=str, default="./saved_nets/", help="path to saved network."
    )
    parser.add_argument(
        "--net_type",
        type=str,
        default="HPN",
        choices=["HPN", "MPN", "HebbFF"],
        help="type of network used during training, ignored when eval.",
    )
    parser.add_argument(
        "--param_type",
        type=str,
        default="scalar",
        help="type of lam and eta params during training, ignored during eval.",
    )
    parser.add_argument(
        "--freeze_inputs",
        action="store_true",
        help="whether to freeze the input weights.",
    )
    parser.add_argument(
        "--skip_eval", action="store_true", help="whether to skip evaluation."
    )
    parser.add_argument(
        "--disable_early_stop", action="store_true", help="whether to early stop."
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate.")
    parser.add_argument(
        "--rank", type=int, default=1, help="rank of the weight matrix in MPN."
    )
    parser.add_argument(
        "--hebb_type",
        type=str,
        default="inputOutput",
        help="type of Hebbian plasticity.",
    )
    parser.add_argument(
        "--plot_acc", action="store_true", help="whether to plot accuracy."
    )
    parser.add_argument(
        "--plot_norm", action="store_true", help="whether to plot norms."
    )
    parser.add_argument(
        "--plot_patterns_gif",
        action="store_true",
        help="whether to plot patterns as gif.",
    )
    args = parser.parse_args()

    return args


def run_neurogym():
    args = get_neurogym_args()
    save_dir = os.path.join("./log/", args.net_type, args.param_type)
    setup_logger(save_dir)
    logging.info("Starting NeuroGym experiment")

    kwargs = {"dt": 100}
    seq_len = 100

    datasets_params = []

    for task_idx, task in enumerate(tasks):
        # Make supervised dataset
        dataset = ngym.Dataset(task, env_kwargs=kwargs, batch_size=16, seq_len=seq_len)

        dataset_params = {
            "dataset_name": task,
            "seq_length": seq_len,
            "dt": kwargs["dt"],
            "dataset": dataset,
            "convert_inputs": True,  # Remap inputs through a random matrix + bias
            "input_dim": 10,
        }

        env = dataset.env
        ob_size = env.observation_space.shape[0]
        act_size = env.action_space.n.item()

        logging.info("Task {}: {}".format(task_idx, task))
        logging.info(
            "  Observation size: {}, Action size: {}".format(ob_size, act_size)
        )

        datasets_params.append(dataset_params)

    train = args.train
    save = args.save
    net_type = args.net_type
    if not args.freeze_inputs:
        save_root = os.path.join(args.save_path, args.param_type, net_type)
    else:
        save_root = os.path.join(args.save_path, "freeze", args.param_type, net_type)

    n_trials = 1
    acc_thresh = 0.99
    valid_early_stop = not args.disable_early_stop
    min_max_iter = (0, 10000)
    init_seed = 1003
    device = use_gpu()

    if args.param_type == PARAM_TYPE[1]:
        lam_type = "matrix"
        eta_type = "matrix"
    elif args.param_type == PARAM_TYPE[0]:
        lam_type = "scalar"
        eta_type = "scalar"
    elif args.param_type == PARAM_TYPE[2]:
        lam_type = "matrix"
        eta_type = "scalar"
    elif args.param_type == PARAM_TYPE[3]:
        lam_type = "scalar"
        eta_type = "matrix"
    else:
        raise ValueError(f"Unknown parameter type: {args.param_type}")

    if train:
        for task_idx, task in enumerate(tasks):
            dataset_params = datasets_params[task_idx]

            logging.info("Task {}: {}".format(task_idx, dataset_params["dataset_name"]))

            env = dataset_params["dataset"].env
            ob_size = env.observation_space.shape[0]
            act_size = env.action_space.n.item()

            net_params = {
                "netType": net_type,  # HPN, MPN, HebbFF
                "n_inputs": ob_size,  # input dim
                "n_hidden": 100,  # hidden dim
                "n_outputs": act_size,  # output dim
                "f_act": "tanh",  # 1st layer actiivation function # linear, sigmoid, tanh, relu, softmax
                "f0_act": "linear",  # 2nd layer actiivation function
                "output_layer": "single",  # single | double
                # STPN Features
                "A_act": None,  # Activation on the A update (tanh or None)
                "lam_type": lam_type,  # scalar or matrix
                "lam_clamp": 1,  # Maximum lambda value
                "layer_bias": False,  # Use bias on the hidden layer
                "eta_type": eta_type,  # scalar or vector
                "eta_force": None,  # ensure either Hebbian or anti-Hebbian plasticity
                "hebb_type": args.hebb_type,  # input, output, inputOutput
                "modulation_bounds": False,  # bound modulations
                "mod_bound_val": 0.1,
                "trainable_state0": False,  # Train the initial weights
                "mp_type": "free",
                "winp_rank": args.rank,
                # Train parameters
                "train_mode": "seq_inf",  # 'seq' or 'seq_inf'
                "weight_reg": "L1",
                "reg_lambda": 1e-8,
                "learning_rate": args.lr,
                "hidden_bias": False,
                "ro_bias": True,  # use readout bias or not
                "gradient_clip": 10,
                "freeze_inputs": args.freeze_inputs,  # freeze the input layer (and hidden bias)
                "sparsification": 0.0,  # Amount to sparsify network's weights (0.0 = no sparsification)
                "noise_type": "input",  # None, 'input', 'hidden'
                "noise_scale": 0.1,  # Expected magnitude of noise vector
                "validEarlyStop": valid_early_stop,  # Early stop when average validation loss saturates
                "accEarlyStop": acc_thresh,  # Accuracy to stop early at (None to ignore)
                "minMaxIter": min_max_iter,  # (2000, 10000),  # Bounds on training time
                "seed": init_seed,  # This seed is used to generate training/valid data too
                "train_set_size": 3200,
                "valid_set_size": 250,
                "batch_size": 32,
                "epochs": 40,
            }
            for trial_idx in range(n_trials):
                if dataset_params["convert_inputs"]:
                    net_params["n_inputs"] = dataset_params["input_dim"]

                # Hidden bias is on for all networks now
                # # Keep forgetting to turn this on for RNNs, so just automate it
                # net_params['hidden_bias'] = False if net_params['netType'] in ('HebbNet', 'HebbNet_M') else True

                logging.info("Trial: {}".format(trial_idx))
                verbose = True if trial_idx == 0 else False
                net, net_params = train_network_ngym(
                    net_params,
                    dataset_params,
                    save=save,
                    save_root=save_root,
                    verbose=verbose,
                    tasks_masks=tasks_masks,
                    device=device,
                )
    else:
        logging.info("Not training (set train=True if you want to train).")

    ############
    # Evaluate!#
    ############
    if args.skip_eval or train:
        return
    load_root_start = args.save_path

    # n_trials = 5 # For main text figure
    n_trials = 1  # For eta > 0 and eta < 0 figure

    load_types = [
        "scalar/{net}/{net}[10,100,{{}}]_train=seq_inf_task={{}}_{{}}len".format(net=net_type),
        "eta_scalar_lam_mat/{net}/{net}[10,100,{{}}]_train=seq_inf_task={{}}_{{}}len".format(net=net_type),
        "eta_mat_lam_scalar/{net}/{net}[10,100,{{}}]_train=seq_inf_task={{}}_{{}}len".format(net=net_type),
        "matrix/{net}/{net}[10,100,{{}}]_train=seq_inf_task={{}}_{{}}len".format(net=net_type),
    ]

    test_set_size = 250

    accs = np.zeros(
        (
            len(load_types),
            len(tasks),
            n_trials,
        )
    )
    load_idx_names = []
    for task_idx, task in enumerate(tasks):
        # Uses the dataset_params array created above just to specify loading name
        dataset_params = datasets_params[task_idx]
        logging.info("Task {}: {}".format(task_idx, dataset_params["dataset_name"]))

        # Have to recreate the dataset in dataset_params_load since its not saved
        kwargs = {"dt": dataset_params["dt"]}
        dataset = ngym.Dataset(
            dataset_params["dataset_name"],
            env_kwargs=kwargs,
            batch_size=test_set_size,
            seq_len=dataset_params["seq_length"],
        )

        env = dataset.env
        ob_size = env.observation_space.shape[0]
        act_size = env.action_space.n

        for load_idx, load_type in enumerate(load_types):
            for trial_idx in range(n_trials):
                load_path = os.path.join(
                    load_root_start,
                    load_type.format(
                        act_size,
                        dataset_params["dataset_name"],
                        dataset_params["seq_length"],
                    ),
                )
                net_load, net_params_load, dataset_params_load = load_net(
                    load_path, init_seed + trial_idx, device=device
                )

                if task_idx == 0:
                    net_type = net_params_load["netType"]
                    eta_type = net_params_load["eta_type"]
                    lam_type = net_params_load["lam_type"]
                    freeze_type = "freeze" if net_params_load["freeze_inputs"] else ""
                    if net_type == "HebbNet_M":
                        net_type = "MPN"
                    if net_type == "FreeNet":
                        net_type = "HPN"
                    # load_idx_names.append(fr"{net_type} $\eta$ {eta_type} $\lambda$ {lam_type} {freeze_type}")
                    if eta_type == "scalar":
                        eta_type = "uniform"
                    if lam_type == "scalar":
                        lam_type = "uniform"
                    if eta_type == "matrix":
                        eta_type = "hetero"
                    if lam_type == "matrix":
                        lam_type = "hetero"
                    load_idx_names.append(
                        rf"$\eta$ {eta_type} $\lambda$ {lam_type} {freeze_type}"
                    )

                net_load.to(device)
                # Have to recreate the dataset in dataset_params_load since its not saved
                kwargs = {"dt": dataset_params_load["dt"]}
                dataset_params_load["dataset"] = ngym.Dataset(
                    dataset_params_load["dataset_name"],
                    env_kwargs=kwargs,
                    batch_size=test_set_size,
                    seq_len=dataset_params_load["seq_length"],
                )

                if "convert_inputs" not in dataset_params_load:
                    dataset_params_load["convert_inputs"] = False

                testData, testOutputMask, _, unconverted_inputs = convert_ngym_dataset(
                    dataset_params_load,
                    set_size=1000,
                    device=device,
                    mask_type=tasks_masks[dataset_params_load["dataset_name"]],
                    output_unconverted_data=True,
                )

                # db_load (debug_loaded_net) has the following keys: ['x', 'h_tilde', 'h', 'Wxb', 'M', 'Mx', 'y_tilde', 'out', 'acc']
                db_load = net_load.evaluate_debug(testData[:], batchMask=testOutputMask)
                accs[load_idx, task_idx, trial_idx] = db_load["acc"]
                net_type = net_params_load["netType"]
                lam_type = net_params_load["lam_type"]
                eta_type = net_params_load["eta_type"]
                if args.plot_norm and task == "ContextDecisionMaking-v0":
                    plot_norm_dm(
                        net_type,
                        db_load,
                        testData[:],
                        "./figures/norm/",
                        f"norms_{task}_{net_type}_{lam_type}_{eta_type}",
                        task=task,
                    )

                if args.plot_norm and task == "ReadySetGo-v0":
                    plot_norm_readysetgo(
                        net_type,
                        db_load,
                        testData[:],
                        unconverted_inputs,
                        "./figures/norm/",
                        f"norms_{task}_{net_type}_{lam_type}_{eta_type}",
                    )

                if args.plot_patterns_gif:
                    plot_pattern_gif(
                        net_type,
                        db_load,
                        testData[:],
                        "./figures/patterns",
                        f"patterns_{task}_{net_type}_{lam_type}",
                    )

            logging.info(
                "  Acc: {:.3f}".format(np.mean(accs[load_idx, task_idx, :], axis=-1))
            )
    if args.plot_acc:
        plot_acc(load_idx_names, tasks, accs, n_trials)
