"""
Train HPN, MPN, and HebbFF on contextdelaydm1 and compare final accuracy.

Usage:
    python main_contextdelaydm.py --train --plot_acc
    python main_contextdelaydm.py --train --save --save_path ./saved_nets/ --plot_acc
    python main_contextdelaydm.py --train --rule contextdelaydm2 --plot_acc
"""
import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from utility import (
    convert_mpntask_dataset,
    init_net,
    save_net,
    setup_logger,
    use_gpu,
)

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

    logging.info(f"\n=== Training {net_type} on {rule} ===")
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
        logging.info(f"{net_type}: acc={accs[net_type]:.3f}")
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
    logging.info(f"Saved accuracy plot to {fig_path}")
    plt.show()


def get_args():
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


def main():
    args = get_args()
    setup_logger(args.save_path)
    device = use_gpu()

    param_type_map = {
        "scalar":           ("scalar", "scalar"),
        "matrix":           ("matrix", "matrix"),
        "eta_scalar_lam_mat": ("matrix", "scalar"),
        "eta_mat_lam_scalar": ("scalar", "matrix"),
    }
    lam_type, eta_type = param_type_map[args.param_type]

    hp = build_hp(args.seed, args.rule)
    logging.info(f"Task: {args.rule}  |  n_input={hp['n_input']}  n_output={hp['n_output']}")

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


if __name__ == "__main__":
    main()
