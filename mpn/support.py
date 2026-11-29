import copy
import logging
import os
import pickle
import time

import matplotlib.pyplot as plt
import neurogym as ngym
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from sklearn.decomposition import PCA

from .models import FreeNet, HebbFF, MPN
from .net_utils import random_weight_init


# Training, conversion, and experiment support

# Canonical netType strings for the three-way comparison.
NET_TYPES = ("HPN", "MPN", "HebbFF")

# Legacy netType strings (from older saved checkpoints) are aliased to the
# canonical names so existing pickles still load.
_NET_TYPE_ALIASES = {
    "FreeNet": "HPN",
    "HebbNet_M": "MPN",
    "HebbNet": "HebbFF",
}

_NET_CLASSES = {
    "HPN": FreeNet,
    "MPN": MPN,
    "HebbFF": HebbFF,
}


def _resolve_net_type(net_type):
    return _NET_TYPE_ALIASES.get(net_type, net_type)


def init_net(net_params, verbose=True, device="cpu"):
    net_type = _resolve_net_type(net_params["netType"])
    if net_type not in _NET_CLASSES:
        raise ValueError("Network type {} not recognized".format(net_params["netType"]))

    netClass = _NET_CLASSES[net_type]

    net = netClass(
        [net_params["n_inputs"], net_params["n_hidden"], net_params["n_outputs"]],
        trainableState0=net_params["trainable_state0"],
        roBias=net_params["ro_bias"],
        updateType="hebb",
        lamClamp=net_params["lam_clamp"],
        lamType=net_params["lam_type"],
        layerBias=net_params["layer_bias"],
        hebbType=net_params["hebb_type"],
        etaType=net_params["eta_type"],
        freezeInputs=net_params["freeze_inputs"],
        sparsification=net_params["sparsification"],
        noiseType=net_params["noise_type"],
        noiseScale=net_params["noise_scale"],
        AAct=net_params["A_act"],
        fAct=net_params["f_act"],
        fOutAct=net_params["f0_act"],
        verbose=verbose,
        batch_size=net_params["batch_size"],
        outputLayer=net_params["output_layer"],
        device=device,
    )

    if net_params.get("eta_force") is not None:
        raise NotImplementedError(
            "eta_force is not supported by the new HPN/MPN/HebbFF classes; "
            "set net_params['eta_force'] = None."
        )

    return net.to(device)


def save_net(
    net, net_params, dataset_details, root_path, overwrite=False, verbose=True
):
    """
    Saves the network plus its net_params and dataset_details so it can be
    reconstructed later. Two files: a params pickle and a state_dict pickle.
    """
    save_file = True

    if "dataset" in dataset_details:  # neuroGym case
        del dataset_details["dataset"]  # not always picklable
        dataset_details = copy.deepcopy(dataset_details)
        filename = os.path.join(
            root_path,
            "{}[{},{},{}]_train={}_task={}_{}len_seed{}.pkl".format(
                net_params["netType"],
                net_params["n_inputs"],
                net_params["n_hidden"],
                net_params["n_outputs"],
                net_params["train_mode"],
                dataset_details["dataset_name"],
                dataset_details["seq_length"],
                net_params["seed"],
            ),
        )
    else:
        raise ValueError("dataset_details not recognized")

    directory = os.path.split(filename)[0]
    if directory:
        os.makedirs(directory, exist_ok=True)

    if os.path.exists(filename):
        logging.warning("Overwriting existing parameter file: %s", filename)
        override = "Y"
        if override.upper() == "N":
            save_file = False
        elif override.upper() != "Y":
            raise ValueError(f"Input {override} not recognized!")

    state_filename = filename[: filename.find(".pkl")] + "_netstate.pkl"

    if save_file:
        if verbose:
            logging.info("Saving network parameters to %s", filename)
        with open(filename, "wb") as f:
            pickle.dump(net_params, f, protocol=pickle.HIGHEST_PROTOCOL)
            pickle.dump(dataset_details, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Reset batch size to 1 to avoid a warning on subsequent load
        net.reset_state()

        if verbose:
            logging.info("Saving network state to %s", state_filename)
        with open(state_filename, "wb") as f:
            net.save(f)
    else:
        logging.info("Network file not saved.")


def load_net(filename, seed, device="cpu"):
    """
    Loads net_params and dataset_details, then reconstructs the network and
    its trained state.

    filename: pkl filename WITHOUT seed or extension.
    """
    filename = filename + "_seed{}.pkl".format(seed)

    logging.info("Loading network from %s", filename)
    if not os.path.exists(filename):
        raise ValueError("No file at path:", filename)

    state_filename = filename[: filename.find(".pkl")] + "_netstate.pkl"

    with open(filename, "rb") as f:
        net_params_load = pickle.load(f)
        dataset_details_load = pickle.load(f)

    net_load = init_net(net_params_load, verbose=True, device=device)
    with open(state_filename, "rb") as f:
        net_load.load(f)
    net_load.to(device)
    return net_load, net_params_load, dataset_details_load


def convert_ngym_dataset(
    dataset_params,
    set_size=None,
    device="cpu",
    mask_type=None,
    output_unconverted_data=False,
):
    """
    Converts a neuroGym dataset into the (inputs, labels, masks) format the
    training loop expects.

    mask_type:
        None    -- all timesteps included
        "label" -- include only timesteps with nonzero label
        "no_fix" -- include only timesteps where fixation (input 0) is zero
    """
    dataset = ngym.Dataset(
        dataset_params["dataset_name"],
        env_kwargs={"dt": dataset_params["dt"]},
        batch_size=set_size,
        seq_len=dataset_params["seq_length"],
    )
    inputs, labels = dataset()

    # (seq, batch, ...) -> (batch, seq, ...)
    inputs = np.transpose(inputs, axes=(1, 0, 2))
    labels = np.transpose(labels, axes=(1, 0))[:, :, np.newaxis]

    act_size = dataset.env.action_space.n
    if mask_type is None:
        masks = np.ones((inputs.shape[0], inputs.shape[1], act_size))
    elif mask_type == "label":
        masks_flat = (labels > 0.0).astype(np.int32)
        masks = np.repeat(masks_flat, act_size, axis=-1)
    elif mask_type == "no_fix":
        masks_flat = (inputs[:, :, 0:1] == 0.0).astype(np.int32)
        if np.sum(masks_flat) == 0:
            raise ValueError("Mask is all zeros!")
        masks = np.repeat(masks_flat, act_size, axis=-1)
    else:
        raise ValueError("mask type {} not recognized".format(mask_type))

    unconverted_inputs = None
    if output_unconverted_data:
        unconverted_inputs = np.array(inputs)
    if dataset_params["convert_inputs"]:
        if "convert_mat" not in dataset_params:
            W, b = random_weight_init(
                [inputs.shape[-1], dataset_params["input_dim"]], bias=True
            )
            dataset_params["convert_mat"] = W[0]
            dataset_params["convert_b"] = b[0][np.newaxis, np.newaxis, :]
        inputs = (
            np.matmul(inputs, dataset_params["convert_mat"].T)
            + dataset_params["convert_b"]
        )

    inputs = torch.from_numpy(inputs).type(torch.float).to(device)
    labels = torch.from_numpy(labels).type(torch.long).to(device)
    masks = torch.tensor(masks, dtype=torch.bool, device=device)

    trainData = torch.utils.data.TensorDataset(inputs, labels)

    if output_unconverted_data:
        return trainData, masks, dataset_params, unconverted_inputs
    return trainData, masks, dataset_params


def convert_mpntask_dataset(rule, hp, batch_size, device, mask_type="label"):
    """
    Generate one batch of mpn_tasks trials and return (data, mask, hp).

    Bridges the mpn_tasks.py Trial format to the TensorDataset format that
    net_utils.py's training loop expects.

    mask_type:
        "label" -- include only timesteps during the response period (argmax output > 0)
        None    -- all timesteps included
    """
    from mpn_tasks import generate_trials

    trial = generate_trials(rule, hp, mode="random", batch_size=batch_size)

    # trial.x: [T, B, Nx] -> [B, T, Nx]
    x = torch.tensor(trial.x, dtype=torch.float32, device=device).permute(1, 0, 2)
    # trial.y: [T, B, Ny] -> [B, T, Ny]; argmax gives integer class index per timestep
    y_soft = torch.tensor(trial.y, dtype=torch.float32).permute(1, 0, 2)
    labels = y_soft.argmax(dim=-1, keepdim=True).to(torch.long).to(device)  # [B, T, 1]

    n_output = trial.y.shape[-1]
    if mask_type == "label":
        masks = (labels > 0).expand(-1, -1, n_output).to(device)
    else:
        masks = torch.ones(labels.shape[0], labels.shape[1], n_output, dtype=torch.bool, device=device)

    data = torch.utils.data.TensorDataset(x, labels)
    return data, masks, hp


def use_gpu(gpu_id: int = 0):
    if gpu_id < 0:
        raise ValueError(f"GPU id must be non-negative, got {gpu_id}.")
    num_of_gpus = torch.cuda.device_count()
    if num_of_gpus > 0 and gpu_id >= num_of_gpus:
        raise ValueError(f"GPU id {gpu_id} is invalid; found {num_of_gpus} GPU(s).")
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    logging.info("Using %s device", device)
    return device


def setup_logger(save_dir, filename="stdout.txt", level=logging.INFO):
    """Configure idempotent console and append-only file logging."""
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.abspath(os.path.join(save_dir, filename))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    stream_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(filename)s:%(lineno)d: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in (stream_handler, file_handler):
        handler.setFormatter(formatter)
        handler._mpn_managed = True

    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        if getattr(handler, "_mpn_managed", False):
            logger.removeHandler(handler)
            handler.close()

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.setLevel(level)
    logger.info("Logging to %s", log_path)
    return logger


def create_dir(path="./model"):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        logging.debug("Created directory %s", path)


def savefig(path="./image", filename="image", format="png", include_timestamp=True):
    create_dir(path)
    if include_timestamp:
        t = time.localtime()
        current_time = time.strftime("%H_%M_%S", t)
    else:
        current_time = ""
    full_path = os.path.join(path, current_time + filename + "." + format)
    plt.savefig(full_path, dpi=300, format=format)
    logging.info("Saving figure to %s", full_path)


# Plotting helpers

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
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams.update({"font.size": 28})
    # load_colors = (c_vals[5], c_vals[3])
    # load_colors = (c_vals[5], c_vals[3], c_vals_dl[8], "#ecc94b", c_vals[6], c_vals[2])

    _, ax1 = plt.subplots(1, 1, figsize=(24, 16))

    bar_width = 0.8 / len(load_idx_names)
    for load_idx, _ in enumerate(load_idx_names):
        ax1.bar(
            np.arange(len(tasks))
            + bar_width * (load_idx - len(load_idx_names) / 2 + 0.5),
            np.mean(accs[load_idx], axis=-1),
            bar_width,
            # color=load_colors[load_idx],
            label=load_idx_names[load_idx],
        )

    ax1.set_xticks(np.arange(len(tasks)))
    ax1.set_xticklabels(
        [task_names[task] for task in tasks], rotation=45, ha="right", fontsize=36
    )

    ax1.set_ylim((0.4, 1.2))
    ax1.set_yticks((0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    ax1.set_yticklabels((0.5, None, None, None, None, 1.0), fontsize=36)
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=36)

    for it in range(0, len(tasks), 2):
        ax1.axvline(it, color="grey", alpha=0.2, zorder=-1)

    # jetplot.breathe(ax=ax1)
    plt.tight_layout()
    savefig("./figures", "ngym_accs", "pdf")


"""
Plot the patterns in the FreeNet model for decision making task.
Parameters:
    - batch: input data
"""


def plot_norm_dm(net_type, db, batch, save_dir, save_name, task):
    assert task in ["ContextDecisionMaking-v0"]
    plt.clf()
    plt.rcParams["font.family"] = "DejaVu Sans"
    n_batch = 2
    if net_type in ("FreeNet", "HPN"):
        M_hist = db["M"][:n_batch]  # shape: [B, T, Nh, Nx]
    elif net_type in ("HebbFF", "MPN"):
        raise NotImplementedError("plot norm not implemented for HebbFF/MPN")
    cue_time = (
        np.nonzero(batch[1][:n_batch, :])[:, :2].cpu().numpy()
    )  # when label is non-zero, it is a cue time
    # cue_time = cue_time[0:1, :]
    patterns = (
        M_hist[cue_time[:, 0], cue_time[:, 1], :, :]
        .squeeze()
        .reshape(-1, M_hist.shape[-1])
    )
    # cluster = cue_time[:, 0]
    cluster = np.arange(cue_time.shape[0])
    cluster = np.repeat(cluster, M_hist.shape[2])
    pca = PCA(n_components=2)
    pca.fit(patterns)
    patterns_pca = pca.transform(patterns)
    patterns_pca = patterns_pca + np.random.normal(0, 0.01, patterns_pca.shape)
    # for i in range(n_batch):
    #     plt.scatter(
    #         patterns_pca[cluster == i, 0],
    #         patterns_pca[cluster == i, 1],
    #         s=10,
    #     )
    # breakpoint()
    plt.scatter(
        patterns_pca[:, 0],
        patterns_pca[:, 1],
        s=10,
        c=cluster.flatten(),
        cmap="Set1",
        alpha=0.5,
        marker=".",
    )
    # plt.xlim(-3, 3)
    # plt.ylim(-3, 3)
    savefig(save_dir, save_name, "png")


def plot_norm_readysetgo(net_type, db, batch, raw_input, save_dir, save_name):
    plt.clf()
    plt.rcParams["font.family"] = "DejaVu Sans"
    n_batch = 1
    raw_input = raw_input[:n_batch]
    if net_type in ("FreeNet", "HPN"):
        M_hist = db["M"][:n_batch].cpu().numpy()  # shape: [B, T, Nhidden, Ninput]
    elif net_type in ("HebbFF", "MPN"):
        raise NotImplementedError("plot norm not implemented for HebbFF/MPN")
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
    n_batch = 1
    if net_type in ("FreeNet", "HPN"):
        M_hist = db["M"][:n_batch]  # shape: [B, T, Nh, Nx]
    elif net_type in ("HebbFF", "MPN"):
        raise NotImplementedError("plot pattern gif not implemented for HebbFF/MPN")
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
    logging.info("Saved gif to %s/%s.gif", save_dir, save_name)
    # plt.scatter(patterns_pca[:, 0], patterns_pca[:, 1], c=cluster.flatten(), cmap="viridis")
    # savefig(save_dir, save_name, "png")
