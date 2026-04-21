import csv
import itertools
import json
import os
import random
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from decision_transformer_train import (
    DecisionTransformer,
    DecisionTransformerWindowDataset,
    collect_eval_logits as dt_collect_eval_logits,
    topk_metrics_from_logits as dt_topk_metrics_from_logits,
    train_one_epoch as dt_train_one_epoch,
)
from trajectory_transformer_train import (
    ScalarBinDecoder,
    TokenWindowDataset,
    TrajectoryBeamPlanner,
    TrajectoryTransformerTokenModel,
    collect_planner_action_scores,
    run_epoch as tt_run_epoch,
    topk_metrics_from_scores as tt_topk_metrics_from_scores,
)
from torch_runtime_utils import (
    configure_torch_runtime,
    dataloader_kwargs,
    load_torch_artifact,
    make_grad_scaler,
    resolve_amp_dtype,
    resolve_device,
)

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    # "tt", "dt" o ambos: ["tt", "dt"]
    "models_to_run": ["tt", "dt"],
    "seed": 42,
    "device": "auto",  # "auto", "cpu", "cuda"
    "save_dir": None,  # None => usa data/processed/grid_search relativo al repo
    "max_trials_per_model": None,  # None = todos los combos
    "training": {
        "epochs": 20,
        "grad_clip_norm": 1.0,
        "early_stopping_patience": 5,
        "early_stopping_min_delta": 1e-4,
    },
    # Seleccion de checkpoint (early stopping siempre por val_loss)
    "checkpoint_selection_metric_dt": "val_mrr",  # "val_mrr", "val_ndcg", "val_hr", "val_loss"
    "checkpoint_selection_metric_tt": "val_planner_mrr",  # "val_planner_mrr", "val_planner_ndcg", "val_planner_hr", "val_action_token_acc", "val_loss"
    "checkpoint_selection_k": 10,
    "checkpoint_selection_eval_every_n_epochs_tt": 1,
    # Limites para metricas planner en val (durante grid)
    "tt_ckpt_planner_max_trajectories": 30,
    "tt_ckpt_planner_max_steps_per_traj": 5,
    "tt_ckpt_planner_action_candidates": 12,
    # Configuracion planner para test TT
    "tt_test_planner_enabled": True,
    "tt_test_planner_horizon_transitions": 3,
    "tt_test_planner_beam_width": 8,
    "tt_test_planner_expand_candidates_per_beam": 8,
    "tt_test_planner_value_weight": 1.0,
    "tt_test_planner_logprob_weight": 1e-2,
    "tt_test_planner_action_candidates": None,  # int o None
    "tt_test_planner_max_trajectories": 150,
    "tt_test_planner_max_steps_per_traj": 20,
    "tt_topk": [5, 10],
    "dt_topk": [5, 10],
    "dt_eval_max_steps_per_traj": None,  # int o None
    "loader_num_workers": None,  # None => auto
    "loader_pin_memory": None,  # None => True en cuda
    "loader_persistent_workers": True,
    "loader_prefetch_factor": 4,
    "amp_enabled": True,
    "amp_dtype": "auto",  # "auto", "bfloat16", "float16", "none"
    "allow_tf32": True,
    "cudnn_benchmark": True,
    "matmul_precision": "high",
    # Espacios de busqueda separados por modelo
    "search_space_dt": {
        "lr": {"type": "numeric", "min": 1e-4, "max": 1e-3, "steps": 3, "dtype": "float"},
        "weight_decay": {"type": "categorical", "values": [1e-3, 1e-4]},
        "d_model": {"type": "categorical", "values": [128]},
        "num_layers": {"type": "categorical", "values": [3, 4]},
        "num_heads": {"type": "categorical", "values": [2, 4]},
        "dropout": {"type": "categorical", "values": [0.1, 0.2]},
        "batch_size": {"type": "categorical", "values": [128]},
        "max_context_len": {"type": "categorical", "values": [10, 20]},
    },
    "search_space_tt": {
        "lr": {"type": "numeric", "min": 1e-4, "max": 1e-3, "steps": 3, "dtype": "float"},
        "weight_decay": {"type": "categorical", "values": [1e-3, 1e-4]},
        "d_model": {"type": "categorical", "values": [128, 256]},
        "num_layers": {"type": "categorical", "values": [3, 4]},
        "num_heads": {"type": "categorical", "values": [2, 4]},
        "dropout": {"type": "categorical", "values": [0.1, 0.2]},
        "batch_size": {"type": "categorical", "values": [64, 128]},
        "context_transitions": {"type": "categorical", "values": [10, 20]},
        "window_stride_transitions": {"type": "categorical", "values": [5, 10]},
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
def _resolve_paths() -> Dict[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    save_dir = str(CONFIG["save_dir"] or os.path.join(processed_dir, "grid_search"))
    return {
        "dt_train": os.path.join(processed_dir, "dt_dataset_train.pt"),
        "dt_val": os.path.join(processed_dir, "dt_dataset_val.pt"),
        "dt_test": os.path.join(processed_dir, "dt_dataset_test.pt"),
        "tt_train": os.path.join(processed_dir, "tt_dataset_train.pt"),
        "tt_val": os.path.join(processed_dir, "tt_dataset_val.pt"),
        "tt_test": os.path.join(processed_dir, "tt_dataset_test.pt"),
        "tt_discretizer": os.path.join(processed_dir, "tt_discretizer.pt"),
        "save_dir": save_dir,
    }


def _load_tensor(path: str, error_hint: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe: {path}. {error_hint}")
    return load_torch_artifact(path)


def values_from_spec(spec: Dict) -> List:
    stype = spec["type"]
    if stype == "categorical":
        return list(spec["values"])
    if stype == "numeric":
        vmin = spec["min"]
        vmax = spec["max"]
        steps = int(spec["steps"])
        dtype = spec.get("dtype", "float")
        vals = [vmin] if steps <= 1 else np.linspace(vmin, vmax, num=steps).tolist()
        if dtype == "int":
            vals = [int(round(v)) for v in vals]
            dedup = []
            for v in vals:
                if v not in dedup:
                    dedup.append(v)
            vals = dedup
        return vals
    raise ValueError(f"Tipo de spec no soportado: {stype}")


def build_grid(search_space: Dict[str, Dict]) -> List[Dict]:
    keys = list(search_space.keys())
    values_lists = [values_from_spec(search_space[k]) for k in keys]
    combos = []
    for values in itertools.product(*values_lists):
        combos.append({k: v for k, v in zip(keys, values)})
    return combos


def is_valid_hyperparam_combo(hp: Dict) -> Tuple[bool, str]:
    d_model = int(hp["d_model"])
    num_heads = int(hp["num_heads"])
    if d_model % num_heads != 0:
        return False, "d_model debe ser divisible por num_heads"
    return True, ""


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_results_csv(results: List[Dict], out_csv: str) -> None:
    if not results:
        return
    fieldnames = sorted(set().union(*(r.keys() for r in results)))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def best_per_model(results: List[Dict]) -> Dict[str, Dict]:
    by_model: Dict[str, List[Dict]] = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    out: Dict[str, Dict] = {}
    for model, rows in by_model.items():
        rows_sorted = sorted(rows, key=lambda x: x["optimization_score"], reverse=True)
        out[model] = rows_sorted[0]
    return out


def dt_checkpoint_score(metric_name: str, val_loss: float, val_metrics: Dict[str, float], k: int) -> float:
    metric = str(metric_name).strip().lower()
    if metric == "val_loss":
        return -float(val_loss)
    if metric == "val_mrr":
        return float(val_metrics["MRR"])
    if metric == "val_ndcg":
        return float(val_metrics[f"NDCG@{k}"])
    if metric == "val_hr":
        return float(val_metrics[f"HR@{k}"])
    raise ValueError(f"checkpoint_selection_metric_dt no valido: {metric_name}")


def run_trial_dt(
    hp: Dict,
    train_data: Dict,
    val_data: Dict,
    test_data: Dict,
    device: torch.device,
    training_cfg: Dict,
    loader_extra_kwargs: Dict,
    amp_dtype: Optional[torch.dtype],
) -> Dict:
    batch_size = int(hp["batch_size"])
    topk = [int(k) for k in CONFIG["dt_topk"]]
    ckpt_k = int(CONFIG["checkpoint_selection_k"])
    val_metric_ks = sorted(set(topk + [ckpt_k]))
    checkpoint_metric_name = str(CONFIG["checkpoint_selection_metric_dt"]).strip().lower()

    state_dim = int(train_data["state_dim"])
    act_dim = int(train_data["act_dim"])
    context_len = int(hp["max_context_len"])
    max_timestep = max(
        int(train_data["max_timestep"]),
        int(val_data["max_timestep"]),
        int(test_data["max_timestep"]),
    )
    train_loader = DataLoader(
        DecisionTransformerWindowDataset(
            split_data=train_data,
            context_len=context_len,
        ),
        batch_size=batch_size,
        shuffle=True,
        **loader_extra_kwargs,
    )
    model = DecisionTransformer(
        state_dim=state_dim,
        act_dim=act_dim,
        d_model=int(hp["d_model"]),
        num_layers=int(hp["num_layers"]),
        num_heads=int(hp["num_heads"]),
        dropout=float(hp["dropout"]),
        max_context_len=context_len,
        max_timestep=max_timestep,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
    )
    scaler = make_grad_scaler(device, amp_dtype)
    criterion = nn.CrossEntropyLoss()
    epochs = int(training_cfg["epochs"])
    patience = int(training_cfg["early_stopping_patience"])
    min_delta = float(training_cfg["early_stopping_min_delta"])
    grad_clip_norm = float(training_cfg["grad_clip_norm"])

    best_val_loss = float("inf")
    best_val_loss_state = None
    best_checkpoint_state = None
    best_checkpoint_score = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    t0 = time.time()
    train_loss_last = float("nan")
    train_acc_last = float("nan")
    val_metrics_last = {f"HR@{k}": 0.0 for k in val_metric_ks}
    val_metrics_last.update({f"NDCG@{k}": 0.0 for k in val_metric_ks})
    val_metrics_last["MRR"] = 0.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = dt_train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip_norm=grad_clip_norm,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        train_loss_last = float(train_loss)
        train_acc_last = float(train_acc)

        val_logits, val_targets = dt_collect_eval_logits(
            model=model,
            split_data=val_data,
            device=device,
            context_len=context_len,
            batch_size=batch_size,
            max_steps_per_traj=CONFIG["dt_eval_max_steps_per_traj"],
            loader_extra_kwargs=loader_extra_kwargs,
            amp_dtype=amp_dtype,
        )
        if val_targets.numel() == 0 or (val_logits.numel() > 0 and not torch.isfinite(val_logits).all()):
            val_loss = float("inf")
            val_metrics = {f"HR@{k}": 0.0 for k in val_metric_ks}
            val_metrics.update({f"NDCG@{k}": 0.0 for k in val_metric_ks})
            val_metrics["MRR"] = 0.0
        else:
            val_loss = criterion(val_logits, val_targets).item()
            val_metrics = dt_topk_metrics_from_logits(val_logits, val_targets, val_metric_ks)
        val_metrics_last = val_metrics

        score = dt_checkpoint_score(checkpoint_metric_name, val_loss, val_metrics, ckpt_k)
        if score > best_checkpoint_score:
            best_checkpoint_score = score
            best_checkpoint_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_val_loss_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_checkpoint_state is not None:
        model.load_state_dict(best_checkpoint_state)
    elif best_val_loss_state is not None:
        model.load_state_dict(best_val_loss_state)

    test_logits, test_targets = dt_collect_eval_logits(
        model=model,
        split_data=test_data,
        device=device,
        context_len=context_len,
        batch_size=batch_size,
        max_steps_per_traj=CONFIG["dt_eval_max_steps_per_traj"],
        loader_extra_kwargs=loader_extra_kwargs,
        amp_dtype=amp_dtype,
    )
    test_metrics = dt_topk_metrics_from_logits(test_logits, test_targets, topk)
    elapsed = time.time() - t0

    result = {
        "model": "dt",
        "optimization_metric": checkpoint_metric_name,
        "optimization_score": float(best_checkpoint_score),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "train_loss_last": train_loss_last,
        "train_acc_last": train_acc_last,
        "val_MRR_last": float(val_metrics_last["MRR"]),
        f"val_NDCG@{ckpt_k}_last": float(val_metrics_last[f"NDCG@{ckpt_k}"]),
        f"val_HR@{ckpt_k}_last": float(val_metrics_last[f"HR@{ckpt_k}"]),
        "elapsed_sec": float(elapsed),
        "MRR": float(test_metrics["MRR"]),
    }
    for k in topk:
        result[f"HR@{k}"] = float(test_metrics[f"HR@{k}"])
        result[f"NDCG@{k}"] = float(test_metrics[f"NDCG@{k}"])
    result["hyperparams_json"] = json.dumps(hp, ensure_ascii=True)
    for k, v in hp.items():
        result[f"hp_{k}"] = v
    return result


def tt_checkpoint_score(
    metric_name: str,
    val_loss: float,
    val_action_token_acc: float,
    planner_metrics: Optional[Dict[str, float]],
    k: int,
) -> float:
    metric = str(metric_name).strip().lower()
    if metric == "val_loss":
        return -float(val_loss)
    if metric == "val_action_token_acc":
        return float(val_action_token_acc)
    if metric == "val_planner_mrr":
        return float("-inf") if planner_metrics is None else float(planner_metrics["MRR"])
    if metric == "val_planner_ndcg":
        return float("-inf") if planner_metrics is None else float(planner_metrics[f"NDCG@{k}"])
    if metric == "val_planner_hr":
        return float("-inf") if planner_metrics is None else float(planner_metrics[f"HR@{k}"])
    raise ValueError(f"checkpoint_selection_metric_tt no valido: {metric_name}")


def run_trial_tt(
    hp: Dict,
    train_data: Dict,
    val_data: Dict,
    test_data: Dict,
    discretizer_data: Dict,
    device: torch.device,
    training_cfg: Dict,
    loader_extra_kwargs: Dict,
    amp_dtype: Optional[torch.dtype],
) -> Dict:
    checkpoint_metric_name = str(CONFIG["checkpoint_selection_metric_tt"]).strip().lower()
    ckpt_k = int(CONFIG["checkpoint_selection_k"])
    planner_metric_ks = sorted(set([int(k) for k in CONFIG["tt_topk"]] + [ckpt_k]))
    eval_every = max(1, int(CONFIG["checkpoint_selection_eval_every_n_epochs_tt"]))
    needs_planner_ckpt = checkpoint_metric_name.startswith("val_planner_")

    transition_dim = int(train_data["transition_dim"])
    num_bins = int(train_data["num_bins"])
    action_dim = int(train_data["action_dim"])
    action_position = int(train_data["action_position"])
    reward_position = int(train_data["reward_position"])
    value_position = int(train_data["value_position"])
    stop_token_id = int(train_data["stop_token_id"])
    global_vocab_size = int(train_data.get("global_vocab_size", stop_token_id + 1))
    pad_token_id = global_vocab_size
    model_vocab_size = global_vocab_size + 1

    block_size = int(hp["context_transitions"]) * transition_dim
    stride_tokens = max(1, int(hp["window_stride_transitions"]) * transition_dim)
    batch_size = int(hp["batch_size"])

    train_dataset = TokenWindowDataset(
        split_data=train_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
    )
    val_dataset = TokenWindowDataset(
        split_data=val_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
    )
    test_dataset = TokenWindowDataset(
        split_data=test_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_extra_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **loader_extra_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **loader_extra_kwargs)

    model = TrajectoryTransformerTokenModel(
        vocab_size=model_vocab_size,
        d_model=int(hp["d_model"]),
        num_layers=int(hp["num_layers"]),
        num_heads=int(hp["num_heads"]),
        dropout=float(hp["dropout"]),
        block_size=block_size,
        pad_token_id=pad_token_id,
    ).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
    )
    scaler = make_grad_scaler(device, amp_dtype)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    epochs = int(training_cfg["epochs"])
    patience = int(training_cfg["early_stopping_patience"])
    min_delta = float(training_cfg["early_stopping_min_delta"])
    grad_clip_norm = float(training_cfg["grad_clip_norm"])

    best_val_loss = float("inf")
    best_val_loss_state = None
    best_checkpoint_state = None
    best_checkpoint_score = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    reward_decoder = ScalarBinDecoder(discretizer_data["reward_thresholds"])
    value_decoder = ScalarBinDecoder(discretizer_data["value_thresholds"])
    planner_for_ckpt = TrajectoryBeamPlanner(
        model=model,
        device=device,
        num_bins=num_bins,
        action_dim=action_dim,
        transition_dim=transition_dim,
        action_position=action_position,
        reward_position=reward_position,
        value_position=value_position,
        reward_decoder=reward_decoder,
        value_decoder=value_decoder,
        beam_width=int(CONFIG["tt_test_planner_beam_width"]),
        expand_candidates_per_beam=int(CONFIG["tt_test_planner_expand_candidates_per_beam"]),
        horizon_transitions=int(CONFIG["tt_test_planner_horizon_transitions"]),
        value_weight=float(CONFIG["tt_test_planner_value_weight"]),
        logprob_weight=float(CONFIG["tt_test_planner_logprob_weight"]),
    )

    t0 = time.time()
    train_loss_last = float("nan")
    train_token_acc_last = float("nan")
    train_action_token_acc_last = float("nan")
    val_loss_last = float("nan")
    val_action_token_acc_last = float("nan")
    planner_val_metrics_last: Optional[Dict[str, float]] = None

    for epoch in range(1, epochs + 1):
        train_loss, train_token_acc, train_action_token_acc = tt_run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip_norm=grad_clip_norm,
            num_bins=num_bins,
            action_position=action_position,
            action_dim=action_dim,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        train_loss_last = float(train_loss)
        train_token_acc_last = float(train_token_acc)
        train_action_token_acc_last = float(train_action_token_acc)

        with torch.no_grad():
            val_loss, _, val_action_token_acc = tt_run_epoch(
                model=model,
                loader=val_loader,
                optimizer=None,
                criterion=criterion,
                device=device,
                grad_clip_norm=grad_clip_norm,
                num_bins=num_bins,
                action_position=action_position,
                action_dim=action_dim,
                amp_dtype=amp_dtype,
            )
        val_loss_last = float(val_loss)
        val_action_token_acc_last = float(val_action_token_acc)

        planner_val_metrics: Optional[Dict[str, float]] = None
        if needs_planner_ckpt and (((epoch % eval_every) == 0) or (epoch == epochs)):
            val_scores, val_targets = collect_planner_action_scores(
                planner=planner_for_ckpt,
                split_data=val_data,
                transition_dim=transition_dim,
                action_position=action_position,
                num_bins=num_bins,
                action_dim=action_dim,
                max_trajectories=CONFIG["tt_ckpt_planner_max_trajectories"],
                max_steps_per_traj=CONFIG["tt_ckpt_planner_max_steps_per_traj"],
                max_action_candidates=CONFIG["tt_ckpt_planner_action_candidates"],
            )
            planner_val_metrics = tt_topk_metrics_from_scores(val_scores, val_targets, planner_metric_ks)
            planner_val_metrics_last = planner_val_metrics

        score = tt_checkpoint_score(
            metric_name=checkpoint_metric_name,
            val_loss=val_loss,
            val_action_token_acc=val_action_token_acc,
            planner_metrics=planner_val_metrics,
            k=ckpt_k,
        )
        if score > best_checkpoint_score:
            best_checkpoint_score = score
            best_checkpoint_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_val_loss_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_checkpoint_state is not None:
        model.load_state_dict(best_checkpoint_state)
    elif best_val_loss_state is not None:
        model.load_state_dict(best_val_loss_state)

    with torch.no_grad():
        test_loss, test_token_acc, test_action_token_acc = tt_run_epoch(
            model=model,
            loader=test_loader,
            optimizer=None,
            criterion=criterion,
            device=device,
            grad_clip_norm=grad_clip_norm,
            num_bins=num_bins,
            action_position=action_position,
            action_dim=action_dim,
            amp_dtype=amp_dtype,
        )

    topk = [int(k) for k in CONFIG["tt_topk"]]
    if bool(CONFIG["tt_test_planner_enabled"]):
        test_scores, test_targets = collect_planner_action_scores(
            planner=planner_for_ckpt,
            split_data=test_data,
            transition_dim=transition_dim,
            action_position=action_position,
            num_bins=num_bins,
            action_dim=action_dim,
            max_trajectories=CONFIG["tt_test_planner_max_trajectories"],
            max_steps_per_traj=CONFIG["tt_test_planner_max_steps_per_traj"],
            max_action_candidates=CONFIG["tt_test_planner_action_candidates"],
        )
        test_metrics = tt_topk_metrics_from_scores(test_scores, test_targets, topk)
    else:
        test_metrics = {f"HR@{k}": float("nan") for k in topk}
        test_metrics.update({f"NDCG@{k}": float("nan") for k in topk})
        test_metrics["MRR"] = float("nan")

    elapsed = time.time() - t0
    result = {
        "model": "tt",
        "optimization_metric": checkpoint_metric_name,
        "optimization_score": float(best_checkpoint_score),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "train_loss_last": train_loss_last,
        "train_token_acc_last": train_token_acc_last,
        "train_action_token_acc_last": train_action_token_acc_last,
        "val_loss_last": val_loss_last,
        "val_action_token_acc_last": val_action_token_acc_last,
        "val_planner_mrr_last": float("nan")
        if planner_val_metrics_last is None
        else float(planner_val_metrics_last["MRR"]),
        f"val_planner_ndcg@{ckpt_k}_last": float("nan")
        if planner_val_metrics_last is None
        else float(planner_val_metrics_last[f"NDCG@{ckpt_k}"]),
        f"val_planner_hr@{ckpt_k}_last": float("nan")
        if planner_val_metrics_last is None
        else float(planner_val_metrics_last[f"HR@{ckpt_k}"]),
        "elapsed_sec": float(elapsed),
        "test_token_loss": float(test_loss),
        "test_token_acc": float(test_token_acc),
        "test_action_token_acc": float(test_action_token_acc),
        "MRR": float(test_metrics["MRR"]),
    }
    for k in topk:
        result[f"HR@{k}"] = float(test_metrics[f"HR@{k}"])
        result[f"NDCG@{k}"] = float(test_metrics[f"NDCG@{k}"])
    result["hyperparams_json"] = json.dumps(hp, ensure_ascii=True)
    for k, v in hp.items():
        result[f"hp_{k}"] = v
    return result


def run_model_grid(
    model_name: str,
    grid: List[Dict],
    paths: Dict[str, str],
    device: torch.device,
    training_cfg: Dict,
    loader_extra_kwargs: Dict,
    amp_dtype: Optional[torch.dtype],
) -> List[Dict]:
    if model_name == "dt":
        train_data = _load_tensor(paths["dt_train"], "Ejecuta src/data/build_dt_dataset.py.")
        val_data = _load_tensor(paths["dt_val"], "Ejecuta src/data/build_dt_dataset.py.")
        test_data = _load_tensor(paths["dt_test"], "Ejecuta src/data/build_dt_dataset.py.")
    elif model_name == "tt":
        train_data = _load_tensor(paths["tt_train"], "Ejecuta src/data/build_tt_dataset.py.")
        val_data = _load_tensor(paths["tt_val"], "Ejecuta src/data/build_tt_dataset.py.")
        test_data = _load_tensor(paths["tt_test"], "Ejecuta src/data/build_tt_dataset.py.")
        discretizer_data = _load_tensor(paths["tt_discretizer"], "Ejecuta src/data/build_tt_dataset.py.")
    else:
        raise ValueError(f"Modelo no soportado: {model_name}")

    results: List[Dict] = []
    total = len(grid)
    print(f"\n=== Grid Search {model_name.upper()} ===")
    for idx, hp in enumerate(grid, start=1):
        pct = 100.0 * idx / max(1, total)
        print(f"[{model_name}] Trial {idx}/{total} ({pct:.2f}%) | hp={hp}")
        if model_name == "dt":
            result = run_trial_dt(
                hp=hp,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                device=device,
                training_cfg=training_cfg,
                loader_extra_kwargs=loader_extra_kwargs,
                amp_dtype=amp_dtype,
            )
        else:
            result = run_trial_tt(
                hp=hp,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                discretizer_data=discretizer_data,
                device=device,
                training_cfg=training_cfg,
                loader_extra_kwargs=loader_extra_kwargs,
                amp_dtype=amp_dtype,
            )
        results.append(result)
        print(
            f"  optimization_score={result['optimization_score']:.6f} | "
            f"best_val_loss={result['best_val_loss']:.4f} | "
            f"MRR={result['MRR']:.4f}"
        )
    return results


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    device = resolve_device(str(CONFIG["device"]))
    configure_torch_runtime(
        device=device,
        allow_tf32=bool(CONFIG["allow_tf32"]),
        cudnn_benchmark=bool(CONFIG["cudnn_benchmark"]),
        matmul_precision=str(CONFIG["matmul_precision"]),
    )
    amp_dtype = resolve_amp_dtype(
        device=device,
        amp_enabled=bool(CONFIG["amp_enabled"]),
        amp_dtype_cfg=str(CONFIG["amp_dtype"]),
    )
    loader_extra_kwargs = dataloader_kwargs(
        device=device,
        num_workers=CONFIG["loader_num_workers"],
        pin_memory=CONFIG["loader_pin_memory"],
        persistent_workers=bool(CONFIG["loader_persistent_workers"]),
        prefetch_factor=CONFIG["loader_prefetch_factor"],
    )
    print(f"Device: {device}")
    print(f"AMP dtype: {amp_dtype} | loader={loader_extra_kwargs}")

    paths = _resolve_paths()
    models_to_run = list(CONFIG["models_to_run"])
    for m in models_to_run:
        if m not in ("tt", "dt"):
            raise ValueError(f"Modelo invalido en models_to_run: {m}")

    grids: Dict[str, List[Dict]] = {
        "dt": build_grid(CONFIG["search_space_dt"]),
        "tt": build_grid(CONFIG["search_space_tt"]),
    }

    for model_name in models_to_run:
        valid_grid = []
        invalid_count = 0
        for hp in grids[model_name]:
            valid, _ = is_valid_hyperparam_combo(hp)
            if valid:
                valid_grid.append(hp)
            else:
                invalid_count += 1
        grids[model_name] = valid_grid
        print(
            f"Grid {model_name.upper()} -> total_valid={len(valid_grid)} "
            f"(invalidas descartadas={invalid_count})"
        )
        if not valid_grid:
            raise ValueError(f"No quedaron combinaciones validas para {model_name}.")

        max_trials = CONFIG["max_trials_per_model"]
        if isinstance(max_trials, int) and max_trials > 0:
            grids[model_name] = grids[model_name][:max_trials]
            print(f"Limitando {model_name.upper()} a {len(grids[model_name])} trials.")

    all_results: List[Dict] = []
    for model_name in models_to_run:
        model_results = run_model_grid(
            model_name=model_name,
            grid=grids[model_name],
            paths=paths,
            device=device,
            training_cfg=CONFIG["training"],
            loader_extra_kwargs=loader_extra_kwargs,
            amp_dtype=amp_dtype,
        )
        all_results.extend(model_results)

    ensure_dir(paths["save_dir"])
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(paths["save_dir"], f"grid_search_results_{ts}.csv")
    out_best = os.path.join(paths["save_dir"], f"grid_search_best_{ts}.json")
    save_results_csv(all_results, out_csv)

    best = best_per_model(all_results)
    payload = {
        "timestamp": ts,
        "models_to_run": models_to_run,
        "num_trials_total": len(all_results),
        "best_by_model": best,
    }
    with open(out_best, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)

    print("\nGrid search finalizado.")
    print(f"Resultados: {out_csv}")
    print(f"Mejores combinaciones: {out_best}")


if __name__ == "__main__":
    main()
