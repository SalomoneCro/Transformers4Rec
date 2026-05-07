import csv
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from behavior_cloning_train import (
    CONFIG as BC_CONFIG,
    BehaviorCloningBaseline,
    _build_loader as build_bc_loader,
    collect_eval_logits as collect_bc_eval_logits,
    popularity_ranking_from_train as bc_popularity_ranking_from_train,
    topk_metrics_from_fixed_ranking as metrics_from_fixed_ranking,
    topk_metrics_from_logits,
)
from decision_transformer_train import (
    CONFIG as DT_CONFIG,
    DecisionTransformer,
    collect_eval_logits as collect_dt_eval_logits,
    collect_eval_logits_manual_target_return,
    suggest_target_return,
)
from torch_runtime_utils import (
    configure_torch_runtime,
    dataloader_kwargs,
    load_torch_artifact,
    resolve_amp_dtype,
    resolve_device,
)
from trajectory_transformer_train import (
    CONFIG as TT_CONFIG,
    ScalarBinDecoder,
    TrajectoryBeamPlanner,
    TrajectoryTransformerTokenModel,
    collect_planner_action_scores,
    popularity_ranking_from_train_tokens,
    topk_metrics_from_scores,
)

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    "seed": 42,
    "device": "auto",  # "auto", "cpu", "cuda"
    "batch_size": 128,
    "topk": [5, 10],
    # None => usa data/processed/splits_seller_groups.json relativo al repo
    "splits_json_path": None,
    "output_dir": None,  # None => data/processed/model_comparison
    "models": ["Popularity", "BehaviorCloning", "DecisionTransformer", "TrajectoryTransformer"],
    # Para DT paper-style: condiciona todos los tests con un RTG fijo derivado
    # del p90 observado en train y escalado por dt_target_return_multiplier.
    "dt_eval_modes": ["manual_target_return"],  # "teacher_forced", "manual_target_return"
    "dt_manual_target_return": None,  # None => p90 sobre train * multiplier
    "dt_target_return_hint_quantile": 0.9,
    "dt_target_return_multiplier": 1.25,
    "dt_eval_max_steps_per_traj": None,
    # TT-planner alineado al regimen usado para seleccionar checkpoint en entrenamiento.
    "tt_planner_horizon_transitions": 2,
    "tt_planner_beam_width": int(TT_CONFIG["planner_beam_width"]),
    "tt_planner_expand_candidates_per_beam": int(TT_CONFIG["planner_expand_candidates_per_beam"]),
    "tt_planner_value_weight": float(TT_CONFIG["planner_value_weight"]),
    "tt_planner_logprob_weight": float(TT_CONFIG["planner_logprob_weight"]),
    "tt_planner_eval_action_candidates": int(TT_CONFIG["checkpoint_selection_planner_action_candidates"]),
    "tt_planner_eval_max_trajectories": int(TT_CONFIG["checkpoint_selection_planner_max_trajectories"]),
    "tt_planner_eval_max_steps_per_traj": int(TT_CONFIG["checkpoint_selection_planner_max_steps_per_traj"]),
    "loader_num_workers": None,
    "loader_pin_memory": None,
    "loader_persistent_workers": True,
    "loader_prefetch_factor": 4,
    "amp_enabled": True,
    "amp_dtype": "auto",
    "allow_tf32": True,
    "cudnn_benchmark": True,
    "matmul_precision": "high",
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _project_paths() -> Dict[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    models_dir = os.path.join(project_root, "models")
    output_dir = str(CONFIG["output_dir"] or os.path.join(processed_dir, "model_comparison"))
    splits_json_path = str(CONFIG["splits_json_path"] or os.path.join(processed_dir, "splits_seller_groups.json"))
    return {
        "project_root": project_root,
        "processed_dir": processed_dir,
        "models_dir": models_dir,
        "output_dir": output_dir,
        "splits_json_path": splits_json_path,
        "bc_model": os.path.join(models_dir, "modelo_baseline_bc.pth"),
        "dt_model": os.path.join(models_dir, "modelo_decision_transformer.pth"),
        "tt_model": os.path.join(models_dir, "modelo_trajectory_transformer_tokens.pth"),
        "tt_discretizer": os.path.join(processed_dir, "tt_discretizer.pt"),
    }


def _load_split_names(splits_json_path: str) -> Tuple[str, str, List[str]]:
    if not os.path.exists(splits_json_path):
        raise FileNotFoundError(f"No existe el split maestro: {splits_json_path}")
    with open(splits_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    indices = payload.get("indices", {})
    for required in ("train", "val"):
        if required not in indices:
            raise KeyError(f"Falta split requerido en {splits_json_path}: {required}")
    test_splits = [str(name) for name in indices if str(name).startswith("test")]
    if not test_splits:
        raise KeyError(f"No hay splits test_* en {splits_json_path}")
    return "train", "val", test_splits


def _require_file(path: str, hint: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe {path}. {hint}")


def _tensor_group_path(processed_dir: str, split_name: str) -> str:
    if split_name in {"train", "val"}:
        return os.path.join(processed_dir, f"tensor_dataset_group_{split_name}.pt")
    return os.path.join(processed_dir, f"tensor_dataset_group_{split_name}.pt")


def _dt_path(processed_dir: str, split_name: str) -> str:
    return os.path.join(processed_dir, f"dt_dataset_{split_name}.pt")


def _tt_path(processed_dir: str, split_name: str) -> str:
    return os.path.join(processed_dir, f"tt_dataset_{split_name}.pt")


def _format_split_label(split_name: str) -> str:
    return split_name.removeprefix("test_")


def _metric_row(
    model: str,
    split_name: str,
    metrics: Dict[str, float],
    topk: Sequence[int],
    num_eval_samples: int,
    eval_mode: str = "default",
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "test_split": _format_split_label(split_name),
        "split_artifact": split_name,
        "model": model,
        "eval_mode": eval_mode,
        "num_eval_samples": int(num_eval_samples),
        "MRR": float(metrics["MRR"]),
    }
    for k in topk:
        row[f"HR@{k}"] = float(metrics[f"HR@{k}"])
        row[f"NDCG@{k}"] = float(metrics[f"NDCG@{k}"])
    return row


def _write_csv(path: str, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_outputs(output_dir: str, rows: List[Dict[str, object]], topk: Sequence[int]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    metric_names = [f"HR@{k}" for k in topk] + [f"NDCG@{k}" for k in topk] + ["MRR"]
    long_fields = ["test_split", "split_artifact", "model", "eval_mode", "num_eval_samples"] + metric_names

    long_path = os.path.join(output_dir, "model_comparison_long.csv")
    _write_csv(long_path, rows, long_fields)

    split_names = []
    model_names = []
    for row in rows:
        if str(row["test_split"]) not in split_names:
            split_names.append(str(row["test_split"]))
        model_label = str(row["model"])
        if str(row["eval_mode"]) != "default":
            model_label = f"{model_label}__{row['eval_mode']}"
        if model_label not in model_names:
            model_names.append(model_label)

    for split_name in split_names:
        split_rows = [r for r in rows if str(r["test_split"]) == split_name]
        out_rows = []
        for row in split_rows:
            model_label = str(row["model"])
            if str(row["eval_mode"]) != "default":
                model_label = f"{model_label}__{row['eval_mode']}"
            out = {"model": model_label, "num_eval_samples": row["num_eval_samples"]}
            for metric_name in metric_names:
                out[metric_name] = row[metric_name]
            out_rows.append(out)
        _write_csv(
            os.path.join(output_dir, f"comparison_{split_name}.csv"),
            out_rows,
            ["model", "num_eval_samples"] + metric_names,
        )

    for metric_name in metric_names:
        out_rows = []
        for model_name in model_names:
            out = {"model": model_name}
            for split_name in split_names:
                match = None
                for row in rows:
                    row_label = str(row["model"])
                    if str(row["eval_mode"]) != "default":
                        row_label = f"{row_label}__{row['eval_mode']}"
                    if row_label == model_name and str(row["test_split"]) == split_name:
                        match = row
                        break
                out[split_name] = "" if match is None else match[metric_name]
            out_rows.append(out)
        safe_metric = metric_name.replace("@", "_at_")
        _write_csv(
            os.path.join(output_dir, f"comparison_metric_{safe_metric}.csv"),
            out_rows,
            ["model"] + split_names,
        )

    manifest = {
        "long_csv": long_path,
        "by_split_csvs": [os.path.join(output_dir, f"comparison_{name}.csv") for name in split_names],
        "by_metric_csvs": [
            os.path.join(output_dir, f"comparison_metric_{name.replace('@', '_at_')}.csv")
            for name in metric_names
        ],
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)


def _latency_row(
    model: str,
    split_name: str,
    latency_seconds: float,
    num_eval_samples: int,
    eval_mode: str = "default",
) -> Dict[str, object]:
    latency_seconds = float(max(0.0, latency_seconds))
    n = int(max(0, num_eval_samples))
    return {
        "model": model,
        "eval_mode": eval_mode,
        "test_split": _format_split_label(split_name),
        "split_artifact": split_name,
        "num_eval_samples": n,
        "latency_seconds": latency_seconds,
        "latency_ms_per_sample": (1000.0 * latency_seconds / n) if n > 0 else 0.0,
    }


def _write_latency_outputs(output_dir: str, latency_rows: List[Dict[str, object]]) -> None:
    if not latency_rows:
        return

    os.makedirs(output_dir, exist_ok=True)
    long_path = os.path.join(output_dir, "model_latency_long.csv")
    long_fields = [
        "model",
        "eval_mode",
        "test_split",
        "split_artifact",
        "num_eval_samples",
        "latency_seconds",
        "latency_ms_per_sample",
    ]
    _write_csv(long_path, latency_rows, long_fields)

    totals: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in latency_rows:
        key = (str(row["model"]), str(row["eval_mode"]))
        if key not in totals:
            totals[key] = {"seconds": 0.0, "samples": 0.0}
        totals[key]["seconds"] += float(row["latency_seconds"])
        totals[key]["samples"] += float(row["num_eval_samples"])

    totals_rows: List[Dict[str, object]] = []
    for (model, eval_mode), agg in totals.items():
        samples = int(agg["samples"])
        seconds = float(agg["seconds"])
        totals_rows.append(
            {
                "model": model,
                "eval_mode": eval_mode,
                "num_eval_samples": samples,
                "latency_seconds_total": seconds,
                "latency_ms_per_sample": (1000.0 * seconds / samples) if samples > 0 else 0.0,
            }
        )
    totals_rows.sort(key=lambda row: (str(row["model"]), str(row["eval_mode"])))
    totals_path = os.path.join(output_dir, "model_latency_totals.csv")
    _write_csv(
        totals_path,
        totals_rows,
        ["model", "eval_mode", "num_eval_samples", "latency_seconds_total", "latency_ms_per_sample"],
    )

    # Extiende el manifest principal para incluir artefactos de latencia.
    manifest_path = os.path.join(output_dir, "manifest.json")
    manifest_payload: Dict[str, object] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_payload = json.load(f)
    manifest_payload["latency_long_csv"] = long_path
    manifest_payload["latency_totals_csv"] = totals_path
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, ensure_ascii=True, indent=2)

    print("\n=== Latencia de testeo por modelo ===")
    for row in totals_rows:
        label = str(row["model"])
        if str(row["eval_mode"]) != "default":
            label = f"{label} ({row['eval_mode']})"
        print(
            f"{label} | n={row['num_eval_samples']} | "
            f"total_s={float(row['latency_seconds_total']):.2f} | "
            f"ms/sample={float(row['latency_ms_per_sample']):.2f}"
        )


@torch.no_grad()
def evaluate_popularity_and_bc(
    rows: List[Dict[str, object]],
    latency_rows: List[Dict[str, object]],
    processed_dir: str,
    model_path: str,
    train_split_name: str,
    test_split_names: Sequence[str],
    topk: Sequence[int],
    batch_size: int,
    device: torch.device,
    map_location,
) -> None:
    train_path = _tensor_group_path(processed_dir, train_split_name)
    _require_file(train_path, "Ejecuta src/data/generate_seller_group_splits.py.")
    _require_file(model_path, "Ejecuta src/models/behavior_cloning_train.py o reentrena BC sobre splits group.")

    train_data = load_torch_artifact(train_path, map_location=map_location)
    input_dim = int(train_data["state_dim"])
    output_dim = int(train_data["act_dim"])
    train_loader = build_bc_loader(train_data, batch_size=batch_size, shuffle=False)

    popularity_rank = bc_popularity_ranking_from_train(train_loader, input_dim, output_dim)

    bc_model = BehaviorCloningBaseline(
        input_dim=input_dim,
        hidden_dim=int(BC_CONFIG["hidden_dim"]),
        output_dim=output_dim,
    ).to(device)
    bc_state = load_torch_artifact(model_path, map_location=map_location)
    bc_model.load_state_dict(bc_state)
    bc_model.eval()

    for split_name in test_split_names:
        print(f"Evaluando Popularity/BC en {split_name}...", flush=True)
        test_path = _tensor_group_path(processed_dir, split_name)
        _require_file(test_path, "Ejecuta src/data/generate_seller_group_splits.py.")
        test_data = load_torch_artifact(test_path, map_location=map_location)
        test_loader = build_bc_loader(test_data, batch_size=batch_size, shuffle=False)
        t0 = time.perf_counter()
        bc_logits, targets = collect_bc_eval_logits(bc_model, test_loader, input_dim, device)
        bc_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        pop_metrics = metrics_from_fixed_ranking(popularity_rank, targets, topk)
        pop_seconds = time.perf_counter() - t0
        bc_metrics = topk_metrics_from_logits(bc_logits, targets, topk)
        n_eval = int(targets.numel())
        rows.append(_metric_row("Popularity", split_name, pop_metrics, topk, int(targets.numel())))
        rows.append(_metric_row("BehaviorCloning", split_name, bc_metrics, topk, int(targets.numel())))
        latency_rows.append(_latency_row("Popularity", split_name, pop_seconds, n_eval))
        latency_rows.append(_latency_row("BehaviorCloning", split_name, bc_seconds, n_eval))


@torch.no_grad()
def evaluate_dt(
    rows: List[Dict[str, object]],
    latency_rows: List[Dict[str, object]],
    processed_dir: str,
    model_path: str,
    train_split_name: str,
    val_split_name: str,
    test_split_names: Sequence[str],
    topk: Sequence[int],
    batch_size: int,
    device: torch.device,
    loader_extra_kwargs: Dict,
    amp_dtype: Optional[torch.dtype],
    map_location,
) -> None:
    _require_file(model_path, "Ejecuta src/models/decision_transformer_train.py.")
    train_data = load_torch_artifact(_dt_path(processed_dir, train_split_name), map_location=map_location)
    val_data = load_torch_artifact(_dt_path(processed_dir, val_split_name), map_location=map_location)
    test_splits = {
        split_name: load_torch_artifact(_dt_path(processed_dir, split_name), map_location=map_location)
        for split_name in test_split_names
    }

    state_dim = int(train_data["state_dim"])
    act_dim = int(train_data["act_dim"])
    max_timestep = max(
        int(train_data["max_timestep"]),
        int(val_data["max_timestep"]),
        max(int(data["max_timestep"]) for data in test_splits.values()),
    )
    context_len = int(DT_CONFIG["max_context_len"])
    model = DecisionTransformer(
        state_dim=state_dim,
        act_dim=act_dim,
        d_model=int(DT_CONFIG["d_model"]),
        num_layers=int(DT_CONFIG["num_layers"]),
        num_heads=int(DT_CONFIG["num_heads"]),
        dropout=float(DT_CONFIG["dropout"]),
        max_context_len=context_len,
        max_timestep=max_timestep,
    ).to(device)
    model.load_state_dict(load_torch_artifact(model_path, map_location=map_location))
    model.eval()

    eval_modes = [str(mode).strip().lower() for mode in CONFIG["dt_eval_modes"]]
    valid_modes = {"teacher_forced", "manual_target_return"}
    invalid = [mode for mode in eval_modes if mode not in valid_modes]
    if invalid:
        raise ValueError(f"dt_eval_modes invalidos: {invalid}. Usa {sorted(valid_modes)}.")

    configured_target_return = CONFIG["dt_manual_target_return"]
    if configured_target_return is None:
        target_return_base = suggest_target_return(
            train_data,
            quantile=float(CONFIG["dt_target_return_hint_quantile"]),
        )
        manual_target_return = target_return_base * float(CONFIG["dt_target_return_multiplier"])
    else:
        target_return_base = float(configured_target_return)
        manual_target_return = target_return_base

    if "manual_target_return" in eval_modes:
        print(
            "DT manual_target_return -> "
            f"base_p{int(float(CONFIG['dt_target_return_hint_quantile']) * 100)}_train={target_return_base:.4f} | "
            f"multiplier={float(CONFIG['dt_target_return_multiplier']):.4f} | "
            f"used_for_all_tests={manual_target_return:.4f}",
            flush=True,
        )

    for split_name, test_data in test_splits.items():
        if "teacher_forced" in eval_modes:
            print(f"Evaluando DecisionTransformer teacher_forced en {split_name}...", flush=True)
            t0 = time.perf_counter()
            logits, targets = collect_dt_eval_logits(
                model=model,
                split_data=test_data,
                device=device,
                context_len=context_len,
                batch_size=batch_size,
                max_steps_per_traj=CONFIG["dt_eval_max_steps_per_traj"],
                loader_extra_kwargs=loader_extra_kwargs,
                amp_dtype=amp_dtype,
            )
            seconds = time.perf_counter() - t0
            metrics = topk_metrics_from_logits(logits, targets, topk)
            n_eval = int(targets.numel())
            rows.append(
                _metric_row(
                    "DecisionTransformer",
                    split_name,
                    metrics,
                    topk,
                    int(targets.numel()),
                    eval_mode="teacher_forced" if len(eval_modes) > 1 else "default",
                )
            )
            latency_rows.append(
                _latency_row(
                    "DecisionTransformer",
                    split_name,
                    seconds,
                    n_eval,
                    eval_mode="teacher_forced" if len(eval_modes) > 1 else "default",
                )
            )

        if "manual_target_return" in eval_modes:
            print(f"Evaluando DecisionTransformer manual_target_return en {split_name}...", flush=True)
            t0 = time.perf_counter()
            logits, targets = collect_eval_logits_manual_target_return(
                model=model,
                split_data=test_data,
                device=device,
                context_len=context_len,
                batch_size=batch_size,
                initial_target_return=float(manual_target_return),
                max_steps_per_traj=CONFIG["dt_eval_max_steps_per_traj"],
                loader_extra_kwargs=loader_extra_kwargs,
                amp_dtype=amp_dtype,
            )
            seconds = time.perf_counter() - t0
            metrics = topk_metrics_from_logits(logits, targets, topk)
            n_eval = int(targets.numel())
            rows.append(
                _metric_row(
                    "DecisionTransformer",
                    split_name,
                    metrics,
                    topk,
                    int(targets.numel()),
                    eval_mode="manual_target_return",
                )
            )
            latency_rows.append(
                _latency_row(
                    "DecisionTransformer",
                    split_name,
                    seconds,
                    n_eval,
                    eval_mode="manual_target_return",
                )
            )


def _load_tt_model(
    checkpoint_path: str,
    device: torch.device,
    map_location,
) -> Tuple[TrajectoryTransformerTokenModel, Dict]:
    checkpoint = load_torch_artifact(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"{checkpoint_path} no parece ser el checkpoint token-level de TT. "
            "Usa models/modelo_trajectory_transformer_tokens.pth."
        )
    model_cfg = checkpoint.get("config", {})
    model = TrajectoryTransformerTokenModel(
        vocab_size=int(checkpoint["model_vocab_size"]),
        d_model=int(model_cfg.get("d_model", 256)),
        num_layers=int(model_cfg.get("num_layers", 4)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        block_size=int(checkpoint["block_size"]),
        pad_token_id=int(checkpoint["pad_token_id"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def evaluate_tt(
    rows: List[Dict[str, object]],
    latency_rows: List[Dict[str, object]],
    processed_dir: str,
    model_path: str,
    discretizer_path: str,
    train_split_name: str,
    test_split_names: Sequence[str],
    topk: Sequence[int],
    device: torch.device,
    map_location,
) -> None:
    _require_file(model_path, "Ejecuta src/models/trajectory_transformer_train.py.")
    _require_file(discretizer_path, "Ejecuta src/data/build_tt_dataset.py.")
    model, checkpoint = _load_tt_model(model_path, device=device, map_location=map_location)
    discretizer_data = load_torch_artifact(discretizer_path, map_location=map_location)
    train_data = load_torch_artifact(_tt_path(processed_dir, train_split_name), map_location=map_location)

    transition_dim = int(checkpoint["transition_dim"])
    num_bins = int(checkpoint["num_bins"])
    action_dim = int(checkpoint["action_dim"])
    action_position = int(checkpoint["action_position"])
    reward_position = int(checkpoint["reward_position"])
    value_position = int(checkpoint["value_position"])

    planner = TrajectoryBeamPlanner(
        model=model,
        device=device,
        num_bins=num_bins,
        action_dim=action_dim,
        transition_dim=transition_dim,
        action_position=action_position,
        reward_position=reward_position,
        value_position=value_position,
        reward_decoder=ScalarBinDecoder(discretizer_data["reward_thresholds"]),
        value_decoder=ScalarBinDecoder(discretizer_data["value_thresholds"]),
        beam_width=int(CONFIG["tt_planner_beam_width"]),
        expand_candidates_per_beam=int(CONFIG["tt_planner_expand_candidates_per_beam"]),
        horizon_transitions=int(CONFIG["tt_planner_horizon_transitions"]),
        value_weight=float(CONFIG["tt_planner_value_weight"]),
        logprob_weight=float(CONFIG["tt_planner_logprob_weight"]),
    )
    popularity_rank = popularity_ranking_from_train_tokens(
        split_data=train_data,
        transition_dim=transition_dim,
        action_position=action_position,
        num_bins=num_bins,
        action_dim=action_dim,
    )

    for split_name in test_split_names:
        print(f"Evaluando TrajectoryTransformer planner en {split_name}...", flush=True)
        test_data = load_torch_artifact(_tt_path(processed_dir, split_name), map_location=map_location)
        t0 = time.perf_counter()
        scores, targets = collect_planner_action_scores(
            planner=planner,
            split_data=test_data,
            transition_dim=transition_dim,
            action_position=action_position,
            num_bins=num_bins,
            action_dim=action_dim,
            max_trajectories=CONFIG["tt_planner_eval_max_trajectories"],
            max_steps_per_traj=CONFIG["tt_planner_eval_max_steps_per_traj"],
            max_action_candidates=CONFIG["tt_planner_eval_action_candidates"],
        )
        seconds = time.perf_counter() - t0
        metrics = topk_metrics_from_scores(scores, targets, topk)
        rows.append(_metric_row("TrajectoryTransformer", split_name, metrics, topk, int(targets.numel())))
        latency_rows.append(_latency_row("TrajectoryTransformer", split_name, seconds, int(targets.numel())))

        # Sanity check only: this should match the Popularity row computed from tensor splits.
        _ = metrics_from_fixed_ranking(popularity_rank, targets, topk)


def print_summary(rows: Iterable[Dict[str, object]], topk: Sequence[int]) -> None:
    metric_cols = [f"HR@{k}" for k in topk] + [f"NDCG@{k}" for k in topk] + ["MRR"]
    print("\n=== Comparacion por split ===")
    for row in rows:
        model_label = str(row["model"])
        if str(row["eval_mode"]) != "default":
            model_label = f"{model_label} ({row['eval_mode']})"
        metrics = " | ".join([f"{m}={float(row[m]):.4f}" for m in metric_cols])
        print(
            f"[{row['test_split']}] {model_label} "
            f"n={row['num_eval_samples']} | {metrics}"
        )


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    paths = _project_paths()
    train_split_name, val_split_name, test_split_names = _load_split_names(paths["splits_json_path"])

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
    # Mantener los artefactos/datasets en CPU evita mezclar DataLoader multiprocessing
    # con tensores CUDA; las funciones de evaluacion mueven cada batch al device.
    map_location = torch.device("cpu")
    topk = [int(k) for k in CONFIG["topk"]]
    batch_size = int(CONFIG["batch_size"])
    requested_models = {str(name).strip().lower() for name in CONFIG["models"]}

    print(f"Device: {device} | amp_dtype={amp_dtype} | loader={loader_extra_kwargs}")
    print(f"Split maestro: {paths['splits_json_path']}")
    print("Tests:", ", ".join(test_split_names))
    print(
        "TT planner config -> "
        f"horizon={int(CONFIG['tt_planner_horizon_transitions'])}, "
        f"beam={int(CONFIG['tt_planner_beam_width'])}, "
        f"expand={int(CONFIG['tt_planner_expand_candidates_per_beam'])}, "
        f"max_action_candidates={CONFIG['tt_planner_eval_action_candidates']}, "
        f"max_trajectories={CONFIG['tt_planner_eval_max_trajectories']}, "
        f"max_steps_per_traj={CONFIG['tt_planner_eval_max_steps_per_traj']}",
        flush=True,
    )

    rows: List[Dict[str, object]] = []
    latency_rows: List[Dict[str, object]] = []
    needs_bc_family = bool({"popularity", "behaviorcloning", "behavior_cloning"} & requested_models)
    if needs_bc_family:
        evaluate_popularity_and_bc(
            rows=rows,
            latency_rows=latency_rows,
            processed_dir=paths["processed_dir"],
            model_path=paths["bc_model"],
            train_split_name=train_split_name,
            test_split_names=test_split_names,
            topk=topk,
            batch_size=batch_size,
            device=device,
            map_location=map_location,
        )

    if "decisiontransformer" in requested_models or "decision_transformer" in requested_models:
        evaluate_dt(
            rows=rows,
            latency_rows=latency_rows,
            processed_dir=paths["processed_dir"],
            model_path=paths["dt_model"],
            train_split_name=train_split_name,
            val_split_name=val_split_name,
            test_split_names=test_split_names,
            topk=topk,
            batch_size=batch_size,
            device=device,
            loader_extra_kwargs=loader_extra_kwargs,
            amp_dtype=amp_dtype,
            map_location=map_location,
        )

    if "trajectorytransformer" in requested_models or "trajectory_transformer" in requested_models:
        evaluate_tt(
            rows=rows,
            latency_rows=latency_rows,
            processed_dir=paths["processed_dir"],
            model_path=paths["tt_model"],
            discretizer_path=paths["tt_discretizer"],
            train_split_name=train_split_name,
            test_split_names=test_split_names,
            topk=topk,
            device=device,
            map_location=map_location,
        )

    model_order = {
        "Popularity": 0,
        "BehaviorCloning": 1,
        "DecisionTransformer": 2,
        "TrajectoryTransformer": 3,
    }
    split_order = {name: idx for idx, name in enumerate(test_split_names)}
    rows.sort(
        key=lambda row: (
            split_order.get(str(row["split_artifact"]), 999),
            model_order.get(str(row["model"]), 999),
            str(row["eval_mode"]),
        )
    )
    _write_outputs(paths["output_dir"], rows, topk)
    _write_latency_outputs(paths["output_dir"], latency_rows)
    print_summary(rows, topk)
    print(f"\nCSV listos en: {paths['output_dir']}")


if __name__ == "__main__":
    main()
