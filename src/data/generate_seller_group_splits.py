import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    "seed": 42,
    # None => usa paths relativos al repo
    "raw_csv_path": None,
    "tensor_path": None,
    "trajectory_path": None,
    "processed_dir": None,
    "id_col": "CUS_CUST_ID_SEL",
    "time_col": "SELLER_TIMESTAMP",
    "cluster_col": "CLUSTER_SELLER",
    "test_ratio_per_group": 0.20,
    # 0.1875 sobre el 80% remanente => 15% del total aprox.
    "val_ratio_within_remaining": 0.1875,
    "group_definitions": {
        "pro": ["MeliPro", "CrownJewels"],
        "new": ["Newbie", "Starter/Newbie"],
        "growth": ["Emerging", "Core"],
        "mostly": ["Stall", "Churn", "HobbySeller", "Seasonal", "NKOB", "unknown"],
    },
}


def _torch_load_compat(path: str):
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def _resolve_paths() -> Tuple[str, str, str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    processed_dir = str(CONFIG["processed_dir"] or os.path.join(project_root, "data", "processed"))
    raw_csv_path = str(CONFIG["raw_csv_path"] or os.path.join(project_root, "data", "raw", "202512_data_train_SC_GMV.csv"))
    tensor_path = str(CONFIG["tensor_path"] or os.path.join(processed_dir, "tensor_dataset.pt"))
    trajectory_path = str(CONFIG["trajectory_path"] or os.path.join(processed_dir, "trajectorys_df.csv"))
    return raw_csv_path, tensor_path, trajectory_path, processed_dir


def _load_tensor_dataset(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el dataset tensorizado: {path}. "
            "Primero ejecuta src/data/data_transform2torch.py."
        )
    return _torch_load_compat(path)


def _cluster_to_group_map(group_definitions: Dict[str, List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for group_name, cluster_values in group_definitions.items():
        for cluster_value in cluster_values:
            if cluster_value in out:
                raise ValueError(f"Cluster repetido en group_definitions: {cluster_value}")
            out[str(cluster_value)] = str(group_name)
    return out


def _load_seller_groups(
    raw_csv_path: str,
    id_col: str,
    time_col: str,
    cluster_col: str,
    group_definitions: Dict[str, List[str]],
) -> pd.DataFrame:
    usecols = [id_col, time_col, cluster_col]
    raw = pd.read_csv(raw_csv_path, usecols=usecols, low_memory=False)
    raw[cluster_col] = raw[cluster_col].fillna("unknown").astype(str)
    raw[time_col] = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
    raw = raw.sort_values([id_col, time_col], kind="mergesort")
    seller_first = raw.drop_duplicates(subset=[id_col], keep="first")[[id_col, cluster_col]].copy()

    cluster_to_group = _cluster_to_group_map(group_definitions)
    seller_first["seller_group"] = seller_first[cluster_col].map(cluster_to_group)

    missing = seller_first[seller_first["seller_group"].isna()][cluster_col].value_counts(dropna=False)
    if not missing.empty:
        raise ValueError(
            "Hay valores de CLUSTER_SELLER sin mapear en group_definitions: "
            f"{missing.to_dict()}"
        )
    return seller_first.rename(columns={cluster_col: "cluster_seller_raw"})


def _load_trajectory_assignments(
    trajectory_path: str,
    seller_groups: pd.DataFrame,
    id_col: str,
) -> pd.DataFrame:
    trajectories = pd.read_csv(trajectory_path, usecols=[id_col]).copy()
    trajectories["_row_id"] = np.arange(len(trajectories), dtype=np.int64)
    merged = trajectories.merge(seller_groups, on=id_col, how="left")

    missing = merged[merged["seller_group"].isna()]
    if not missing.empty:
        raise ValueError(
            f"Hay sellers en trajectorys_df.csv sin cluster/grupo asignado. "
            f"Cantidad: {len(missing)}"
        )
    return merged


def _sample_group_splits(
    assignments: pd.DataFrame,
    group_definitions: Dict[str, List[str]],
    test_ratio_per_group: float,
    val_ratio_within_remaining: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, int]]]:
    rng = np.random.default_rng(seed)
    split_indices: Dict[str, np.ndarray] = {}
    split_counts: Dict[str, Dict[str, int]] = {}

    pooled_train: List[np.ndarray] = []
    pooled_val: List[np.ndarray] = []

    for group_name in group_definitions:
        group_rows = assignments.loc[assignments["seller_group"] == group_name, "_row_id"].to_numpy(dtype=np.int64)
        group_rows = np.array(group_rows, copy=True)
        rng.shuffle(group_rows)

        total = int(len(group_rows))
        n_test = int(total * test_ratio_per_group)
        test_idx = np.sort(group_rows[:n_test])

        remaining = group_rows[n_test:]
        n_val = int(len(remaining) * val_ratio_within_remaining)
        val_idx = np.sort(remaining[:n_val])
        train_idx = np.sort(remaining[n_val:])

        split_indices[f"test_{group_name}"] = test_idx
        split_counts[group_name] = {
            "total": total,
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        }
        pooled_train.append(train_idx)
        pooled_val.append(val_idx)

    split_indices["train"] = np.sort(np.concatenate(pooled_train)) if pooled_train else np.empty((0,), dtype=np.int64)
    split_indices["val"] = np.sort(np.concatenate(pooled_val)) if pooled_val else np.empty((0,), dtype=np.int64)
    return split_indices, split_counts


def _subset_tensor_data(tensor_data: Dict[str, torch.Tensor], indices: np.ndarray) -> Dict[str, torch.Tensor]:
    idx = torch.tensor(indices, dtype=torch.long)
    payload = {
        "states": tensor_data["states"].float()[idx],
        "actions": tensor_data["actions"].long()[idx],
        "attention_mask": tensor_data["attention_mask"].float()[idx],
        "state_dim": int(tensor_data["state_dim"]),
        "act_dim": int(tensor_data["act_dim"]),
        "max_timestep": int(tensor_data["max_timestep"]),
    }
    if "rtgs" in tensor_data:
        payload["rtgs"] = tensor_data["rtgs"].float()[idx]
    if "timesteps" in tensor_data:
        payload["timesteps"] = tensor_data["timesteps"].long()[idx]
    return payload


def _save_tensor_artifacts(
    processed_dir: str,
    tensor_data: Dict[str, torch.Tensor],
    split_indices: Dict[str, np.ndarray],
    group_definitions: Dict[str, List[str]],
) -> None:
    out_map = {
        "train": os.path.join(processed_dir, "tensor_dataset_group_train.pt"),
        "val": os.path.join(processed_dir, "tensor_dataset_group_val.pt"),
    }
    for group_name in group_definitions:
        out_map[f"test_{group_name}"] = os.path.join(processed_dir, f"tensor_dataset_group_test_{group_name}.pt")

    for split_name, out_path in out_map.items():
        payload = _subset_tensor_data(tensor_data=tensor_data, indices=split_indices[split_name])
        torch.save(payload, out_path)


def _save_split_jsons(
    processed_dir: str,
    split_indices: Dict[str, np.ndarray],
    split_counts: Dict[str, Dict[str, int]],
    group_definitions: Dict[str, List[str]],
    seed: int,
    test_ratio_per_group: float,
    val_ratio_within_remaining: float,
) -> None:
    master_path = os.path.join(processed_dir, "splits_seller_groups.json")
    master_payload = {
        "strategy": "random_by_seller_group_hard_rules",
        "seed": int(seed),
        "test_ratio_per_group": float(test_ratio_per_group),
        "val_ratio_within_remaining": float(val_ratio_within_remaining),
        "group_definitions": group_definitions,
        "group_counts": split_counts,
        "indices": {name: values.tolist() for name, values in split_indices.items()},
    }
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master_payload, f, ensure_ascii=True, indent=2)

    for group_name in group_definitions:
        group_payload = {
            "strategy": "random_by_seller_group_hard_rules_single_test",
            "seed": int(seed),
            "group_name": group_name,
            "test_ratio_per_group": float(test_ratio_per_group),
            "val_ratio_within_remaining": float(val_ratio_within_remaining),
            "group_definitions": group_definitions,
            "group_counts": split_counts,
            "indices": {
                "train": split_indices["train"].tolist(),
                "val": split_indices["val"].tolist(),
                "test": split_indices[f"test_{group_name}"].tolist(),
            },
        }
        out_path = os.path.join(processed_dir, f"splits_seller_group_{group_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(group_payload, f, ensure_ascii=True, indent=2)


def _save_assignment_artifact(processed_dir: str, assignments: pd.DataFrame) -> None:
    out_path = os.path.join(processed_dir, "seller_group_assignments.csv")
    assignments.sort_values("_row_id", kind="mergesort").to_csv(out_path, index=False)


def main() -> None:
    raw_csv_path, tensor_path, trajectory_path, processed_dir = _resolve_paths()
    os.makedirs(processed_dir, exist_ok=True)

    tensor_data = _load_tensor_dataset(tensor_path)
    assignments = _load_trajectory_assignments(
        trajectory_path=trajectory_path,
        seller_groups=_load_seller_groups(
            raw_csv_path=raw_csv_path,
            id_col=CONFIG["id_col"],
            time_col=CONFIG["time_col"],
            cluster_col=CONFIG["cluster_col"],
            group_definitions=CONFIG["group_definitions"],
        ),
        id_col=CONFIG["id_col"],
    )

    if int(tensor_data["states"].shape[0]) != int(len(assignments)):
        raise ValueError(
            "tensor_dataset.pt y trajectorys_df.csv no tienen la misma cantidad de filas. "
            f"tensor={int(tensor_data['states'].shape[0])}, trajectories={int(len(assignments))}"
        )

    split_indices, split_counts = _sample_group_splits(
        assignments=assignments,
        group_definitions=CONFIG["group_definitions"],
        test_ratio_per_group=float(CONFIG["test_ratio_per_group"]),
        val_ratio_within_remaining=float(CONFIG["val_ratio_within_remaining"]),
        seed=int(CONFIG["seed"]),
    )

    _save_split_jsons(
        processed_dir=processed_dir,
        split_indices=split_indices,
        split_counts=split_counts,
        group_definitions=CONFIG["group_definitions"],
        seed=int(CONFIG["seed"]),
        test_ratio_per_group=float(CONFIG["test_ratio_per_group"]),
        val_ratio_within_remaining=float(CONFIG["val_ratio_within_remaining"]),
    )
    _save_tensor_artifacts(
        processed_dir=processed_dir,
        tensor_data=tensor_data,
        split_indices=split_indices,
        group_definitions=CONFIG["group_definitions"],
    )
    _save_assignment_artifact(processed_dir=processed_dir, assignments=assignments)

    print("✅ Splits por seller-group generados.")
    print(
        f"Train={len(split_indices['train'])} | "
        f"Val={len(split_indices['val'])} | "
        + " | ".join(
            [f"Test {group_name}={len(split_indices[f'test_{group_name}'])}" for group_name in CONFIG["group_definitions"]]
        )
    )
    for group_name, counts in split_counts.items():
        print(
            f"[{group_name}] total={counts['total']} | "
            f"train={counts['train']} | val={counts['val']} | test={counts['test']}"
        )


if __name__ == "__main__":
    main()
