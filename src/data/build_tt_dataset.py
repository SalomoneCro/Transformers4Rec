import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from tt_dataset_utils import TTDiscretizer, load_trajectories

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    "num_bins": 100,
    "add_stop_token": True,
    # None => usa data/processed/splits_seller_groups.json relativo al repo
    "splits_json_path": None,
}


def _resolve_paths() -> Tuple[str, str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    trajectory_path = os.path.join(project_root, "data", "processed", "trajectorys_df.csv")
    processed_dir = os.path.join(project_root, "data", "processed")
    splits_path = str(CONFIG["splits_json_path"] or os.path.join(processed_dir, "splits_seller_groups.json"))
    return trajectory_path, splits_path, processed_dir


def _load_split_indices(path: str) -> Dict[str, List[int]]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el split persistido: {path}. "
            "Primero genera el split que quieras usar."
        )
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    indices = payload.get("indices", {})
    required = ("train", "val")
    missing = [name for name in required if name not in indices]
    if missing:
        raise KeyError(f"Faltan splits requeridos en {path}: {missing}")
    return {str(name): [int(x) for x in split_idx] for name, split_idx in indices.items()}


def _build_split_payload(
    split_name: str,
    split_indices: List[int],
    trajectories,
    discretizer: TTDiscretizer,
    add_stop_token: bool,
) -> Dict:
    token_trajectories = []
    transition_lengths = []
    token_lengths = []

    for idx in split_indices:
        trajectory = trajectories[idx]
        tokens = discretizer.encode_trajectory(trajectory, add_stop_token=add_stop_token)
        token_tensor = torch.tensor(tokens, dtype=torch.long)
        token_trajectories.append(token_tensor)
        transition_lengths.append(trajectory.length)
        token_lengths.append(int(token_tensor.numel()))

    global_vocab_size = discretizer.stop_token_id + 1

    return {
        "split_name": split_name,
        "source_indices": torch.tensor(split_indices, dtype=torch.long),
        "token_trajectories": token_trajectories,
        "transition_lengths": torch.tensor(transition_lengths, dtype=torch.long),
        "token_lengths": torch.tensor(token_lengths, dtype=torch.long),
        "num_trajectories": len(split_indices),
        "max_transition_length": int(max(transition_lengths) if transition_lengths else 0),
        "max_token_length": int(max(token_lengths) if token_lengths else 0),
        "num_bins": discretizer.num_bins,
        "vocab_size": global_vocab_size,
        "global_vocab_size": global_vocab_size,
        "local_vocab_size": discretizer.num_bins,
        "action_dim": discretizer.action_dim,
        "observation_dim": discretizer.observation_dim,
        "transition_dim": discretizer.transition_dim,
        "action_position": discretizer.action_position,
        "reward_position": discretizer.reward_position,
        "value_position": discretizer.value_position,
        "stop_token_id": discretizer.stop_token_id,
        "has_stop_token": add_stop_token,
        "token_layout": {
            "state_positions": list(range(discretizer.observation_dim)),
            "action_position": discretizer.action_position,
            "reward_position": discretizer.reward_position,
            "value_position": discretizer.value_position,
        },
        "uses_shared_temporal_splits": True,
    }


def main() -> None:
    trajectory_path, splits_path, processed_dir = _resolve_paths()
    print(f"📂 Cargando trayectorias para TT desde: {trajectory_path}")
    print(f"📂 Reutilizando split persistido desde: {splits_path}")

    trajectories = load_trajectories(trajectory_path)
    split_indices = _load_split_indices(splits_path)

    train_trajectories = [trajectories[idx] for idx in split_indices["train"]]
    action_dim = max(int(traj.actions.max()) for traj in trajectories) + 1
    discretizer = TTDiscretizer.fit(
        train_trajectories,
        num_bins=int(CONFIG["num_bins"]),
        action_dim=action_dim,
    )

    discretizer_payload = discretizer.to_payload()
    discretizer_payload.update(
        {
            "source_trajectory_path": trajectory_path,
            "source_splits_path": splits_path,
            "split_strategy": "persisted_external_split",
            "has_stop_token": bool(CONFIG["add_stop_token"]),
            "num_train_trajectories": len(split_indices["train"]),
            "num_val_trajectories": len(split_indices["val"]),
            "num_test_trajectories_total": int(
                sum(len(v) for k, v in split_indices.items() if str(k).startswith("test"))
            ),
        }
    )
    discretizer_path = os.path.join(processed_dir, "tt_discretizer.pt")
    torch.save(discretizer_payload, discretizer_path)
    print(f"💾 Discretizador TT guardado en: {discretizer_path}")

    for split_name, split_idx in split_indices.items():
        payload = _build_split_payload(
            split_name=split_name,
            split_indices=split_idx,
            trajectories=trajectories,
            discretizer=discretizer,
            add_stop_token=bool(CONFIG["add_stop_token"]),
        )
        out_path = os.path.join(processed_dir, f"tt_dataset_{split_name}.pt")
        torch.save(payload, out_path)
        print(
            f"💾 TT split '{split_name}' guardado en: {out_path} | "
            f"trayectorias={payload['num_trajectories']} | "
            f"max_transitions={payload['max_transition_length']} | "
            f"max_tokens={payload['max_token_length']}"
        )

    train_lengths = torch.tensor([traj.length for traj in train_trajectories], dtype=torch.float32)
    print(
        "TT dataset listo -> "
        f"obs_dim={discretizer.observation_dim}, action_dim={discretizer.action_dim}, "
        f"transition_dim={discretizer.transition_dim}, num_bins={discretizer.num_bins}, "
        f"train_len_p50={float(train_lengths.median().item()):.1f}, "
        f"train_len_p90={float(np.quantile(train_lengths.numpy(), 0.9)):.1f}"
    )


if __name__ == "__main__":
    main()
