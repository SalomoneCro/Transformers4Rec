import json
import os
from typing import Dict, List, Tuple

import torch

from tt_dataset_utils import load_trajectories

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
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


def _build_split_payload(split_name: str, split_indices: List[int], trajectories) -> Dict:
    states_list = []
    actions_list = []
    rewards_list = []
    rtgs_list = []
    timesteps_list = []
    lengths = []

    state_dim = 0
    act_dim = 0
    max_timestep = 0

    for idx in split_indices:
        trajectory = trajectories[idx]
        length = int(trajectory.length)

        states = torch.tensor(trajectory.states, dtype=torch.float32)
        actions = torch.tensor(trajectory.actions, dtype=torch.long)
        rewards = torch.tensor(trajectory.rewards, dtype=torch.float32)
        rtgs = torch.tensor(trajectory.rtgs, dtype=torch.float32)
        timesteps = torch.arange(length, dtype=torch.long)

        states_list.append(states)
        actions_list.append(actions)
        rewards_list.append(rewards)
        rtgs_list.append(rtgs)
        timesteps_list.append(timesteps)
        lengths.append(length)

        if length > 0:
            state_dim = int(states.shape[-1])
            act_dim = max(act_dim, int(actions.max().item()) + 1)
            max_timestep = max(max_timestep, length - 1)

    return {
        "split_name": split_name,
        "source_indices": torch.tensor(split_indices, dtype=torch.long),
        "states_list": states_list,
        "actions_list": actions_list,
        "rewards_list": rewards_list,
        "rtgs_list": rtgs_list,
        "timesteps_list": timesteps_list,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "num_trajectories": len(split_indices),
        "state_dim": state_dim,
        "act_dim": act_dim,
        "max_timestep": max_timestep,
        "uses_shared_temporal_splits": True,
    }


def main() -> None:
    trajectory_path, splits_path, processed_dir = _resolve_paths()
    print(f"📂 Cargando trayectorias para DT desde: {trajectory_path}")
    print(f"📂 Reutilizando split persistido desde: {splits_path}")

    trajectories = load_trajectories(trajectory_path)
    split_indices = _load_split_indices(splits_path)

    for split_name, split_idx in split_indices.items():
        payload = _build_split_payload(
            split_name=split_name,
            split_indices=split_idx,
            trajectories=trajectories,
        )
        out_path = os.path.join(processed_dir, f"dt_dataset_{split_name}.pt")
        torch.save(payload, out_path)
        print(
            f"💾 DT split '{split_name}' guardado en: {out_path} | "
            f"trayectorias={payload['num_trajectories']} | "
            f"max_timestep={payload['max_timestep']}"
        )


if __name__ == "__main__":
    main()
