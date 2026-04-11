import ast
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def parse_list_column(value):
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def compute_rtg(rewards: Sequence[float]) -> List[float]:
    rewards_np = np.asarray(rewards, dtype=np.float32)
    if rewards_np.size == 0:
        return []
    return np.cumsum(rewards_np[::-1])[::-1].astype(np.float32).tolist()


@dataclass
class ParsedTrajectory:
    source_index: int
    timestamps: List[str]
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    rtgs: np.ndarray

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


def load_trajectories(csv_path: str) -> List[ParsedTrajectory]:
    df = pd.read_csv(csv_path)
    trajectories: List[ParsedTrajectory] = []
    for row_idx, row in df.iterrows():
        timestamps = parse_list_column(row["timestamps"])
        states = np.asarray(parse_list_column(row["observations"]), dtype=np.float32)
        actions = np.asarray(parse_list_column(row["actions"]), dtype=np.int64)
        rewards = np.asarray(parse_list_column(row["rewards"]), dtype=np.float32)
        rtgs = np.asarray(compute_rtg(rewards), dtype=np.float32)

        if states.ndim != 2:
            raise ValueError(f"La trayectoria {row_idx} no tiene observaciones 2D.")
        if actions.ndim != 1 or rewards.ndim != 1 or rtgs.ndim != 1:
            raise ValueError(f"La trayectoria {row_idx} no tiene acciones/rewards 1D.")
        if not (len(states) == len(actions) == len(rewards) == len(rtgs)):
            raise ValueError(f"La trayectoria {row_idx} tiene longitudes inconsistentes.")

        trajectories.append(
            ParsedTrajectory(
                source_index=row_idx,
                timestamps=list(timestamps),
                states=states,
                actions=actions,
                rewards=rewards,
                rtgs=rtgs,
            )
        )
    return trajectories


class QuantileThresholds:
    def __init__(self, thresholds: np.ndarray, num_bins: int) -> None:
        self.thresholds = np.asarray(thresholds, dtype=np.float32)
        self.num_bins = int(num_bins)
        if self.thresholds.ndim != 2:
            raise ValueError("thresholds debe ser 2D.")

    @classmethod
    def fit(cls, data: np.ndarray, num_bins: int) -> "QuantileThresholds":
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2:
            raise ValueError("data debe ser 2D.")
        if len(data) == 0:
            raise ValueError("No se puede ajustar discretizacion con data vacia.")

        n_points_per_bin = int(np.ceil(len(data) / float(num_bins)))
        sorted_data = np.sort(data, axis=0)
        thresholds = sorted_data[::n_points_per_bin, :]
        maxs = data.max(axis=0, keepdims=True)
        thresholds = np.concatenate([thresholds, maxs], axis=0)
        if thresholds.shape[0] < 2:
            thresholds = np.concatenate([thresholds, thresholds], axis=0)
        return cls(thresholds=thresholds, num_bins=num_bins)

    def encode(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2:
            raise ValueError("values debe ser 2D.")

        encoded = np.zeros_like(values, dtype=np.int64)
        for dim in range(values.shape[1]):
            thresholds_dim = self.thresholds[:, dim]
            indices = np.searchsorted(thresholds_dim, values[:, dim], side="right") - 1
            encoded[:, dim] = np.clip(indices, 0, self.num_bins - 1)
        return encoded


class TTDiscretizer:
    def __init__(
        self,
        state_discretizer: QuantileThresholds,
        reward_discretizer: QuantileThresholds,
        value_discretizer: QuantileThresholds,
        num_bins: int,
        action_dim: int,
    ) -> None:
        self.state_discretizer = state_discretizer
        self.reward_discretizer = reward_discretizer
        self.value_discretizer = value_discretizer
        self.num_bins = int(num_bins)
        self.action_dim = int(action_dim)
        self.observation_dim = int(state_discretizer.thresholds.shape[1])
        self.transition_dim = self.observation_dim + 3
        self.action_position = self.observation_dim
        self.reward_position = self.observation_dim + 1
        self.value_position = self.observation_dim + 2
        self.stop_token_id = self.transition_dim * self.num_bins

        if self.action_dim > self.num_bins:
            raise ValueError(
                f"action_dim={self.action_dim} excede num_bins={self.num_bins}. "
                "Aumenta num_bins para reservar tokens exactos de accion."
            )

    @classmethod
    def fit(cls, trajectories: Iterable[ParsedTrajectory], num_bins: int, action_dim: int) -> "TTDiscretizer":
        states = np.concatenate([traj.states for traj in trajectories], axis=0)
        rewards = np.concatenate([traj.rewards[:, None] for traj in trajectories], axis=0)
        values = np.concatenate([traj.rtgs[:, None] for traj in trajectories], axis=0)
        return cls(
            state_discretizer=QuantileThresholds.fit(states, num_bins=num_bins),
            reward_discretizer=QuantileThresholds.fit(rewards, num_bins=num_bins),
            value_discretizer=QuantileThresholds.fit(values, num_bins=num_bins),
            num_bins=num_bins,
            action_dim=action_dim,
        )

    def encode_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
    ) -> np.ndarray:
        state_bins = self.state_discretizer.encode(np.asarray(state, dtype=np.float32))[0]
        reward_bin = int(self.reward_discretizer.encode(np.asarray([reward], dtype=np.float32))[0, 0])
        value_bin = int(self.value_discretizer.encode(np.asarray([value], dtype=np.float32))[0, 0])
        action_bin = int(action)
        if action_bin < 0 or action_bin >= self.action_dim:
            raise ValueError(f"Accion fuera de rango: {action_bin}")

        local_bins = np.concatenate(
            [
                state_bins,
                np.asarray([action_bin, reward_bin, value_bin], dtype=np.int64),
            ]
        )
        slot_offsets = np.arange(self.transition_dim, dtype=np.int64) * self.num_bins
        return local_bins + slot_offsets

    def encode_trajectory(self, trajectory: ParsedTrajectory, add_stop_token: bool = True) -> np.ndarray:
        encoded_steps = [
            self.encode_transition(
                state=trajectory.states[t],
                action=int(trajectory.actions[t]),
                reward=float(trajectory.rewards[t]),
                value=float(trajectory.rtgs[t]),
            )
            for t in range(trajectory.length)
        ]
        if encoded_steps:
            tokens = np.concatenate(encoded_steps, axis=0)
        else:
            tokens = np.empty((0,), dtype=np.int64)
        if add_stop_token:
            tokens = np.concatenate([tokens, np.asarray([self.stop_token_id], dtype=np.int64)], axis=0)
        return tokens

    def to_payload(self) -> Dict:
        global_vocab_size = self.stop_token_id + 1
        return {
            "num_bins": self.num_bins,
            "vocab_size": global_vocab_size,
            "global_vocab_size": global_vocab_size,
            "local_vocab_size": self.num_bins,
            "action_dim": self.action_dim,
            "observation_dim": self.observation_dim,
            "transition_dim": self.transition_dim,
            "action_position": self.action_position,
            "reward_position": self.reward_position,
            "value_position": self.value_position,
            "stop_token_id": self.stop_token_id,
            "token_layout": {
                "state_positions": list(range(self.observation_dim)),
                "action_position": self.action_position,
                "reward_position": self.reward_position,
                "value_position": self.value_position,
            },
            "state_thresholds": self.state_discretizer.thresholds,
            "reward_thresholds": self.reward_discretizer.thresholds,
            "value_thresholds": self.value_discretizer.thresholds,
        }
