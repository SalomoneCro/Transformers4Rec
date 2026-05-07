import json
import os
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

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
    "seed": 42,
    "device": "auto",  # "auto", "cpu", "cuda"
    "epochs": 30,
    "batch_size": 128,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "d_model": 256,
    "num_layers": 4,
    "num_heads": 4,
    "dropout": 0.1,
    "context_transitions": 20,
    "window_stride_transitions": 10,
    "grad_clip_norm": 1.0,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 1e-4,
    "max_train_windows": None,  # int or None
    "max_val_windows": None,  # int or None
    "max_test_windows": None,  # int or None
    # early stopping se mantiene por val_loss (senal suave)
    # y el checkpoint final puede seleccionarse por metrica de accion en val.
    "checkpoint_selection_metric": "val_planner_mrr",  # "val_planner_mrr", "val_planner_ndcg", "val_planner_hr", "val_action_token_acc", "val_loss"
    "checkpoint_selection_k": 10,
    "checkpoint_selection_eval_every_n_epochs": 1,
    "checkpoint_selection_planner_max_trajectories": 30,
    "checkpoint_selection_planner_max_steps_per_traj": 3,
    "checkpoint_selection_planner_action_candidates": 8,
    "planner_eval_enabled": False,
    "planner_horizon_transitions": 3,
    "planner_beam_width": 8,
    "planner_expand_candidates_per_beam": 8,
    "planner_value_weight": 1.0,
    "planner_logprob_weight": 1e-2,
    "planner_eval_action_candidates": None,  # int or None; None => evalua todas las acciones
    "planner_eval_max_trajectories": 150,  # int or None
    "planner_eval_max_steps_per_traj": 20,  # int or None
    "planner_topk": [5, 10],
    "loader_num_workers": None,  # None => auto
    "loader_pin_memory": None,  # None => True en cuda
    "loader_persistent_workers": True,
    "loader_prefetch_factor": 4,
    "amp_enabled": True,
    "amp_dtype": "auto",  # "auto", "bfloat16", "float16", "none"
    "allow_tf32": True,
    "cudnn_benchmark": True,
    "matmul_precision": "high",
    # None => usa data/processed/splits_seller_groups.json relativo al repo
    "splits_json_path": None,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_paths() -> Tuple[str, str, str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    discretizer_path = os.path.join(processed_dir, "tt_discretizer.pt")
    model_path = os.path.join(project_root, "models", "modelo_trajectory_transformer_tokens.pth")
    splits_json_path = str(CONFIG["splits_json_path"] or os.path.join(processed_dir, "splits_seller_groups.json"))
    return processed_dir, splits_json_path, discretizer_path, model_path


def _resolve_split_names(splits_json_path: str) -> Tuple[str, str, List[str]]:
    if not os.path.exists(splits_json_path):
        raise FileNotFoundError(
            f"No existe el split persistido: {splits_json_path}. "
            "Primero genera el split que quieras usar."
        )
    with open(splits_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    indices = payload.get("indices", {})
    required = ("train", "val")
    missing = [name for name in required if name not in indices]
    if missing:
        raise KeyError(f"Faltan splits requeridos en {splits_json_path}: {missing}")
    test_split_names = [str(name) for name in indices.keys() if str(name).startswith("test")]
    if not test_split_names:
        raise KeyError(f"No se encontraron splits de test en {splits_json_path}.")
    return "train", "val", test_split_names


def _load_split_tensor(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el split TT: {path}. "
            "Primero ejecuta src/data/build_tt_dataset.py."
        )
    data = load_torch_artifact(path)
    required = (
        "token_trajectories",
        "transition_dim",
        "num_bins",
        "action_position",
        "reward_position",
        "value_position",
        "stop_token_id",
        "action_dim",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"El split {path} no contiene claves requeridas: {missing}")
    return data


def _load_discretizer(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el discretizador TT: {path}. "
            "Primero ejecuta src/data/build_tt_dataset.py."
        )
    data = load_torch_artifact(path)
    required = ("reward_thresholds", "value_thresholds")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"El discretizador {path} no contiene claves requeridas: {missing}")
    return data


class TokenWindowDataset(Dataset):
    def __init__(
        self,
        split_data: Dict,
        block_size: int,
        stride_tokens: int,
        pad_token_id: int,
        max_windows: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.token_trajectories: List[torch.Tensor] = split_data["token_trajectories"]
        self.block_size = int(block_size)
        self.stride_tokens = int(max(1, stride_tokens))
        self.pad_token_id = int(pad_token_id)
        self.index_map: List[Tuple[int, int]] = self._build_index_map()

        if max_windows is not None and len(self.index_map) > int(max_windows):
            selected = np.linspace(0, len(self.index_map) - 1, num=int(max_windows), dtype=np.int64)
            self.index_map = [self.index_map[int(i)] for i in selected]

        if not self.index_map:
            raise ValueError("No hay ventanas validas para entrenar/evaluar TT.")

    def _build_index_map(self) -> List[Tuple[int, int]]:
        index_map: List[Tuple[int, int]] = []
        for traj_idx, token_tensor in enumerate(self.token_trajectories):
            length = int(token_tensor.numel())
            if length < 2:
                continue
            last_start = max(0, length - 2)
            starts = list(range(0, last_start + 1, self.stride_tokens))
            if starts[-1] != last_start:
                starts.append(last_start)
            for start in starts:
                index_map.append((traj_idx, int(start)))
        return index_map

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        traj_idx, start = self.index_map[idx]
        tokens = self.token_trajectories[traj_idx].long()
        chunk = tokens[start : start + self.block_size + 1]
        chunk_len = int(chunk.numel())
        valid_len = max(0, min(self.block_size, chunk_len - 1))

        input_ids = torch.full((self.block_size,), fill_value=self.pad_token_id, dtype=torch.long)
        targets = torch.full((self.block_size,), fill_value=-100, dtype=torch.long)
        valid_mask = torch.zeros((self.block_size,), dtype=torch.bool)

        if valid_len > 0:
            input_ids[:valid_len] = chunk[:-1][:valid_len]
            targets[:valid_len] = chunk[1:][:valid_len]
            valid_mask[:valid_len] = True

        return input_ids, targets, valid_mask


class TrajectoryTransformerTokenModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        block_size: int,
        pad_token_id: int,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.block_size = int(block_size)
        self.pad_token_id = int(pad_token_id)

        self.token_embed = nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.pad_token_id)
        self.pos_embed = nn.Embedding(self.block_size, self.d_model)
        self.embed_ln = nn.LayerNorm(self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.block_size:
            raise ValueError(f"seq_len={seq_len} excede block_size={self.block_size}")

        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_embed(input_ids) + self.pos_embed(pos_ids)
        x = self.embed_ln(x)
        x = x * attention_mask.unsqueeze(-1).float()

        hidden = self.encoder(
            x,
            mask=self._causal_mask(seq_len, input_ids.device),
            src_key_padding_mask=~attention_mask.bool(),
        )
        hidden = hidden * attention_mask.unsqueeze(-1).float()
        return self.lm_head(hidden)


def _prepare_batch(
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids, targets, valid_mask = batch
    input_ids = input_ids.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    valid_mask = valid_mask.to(device, non_blocking=True)
    return input_ids, targets, valid_mask


def _action_target_mask(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    num_bins: int,
    action_position: int,
    action_dim: int,
) -> torch.Tensor:
    action_low = int(action_position * num_bins)
    action_high = int(action_low + action_dim)
    return valid_mask & (targets >= action_low) & (targets < action_high)


def _safe_accuracy(pred: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> float:
    total = int(mask.sum().item())
    if total == 0:
        return 0.0
    correct = int((pred[mask] == targets[mask]).sum().item())
    return 100.0 * correct / total


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optional[optim.Optimizer],
    criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float,
    num_bins: int,
    action_position: int,
    action_dim: int,
    amp_dtype: Optional[torch.dtype] = None,
    scaler=None,
) -> Tuple[float, float, float]:
    train_mode = optimizer is not None
    model.train(train_mode)

    total_loss = 0.0
    total_token_acc = 0.0
    total_action_token_acc = 0.0
    batches = 0
    skipped_non_finite = 0

    for batch in loader:
        input_ids, targets, valid_mask = _prepare_batch(batch, device)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=input_ids, attention_mask=valid_mask)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
        if not torch.isfinite(loss):
            skipped_non_finite += 1
            continue

        if train_mode:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            token_acc = _safe_accuracy(pred, targets, valid_mask)
            action_mask = _action_target_mask(
                targets=targets,
                valid_mask=valid_mask,
                num_bins=num_bins,
                action_position=action_position,
                action_dim=action_dim,
            )
            action_token_acc = _safe_accuracy(pred, targets, action_mask)

        total_loss += float(loss.item())
        total_token_acc += token_acc
        total_action_token_acc += action_token_acc
        batches += 1

    if skipped_non_finite > 0:
        print(f"WARNING: batches omitidos por loss no finita: {skipped_non_finite}")

    denom = max(1, batches)
    return (
        total_loss / denom,
        total_token_acc / denom,
        total_action_token_acc / denom,
    )


class ScalarBinDecoder:
    def __init__(self, thresholds: np.ndarray) -> None:
        thresholds_np = np.asarray(thresholds, dtype=np.float32).reshape(-1)
        if thresholds_np.size < 2:
            raise ValueError("Se requieren al menos 2 thresholds para decodificar bins.")
        self.thresholds = thresholds_np

    def decode_bin(self, bin_idx: int) -> float:
        idx = int(np.clip(bin_idx, 0, len(self.thresholds) - 1))
        low = float(self.thresholds[idx])
        high_idx = min(idx + 1, len(self.thresholds) - 1)
        high = float(self.thresholds[high_idx])
        return 0.5 * (low + high)


class TrajectoryBeamPlanner:
    def __init__(
        self,
        model: TrajectoryTransformerTokenModel,
        device: torch.device,
        num_bins: int,
        action_dim: int,
        transition_dim: int,
        action_position: int,
        reward_position: int,
        value_position: int,
        reward_decoder: ScalarBinDecoder,
        value_decoder: ScalarBinDecoder,
        beam_width: int,
        expand_candidates_per_beam: int,
        horizon_transitions: int,
        value_weight: float,
        logprob_weight: float,
    ) -> None:
        self.model = model
        self.device = device
        self.num_bins = int(num_bins)
        self.action_dim = int(action_dim)
        self.transition_dim = int(transition_dim)
        self.action_position = int(action_position)
        self.reward_position = int(reward_position)
        self.value_position = int(value_position)
        self.reward_decoder = reward_decoder
        self.value_decoder = value_decoder
        self.beam_width = int(max(1, beam_width))
        self.expand_candidates_per_beam = int(max(1, expand_candidates_per_beam))
        self.horizon_transitions = int(max(1, horizon_transitions))
        self.value_weight = float(value_weight)
        self.logprob_weight = float(logprob_weight)
        self._all_slots = list(range(self.transition_dim))

    def _planning_slots(self) -> List[int]:
        slots = [self.action_position, self.reward_position, self.value_position]
        for _ in range(self.horizon_transitions - 1):
            slots.extend(self._all_slots)
        return slots

    def _next_logprobs(self, seq: torch.Tensor) -> torch.Tensor:
        ctx = seq[-self.model.block_size :]
        input_ids = ctx.unsqueeze(0).to(self.device)
        attention_mask = torch.ones((1, input_ids.size(1)), dtype=torch.bool, device=self.device)
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask)[0, -1]
        return torch.log_softmax(logits, dim=-1)

    def _allowed_token_range(self, slot: int) -> Tuple[int, int]:
        start = int(slot * self.num_bins)
        if slot == self.action_position:
            end = start + self.action_dim
        else:
            end = start + self.num_bins
        return start, end

    def _decode_scalar_token(self, token_id: int, slot: int) -> float:
        slot_start = int(slot * self.num_bins)
        bin_idx = int(token_id - slot_start)
        if slot == self.reward_position:
            return self.reward_decoder.decode_bin(bin_idx)
        if slot == self.value_position:
            return self.value_decoder.decode_bin(bin_idx)
        return 0.0

    def _beam_rank_score(self, reward_sum: float, last_value: float, logprob_sum: float) -> float:
        return reward_sum + self.value_weight * last_value + self.logprob_weight * logprob_sum

    @torch.no_grad()
    def _plan_forced_action(self, context_tokens: torch.Tensor, forced_action: int) -> float:
        forced_token = int(self.action_position * self.num_bins + forced_action)
        context_tokens = context_tokens.long().to(self.device)
        logprobs_first = self._next_logprobs(context_tokens)
        forced_logprob = float(logprobs_first[forced_token].item())

        initial_seq = torch.cat(
            [context_tokens, torch.tensor([forced_token], dtype=torch.long, device=self.device)],
            dim=0,
        )
        beams = [
            {
                "seq": initial_seq,
                "logprob_sum": forced_logprob,
                "reward_sum": 0.0,
                "last_value": 0.0,
            }
        ]

        planning_slots = self._planning_slots()
        for slot in planning_slots[1:]:
            start, end = self._allowed_token_range(slot)
            candidates_next = []

            for beam in beams:
                logprobs = self._next_logprobs(beam["seq"])
                local = logprobs[start:end]
                topk = min(self.expand_candidates_per_beam, local.numel())
                values, indices = torch.topk(local, k=topk)

                for value, index in zip(values, indices):
                    token_id = int(start + int(index.item()))
                    lp = float(value.item())

                    seq_new = torch.cat(
                        [beam["seq"], torch.tensor([token_id], dtype=torch.long, device=self.device)],
                        dim=0,
                    )
                    reward_sum = float(beam["reward_sum"])
                    last_value = float(beam["last_value"])
                    if slot == self.reward_position:
                        reward_sum += self._decode_scalar_token(token_id, slot)
                    elif slot == self.value_position:
                        last_value = self._decode_scalar_token(token_id, slot)

                    logprob_sum = float(beam["logprob_sum"]) + lp
                    rank_score = self._beam_rank_score(reward_sum, last_value, logprob_sum)
                    candidates_next.append(
                        {
                            "seq": seq_new,
                            "logprob_sum": logprob_sum,
                            "reward_sum": reward_sum,
                            "last_value": last_value,
                            "rank_score": rank_score,
                        }
                    )

            candidates_next.sort(key=lambda x: x["rank_score"], reverse=True)
            beams = candidates_next[: self.beam_width]
            if not beams:
                return -1e12

        best = max(beams, key=lambda x: x["rank_score"])
        return float(best["rank_score"])

    @torch.no_grad()
    def rank_actions(self, context_tokens: torch.Tensor, max_action_candidates: Optional[int] = None) -> np.ndarray:
        context_tokens = context_tokens.long().to(self.device)
        action_scores = np.full((self.action_dim,), -1e12, dtype=np.float32)

        action_slot_start = int(self.action_position * self.num_bins)
        action_slot_end = int(action_slot_start + self.action_dim)

        first_logprobs = self._next_logprobs(context_tokens)
        action_logprobs = first_logprobs[action_slot_start:action_slot_end]
        action_order = torch.argsort(action_logprobs, descending=True).tolist()

        if max_action_candidates is None or int(max_action_candidates) >= self.action_dim:
            candidate_actions = list(range(self.action_dim))
        else:
            candidate_actions = [int(a) for a in action_order[: int(max_action_candidates)]]

        for action in candidate_actions:
            action_scores[action] = self._plan_forced_action(
                context_tokens=context_tokens,
                forced_action=action,
            )

        # Fallback para acciones no exploradas por planning: score local del primer token de accion.
        # Esto mantiene ranking completo aun si se restringe max_action_candidates.
        fallback_weight = 0.1
        for action in range(self.action_dim):
            if action_scores[action] > -1e11:
                continue
            action_scores[action] = float(fallback_weight * action_logprobs[action].item())

        return action_scores


def _action_id_from_action_token(token_id: int, action_position: int, num_bins: int, action_dim: int) -> int:
    action_slot_start = int(action_position * num_bins)
    action_idx = int(token_id - action_slot_start)
    if action_idx < 0 or action_idx >= action_dim:
        raise ValueError(f"Token {token_id} no pertenece al slot de accion valido.")
    return action_idx


@torch.no_grad()
def collect_planner_action_scores(
    planner: TrajectoryBeamPlanner,
    split_data: Dict,
    transition_dim: int,
    action_position: int,
    num_bins: int,
    action_dim: int,
    max_trajectories: Optional[int],
    max_steps_per_traj: Optional[int],
    max_action_candidates: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    token_trajectories: List[torch.Tensor] = split_data["token_trajectories"]
    transition_lengths = split_data["transition_lengths"]

    traj_limit = len(token_trajectories) if max_trajectories is None else min(len(token_trajectories), int(max_trajectories))
    all_scores: List[torch.Tensor] = []
    all_targets: List[int] = []

    for traj_idx in range(traj_limit):
        if traj_idx == 0 or (traj_idx + 1) % 25 == 0 or traj_idx + 1 == traj_limit:
            print(
                "TT-planner progreso -> "
                f"trayectoria {traj_idx + 1}/{traj_limit}, "
                f"muestras_eval={len(all_targets)}",
                flush=True,
            )
        tokens = token_trajectories[traj_idx].long()
        num_transitions = int(transition_lengths[traj_idx].item())
        if num_transitions <= 0:
            continue

        step_limit = num_transitions if max_steps_per_traj is None else min(num_transitions, int(max_steps_per_traj))
        for t in range(step_limit):
            step_start = int(t * transition_dim)
            action_token_index = int(step_start + action_position)
            if action_token_index >= int(tokens.numel()):
                continue

            context_tokens = tokens[:action_token_index]
            if context_tokens.numel() == 0:
                continue

            observed_action_token = int(tokens[action_token_index].item())
            observed_action = _action_id_from_action_token(
                token_id=observed_action_token,
                action_position=action_position,
                num_bins=num_bins,
                action_dim=action_dim,
            )

            action_scores = planner.rank_actions(
                context_tokens=context_tokens,
                max_action_candidates=max_action_candidates,
            )
            all_scores.append(torch.tensor(action_scores, dtype=torch.float32))
            all_targets.append(observed_action)

    if not all_scores:
        return torch.empty((0, action_dim), dtype=torch.float32), torch.empty((0,), dtype=torch.long)
    return torch.stack(all_scores, dim=0), torch.tensor(all_targets, dtype=torch.long)


def popularity_ranking_from_train_tokens(
    split_data: Dict,
    transition_dim: int,
    action_position: int,
    num_bins: int,
    action_dim: int,
) -> torch.Tensor:
    counts = torch.zeros(action_dim, dtype=torch.long)
    token_trajectories: List[torch.Tensor] = split_data["token_trajectories"]
    transition_lengths = split_data["transition_lengths"]

    for tokens, length_tensor in zip(token_trajectories, transition_lengths):
        num_transitions = int(length_tensor.item())
        for t in range(num_transitions):
            action_idx = int(t * transition_dim + action_position)
            if action_idx >= int(tokens.numel()):
                continue
            action_token = int(tokens[action_idx].item())
            action_id = _action_id_from_action_token(action_token, action_position, num_bins, action_dim)
            counts[action_id] += 1
    return torch.argsort(counts, descending=True)


def _dcg_gain(rank: int) -> float:
    return 1.0 / np.log2(rank + 2.0)


def topk_metrics_from_scores(
    scores: torch.Tensor,
    targets: torch.Tensor,
    ks: Sequence[int],
) -> Dict[str, float]:
    if scores.numel() == 0 or targets.numel() == 0:
        metrics = {f"HR@{k}": 0.0 for k in ks}
        metrics.update({f"NDCG@{k}": 0.0 for k in ks})
        metrics["MRR"] = 0.0
        return metrics

    ranking = torch.argsort(scores, dim=1, descending=True)
    target_np = targets.numpy()
    ranks = []
    for i, tgt in enumerate(target_np):
        row = ranking[i].numpy()
        match = np.where(row == tgt)[0]
        rank = int(match[0]) + 1 if len(match) else len(row) + 1
        ranks.append(rank)
    ranks = np.array(ranks, dtype=np.int64)

    out: Dict[str, float] = {}
    for k in ks:
        hits = (ranks <= k).astype(np.float32)
        ndcgs = np.array([_dcg_gain(r - 1) if r <= k else 0.0 for r in ranks], dtype=np.float32)
        out[f"HR@{k}"] = float(hits.mean())
        out[f"NDCG@{k}"] = float(ndcgs.mean())
    out["MRR"] = float((1.0 / ranks).mean())
    return out


def topk_metrics_from_fixed_ranking(
    ranking: torch.Tensor,
    targets: torch.Tensor,
    ks: Sequence[int],
) -> Dict[str, float]:
    if targets.numel() == 0:
        metrics = {f"HR@{k}": 0.0 for k in ks}
        metrics.update({f"NDCG@{k}": 0.0 for k in ks})
        metrics["MRR"] = 0.0
        return metrics

    ranking = ranking.cpu()
    targets = targets.cpu()
    rank_map = torch.empty_like(ranking)
    rank_map[ranking] = torch.arange(1, len(ranking) + 1)
    ranks_np = rank_map[targets].numpy()

    out: Dict[str, float] = {}
    for k in ks:
        hits = (ranks_np <= k).astype(np.float32)
        ndcg_vals = np.array([_dcg_gain(r - 1) if r <= k else 0.0 for r in ranks_np], dtype=np.float32)
        out[f"HR@{k}"] = float(hits.mean())
        out[f"NDCG@{k}"] = float(ndcg_vals.mean())
    out["MRR"] = float((1.0 / ranks_np).mean())
    return out


def format_metrics(title: str, metrics: Dict[str, float], ks: Iterable[int]) -> str:
    ordered = [f"HR@{k}={metrics[f'HR@{k}']:.4f}" for k in ks]
    ordered += [f"NDCG@{k}={metrics[f'NDCG@{k}']:.4f}" for k in ks]
    ordered.append(f"MRR={metrics['MRR']:.4f}")
    return f"{title}: " + " | ".join(ordered)


def checkpoint_metric_requires_planner(metric_name: str) -> bool:
    metric = str(metric_name).strip().lower()
    return metric.startswith("val_planner_")


def checkpoint_selection_score(
    metric_name: str,
    val_loss: float,
    val_action_token_acc: float,
    planner_metrics: Optional[Dict[str, float]],
    k: int,
) -> float:
    metric = str(metric_name).strip().lower()
    if metric == "val_loss":
        return -float(val_loss)  # max score => min loss
    if metric == "val_action_token_acc":
        return float(val_action_token_acc)
    if metric == "val_planner_mrr":
        return float("-inf") if planner_metrics is None else float(planner_metrics["MRR"])
    if metric == "val_planner_ndcg":
        if planner_metrics is None:
            return float("-inf")
        return float(planner_metrics[f"NDCG@{int(k)}"])
    if metric == "val_planner_hr":
        if planner_metrics is None:
            return float("-inf")
        return float(planner_metrics[f"HR@{int(k)}"])
    raise ValueError(
        f"checkpoint_selection_metric={metric_name} no es valido. "
        "Usa: val_planner_mrr, val_planner_ndcg, val_planner_hr, val_action_token_acc o val_loss."
    )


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
    scaler = make_grad_scaler(device, amp_dtype)
    loader_extra_kwargs = dataloader_kwargs(
        device=device,
        num_workers=CONFIG["loader_num_workers"],
        pin_memory=CONFIG["loader_pin_memory"],
        persistent_workers=bool(CONFIG["loader_persistent_workers"]),
        prefetch_factor=CONFIG["loader_prefetch_factor"],
    )
    print(f"Device: {device} | amp_dtype={amp_dtype} | loader={loader_extra_kwargs}")

    processed_dir, splits_json_path, discretizer_path, model_path = _resolve_paths()
    train_split_name, val_split_name, test_split_names = _resolve_split_names(splits_json_path)
    train_path = os.path.join(processed_dir, f"tt_dataset_{train_split_name}.pt")
    val_path = os.path.join(processed_dir, f"tt_dataset_{val_split_name}.pt")
    print(f"Cargando TT splits:\n- {train_path}\n- {val_path}")
    print(f"Split maestro: {splits_json_path}")
    print("Tests detectados:")
    for split_name in test_split_names:
        print(f"- {os.path.join(processed_dir, f'tt_dataset_{split_name}.pt')}")

    train_data = _load_split_tensor(train_path)
    val_data = _load_split_tensor(val_path)
    test_splits = {
        split_name: _load_split_tensor(os.path.join(processed_dir, f"tt_dataset_{split_name}.pt"))
        for split_name in test_split_names
    }

    transition_dim = int(train_data["transition_dim"])
    num_bins = int(train_data["num_bins"])
    action_position = int(train_data["action_position"])
    reward_position = int(train_data["reward_position"])
    value_position = int(train_data["value_position"])
    action_dim = int(train_data["action_dim"])
    stop_token_id = int(train_data["stop_token_id"])
    global_vocab_size = int(train_data.get("global_vocab_size", stop_token_id + 1))
    pad_token_id = global_vocab_size
    model_vocab_size = global_vocab_size + 1

    context_transitions = int(CONFIG["context_transitions"])
    block_size = context_transitions * transition_dim
    stride_transitions = int(CONFIG["window_stride_transitions"])
    stride_tokens = max(1, stride_transitions * transition_dim)

    print(
        "TT contrato -> "
        f"transition_dim={transition_dim}, num_bins={num_bins}, action_dim={action_dim}, "
        f"action_pos={action_position}, reward_pos={reward_position}, value_pos={value_position}, "
        f"stop_token_id={stop_token_id}, global_vocab_size={global_vocab_size}, "
        f"model_vocab_size={model_vocab_size}"
    )
    print(
        "Ventanas -> "
        f"context_transitions={context_transitions}, block_size_tokens={block_size}, "
        f"stride_tokens={stride_tokens}"
    )

    checkpoint_metric_name = str(CONFIG["checkpoint_selection_metric"]).strip().lower()
    checkpoint_k = int(CONFIG["checkpoint_selection_k"])
    checkpoint_eval_every = max(1, int(CONFIG["checkpoint_selection_eval_every_n_epochs"]))
    planner_metric_ks = sorted(set([int(k) for k in CONFIG["planner_topk"]] + [checkpoint_k]))
    needs_planner_for_ckpt = checkpoint_metric_requires_planner(checkpoint_metric_name)

    train_dataset = TokenWindowDataset(
        split_data=train_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
        max_windows=CONFIG["max_train_windows"],
    )
    val_dataset = TokenWindowDataset(
        split_data=val_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
        max_windows=CONFIG["max_val_windows"],
    )
    batch_size = int(CONFIG["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_extra_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **loader_extra_kwargs)
    test_datasets = {
        split_name: TokenWindowDataset(
            split_data=test_data,
            block_size=block_size,
            stride_tokens=stride_tokens,
            pad_token_id=pad_token_id,
            max_windows=CONFIG["max_test_windows"],
        )
        for split_name, test_data in test_splits.items()
    }
    test_loaders = {
        split_name: DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **loader_extra_kwargs)
        for split_name, test_dataset in test_datasets.items()
    }

    print(
        "Windows por split -> "
        f"train={len(train_dataset)}, val={len(val_dataset)}, "
        + " | ".join([f"{split_name}={len(test_datasets[split_name])}" for split_name in test_split_names])
    )

    model = TrajectoryTransformerTokenModel(
        vocab_size=model_vocab_size,
        d_model=int(CONFIG["d_model"]),
        num_layers=int(CONFIG["num_layers"]),
        num_heads=int(CONFIG["num_heads"]),
        dropout=float(CONFIG["dropout"]),
        block_size=block_size,
        pad_token_id=pad_token_id,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(CONFIG["lr"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_loss = float("inf")
    best_val_loss_state = None
    best_checkpoint_state = None
    best_checkpoint_score = float("-inf")
    best_checkpoint_epoch = 0
    best_checkpoint_aux = ""
    epochs_without_improvement = 0
    patience = int(CONFIG["early_stopping_patience"])
    min_delta = float(CONFIG["early_stopping_min_delta"])

    planner_for_checkpoint = None
    if needs_planner_for_ckpt:
        discretizer_data = _load_discretizer(discretizer_path)
        reward_decoder_ckpt = ScalarBinDecoder(discretizer_data["reward_thresholds"])
        value_decoder_ckpt = ScalarBinDecoder(discretizer_data["value_thresholds"])
        planner_for_checkpoint = TrajectoryBeamPlanner(
            model=model,
            device=device,
            num_bins=num_bins,
            action_dim=action_dim,
            transition_dim=transition_dim,
            action_position=action_position,
            reward_position=reward_position,
            value_position=value_position,
            reward_decoder=reward_decoder_ckpt,
            value_decoder=value_decoder_ckpt,
            beam_width=int(CONFIG["planner_beam_width"]),
            expand_candidates_per_beam=int(CONFIG["planner_expand_candidates_per_beam"]),
            horizon_transitions=int(CONFIG["planner_horizon_transitions"]),
            value_weight=float(CONFIG["planner_value_weight"]),
            logprob_weight=float(CONFIG["planner_logprob_weight"]),
        )

    epochs = int(CONFIG["epochs"])
    print(f"Entrenando TT token-level por {epochs} epocas...")
    for epoch in range(epochs):
        train_loss, train_token_acc, train_action_token_acc = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip_norm=float(CONFIG["grad_clip_norm"]),
            num_bins=num_bins,
            action_position=action_position,
            action_dim=action_dim,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        with torch.no_grad():
            val_loss, val_token_acc, val_action_token_acc = run_epoch(
                model=model,
                loader=val_loader,
                optimizer=None,
                criterion=criterion,
                device=device,
            grad_clip_norm=float(CONFIG["grad_clip_norm"]),
            num_bins=num_bins,
            action_position=action_position,
            action_dim=action_dim,
            amp_dtype=amp_dtype,
        )

        planner_val_metrics: Optional[Dict[str, float]] = None
        should_eval_ckpt_planner = needs_planner_for_ckpt and (
            ((epoch + 1) % checkpoint_eval_every == 0) or ((epoch + 1) == epochs)
        )
        if should_eval_ckpt_planner:
            val_planner_scores, val_planner_targets = collect_planner_action_scores(
                planner=planner_for_checkpoint,  # type: ignore[arg-type]
                split_data=val_data,
                transition_dim=transition_dim,
                action_position=action_position,
                num_bins=num_bins,
                action_dim=action_dim,
                max_trajectories=CONFIG["checkpoint_selection_planner_max_trajectories"],
                max_steps_per_traj=CONFIG["checkpoint_selection_planner_max_steps_per_traj"],
                max_action_candidates=CONFIG["checkpoint_selection_planner_action_candidates"],
            )
            planner_val_metrics = topk_metrics_from_scores(
                val_planner_scores,
                val_planner_targets,
                planner_metric_ks,
            )

        selection_score = checkpoint_selection_score(
            metric_name=checkpoint_metric_name,
            val_loss=val_loss,
            val_action_token_acc=val_action_token_acc,
            planner_metrics=planner_val_metrics,
            k=checkpoint_k,
        )
        if selection_score > best_checkpoint_score:
            best_checkpoint_score = selection_score
            best_checkpoint_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_checkpoint_epoch = epoch + 1
            if planner_val_metrics is None:
                best_checkpoint_aux = (
                    f"val_loss={val_loss:.4f} | val_action_token_acc={val_action_token_acc:.2f}%"
                )
            else:
                best_checkpoint_aux = (
                    f"val_loss={val_loss:.4f} | val_action_token_acc={val_action_token_acc:.2f}% | "
                    f"val_planner_MRR={planner_val_metrics['MRR']:.4f} | "
                    f"val_planner_NDCG@{checkpoint_k}={planner_val_metrics[f'NDCG@{checkpoint_k}']:.4f} | "
                    f"val_planner_HR@{checkpoint_k}={planner_val_metrics[f'HR@{checkpoint_k}']:.4f}"
                )

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_val_loss_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        planner_val_mrr = "NA" if planner_val_metrics is None else f"{planner_val_metrics['MRR']:.4f}"
        planner_val_ndcg = (
            "NA" if planner_val_metrics is None else f"{planner_val_metrics[f'NDCG@{checkpoint_k}']:.4f}"
        )
        planner_val_hr = (
            "NA" if planner_val_metrics is None else f"{planner_val_metrics[f'HR@{checkpoint_k}']:.4f}"
        )
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_token_acc={train_token_acc:.2f}% | "
            f"train_action_token_acc={train_action_token_acc:.2f}% | "
            f"val_loss={val_loss:.4f} | val_token_acc={val_token_acc:.2f}% | "
            f"val_action_token_acc={val_action_token_acc:.2f}% | "
            f"val_planner_MRR={planner_val_mrr} | "
            f"val_planner_NDCG@{checkpoint_k}={planner_val_ndcg} | "
            f"val_planner_HR@{checkpoint_k}={planner_val_hr}"
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping: sin mejora de val_loss por {patience} epocas.")
            break

    if best_checkpoint_state is not None:
        model.load_state_dict(best_checkpoint_state)
        print(
            "Checkpoint seleccionado por métrica de acción en val -> "
            f"metric={checkpoint_metric_name}, epoch={best_checkpoint_epoch}, {best_checkpoint_aux}"
        )
    elif best_val_loss_state is not None:
        model.load_state_dict(best_val_loss_state)
        print("Checkpoint de fallback seleccionado por val_loss.")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": dict(CONFIG),
        "transition_dim": transition_dim,
        "num_bins": num_bins,
        "action_dim": action_dim,
        "action_position": action_position,
        "reward_position": reward_position,
        "value_position": value_position,
        "stop_token_id": stop_token_id,
        "global_vocab_size": global_vocab_size,
        "model_vocab_size": model_vocab_size,
        "pad_token_id": pad_token_id,
        "block_size": block_size,
    }
    torch.save(checkpoint, model_path)
    print(f"Modelo guardado en: {model_path}")

    print("\n=== Evaluacion Test (token-level) ===")
    for split_name in test_split_names:
        with torch.no_grad():
            test_loss, test_token_acc, test_action_token_acc = run_epoch(
                model=model,
                loader=test_loaders[split_name],
                optimizer=None,
                criterion=criterion,
                device=device,
                grad_clip_norm=float(CONFIG["grad_clip_norm"]),
                num_bins=num_bins,
                action_position=action_position,
                action_dim=action_dim,
                amp_dtype=amp_dtype,
            )
        test_ppl = float(np.exp(min(test_loss, 20.0)))
        print(
            f"[{split_name}] "
            f"TT_token_loss={test_loss:.4f} | "
            f"TT_token_ppl={test_ppl:.4f} | "
            f"TT_token_acc={test_token_acc:.2f}% | "
            f"TT_action_token_acc={test_action_token_acc:.2f}%"
        )

    if bool(CONFIG["planner_eval_enabled"]):
        discretizer_data = _load_discretizer(discretizer_path)
        reward_decoder = ScalarBinDecoder(discretizer_data["reward_thresholds"])
        value_decoder = ScalarBinDecoder(discretizer_data["value_thresholds"])

        planner = TrajectoryBeamPlanner(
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
            beam_width=int(CONFIG["planner_beam_width"]),
            expand_candidates_per_beam=int(CONFIG["planner_expand_candidates_per_beam"]),
            horizon_transitions=int(CONFIG["planner_horizon_transitions"]),
            value_weight=float(CONFIG["planner_value_weight"]),
            logprob_weight=float(CONFIG["planner_logprob_weight"]),
        )

        topk = [int(k) for k in CONFIG["planner_topk"]]
        pop_ranking = popularity_ranking_from_train_tokens(
            split_data=train_data,
            transition_dim=transition_dim,
            action_position=action_position,
            num_bins=num_bins,
            action_dim=action_dim,
        )
        print("\n=== Evaluacion Test (TT-planner) ===")
        for split_name, test_data in test_splits.items():
            planner_scores, planner_targets = collect_planner_action_scores(
                planner=planner,
                split_data=test_data,
                transition_dim=transition_dim,
                action_position=action_position,
                num_bins=num_bins,
                action_dim=action_dim,
                max_trajectories=CONFIG["planner_eval_max_trajectories"],
                max_steps_per_traj=CONFIG["planner_eval_max_steps_per_traj"],
                max_action_candidates=CONFIG["planner_eval_action_candidates"],
            )
            tt_planner_metrics = topk_metrics_from_scores(planner_scores, planner_targets, topk)
            pop_metrics = topk_metrics_from_fixed_ranking(pop_ranking, planner_targets, topk)
            print(
                f"[{split_name}] Planner setup -> "
                f"horizon={int(CONFIG['planner_horizon_transitions'])}, "
                f"beam_width={int(CONFIG['planner_beam_width'])}, "
                f"expand_per_beam={int(CONFIG['planner_expand_candidates_per_beam'])}, "
                f"max_action_candidates={CONFIG['planner_eval_action_candidates']}, "
                f"eval_samples={int(planner_targets.numel())}"
            )
            print(format_metrics(f"TrajectoryTransformerPlanner [{split_name}]", tt_planner_metrics, topk))
            print(format_metrics(f"Popularity [{split_name}]", pop_metrics, topk))


if __name__ == "__main__":
    main()
