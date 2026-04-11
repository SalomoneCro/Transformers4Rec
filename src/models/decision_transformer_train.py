import os
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    "seed": 42,
    "epochs": 30,
    "batch_size": 128,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "d_model": 128,
    "num_layers": 3,
    "num_heads": 4,
    "dropout": 0.1,
    "max_context_len": 20,
    "topk": [5, 10],
    "grad_clip_norm": 1.0,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 1e-4,
    # early stopping se mantiene por val_loss (senal suave)
    # y el checkpoint final se selecciona por metrica downstream de accion en val.
    "checkpoint_selection_metric": "val_mrr",  # "val_mrr", "val_ndcg", "val_hr", "val_loss"
    "checkpoint_selection_k": 10,
    "target_return_hint_quantile": 0.9,
    "test_eval_mode": "both",  # "teacher_forced", "manual_target_return", "both"
    "manual_test_target_return": 3,  # None => usa target_return_hint_quantile sobre train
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
    train_path = os.path.join(processed_dir, "tensor_dataset_train.pt")
    val_path = os.path.join(processed_dir, "tensor_dataset_val.pt")
    test_path = os.path.join(processed_dir, "tensor_dataset_test.pt")
    model_path = os.path.join(project_root, "models", "modelo_decision_transformer.pth")
    return train_path, val_path, test_path, model_path


def _load_split_tensor(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el split tensorizado: {path}. "
            "Primero ejecuta src/data/generate_temporal_splits.py para regenerar train/val/test."
        )
    data = torch.load(path)
    required = ("rtgs", "timesteps")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(
            f"El archivo {path} no contiene {missing}. "
            "Regenera el dataset tensorizado y luego los splits temporales."
        )
    return data


def _build_loader(split_data: Dict[str, torch.Tensor], batch_size: int, shuffle: bool) -> DataLoader:
    # DT necesita las cuatro modalidades persistidas por timestep.
    states = split_data["states"].float()
    actions = split_data["actions"].long()
    rtgs = split_data["rtgs"].float()
    timesteps = split_data["timesteps"].long()
    masks = split_data["attention_mask"].float()
    dataset = TensorDataset(states, actions, rtgs, timesteps, masks)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        max_context_len: int,
        max_timestep: int,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.d_model = d_model
        self.max_context_len = max_context_len
        self.max_timestep = max_timestep
        self.pad_action_id = act_dim

        self.embed_state = nn.Linear(state_dim, d_model)
        self.embed_action = nn.Embedding(act_dim + 1, d_model)
        self.embed_return = nn.Linear(1, d_model)
        self.embed_timestep = nn.Embedding(max_timestep + 1, d_model)
        self.embed_ln = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.predict_action = nn.Linear(d_model, act_dim)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def _stack_modalities(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = attention_mask.bool()
        clamped_timesteps = timesteps.clamp(min=0, max=self.max_timestep)

        action_tokens = actions.clone().long()
        action_tokens[~valid_mask] = self.pad_action_id

        time_embeddings = self.embed_timestep(clamped_timesteps)
        state_embeddings = self.embed_state(states) + time_embeddings
        action_embeddings = self.embed_action(action_tokens) + time_embeddings
        returns_embeddings = self.embed_return(returns_to_go) + time_embeddings

        # Secuencia paper-style: (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        stacked_inputs = torch.stack(
            (returns_embeddings, state_embeddings, action_embeddings),
            dim=1,
        ).permute(0, 2, 1, 3).reshape(states.size(0), 3 * states.size(1), self.d_model)
        stacked_inputs = self.embed_ln(stacked_inputs)

        stacked_attention_mask = torch.stack(
            (attention_mask, attention_mask, attention_mask),
            dim=1,
        ).permute(0, 2, 1).reshape(states.size(0), 3 * states.size(1))

        return stacked_inputs, stacked_attention_mask

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if attention_mask.dim() == 3:
            attention_mask = attention_mask.squeeze(-1)
        attention_mask = attention_mask.float()

        # El transformer opera sobre la secuencia intercalada de modalidades.
        stacked_inputs, stacked_attention_mask = self._stack_modalities(
            states=states,
            actions=actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )
        stacked_inputs = stacked_inputs * stacked_attention_mask.unsqueeze(-1)

        hidden = self.encoder(
            stacked_inputs,
            mask=self._causal_mask(stacked_inputs.size(1), stacked_inputs.device),
            src_key_padding_mask=~stacked_attention_mask.bool(),
        )
        hidden = hidden * stacked_attention_mask.unsqueeze(-1)

        batch_size, seq_len = states.size(0), states.size(1)
        hidden = hidden.reshape(batch_size, seq_len, 3, self.d_model).permute(0, 2, 1, 3)
        # El token de estado s_t es el que predice a_t.
        return self.predict_action(hidden[:, 1])

    @torch.no_grad()
    def get_action(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        # Helper de inferencia paper-style: usa un target return dado por el usuario.
        states = states.reshape(1, -1, self.state_dim).to(dtype=torch.float32)

        actions = actions.reshape(1, -1)
        if actions.dim() == 3 and actions.size(-1) == 1:
            actions = actions.squeeze(-1)
        actions = actions.to(dtype=torch.long)

        returns_to_go = returns_to_go.reshape(1, -1, 1).to(dtype=torch.float32)
        timesteps = timesteps.reshape(1, -1).to(dtype=torch.long)

        states = states[:, -self.max_context_len :]
        actions = actions[:, -self.max_context_len :]
        returns_to_go = returns_to_go[:, -self.max_context_len :]
        timesteps = timesteps[:, -self.max_context_len :]

        seq_len = states.size(1)
        if seq_len < self.max_context_len:
            pad_len = self.max_context_len - seq_len
            # Mantenemos padding a la derecha para no romper el esquema usado en train.
            states = torch.cat(
                [
                    states,
                    torch.zeros((1, pad_len, self.state_dim), device=states.device),
                ],
                dim=1,
            )
            actions = torch.cat(
                [
                    actions,
                    torch.full((1, pad_len), self.pad_action_id, dtype=torch.long, device=actions.device),
                ],
                dim=1,
            )
            returns_to_go = torch.cat(
                [
                    returns_to_go,
                    torch.zeros((1, pad_len, 1), device=returns_to_go.device),
                ],
                dim=1,
            )
            timesteps = torch.cat(
                [
                    timesteps,
                    torch.zeros((1, pad_len), dtype=torch.long, device=timesteps.device),
                ],
                dim=1,
            )
            attention_mask = torch.cat(
                [
                    torch.ones((1, seq_len), dtype=torch.float32, device=states.device),
                    torch.zeros((1, pad_len), dtype=torch.float32, device=states.device),
                ],
                dim=1,
            )
        else:
            attention_mask = torch.ones((1, seq_len), dtype=torch.float32, device=states.device)

        logits = self.forward(
            states=states,
            actions=actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )
        return logits[0, seq_len - 1]


def _flatten_valid_positions(
    logits: torch.Tensor,
    actions: torch.Tensor,
    masks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if masks.dim() == 3:
        masks = masks.squeeze(-1)
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = actions.view(-1).long()
    valid_idx = masks.view(-1) > 0
    return logits_flat[valid_idx], targets_flat[valid_idx]


def _prepare_batch(
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Centraliza casting, squeeze y sanitizado de NaN/Inf.
    states, actions, rtgs, timesteps, masks = batch
    states = torch.nan_to_num(states.to(device), nan=0.0, posinf=0.0, neginf=0.0)
    actions = actions.squeeze(-1).to(device)
    rtgs = torch.nan_to_num(rtgs.to(device), nan=0.0, posinf=0.0, neginf=0.0)
    timesteps = timesteps.to(device)
    masks = masks.to(device)
    return states, actions, rtgs, timesteps, masks


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    skipped_non_finite = 0

    for batch in loader:
        states, actions, rtgs, timesteps, masks = _prepare_batch(batch, device)

        optimizer.zero_grad()
        logits = model(states, actions, rtgs, timesteps, masks)
        logits_valid, targets_valid = _flatten_valid_positions(logits, actions, masks)
        if targets_valid.numel() == 0:
            continue

        loss = criterion(logits_valid, targets_valid)
        if not torch.isfinite(loss):
            skipped_non_finite += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        total_loss += loss.item()
        pred = logits_valid.argmax(dim=1)
        total_correct += (pred == targets_valid).sum().item()
        total_count += targets_valid.numel()

    if skipped_non_finite > 0:
        print(f"⚠️ Batches omitidos por loss no finita: {skipped_non_finite}")
    return total_loss / max(1, len(loader)), (100.0 * total_correct / max(1, total_count))


@torch.no_grad()
def collect_eval_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    for batch in loader:
        states, actions, rtgs, timesteps, masks = _prepare_batch(batch, device)
        logits = model(states, actions, rtgs, timesteps, masks)
        logits_valid, targets_valid = _flatten_valid_positions(logits, actions, masks)
        if targets_valid.numel() == 0:
            continue

        all_logits.append(logits_valid.cpu())
        all_targets.append(targets_valid.cpu())

    if not all_logits:
        return torch.empty(0, 0), torch.empty(0, dtype=torch.long)
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


def _rewards_from_rtg(rtgs: torch.Tensor) -> torch.Tensor:
    # Con gamma=1, r_t = RTG_t - RTG_{t+1}.
    rewards = torch.zeros_like(rtgs)
    if rtgs.numel() == 0:
        return rewards
    if rtgs.numel() > 1:
        rewards[:-1] = rtgs[:-1] - rtgs[1:]
    rewards[-1] = rtgs[-1]
    return rewards


@torch.no_grad()
def collect_eval_logits_manual_target_return(
    model: DecisionTransformer,
    loader: DataLoader,
    device: torch.device,
    initial_target_return: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    for batch in loader:
        states, actions, rtgs, timesteps, masks = _prepare_batch(batch, device)
        valid_masks = masks.squeeze(-1) if masks.dim() == 3 else masks

        for i in range(states.size(0)):
            valid_len = int((valid_masks[i] > 0).sum().item())
            if valid_len == 0:
                continue

            seq_states = states[i, :valid_len]
            seq_actions = actions[i, :valid_len]
            seq_timesteps = timesteps[i, :valid_len]
            seq_rtgs = rtgs[i, :valid_len].squeeze(-1)
            # Seguimos en evaluación offline: el historial es logueado y solo cambia
            # la condición de retorno, no el entorno ni los estados siguientes.
            seq_rewards = _rewards_from_rtg(seq_rtgs)

            running_return = torch.tensor(float(initial_target_return), dtype=torch.float32, device=device)
            target_return_history = torch.empty(valid_len, dtype=torch.float32, device=device)

            for t in range(valid_len):
                target_return_history[t] = running_return
                action_context = seq_actions[: t + 1].clone()
                action_context[-1] = model.pad_action_id

                logits_t = model.get_action(
                    states=seq_states[: t + 1],
                    actions=action_context,
                    returns_to_go=target_return_history[: t + 1],
                    timesteps=seq_timesteps[: t + 1],
                )
                if not torch.isfinite(logits_t).all():
                    continue

                all_logits.append(logits_t.cpu().unsqueeze(0))
                all_targets.append(seq_actions[t].cpu().view(1))
                running_return = running_return - seq_rewards[t]

    if not all_logits:
        return torch.empty(0, 0), torch.empty(0, dtype=torch.long)
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


def _dcg_gain(rank: int) -> float:
    return 1.0 / np.log2(rank + 2.0)


def topk_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ks: Sequence[int],
) -> Dict[str, float]:
    if logits.numel() == 0 or targets.numel() == 0:
        metrics = {f"HR@{k}": 0.0 for k in ks}
        metrics.update({f"NDCG@{k}": 0.0 for k in ks})
        metrics["MRR"] = 0.0
        return metrics

    ranking = torch.argsort(logits, dim=1, descending=True)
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


def popularity_ranking_from_train(loader: DataLoader, num_actions: int) -> torch.Tensor:
    counts = torch.zeros(num_actions, dtype=torch.long)
    for _, actions, _, _, masks in loader:
        actions = actions.squeeze(-1)
        valid = masks.view(-1) > 0
        y = actions.view(-1)[valid]
        if y.numel() == 0:
            continue
        counts += torch.bincount(y, minlength=num_actions)
    return torch.argsort(counts, descending=True)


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


def checkpoint_selection_score(
    metric_name: str,
    val_loss: float,
    val_metrics: Dict[str, float],
    k: int,
) -> float:
    metric = str(metric_name).strip().lower()
    if metric == "val_loss":
        return -float(val_loss)  # max score => min loss
    if metric == "val_mrr":
        return float(val_metrics["MRR"])
    if metric == "val_ndcg":
        return float(val_metrics[f"NDCG@{int(k)}"])
    if metric == "val_hr":
        return float(val_metrics[f"HR@{int(k)}"])
    raise ValueError(
        f"checkpoint_selection_metric={metric_name} no es valido. "
        "Usa: val_mrr, val_ndcg, val_hr o val_loss."
    )


def suggest_target_return(split_data: Dict[str, torch.Tensor], quantile: float) -> float:
    # Toma RTG inicial por trayectoria para sugerir una escala razonable de conditioning.
    rtgs = split_data["rtgs"].float().squeeze(-1)
    masks = split_data["attention_mask"].float().squeeze(-1)

    initial_returns: List[float] = []
    for seq_rtgs, seq_mask in zip(rtgs, masks):
        valid_positions = torch.nonzero(seq_mask > 0, as_tuple=False).view(-1)
        if valid_positions.numel() == 0:
            continue
        initial_returns.append(float(seq_rtgs[int(valid_positions[0])].item()))

    if not initial_returns:
        return 0.0
    return float(np.quantile(np.array(initial_returns, dtype=np.float32), quantile))


def summarize_observed_rtgs(split_data: Dict[str, torch.Tensor]) -> Dict[str, float]:
    # Resume la escala real de RTG del split para contextualizar el modo teacher-forced.
    rtgs = split_data["rtgs"].float().squeeze(-1)
    masks = split_data["attention_mask"].float().squeeze(-1)

    initial_returns: List[float] = []
    all_valid_rtgs: List[float] = []
    for seq_rtgs, seq_mask in zip(rtgs, masks):
        valid_positions = torch.nonzero(seq_mask > 0, as_tuple=False).view(-1)
        if valid_positions.numel() == 0:
            continue
        initial_returns.append(float(seq_rtgs[int(valid_positions[0])].item()))
        all_valid_rtgs.extend(seq_rtgs[valid_positions].cpu().tolist())

    if not initial_returns or not all_valid_rtgs:
        return {
            "initial_mean": 0.0,
            "initial_median": 0.0,
            "initial_p90": 0.0,
            "step_mean": 0.0,
            "step_median": 0.0,
        }

    initial_np = np.array(initial_returns, dtype=np.float32)
    all_valid_np = np.array(all_valid_rtgs, dtype=np.float32)
    return {
        "initial_mean": float(initial_np.mean()),
        "initial_median": float(np.median(initial_np)),
        "initial_p90": float(np.quantile(initial_np, 0.9)),
        "step_mean": float(all_valid_np.mean()),
        "step_median": float(np.median(all_valid_np)),
    }


def resolve_manual_target_return(train_data: Dict[str, torch.Tensor]) -> float:
    # Permite fijar manualmente el RTG o derivarlo desde train cuando no se explicita.
    configured = CONFIG.get("manual_test_target_return")
    if configured is not None:
        return float(configured)
    return suggest_target_return(
        train_data,
        quantile=float(CONFIG["target_return_hint_quantile"]),
    )


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path, val_path, test_path, model_path = _resolve_paths()
    print(f"📂 Cargando splits persistidos:\n- {train_path}\n- {val_path}\n- {test_path}")

    train_data = _load_split_tensor(train_path)
    val_data = _load_split_tensor(val_path)
    test_data = _load_split_tensor(test_path)

    state_dim = int(train_data["state_dim"])
    act_dim = int(train_data["act_dim"])
    seq_len = int(train_data["states"].shape[1])
    max_timestep = max(
        int(train_data.get("max_timestep", train_data["timesteps"].max().item())),
        int(val_data.get("max_timestep", val_data["timesteps"].max().item())),
        int(test_data.get("max_timestep", test_data["timesteps"].max().item())),
    )
    print(
        "Dimensiones -> "
        f"state_dim={state_dim}, act_dim={act_dim}, context_len={seq_len}, max_timestep={max_timestep}"
    )

    max_context = max(int(CONFIG["max_context_len"]), seq_len)
    model = DecisionTransformer(
        state_dim=state_dim,
        act_dim=act_dim,
        d_model=int(CONFIG["d_model"]),
        num_layers=int(CONFIG["num_layers"]),
        num_heads=int(CONFIG["num_heads"]),
        dropout=float(CONFIG["dropout"]),
        max_context_len=max_context,
        max_timestep=max_timestep,
    ).to(device)

    batch_size = int(CONFIG["batch_size"])
    topk = [int(k) for k in CONFIG["topk"]]
    ckpt_k = int(CONFIG["checkpoint_selection_k"])
    val_metric_ks = sorted(set(topk + [ckpt_k]))
    checkpoint_metric_name = str(CONFIG["checkpoint_selection_metric"]).strip().lower()
    train_loader = _build_loader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = _build_loader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = _build_loader(test_data, batch_size=batch_size, shuffle=False)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(CONFIG["lr"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_val_loss_state = None
    best_checkpoint_state = None
    best_checkpoint_score = float("-inf")
    best_checkpoint_epoch = 0
    best_checkpoint_aux = ""
    epochs_without_improvement = 0
    patience = int(CONFIG["early_stopping_patience"])
    min_delta = float(CONFIG["early_stopping_min_delta"])

    epochs = int(CONFIG["epochs"])
    print(f"🚀 Entrenando Decision Transformer por {epochs} épocas...")
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            grad_clip_norm=float(CONFIG["grad_clip_norm"]),
        )
        val_logits, val_targets = collect_eval_logits(model, val_loader, device)
        if val_targets.numel() == 0:
            val_loss = float("inf")
            val_metrics = {f"HR@{k}": 0.0 for k in val_metric_ks}
            val_metrics.update({f"NDCG@{k}": 0.0 for k in val_metric_ks})
            val_metrics["MRR"] = 0.0
        elif not torch.isfinite(val_logits).all():
            val_loss = float("inf")
            val_metrics = {f"HR@{k}": 0.0 for k in val_metric_ks}
            val_metrics.update({f"NDCG@{k}": 0.0 for k in val_metric_ks})
            val_metrics["MRR"] = 0.0
        else:
            val_loss = criterion(val_logits, val_targets).item()
            val_metrics = topk_metrics_from_logits(val_logits, val_targets, val_metric_ks)

        selection_score = checkpoint_selection_score(
            metric_name=checkpoint_metric_name,
            val_loss=val_loss,
            val_metrics=val_metrics,
            k=ckpt_k,
        )
        if selection_score > best_checkpoint_score:
            best_checkpoint_score = selection_score
            best_checkpoint_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_checkpoint_epoch = epoch + 1
            best_checkpoint_aux = (
                f"val_loss={val_loss:.4f} | val_MRR={val_metrics['MRR']:.4f} | "
                f"val_NDCG@{ckpt_k}={val_metrics[f'NDCG@{ckpt_k}']:.4f} | "
                f"val_HR@{ckpt_k}={val_metrics[f'HR@{ckpt_k}']:.4f}"
            )

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_val_loss_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} | val_MRR={val_metrics['MRR']:.4f} | "
            f"val_NDCG@{ckpt_k}={val_metrics[f'NDCG@{ckpt_k}']:.4f} | "
            f"val_HR@{ckpt_k}={val_metrics[f'HR@{ckpt_k}']:.4f}"
        )
        if epochs_without_improvement >= patience:
            print(
                "⏹️ Early stopping activado: "
                f"sin mejora de val_loss por {patience} épocas."
            )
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

    torch.save(model.state_dict(), model_path)
    print(f"💾 Modelo guardado en: {model_path}")

    popularity_rank = popularity_ranking_from_train(train_loader, num_actions=act_dim)
    target_hint = suggest_target_return(train_data, quantile=float(CONFIG["target_return_hint_quantile"]))
    manual_target_return = resolve_manual_target_return(train_data)
    observed_test_rtg_summary = summarize_observed_rtgs(test_data)
    test_eval_mode = str(CONFIG["test_eval_mode"]).strip().lower()
    valid_modes = {"teacher_forced", "manual_target_return", "both"}
    if test_eval_mode not in valid_modes:
        raise ValueError(
            f"CONFIG['test_eval_mode']={CONFIG['test_eval_mode']} no es valido. "
            f"Usa uno de: {sorted(valid_modes)}"
        )

    print("\n=== Evaluacion Test ===")
    if test_eval_mode in {"teacher_forced", "both"}:
        test_logits, test_targets = collect_eval_logits(model, test_loader, device)
        dt_metrics = topk_metrics_from_logits(test_logits, test_targets, topk)
        pop_metrics = topk_metrics_from_fixed_ranking(popularity_rank, test_targets, topk)
        print("Modo teacher-forced: usa el rtg observado del dataset.")
        print(
            "RTG real observado en test -> "
            f"inicial_mean={observed_test_rtg_summary['initial_mean']:.4f} | "
            f"inicial_median={observed_test_rtg_summary['initial_median']:.4f} | "
            f"inicial_p90={observed_test_rtg_summary['initial_p90']:.4f} | "
            f"por_paso_mean={observed_test_rtg_summary['step_mean']:.4f} | "
            f"por_paso_median={observed_test_rtg_summary['step_median']:.4f}"
        )
        print(format_metrics("DecisionTransformer TF", dt_metrics, topk))
        print(format_metrics("Popularity TF", pop_metrics, topk))

    if test_eval_mode in {"manual_target_return", "both"}:
        manual_logits, manual_targets = collect_eval_logits_manual_target_return(
            model,
            test_loader,
            device,
            initial_target_return=manual_target_return,
        )
        dt_manual_metrics = topk_metrics_from_logits(manual_logits, manual_targets, topk)
        pop_manual_metrics = topk_metrics_from_fixed_ranking(popularity_rank, manual_targets, topk)
        print(
            "Modo manual_target_return: usa un target return inicial configurable "
            f"de {manual_target_return:.4f}"
        )
        print(format_metrics("DecisionTransformer ManualRTG", dt_manual_metrics, topk))
        print(format_metrics("Popularity ManualRTG", pop_manual_metrics, topk))

    print(
        "Sugerencia de target return inicial para inferencia paper-style: "
        f"{target_hint:.4f} (cuantil {float(CONFIG['target_return_hint_quantile']):.2f} en train)"
    )


if __name__ == "__main__":
    main()
