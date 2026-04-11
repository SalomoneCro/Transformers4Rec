import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# =========================
# PANEL DE CONTROL
# =========================
CONFIG = {
    "seed": 42,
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
    "max_train_windows": None,  # int o None
    "max_val_windows": None,  # int o None
    "max_test_windows": None,  # int o None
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
    train_path = os.path.join(processed_dir, "tt_dataset_train.pt")
    val_path = os.path.join(processed_dir, "tt_dataset_val.pt")
    test_path = os.path.join(processed_dir, "tt_dataset_test.pt")
    model_path = os.path.join(project_root, "models", "modelo_trajectory_transformer_tokens.pth")
    return train_path, val_path, test_path, model_path


def _load_split_tensor(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe el split TT: {path}. "
            "Primero ejecuta src/data/build_tt_dataset.py."
        )
    data = torch.load(path)
    required = ("token_trajectories", "transition_dim", "num_bins", "action_position", "stop_token_id")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"El split {path} no contiene claves requeridas: {missing}")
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
    input_ids = input_ids.to(device)
    targets = targets.to(device)
    valid_mask = valid_mask.to(device)
    return input_ids, targets, valid_mask


def _action_target_mask(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    num_bins: int,
    action_position: int,
) -> torch.Tensor:
    action_low = int(action_position * num_bins)
    action_high = int((action_position + 1) * num_bins)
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
            optimizer.zero_grad()

        logits = model(input_ids=input_ids, attention_mask=valid_mask)
        loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
        if not torch.isfinite(loss):
            skipped_non_finite += 1
            continue

        if train_mode:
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


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path, val_path, test_path, model_path = _resolve_paths()
    print(f"Cargando TT splits:\n- {train_path}\n- {val_path}\n- {test_path}")

    train_data = _load_split_tensor(train_path)
    val_data = _load_split_tensor(val_path)
    test_data = _load_split_tensor(test_path)

    transition_dim = int(train_data["transition_dim"])
    num_bins = int(train_data["num_bins"])
    action_position = int(train_data["action_position"])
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
        f"transition_dim={transition_dim}, num_bins={num_bins}, "
        f"action_position={action_position}, stop_token_id={stop_token_id}, "
        f"global_vocab_size={global_vocab_size}, model_vocab_size={model_vocab_size}"
    )
    print(
        "Ventanas -> "
        f"context_transitions={context_transitions}, block_size_tokens={block_size}, "
        f"stride_tokens={stride_tokens}"
    )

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
    test_dataset = TokenWindowDataset(
        split_data=test_data,
        block_size=block_size,
        stride_tokens=stride_tokens,
        pad_token_id=pad_token_id,
        max_windows=CONFIG["max_test_windows"],
    )

    batch_size = int(CONFIG["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(
        "Windows por split -> "
        f"train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}"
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
    best_state = None
    epochs_without_improvement = 0
    patience = int(CONFIG["early_stopping_patience"])
    min_delta = float(CONFIG["early_stopping_min_delta"])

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
            )

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_token_acc={train_token_acc:.2f}% | "
            f"train_action_token_acc={train_action_token_acc:.2f}% | "
            f"val_loss={val_loss:.4f} | val_token_acc={val_token_acc:.2f}% | "
            f"val_action_token_acc={val_action_token_acc:.2f}%"
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping: sin mejora de val_loss por {patience} epocas.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": dict(CONFIG),
        "transition_dim": transition_dim,
        "num_bins": num_bins,
        "action_position": action_position,
        "stop_token_id": stop_token_id,
        "global_vocab_size": global_vocab_size,
        "model_vocab_size": model_vocab_size,
        "pad_token_id": pad_token_id,
        "block_size": block_size,
    }
    torch.save(checkpoint, model_path)
    print(f"Modelo guardado en: {model_path}")

    with torch.no_grad():
        test_loss, test_token_acc, test_action_token_acc = run_epoch(
            model=model,
            loader=test_loader,
            optimizer=None,
            criterion=criterion,
            device=device,
            grad_clip_norm=float(CONFIG["grad_clip_norm"]),
            num_bins=num_bins,
            action_position=action_position,
        )
    test_ppl = float(np.exp(min(test_loss, 20.0)))

    print("\n=== Evaluacion Test (token-level) ===")
    print(
        f"TT_token_loss={test_loss:.4f} | "
        f"TT_token_ppl={test_ppl:.4f} | "
        f"TT_token_acc={test_token_acc:.2f}% | "
        f"TT_action_token_acc={test_action_token_acc:.2f}%"
    )


if __name__ == "__main__":
    main()
