"""Supervised learning training for the Mahjong AI policy."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import ModelConfig, SLConfig
from .model import MahjongHierarchicalTransformer, to_device


class MahjongSLDataset(Dataset[dict[str, torch.Tensor]]):
    """
    Dataset for supervised learning.
    Expected NPZ keys:
    - hand_tokens: [N, H]
    - table_tokens: [N, T]
    - history_tokens: [N, R]
    - action_label: [N] - Action decision labels
    - claim_label: [N] - Claim decision labels (tile selection for claim actions)
    - discard_label: [N] - Discard decision labels
    """

    def __init__(self, npz_path: Path) -> None:
        raw = np.load(npz_path)
        self.data = {
            "hand_tokens": torch.from_numpy(raw["hand_tokens"]).long(),
            "table_tokens": torch.from_numpy(raw["table_tokens"]).long(),
            "history_tokens": torch.from_numpy(raw["history_tokens"]).long(),
            "action_label": torch.from_numpy(raw["action_label"]).long(),
            "claim_label": torch.from_numpy(raw["claim_label"]).long(),
            "discard_label": torch.from_numpy(raw["discard_label"]).long(),
        }
        n = self.data["action_label"].shape[0]
        for key, value in self.data.items():
            if value.shape[0] != n:
                raise ValueError(f"Key {key} has inconsistent batch size: {value.shape[0]} vs {n}")
        self.length = n

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data.items()}


def train(args: argparse.Namespace) -> None:
    """Train the model using supervised learning."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cfg_model = ModelConfig()
    cfg_sl = SLConfig()

    dataset = MahjongSLDataset(Path(args.train_npz))
    loader = DataLoader(
        dataset,
        batch_size=cfg_sl.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = MahjongHierarchicalTransformer(cfg_model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg_sl.learning_rate,
        weight_decay=cfg_sl.weight_decay,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Mahjong AI Supervised Learning Training")
    print("=" * 60)
    print("Model config:")
    print(f"  - Hidden size: {cfg_model.hidden_size}")
    print(f"  - Inner layers: {cfg_model.inner_layers}")
    print(f"  - Outer layers: {cfg_model.outer_layers}")
    print(f"  - Memory length: {cfg_model.memory_length}")
    print(f"  - Heads: {cfg_model.num_heads}")
    print(f"SL config:")
    print(f"  - Learning rate: {cfg_sl.learning_rate}")
    print(f"  - Batch size: {cfg_sl.batch_size}")
    print(f"  - Epochs: {cfg_sl.epochs}")
    print(f"Train samples: {len(dataset)}")
    print("=" * 60)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} (~{total_params/1e6:.1f}M)")

    model.train()
    global_step = 0

    for epoch in range(cfg_sl.epochs):
        running = {"total": 0.0, "action": 0.0, "claim": 0.0, "discard": 0.0, "count": 0}
        epoch_start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        epoch_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

        for batch in loader:
            batch = to_device(batch, device)
            loss_dict = model.sl_loss(batch)

            optimizer.zero_grad(set_to_none=True)
            loss_dict["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = batch["action_label"].size(0)
            running["total"] += float(loss_dict["total_loss"].item()) * bs
            running["action"] += float(loss_dict["action_loss"].item()) * bs
            running["claim"] += float(loss_dict["claim_loss"].item()) * bs
            running["discard"] += float(loss_dict["discard_loss"].item()) * bs
            running["count"] += bs
            global_step += 1

            if global_step % args.log_every == 0:
                denom = max(1, running["count"])
                print(
                    f"[Epoch {epoch+1}/{cfg_sl.epochs}] "
                    f"step={global_step} "
                    f"loss={running['total']/denom:.4f} "
                    f"action={running['action']/denom:.4f} "
                    f"claim={running['claim']/denom:.4f} "
                    f"discard={running['discard']/denom:.4f}"
                )

        # Epoch summary
        denom = max(1, running["count"])
        print(f"=== Epoch {epoch+1} Summary ===")
        print(f"  Avg loss: {running['total']/denom:.4f}")
        print(f"  Avg action loss: {running['action']/denom:.4f}")
        print(f"  Avg claim loss: {running['claim']/denom:.4f}")
        print(f"  Avg discard loss: {running['discard']/denom:.4f}")

        # Save checkpoint
        ckpt = out_dir / f"sl_epoch_{epoch+1}.pt"
        torch.save(
            {
"model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
            },
            ckpt,
        )
        print(f"Saved: {ckpt}")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supervised training for a hierarchical Mahjong policy model."
    )
    parser.add_argument("--train-npz", required=True)
    parser.add_argument("--out-dir", default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
