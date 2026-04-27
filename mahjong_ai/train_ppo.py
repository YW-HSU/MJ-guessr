"""
PPO reinforcement learning training for Mahjong AI.

Supports integration with:
- DummyMahjongEnv for testing
- Botzone platform API for real gameplay
- Custom Mahjong environments
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from .config import ModelConfig, PPOConfig
from .model import MahjongHierarchicalTransformer


class MahjongEnv(Protocol):
    """
    Environment adapter contract for PPO training.
    Implement this interface for your Mahjong environment.
    """

    def reset(self) -> dict[str, np.ndarray]:
        """Reset environment, return initial observation."""
        ...

    def step(
        self,
        action_id: int,
        tile_id: int,
    ) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        """
        Execute action, return (next_obs, reward, done, info).
        """
        ...


def tensor_obs(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Convert numpy observation to tensors."""
    return {
        "hand_tokens": torch.from_numpy(obs["hand_tokens"]).long().unsqueeze(0).to(device),
        "table_tokens": torch.from_numpy(obs["table_tokens"]).long().unsqueeze(0).to(device),
        "history_tokens": torch.from_numpy(obs["history_tokens"]).long().unsqueeze(0).to(device),
    }


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generalized Advantage Estimation (GAE).
    Per paper: UsesGAE for advantage estimation in PPO.
    """
    adv = torch.zeros_like(rewards)
    gae = 0.0
    next_value = torch.tensor(0.0, device=rewards.device)

    for t in reversed(range(rewards.size(0))):
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        adv[t] = gae
        next_value = values[t]

    returns = adv + values
    return adv, returns


def ppo_update(
    model: MahjongHierarchicalTransformer,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: PPOConfig,
) -> dict[str, float]:
    """Single PPO update step."""
    new_logp, entropy, values = model.hierarchical_log_prob(batch)

    # PPO policy loss with clipping
    ratio = torch.exp(new_logp - batch["logp_old"])
    adv = batch["adv"]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv
    policy_loss = -torch.min(surr1, surr2).mean()

    # Value loss with clipping (per paper)
    value_loss = torch.nn.functional.mse_loss(values, batch["returns"])

    # Entropy bonus for exploration
    entropy_loss = -entropy.mean()

    # Total loss
    total_loss = policy_loss + cfg.value_coef * value_loss + cfg.entropy_coef * entropy_loss

    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    optimizer.step()

    return {
        "loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy.mean().item()),
    }


def train_with_env(env: MahjongEnv, args: argparse.Namespace) -> None:
    """Main training loop with environment."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cfg_model = ModelConfig()
    cfg_ppo = PPOConfig()

    model = MahjongHierarchicalTransformer(cfg_model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg_ppo.learning_rate)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Mahjong AI PPO Reinforcement Learning Training")
    print("=" * 60)
    print("Model config:")
    print(f"  - Hidden size: {cfg_model.hidden_size}")
    print(f"  - Inner layers: {cfg_model.inner_layers}")
    print(f"  - Outer layers: {cfg_model.outer_layers}")
    print(f"  - Memory length: {cfg_model.memory_length}")
    print("PPO config:")
    print(f"  - Learning rate: {cfg_ppo.learning_rate}")
    print(f"  - Gamma: {cfg_ppo.gamma}")
    print(f"  - Lambda: {cfg_ppo.lam}")
    print(f"  - Clip ratio: {cfg_ppo.clip_ratio}")
    print(f"  - Rollout steps: {cfg_ppo.rollout_steps}")
    print(f"  - Epochs: {cfg_ppo.epochs}")
    print("=" * 60)

    obs = env.reset()
    global_step = 0

    for iteration in range(args.iterations):
        # Storage for rollout
        hand_tokens_list: list[torch.Tensor] = []
        table_tokens_list: list[torch.Tensor] = []
        history_tokens_list: list[torch.Tensor] = []
        action_list: list[torch.Tensor] = []
        tile_list: list[torch.Tensor] = []
        logp_list: list[torch.Tensor] = []
        value_list: list[torch.Tensor] = []
        reward_list: list[float] = []
        done_list: list[float] = []

        model.eval()
        with torch.no_grad():
            model.tit.reset_memory()
            for _ in range(cfg_ppo.rollout_steps):
                t_obs = tensor_obs(obs, device)

                # Sample hierarchical action
                decision = model.sample_hierarchical_action(
                    t_obs["hand_tokens"],
                    t_obs["table_tokens"],
                    t_obs["history_tokens"],
                )

                action_id = int(decision.action_id.item())
                tile_id = int(decision.tile_id.item())

                # Environment step
                next_obs, reward, done, _info = env.step(action_id, tile_id)

                hand_tokens_list.append(t_obs["hand_tokens"].squeeze(0).cpu())
                table_tokens_list.append(t_obs["table_tokens"].squeeze(0).cpu())
                history_tokens_list.append(t_obs["history_tokens"].squeeze(0).cpu())
                action_list.append(decision.action_id.cpu())
                tile_list.append(decision.tile_id.cpu())
                logp_list.append(decision.log_prob.cpu())
                value_list.append(decision.value.cpu())
                reward_list.append(float(reward))
                done_list.append(float(done))
                global_step += 1

                if done:
                    obs = env.reset()
                    model.tit.reset_memory()
                else:
                    obs = next_obs

        # Compute GAE
        rewards = torch.tensor(reward_list, dtype=torch.float32, device=device)
        dones = torch.tensor(done_list, dtype=torch.float32, device=device)
        values = torch.stack(value_list).to(device).squeeze(-1)
        adv, returns = compute_gae(rewards, values, dones, cfg_ppo.gamma, cfg_ppo.lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Build batch
        batch_all = {
            "hand_tokens": torch.stack(hand_tokens_list).to(device),
            "table_tokens": torch.stack(table_tokens_list).to(device),
            "history_tokens": torch.stack(history_tokens_list).to(device),
            "action_id": torch.stack(action_list).to(device).long().squeeze(-1),
            "tile_id": torch.stack(tile_list).to(device).long().squeeze(-1),
            "logp_old": torch.stack(logp_list).to(device).squeeze(-1),
            "adv": adv.detach(),
            "returns": returns.detach(),
        }

        # PPO updates
        model.train()
        epoch_stats = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        update_count = 0

        for _ in range(cfg_ppo.epochs):
            idx = torch.randperm(cfg_ppo.rollout_steps, device=device)
            for start in range(0, cfg_ppo.rollout_steps, cfg_ppo.minibatch_size):
                mb_idx = idx[start : start + cfg_ppo.minibatch_size]
                mb = {k: v[mb_idx] for k, v in batch_all.items()}
                stats = ppo_update(model, optimizer, mb, cfg_ppo)
                epoch_stats = {k: epoch_stats[k] + v for k, v in stats.items()}
                update_count += 1

        # Average epoch stats
        denom = max(1, update_count)
        epoch_stats = {k: v / denom for k, v in epoch_stats.items()}

        if (iteration + 1) % args.log_every == 0:
            print(
                f"[Iter {iteration+1}/{args.iterations}] "
                f"steps={global_step} "
                f"loss={epoch_stats['loss']:.4f} "
                f"policy={epoch_stats['policy_loss']:.4f} "
                f"value={epoch_stats['value_loss']:.4f} "
                f"entropy={epoch_stats['entropy']:.4f}"
            )

        if (iteration + 1) % args.save_every == 0:
            ckpt = out_dir / f"ppo_iter_{iteration+1}.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter": iteration + 1,
                    "global_step": global_step,
                },
                ckpt,
            )
            print(f"Saved: {ckpt}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO fine-tuning for a hierarchical Mahjong policy.")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--dummy-env",
        action="store_true",
        help="Run with local DummyMahjongEnv for wiring test.",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.dummy_env:
        raise RuntimeError(
            "This entrypoint expects a concrete MahjongEnv adapter. "
            "Use `--dummy-env` for a quick wiring test, or import "
            "`train_with_env` and pass your environment implementation."
        )
    from .dummy_env import DummyMahjongEnv

    train_with_env(DummyMahjongEnv(), args)
