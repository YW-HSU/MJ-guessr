# Mahjong AI Reproduction Starter

This workspace contains a practical reproduction starter for:

`Transformer-based Mahjong AI with hierarchical decision-making and reward shaping`

## Repo status check (as of 2026-04-27)

The original paper's public repository link is currently unavailable, so this starter is meant to unblock implementation.

## What is included

- A hierarchical Mahjong policy network with Transformer backbone:
  - action decision head
  - claim tile decision head
  - discard tile decision head
  - value head for RL
- A fan-backward reward shaping utility.
- Supervised learning training entrypoint.
- PPO fine-tuning entrypoint with a simple environment interface.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run supervised training:

```bash
python -m mahjong_ai.train_sl --help
```

Expected NPZ keys for supervised training:

- `hand_tokens`
- `table_tokens`
- `history_tokens`
- `action_label`
- `claim_label`
- `discard_label`

Run PPO fine-tuning (requires an env adapter):

```bash
python -m mahjong_ai.train_ppo --help
```

Quick PPO wiring test with built-in dummy env:

```bash
python -m mahjong_ai.train_ppo --dummy-env --iterations 1 --cpu
```

## Notes

- This is a reproducible engineering baseline, not a claim of exact parity with the unpublished training pipeline or private data.
- To get close to paper-level performance, the key blocker is high-quality Botzone-style logs and a faithful Chinese Standard Mahjong simulator.
