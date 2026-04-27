"""Configuration for the Mahjong AI model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """
    Model configuration matching paper specifications:
    - Total parameters: ~15M
    - Inner Transformer: 3 layers
    - Outer Transformer: 3 layers
    - Memory length: 4 steps
    """

    # ==========================================
    # Mahjong state encoding dimensions
    # ==========================================
    tile_vocab_size: int = 34  # 34 tile types (excluding flower tiles in competition)
    action_vocab_size: int = 8  # Pass, Hu, Discard, Chow, Pong, MingKong, BuKong, AnKong
    claim_vocab_size: int = 34  # Tile selection for claim actions
    discard_vocab_size: int = 34  # Tile selection for discard actions

    # Tile feature dimensions (per paper: 22 × 34)
    tile_feature_types: int = 22  # Number of tile feature types
    tile_feature_dim: int = 34  # Each type has 34 dimensions (one for each tile)

    # Game feature dimensions (per paper: 1 × 24)
    game_feature_dim: int = 24

    # Hidden info for value network (per paper: 5 × 34)
    hidden_feature_dim: int = 34
    hidden_feature_types: int = 5

    # ==========================================
    # Model architecture
    # ==========================================
    hidden_size: int = 256  # D_model per paper
    num_heads: int = 8  # Multi-head attention heads
    inner_layers: int = 3  # Inner Transformer layers (per paper)
    outer_layers: int = 3  # Outer Transformer layers (per paper)
    dropout: float = 0.1
    max_seq_len: int = 256

    # Memory mechanism (per paper: K = 4)
    memory_length: int = 4

    # ==========================================
    # Action mappings
    # ==========================================
    # Action IDs
    ACTION_PASS: int = 0
    ACTION_HU: int = 1
    ACTION_CHOW: int = 2  # 吃
    ACTION_PONG: int = 3  # 碰
    ACTION_MINGKONG: int = 4  # 明槓
    ACTION_BUKONG: int = 5  # 補槓
    ACTION_ANKONG: int = 6  # 暗槓
    ACTION_DISCARD: int = 7  # 打出

    # Claim actions: Chow, Pong, MingKong, BuKong, AnKong
    claim_action_ids: tuple[int, ...] = (ACTION_CHOW, ACTION_PONG, ACTION_MINGKONG, ACTION_BUKONG, ACTION_ANKONG)
    discard_action_id: int = ACTION_DISCARD


@dataclass
class SLConfig:
    """
    Supervised Learning configuration.
    Matches paper's SL training setup.
    """

    learning_rate: float = 1e-4  # Adam optimizer, lr = 0.0001
    weight_decay: float = 1e-4
    batch_size: int = 1024  # Paper uses M = 1024
    epochs: int = 125  # Matches paper experiments
    label_smoothing: float = 0.0


@dataclass
class PPOConfig:
    """
    Proximal Policy Optimization configuration.
    Used for reinforcement learning fine-tuning.
    """

    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    lam: float = 0.95  # GAE lambda
    clip_ratio: float = 0.2  # Policy clip range
    value_clip_ratio: float = 0.3  # Value clip range (per paper)
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5  # Gradient clip range (per paper)

    # Rollout settings
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256


@dataclass
class ExperimentConfig:
    """Combined experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    sl: SLConfig = field(default_factory=SLConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)


# ==========================================
# State feature encoding helpers
# ==========================================

# Tile feature types (22 dimensions as per paper)
TILE_PRIVATE_HAND = 0  # 私人手牌
TILE_CLAIM_0 = 1  # 鳴牌 ( opponent claimed )
TILE_CLAIM_1 = 2
TILE_CLAIM_2 = 3
TILE_CLAIM_3 = 4
TILE_DISCARD_0 = 5  # 捨牌 ( discarded tiles )
TILE_DISCARD_1 = 6
TILE_DISCARD_2 = 7
TILE_DISCARD_3 = 8
TILE_KONG_0 = 9  # 槓 ( concealed kongs )
TILE_KONG_1 = 10
TILE_KONG_2 = 11
TILE_KONG_3 = 12
TILE_PRIVATE_AFTER_CLAIM = 13  # 鳴牌後私人手牌
TILE_LAST_DRAW = 14  # 最後摸牌
TILE_FLOWER = 15  # 花牌
# ... (extend to 22 total types as needed)


# Game feature indices (24 dimensions as per paper)
GAME_PREVAILING_WIND = 0  # 場風
GAME_SEAT_WIND = 1  # 自風
GAME_OPP_KONG = 2  # 對手暗槓
GAME_OPP_REMAINING = 3  # 對手剩牌
GAME_OPP_TILE_COUNT = 4  # 對手手牌數
GAME_ACTION_MASK_START = 5  # 動作 mask (8 dims)
# ... (extend to 24 total dims as needed)
