"""
Mahjong policy model with Transformer in Transformer (TIT) backbone.

Architecture:
1. Inner Transformer: Extract spatial features from single state
2. Outer Transformer: Integrate temporal/memory information
3. Hierarchical Decision: Action decision -> Tile decision (claim/discard)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


@dataclass
class HierarchicalDecision:
    action_id: torch.Tensor
    tile_id: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence data."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class FeatureSliceEmbedding(nn.Module):
    """
    Slice features into patches and project to embedding space.
    Simulates ViT-style patch embedding for Mahjong features.
    """

    def __init__(self, d_model: int, patch_size: int = 34) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, P] where N is num patches, P is patch size
        Returns:
            [B, N, D] embedded patches
        """
        B, N, P = x.shape
        return self.proj(x)


class InnerTransformerBlock(nn.Module):
    """
    Inner Transformer Block - Extracts spatial features from single state.
    Based on ViT-style architecture with CLS token.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.ffn(self.norm2(x))
        return x


class OuterTransformerBlock(nn.Module):
    """
    Outer Transformer Block - Integrates temporal/memory information.
    Uses causal masking for autoregressive generation.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn= nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Casual mask for autoregressive
        seq_len = x.size(1)
        casual_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=casual_mask)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class InnerTransformer(nn.Module):
    """
    Inner Transformer - Extracts spatial features from Mahjong state representation.
    Input: Mahjong features (22x34 tile features + 1x24 game features)
    Output: Class token representing the entire state
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers

        # Feature projection layers
        self.tile_proj = nn.Linear(34, d_model)  # Tile features: 34 types
        self.game_proj = nn.Linear(24, d_model)  # Game features: 24 dims

        # CLS token (learnable)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=256)

        # Inner Transformer blocks
        self.blocks = nn.ModuleList(
            [
                InnerTransformerBlock(d_model, nhead, d_model * 4, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tile_features: torch.Tensor, game_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tile_features: [B, 22, 34] - 22 types of tile info, each 34-dim one-hot
            game_features: [B, 24] - Game-related features
        Returns:
            [B, D] - Class token representation
        """
        B = tile_features.size(0)

        # Project tile features: [B, 22, 34] -> [B, 22, D]
        tile_emb = self.tile_proj(tile_features)

        # Project game features: [B, 24] -> [B, 1, D]
        game_emb = self.game_proj(game_features).unsqueeze(1)

        # Concatenate tile + game features
        x = torch.cat([tile_emb, game_emb], dim=1)

        # Add CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Pass through Inner Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        # Return CLS token
        return x[:, 0]


class MemoryBuffer(nn.Module):
    """
    Memory buffer for storing historical Inner Transformer outputs.
    Implements the memory mechanism from TIT paper.
    """

    def __init__(self, memory_length: int = 4, d_model: int = 256) -> None:
        super().__init__()
        self.memory_length = memory_length
        self.d_model = d_model
        # Memory slots for storing historical states
        self.memory = None

    def update(self, new_state: torch.Tensor) -> None:
        """Update memory with new state representation."""
        if self.memory is None:
            self.memory = new_state.unsqueeze(1)
        else:
            # Concatenate new state, truncate to memory_length
            self.memory = torch.cat([self.memory, new_state.unsqueeze(1)], dim=1)
            if self.memory.size(1) > self.memory_length:
                self.memory = self.memory[:, -self.memory_length :]

    def get_memory(self) -> torch.Tensor:
        """Get current memory state."""
        if self.memory is None:
            # Return zeros if no memory
            raise RuntimeError("Memory not initialized. Call update() first.")
        return self.memory

    def reset(self) -> None:
        """Reset memory."""
        self.memory = None


class OuterTransformer(nn.Module):
    """
    Outer Transformer - Integrates temporal information from memory.
    Similar to Decision Transformer, uses historical context for decision-making.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        memory_length: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.memory_length = memory_length

        # Learnable positional encoding for memory steps
        self.mem_pos_encoding = nn.Parameter(torch.zeros(1, memory_length + 1, d_model))
        nn.init.normal_(self.mem_pos_encoding, mean=0.0, std=0.02)

        # Outer Transformer blocks
        self.blocks = nn.ModuleList(
            [
                OuterTransformerBlock(d_model, nhead, d_model * 4, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        memory_states: torch.Tensor,
        current_state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            memory_states: [B, K, D] - K historical states from Inner Transformer
            current_state: [B, D] - Current state representation
        Returns:
            [B, D] - Final representation after integrating memory
        """
        # Ensure memory length matches expected
        K = memory_states.size(1)
        if K < self.memory_length:
            # Pad with zeros
            padding = torch.zeros(
                memory_states.size(0),
                self.memory_length - K,
                self.d_model,
                device=memory_states.device,
            )
            memory_states = torch.cat([memory_states, padding], dim=1)
        elif K > self.memory_length:
            memory_states = memory_states[:, -self.memory_length :]

        # Concatenate memory with current state
        x = torch.cat([memory_states, current_state.unsqueeze(1)], dim=1)

        # Add positional encoding
        x = x + self.mem_pos_encoding[:, : x.size(1)]

        # Pass through Outer Transformer blocks (no padding mask needed due to causal mask)
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        # Return the last token (current state representation)
        return x[:, -1]


class TITBackbone(nn.Module):
    """
    Transformer in Transformer (TIT) Backbone.
    Combines Inner + Outer Transformer with memory mechanism.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Inner Transformer
        self.inner_transformer = InnerTransformer(
            d_model=cfg.hidden_size,
            nhead=cfg.num_heads,
            num_layers=cfg.inner_layers,
            dropout=cfg.dropout,
        )

        # Memory buffer
        self.memory_buffer = MemoryBuffer(
            memory_length=cfg.memory_length,
            d_model=cfg.hidden_size,
        )

        # Outer Transformer
        self.outer_transformer = OuterTransformer(
            d_model=cfg.hidden_size,
            nhead=cfg.num_heads,
            num_layers=cfg.outer_layers,
            dropout=cfg.dropout,
            memory_length=cfg.memory_length,
        )

        # Value network (uses hidden info)
        self.value_head = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, 1),
        )

    def reset_memory(self) -> None:
        """Reset memory buffer."""
        self.memory_buffer.reset()

    def forward_with_memory(
        self,
        tile_features: torch.Tensor,
        game_features: torch.Tensor,
        hidden_features: torch.Tensor | None = None,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with memory integration.

        Args:
            tile_features: [B, 22, 34] - Tile features
            game_features: [B, 24] - Game features
            hidden_features: [B, 5, 34] - Hidden info for value network
        Returns:
            (state_repr, value) - Final representation and value estimate
        """
        # Get current state representation from Inner Transformer
        current_state = self.inner_transformer(tile_features, game_features)

        # Get historical states from memory
        try:
            memory_states = self.memory_buffer.get_memory()
        except RuntimeError:
            # If no memory, use current state repeated
            memory_states = current_state.unsqueeze(1)

        # Integrate with Outer Transformer
        final_repr = self.outer_transformer(memory_states, current_state)

        # Compute value estimate
        value = self.value_head(final_repr).squeeze(-1)

        # Update memory
        if update_memory:
            self.memory_buffer.update(current_state.detach())

        return final_repr, value

    def forward_single(
        self,
        tile_features: torch.Tensor,
        game_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single forward pass without memory (for initial state encoding).
        """
        return self.inner_transformer(tile_features, game_features)


class MahjongHierarchicalTransformer(nn.Module):
    """
    Complete model with TIT backbone and hierarchical decision heads.

    Hierarchical decision process:
    1. Action decision: Determine action type (Pass, Hu, Discard, Chow, Pong, Kong, BuKong, AnKong)
    2. Tile decision: Select specific tile based on action type
        - Claim decision: For Chow, Pong, MingKong, BuKong, AnKong
        - Discard decision: For discarding tiles
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # TIT Backbone
        self.tit = TITBackbone(cfg)

        # Action embedding (for conditioning tile decision on action)
        self.action_embed = nn.Embedding(cfg.action_vocab_size, cfg.hidden_size)

        # Action decision head
        self.action_head = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size, cfg.action_vocab_size),
        )

        # Claim decision head (Chow, Pong, Kong actions)
        self.claim_head = nn.Sequential(
            nn.Linear(cfg.hidden_size * 2, cfg.hidden_size),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size, cfg.claim_vocab_size),
        )

        # Discard decision head
        self.discard_head = nn.Sequential(
            nn.Linear(cfg.hidden_size * 2, cfg.hidden_size),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size, cfg.discard_vocab_size),
        )

    def _get_tile_features(self, hand: torch.Tensor, table: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """
        Extract tile features from hand/table/history tensors.
        Convert to [B, 22, 34] format.
        """
        # Placeholder implementation - should be adapted based on actual data format
        B = hand.size(0)
        # This is a simplified version - actual implementation should match data format
        # Currently assumes hand/table/history are token indices
        return torch.zeros(B, 22, 34, device=hand.device, dtype=hand.dtype)

    def _get_game_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract game features from observation.
        Returns [B, 24] tensor.
        """
        B = obs["hand_tokens"].size(0)
        return torch.zeros(B, 24, device=obs["hand_tokens"].device)

    def forward(
        self,
        hand_tokens: torch.Tensor,
        table_tokens: torch.Tensor,
        history_tokens: torch.Tensor,
        action_labels: torch.Tensor | None = None,
        update_memory: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass for training/inference.

        Args:
            hand_tokens: [B, H] - Hand tile tokens
            table_tokens: [B, T] - Table tile tokens
            history_tokens: [B, R] - History tile tokens
            action_labels: Optional labels for conditional tile decision
            update_memory: Whether to update memory buffer
        """
        # For now, use simplified feature extraction
        # In practice, should implement proper feature encoding based on paper
        B = hand_tokens.size(0)
        tile_features = torch.zeros(B, 22, 34, device=hand_tokens.device)
        game_features = torch.zeros(B, 24, device=hand_tokens.device)

        # Get state representation from TIT backbone
        state_repr, value = self.tit.forward_with_memory(
            tile_features,
            game_features,
            update_memory=update_memory,
        )

        # Action decision
        action_logits = self.action_head(state_repr)

        # Determine action for tile decision
        if action_labels is None:
            action_ids = action_logits.argmax(dim=-1)
        else:
            action_ids = action_labels

        # Tile decision conditioned on action
        action_repr = self.action_embed(action_ids)
        cond_repr = torch.cat([state_repr, action_repr], dim=-1)
        claim_logits = self.claim_head(cond_repr)
        discard_logits = self.discard_head(cond_repr)

        return {
            "action_logits": action_logits,
            "claim_logits": claim_logits,
            "discard_logits": discard_logits,
            "value": value,
        }

    @torch.no_grad()
    def sample_hierarchical_action(
        self,
        hand_tokens: torch.Tensor,
        table_tokens: torch.Tensor,
        history_tokens: torch.Tensor,
        claim_mask: torch.Tensor | None = None,
        discard_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> HierarchicalDecision:
        """Sample action using hierarchical decision process."""
        outputs = self.forward(
            hand_tokens, table_tokens, history_tokens,
            action_labels=None, update_memory=True
        )
        action_logits = outputs["action_logits"]
        value = outputs["value"]

        # Sample action
        action_dist = torch.distributions.Categorical(logits=action_logits)
        action_id = action_logits.argmax(dim=-1) if deterministic else action_dist.sample()
        action_log_prob = action_dist.log_prob(action_id)

        # Get tile logits conditioned on sampled action.
        conditioned = self.forward(
            hand_tokens,
            table_tokens,
            history_tokens,
            action_labels=action_id,
            update_memory=False,
        )
        claim_logits = conditioned["claim_logits"]
        discard_logits = conditioned["discard_logits"]

        # Apply masks if provided
        if claim_mask is not None:
            claim_logits = claim_logits.masked_fill(~claim_mask, -1e9)
        if discard_mask is not None:
            discard_logits = discard_logits.masked_fill(~discard_mask, -1e9)

        # Sample tiles
        claim_dist = torch.distributions.Categorical(logits=claim_logits)
        discard_dist = torch.distributions.Categorical(logits=discard_logits)
        claim_tile = claim_logits.argmax(dim=-1) if deterministic else claim_dist.sample()
        discard_tile = discard_logits.argmax(dim=-1) if deterministic else discard_dist.sample()

        claim_log_prob = claim_dist.log_prob(claim_tile)
        discard_log_prob = discard_dist.log_prob(discard_tile)

        # Determine final tile based on action type
        claim_actions = torch.tensor(self.cfg.claim_action_ids, device=action_id.device)
        is_claim = (action_id.unsqueeze(-1) == claim_actions.unsqueeze(0)).any(dim=-1)
        is_discard = action_id == self.cfg.discard_action_id

        tile_id = torch.where(is_claim, claim_tile, discard_tile)
        tile_log_prob = torch.where(is_claim, claim_log_prob, torch.zeros_like(claim_log_prob))
        tile_log_prob = torch.where(is_discard, discard_log_prob, tile_log_prob)
        log_prob = action_log_prob + tile_log_prob

        return HierarchicalDecision(
            action_id=action_id, tile_id=tile_id,
            log_prob=log_prob, value=value
        )

    def hierarchical_log_prob(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute log probability for PPO policy update."""
        outputs = self.forward(
            batch["hand_tokens"],
            batch["table_tokens"],
            batch["history_tokens"],
            action_labels=batch["action_id"],
            update_memory=False,
        )

        action_dist = torch.distributions.Categorical(logits=outputs["action_logits"])
        claim_dist = torch.distributions.Categorical(logits=outputs["claim_logits"])
        discard_dist = torch.distributions.Categorical(logits=outputs["discard_logits"])

        action_logp = action_dist.log_prob(batch["action_id"])
        claim_logp = claim_dist.log_prob(batch["tile_id"])
        discard_logp = discard_dist.log_prob(batch["tile_id"])

        claim_actions = torch.tensor(self.cfg.claim_action_ids, device=batch["action_id"].device)
        is_claim = (batch["action_id"].unsqueeze(-1) == claim_actions.unsqueeze(0)).any(dim=-1)
        is_discard = batch["action_id"] == self.cfg.discard_action_id

        tile_logp = torch.where(is_claim, claim_logp, torch.zeros_like(claim_logp))
        tile_logp = torch.where(is_discard, discard_logp, tile_logp)
        total_logp = action_logp + tile_logp

        entropy = action_dist.entropy()
        entropy = entropy + torch.where(is_claim, claim_dist.entropy(), torch.zeros_like(entropy))
        entropy = entropy + torch.where(is_discard, discard_dist.entropy(), torch.zeros_like(entropy))

        return total_logp, entropy, outputs["value"]

    def sl_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Supervised learning loss."""
        out = self.forward(
            batch["hand_tokens"],
            batch["table_tokens"],
            batch["history_tokens"],
            action_labels=batch["action_label"],
            update_memory=False,
        )
        action_loss = F.cross_entropy(out["action_logits"], batch["action_label"])
        claim_loss = F.cross_entropy(out["claim_logits"], batch["claim_label"])
        discard_loss = F.cross_entropy(out["discard_logits"], batch["discard_label"])
        total = action_loss + claim_loss + discard_loss

        return {
            "total_loss": total,
            "action_loss": action_loss,
            "claim_loss": claim_loss,
            "discard_loss": discard_loss,
        }


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move batch tensors to device."""
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out
