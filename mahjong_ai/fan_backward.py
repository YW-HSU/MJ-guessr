"""
Fan backward technique for reward shaping in Mahjong.

This implements the reward shaping method from the paper:
- Allocates reversed rewards for actions based on winning hands
- Decomposes final score back to each decision step
- Reduces sparsity of rewards in Mahjong RL training
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class TrajectoryStep:
    """Single step in a Mahjong trajectory."""
    turn_id: int
    actor_id: int
    action_id: int  # 0=Pass, 1=Hu, 2=Chow, 3=Pong, 4=MingKong, 5=BuKong, 6=AnKong, 7=Discard
    tile_id: int | None  # Tile involved in the action
    hand_private: np.ndarray  # [34] Private hand counts
    hand_claim: np.ndarray  # [34] Claimed tiles from opponents
    from_whom: int | None  # Who discarded the tile (for claimed tiles)
    is_winner_claimed: bool = False  # Did winner claim this tile?


@dataclass
class WinningHandInfo:
    """Information about a winning hand composition."""
    fan_pattern: str  # e.g., "Three Concealed Pongs", "Two Dragon Pongs"
    fan_score: int  # Score for this pattern
    tiles_involved: list[int]  # Tile type indices involved
    tile_scores: np.ndarray  # [34] Score contribution per tile type


def normalize_tile_score(tile_score: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Normalize tile scores for reward computation.
    Per paper equation (6):
    score_i = score_type_i / n_i, where n_i = hand_private_i + hand_claim_i
    """
    return tile_score / (np.abs(tile_score).sum() + eps)


def calculate_tile_scores(
    hand_private: np.ndarray,
    hand_claim: np.ndarray,
    winning_hand: np.ndarray,
    fan_calculator: callable | None = None,
) -> np.ndarray:
    """
    Calculate score for each tile type in the winning hand.
    
    Based on paper Algorithm 1:
    1. Calculate total fan score for each winning hand pattern
    2. Distribute scores to tiles involved in each pattern
    3. Average scores among tiles of the same type
    
    Args:
        hand_private: [34] Private hand tile counts
        hand_claim: [34] Claimed tile counts
        winning_hand: [34] Final winning hand composition
        fan_calculator: Optional function(hand_private, hand_claim, last_tile) -> list[WinningHandInfo]
    
    Returns:
        tile_scores: [34] Score contribution per tile type
    """
    tile_scores = np.zeros(34, dtype=np.float32)
    n_i = hand_private + hand_claim

    if fan_calculator is not None:
        # Use external fan calculator (e.g., Botzone MahjongFanCalculator)
        fans = fan_calculator(hand_private, hand_claim, winning_hand)
        for fan_info in fans:
            for tile in fan_info.tiles_involved:
                tile_scores[tile] += fan_info.fan_score
    else:
        # Simplified version: distribute score evenly among winning tiles
        total_fan = 26  # Example winning hand from paper
        winning_tiles = np.where(winning_hand > 0)[0]
        if len(winning_tiles) > 0:
            score_per_tile = total_fan / len(winning_tiles)
            for tile in winning_tiles:
                tile_scores[tile] = score_per_tile

    # Apply equation (6): score_i = score_type_i / n_i
    for i in range(34):
        if n_i[i] > 0:
            tile_scores[i] = tile_scores[i] / n_i[i]
        else:
            tile_scores[i] = 0.0

    return tile_scores


def fan_backward(
    trajectories: dict[int, list[TrajectoryStep]],
    winner_id: int,
    loser_id: int | None,
    agent_id: int,
    tile_scores: np.ndarray,
    winning_hand: np.ndarray,
) -> np.ndarray:
    """
    Fan Backward Technique - Algorithm 1 from paper.
    
    Allocates rewards backward from the final winning hand to each step.
    
    Three cases:
    1. Agent wins (Self-draw): Reward based on tiles contributing to winning hand
    2. Agent dianpao (discarded to opponent's win): Negative reward for contributing tile
    3. Agent neither wins nor dianpao: Negative reward if discard led to winner's claim
    
    Args:
        trajectories: {player_id: [TrajectoryStep]} - Trajectories for all 4 players
        winner_id: ID of the winning player
        loser_id: ID of player who discarded to winner (None if self-draw)
        agent_id: ID of our policy player
        tile_scores: [34] Score for each tile type
        winning_hand: [34] Final winning hand composition
    
    Returns:
        rewards: Reward array for the policy player's trajectory steps
    """
    rewards = np.zeros(len(trajectories.get(agent_id, [])), dtype=np.float32)
    agent_traj = trajectories.get(agent_id, [])
    winner_traj = trajectories.get(winner_id, [])

    if len(agent_traj) == 0:
        return rewards

    # === Case 1: Agent wins (Self-draw) ===
    if agent_id == winner_id:
        # Per paper: r = sum((hand_hu_i - hand_now_i) * score_i)
        # hand_hu = winning hand, hand_now = current hand after action
        for i, step in enumerate(agent_traj):
            current_hand = step.hand_private + step.hand_claim
            # Tiles contributed to winning hand = winning_hand - current_hand (clipped to >= 0)
            diff = np.maximum(winning_hand - current_hand, 0)
            rewards[i] = float((diff * tile_scores).sum())

    # === Case 2: Agent dianpao (Discarded to winner) ===
    elif loser_id is not None and loser_id == agent_id:
        # Find the last discard that resulted in dianpao
        if len(winner_traj) > 0:
            last_step = winner_traj[-1]
            if last_step.tile_id is not None:
                # Negative reward: the discarded tile's score in winner's hand
                rewards[-1] = -float(tile_scores[last_step.tile_id])

    # === Case 3: Agent neither wins nor dianpao ===
    else:
        # Check if the policy player's discard led to winner's claim (Chow/Pong/Kong)
        for i, step in enumerate(agent_traj):
            if step.actor_id != agent_id:
                continue
            if step.is_winner_claimed and step.tile_id is not None:
                # Negative reward for contributing tile
                rewards[i] = -float(tile_scores[step.tile_id])

    return rewards


class MahjongFanCalculator:
    """
    Mahjong fan/score calculator.
    Simplified version - in practice should use Botzone's MahjongFanCalculator.
    
    Supports Chinese Standard Mahjong rules:
    - 81 winning hand patterns
    - 88 fan types
    - Minimum 8 points to win
    """

    # Common fan patterns (simplified)
    FAN_PATTERNS = {
        "three_concealed_pongs": 16,
        "two_dragon_pongs": 6,
        "fully_concealed_hand": 4,
        "self_draw": 2,
        "dianpao": 0,
        "prevalent_wind": 2,
        "seat_wind": 2,
        "big_three_drags": 88,
        "seven_pairs": 24,
        "mixed_hand": 6,
        "pure_hand": 8,
    }

    def calculate(self, hand_private: np.ndarray, hand_claim: np.ndarray, last_tile: int) -> list[WinningHandInfo]:
        """
        Calculate winning hand patterns and scores.
        
        Args:
            hand_private: [34] Private hand
            hand_claim: [34] Claimed tiles
            last_tile: Last drawn/discarded tile type
        
        Returns:
            List of winning hand patterns with scores
        """
        results = []
        total_hand = hand_private + hand_claim

        # Example: Check for Three Concealed Pongs (16 fan)
        # (simplified check - actual implementation should be more thorough)
        pongs = 0
        for i in range(27):  # Suited tiles
            if total_hand[i] >= 3:
                pongs += 1

        if pongs >= 3:
            results.append(WinningHandInfo(
                fan_pattern="three_concealed_pongs",
                fan_score=16,
                tiles_involved=[i for i in range(27) if total_hand[i] >= 3],
                tile_scores=np.zeros(34),
            ))

        # Check for Two Dragon Pongs (6 fan)
        # Requires Red Dragon (27) + Green Dragon (28)
        if total_hand[27] >= 3 and total_hand[28] >= 3:
            results.append(WinningHandInfo(
                fan_pattern="two_dragon_pongs",
                fan_score=6,
                tiles_involved=[27, 28],
                tile_scores=np.zeros(34),
            ))

        return results


def compute_fan_backward_rewards(
    trajectory: Sequence[TrajectoryStep],
    winner_id: int,
    loser_id: int | None,
    agent_id: int,
    hand_private: np.ndarray,
    hand_claim: np.ndarray,
    last_tile: int,
) -> np.ndarray:
    """
    Convenience function to compute rewards using fan backward technique.
    
    Args:
        trajectory: Sequence of trajectory steps
        winner_id: Winning player ID
        loser_id: Losing player ID (who dianpao'd)
        agent_id: Our policy player ID
        hand_private: [34] private hand at start
        hand_claim: [34] claimed tiles at start
        last_tile: Last tile in winning hand
    
    Returns:
        Array of rewards for each step
    """
    fan_calc = MahjongFanCalculator()

    # Build trajectories dict
    trajs = {agent_id: list(trajectory)}

    # Calculate winning hand
    winning_hand = hand_private + hand_claim
    if last_tile < 34:
        winning_hand[last_tile] += 1

    # Calculate tile scores
    tile_scores = calculate_tile_scores(hand_private, hand_claim, winning_hand, fan_calc.calculate)

    # Compute rewards
    return fan_backward(trajs, winner_id, loser_id, agent_id, tile_scores, winning_hand)
