"""Player-specific observation extraction from game state."""

from typing import Any

import numpy as np

from figgie.constants import NUM_PLAYERS
from figgie.state import GameState


def get_observation(state: GameState, player: int) -> dict[str, Any]:
    """Extract a player's observation from the full game state.

    Returns a dict with:
    - hand: (4,) int8 — player's cards per suit
    - cash: int — player's current cash
    - opponent_card_counts: (3,) int — total cards each opponent holds
    - bids: (4, 4) int16 — all players' bids (public)
    - asks: (4, 4) int16 — all players' asks (public)
    - trades: (trade_count, 4) int16 — completed trades
    - actions_taken: int
    - trade_count: int
    """
    opponents = [p for p in range(NUM_PLAYERS) if p != player]
    opponent_counts = np.array(
        [int(state.hands[p].sum()) for p in opponents],
        dtype=np.int8,
    )

    return {
        "hand": state.hands[player].copy(),
        "cash": int(state.cash[player]),
        "opponent_card_counts": opponent_counts,
        "bids": state.bids.copy(),
        "asks": state.asks.copy(),
        "trades": state.trades[:state.trade_count].copy(),
        "actions_taken": state.actions_taken,
        "trade_count": state.trade_count,
    }
