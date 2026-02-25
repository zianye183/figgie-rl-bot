"""Action encoding, decoding, and validation for Figgie."""

from typing import NamedTuple

from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    NUM_SUITS, NUM_PLAYERS, MIN_PRICE, MAX_PRICE,
)
from figgie.state import GameState


class Action(NamedTuple):
    """A player action: (type, suit, price)."""

    action_type: int
    suit: int
    price: int


PASS_ACTION = Action(ACTION_PASS, 0, 0)


def _best_ask_from_others(state: GameState, player: int, suit: int) -> int:
    """Find lowest ask price for a suit from players other than `player`.

    Returns -1 if none.
    """
    best = -1
    for p in range(NUM_PLAYERS):
        if p == player:
            continue
        ask_price = int(state.asks[p, suit])
        if ask_price > 0 and (best == -1 or ask_price < best):
            best = ask_price
    return best


def _best_bid_from_others(state: GameState, player: int, suit: int) -> int:
    """Find highest bid price for a suit from players other than `player`.

    Returns -1 if none.
    """
    best = -1
    for p in range(NUM_PLAYERS):
        if p == player:
            continue
        bid_price = int(state.bids[p, suit])
        if bid_price > 0 and bid_price > best:
            best = bid_price
    return best


def validate_action(state: GameState, player: int, action: Action) -> bool:
    """Check if an action is legal for the given player in the current state."""
    action_type, suit, price = action

    if action_type == ACTION_PASS:
        return True

    if not (0 <= suit < NUM_SUITS):
        return False

    if action_type == ACTION_BID:
        if not (MIN_PRICE <= price <= MAX_PRICE):
            return False
        if price > state.cash[player]:
            return False
        return True

    if action_type == ACTION_ASK:
        if not (MIN_PRICE <= price <= MAX_PRICE):
            return False
        if state.hands[player, suit] <= 0:
            return False
        return True

    if action_type == ACTION_BUY:
        best_ask = _best_ask_from_others(state, player, suit)
        if best_ask == -1:
            return False
        if best_ask > state.cash[player]:
            return False
        return True

    if action_type == ACTION_SELL:
        best_bid = _best_bid_from_others(state, player, suit)
        if best_bid == -1:
            return False
        if state.hands[player, suit] <= 0:
            return False
        return True

    return False
