"""Core game engine for Figgie — step function and trade execution."""

from typing import Any, Callable

import numpy as np

from figgie.actions import Action, validate_action, PASS_ACTION, _best_ask_from_others, _best_bid_from_others
from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    NUM_PLAYERS,
)
from figgie.observation import get_observation
from figgie.state import GameState, create_initial_state

AgentFn = Callable[[dict[str, Any], int], Action]


def _find_best_asker(state: GameState, buyer: int, suit: int) -> tuple[int, int]:
    """Find the player with the lowest ask for a suit (excluding buyer).

    Returns (seller_id, ask_price).
    """
    best_price = -1
    best_player = -1
    for p in range(NUM_PLAYERS):
        if p == buyer:
            continue
        ask = int(state.asks[p, suit])
        if ask > 0 and (best_price == -1 or ask < best_price):
            best_price = ask
            best_player = p
    return best_player, best_price


def _find_best_bidder(state: GameState, seller: int, suit: int) -> tuple[int, int]:
    """Find the player with the highest bid for a suit (excluding seller).

    Returns (buyer_id, bid_price).
    """
    best_price = -1
    best_player = -1
    for p in range(NUM_PLAYERS):
        if p == seller:
            continue
        bid = int(state.bids[p, suit])
        if bid > 0 and bid > best_price:
            best_price = bid
            best_player = p
    return best_player, best_price


def step(state: GameState, action: Action) -> GameState:
    """Apply an action to the current state, returning a new state.

    Raises ValueError if the action is invalid.
    """
    player = state.current_player

    if not validate_action(state, player, action):
        raise ValueError(f"Invalid action {action} for player {player}")

    action_type, suit, price = action

    hands = state.hands.copy()
    cash = state.cash.copy()
    bids = state.bids.copy()
    asks = state.asks.copy()
    trades = state.trades.copy()
    trade_count = state.trade_count

    if action_type == ACTION_PASS:
        pass

    elif action_type == ACTION_BID:
        bids[player, suit] = price

    elif action_type == ACTION_ASK:
        asks[player, suit] = price

    elif action_type == ACTION_BUY:
        seller, ask_price = _find_best_asker(state, player, suit)
        hands[player, suit] += 1
        hands[seller, suit] -= 1
        cash[player] -= ask_price
        cash[seller] += ask_price
        trades[trade_count] = [player, seller, suit, ask_price]
        trade_count += 1
        bids[:] = -1
        asks[:] = -1

    elif action_type == ACTION_SELL:
        buyer, bid_price = _find_best_bidder(state, player, suit)
        hands[player, suit] -= 1
        hands[buyer, suit] += 1
        cash[player] += bid_price
        cash[buyer] -= bid_price
        trades[trade_count] = [buyer, player, suit, bid_price]
        trade_count += 1
        bids[:] = -1
        asks[:] = -1

    next_player = (player + 1) % NUM_PLAYERS

    return GameState(
        hands=hands,
        cash=cash,
        bids=bids,
        asks=asks,
        config_id=state.config_id,
        goal_suit=state.goal_suit,
        pot=state.pot,
        actions_taken=state.actions_taken + 1,
        current_player=next_player,
        trades=trades,
        trade_count=trade_count,
    )


def score_round(state: GameState) -> tuple[int, ...]:
    """Compute end-of-round payouts for each player.

    Returns tuple of 4 ints: payout from pot for each player.
    Does NOT include cash from trading — just pot distribution.
    """
    goal = state.goal_suit
    goal_cards = tuple(int(state.hands[p, goal]) for p in range(NUM_PLAYERS))

    # Bonus: $10 per goal suit card
    bonuses = tuple(cards * 10 for cards in goal_cards)
    bonus_total = sum(bonuses)
    remainder = state.pot - bonus_total

    max_cards = max(goal_cards)
    if max_cards == 0:
        per_player = state.pot // NUM_PLAYERS
        leftover = state.pot - per_player * NUM_PLAYERS
        payouts = [per_player] * NUM_PLAYERS
        payouts[0] += leftover
        return tuple(payouts)

    winners = [p for p in range(NUM_PLAYERS) if goal_cards[p] == max_cards]
    remainder_each = remainder // len(winners)
    leftover = remainder - remainder_each * len(winners)

    payouts = list(bonuses)
    for p in winners:
        payouts[p] += remainder_each
    if leftover > 0:
        payouts[winners[0]] += leftover

    return tuple(payouts)


def run_round(
    agents: list[AgentFn],
    max_actions: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run a complete Figgie round.

    Args:
        agents: List of 4 agent functions. Each takes (observation, player_id)
                and returns an Action.
        max_actions: Total number of actions before round ends.
        rng: NumPy random generator for reproducibility.

    Returns:
        Dict with keys: payouts, final_cash, actions_taken, trade_count, final_state
    """
    state = create_initial_state(rng)

    for _ in range(max_actions):
        player = state.current_player
        obs = get_observation(state, player)
        action = agents[player](obs, player)

        if not validate_action(state, player, action):
            action = PASS_ACTION

        state = step(state, action)

    payouts = score_round(state)
    final_cash = tuple(
        int(state.cash[p]) + payouts[p] for p in range(NUM_PLAYERS)
    )

    return {
        "payouts": payouts,
        "final_cash": final_cash,
        "actions_taken": state.actions_taken,
        "trade_count": state.trade_count,
        "final_state": state,
    }
