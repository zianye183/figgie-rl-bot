import numpy as np
import pytest
from figgie.actions import Action, validate_action, PASS_ACTION
from figgie.state import GameState, create_initial_state
from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    SPADES, CLUBS, MIN_PRICE, MAX_PRICE,
)


def test_pass_action():
    assert PASS_ACTION == Action(ACTION_PASS, 0, 0)


def test_validate_pass_always_valid():
    state = create_initial_state(np.random.default_rng(42))
    assert validate_action(state, 0, PASS_ACTION) is True


def test_validate_bid_valid():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BID, SPADES, 5)
    assert validate_action(state, 0, action) is True


def test_validate_bid_price_out_of_range():
    state = create_initial_state(np.random.default_rng(42))
    assert validate_action(state, 0, Action(ACTION_BID, SPADES, MAX_PRICE + 1)) is False
    assert validate_action(state, 0, Action(ACTION_BID, SPADES, 0)) is False


def test_validate_bid_exceeds_cash():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BID, SPADES, state.cash[0] + 1)
    assert validate_action(state, 0, action) is False


def test_validate_ask_must_have_card():
    rng = np.random.default_rng(42)
    state = create_initial_state(rng)
    hands = state.hands.copy()
    hands[0, SPADES] = 0
    state_no_spades = GameState(
        hands=hands,
        cash=state.cash.copy(),
        bids=state.bids.copy(),
        asks=state.asks.copy(),
        config_id=state.config_id,
        goal_suit=state.goal_suit,
        pot=state.pot,
        actions_taken=state.actions_taken,
        current_player=state.current_player,
        trades=state.trades.copy(),
        trade_count=state.trade_count,
    )
    assert validate_action(state_no_spades, 0, Action(ACTION_ASK, SPADES, 10)) is False


def test_validate_buy_needs_existing_ask():
    state = create_initial_state(np.random.default_rng(42))
    assert validate_action(state, 0, Action(ACTION_BUY, SPADES, 0)) is False


def test_validate_sell_needs_existing_bid():
    state = create_initial_state(np.random.default_rng(42))
    assert validate_action(state, 0, Action(ACTION_SELL, SPADES, 0)) is False


def test_validate_buy_cant_buy_own_ask():
    state = create_initial_state(np.random.default_rng(42))
    asks = state.asks.copy()
    asks[0, SPADES] = 10
    state_with_ask = GameState(
        hands=state.hands.copy(),
        cash=state.cash.copy(),
        bids=state.bids.copy(),
        asks=asks,
        config_id=state.config_id,
        goal_suit=state.goal_suit,
        pot=state.pot,
        actions_taken=state.actions_taken,
        current_player=state.current_player,
        trades=state.trades.copy(),
        trade_count=state.trade_count,
    )
    assert validate_action(state_with_ask, 0, Action(ACTION_BUY, SPADES, 0)) is False
