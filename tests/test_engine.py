import numpy as np
import pytest
from figgie.engine import step
from figgie.state import GameState, create_initial_state
from figgie.actions import Action, PASS_ACTION
from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    SPADES, CLUBS, NUM_PLAYERS,
)


def test_step_pass_advances_player():
    state = create_initial_state(np.random.default_rng(42))
    new_state = step(state, PASS_ACTION)
    assert new_state.current_player == 1
    assert new_state.actions_taken == 1
    assert new_state is not state


def test_step_pass_wraps_player():
    state = create_initial_state(np.random.default_rng(42))
    s = state
    for _ in range(NUM_PLAYERS):
        s = step(s, PASS_ACTION)
    assert s.current_player == 0
    assert s.actions_taken == NUM_PLAYERS


def test_step_bid_posts_quote():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BID, SPADES, 5)
    new_state = step(state, action)
    assert new_state.bids[0, SPADES] == 5
    assert state.bids[0, SPADES] == -1


def test_step_ask_posts_quote():
    state = create_initial_state(np.random.default_rng(42))
    suit = int(np.argmax(state.hands[0] > 0))
    action = Action(ACTION_ASK, suit, 15)
    new_state = step(state, action)
    assert new_state.asks[0, suit] == 15


def test_step_buy_executes_trade():
    state = create_initial_state(np.random.default_rng(42))
    suit = int(np.argmax(state.hands[1] > 0))
    ask_price = 10

    asks = state.asks.copy()
    asks[1, suit] = ask_price
    state_with_ask = GameState(
        hands=state.hands.copy(),
        cash=state.cash.copy(),
        bids=state.bids.copy(),
        asks=asks,
        config_id=state.config_id,
        goal_suit=state.goal_suit,
        pot=state.pot,
        actions_taken=state.actions_taken,
        current_player=0,
        trades=state.trades.copy(),
        trade_count=state.trade_count,
    )

    buyer_cards_before = int(state_with_ask.hands[0, suit])
    seller_cards_before = int(state_with_ask.hands[1, suit])
    buyer_cash_before = int(state_with_ask.cash[0])
    seller_cash_before = int(state_with_ask.cash[1])

    action = Action(ACTION_BUY, suit, 0)
    new_state = step(state_with_ask, action)

    assert new_state.hands[0, suit] == buyer_cards_before + 1
    assert new_state.hands[1, suit] == seller_cards_before - 1
    assert new_state.cash[0] == buyer_cash_before - ask_price
    assert new_state.cash[1] == seller_cash_before + ask_price
    assert np.all(new_state.bids == -1)
    assert np.all(new_state.asks == -1)
    assert new_state.trade_count == 1
    assert new_state.trades[0, 0] == 0   # buyer
    assert new_state.trades[0, 1] == 1   # seller
    assert new_state.trades[0, 2] == suit
    assert new_state.trades[0, 3] == ask_price


def test_step_sell_executes_trade():
    state = create_initial_state(np.random.default_rng(42))
    suit = int(np.argmax(state.hands[0] > 0))
    bid_price = 8

    bids = state.bids.copy()
    bids[1, suit] = bid_price
    state_with_bid = GameState(
        hands=state.hands.copy(),
        cash=state.cash.copy(),
        bids=bids,
        asks=state.asks.copy(),
        config_id=state.config_id,
        goal_suit=state.goal_suit,
        pot=state.pot,
        actions_taken=state.actions_taken,
        current_player=0,
        trades=state.trades.copy(),
        trade_count=state.trade_count,
    )

    seller_cards_before = int(state_with_bid.hands[0, suit])
    buyer_cards_before = int(state_with_bid.hands[1, suit])
    seller_cash_before = int(state_with_bid.cash[0])
    buyer_cash_before = int(state_with_bid.cash[1])

    action = Action(ACTION_SELL, suit, 0)
    new_state = step(state_with_bid, action)

    assert new_state.hands[0, suit] == seller_cards_before - 1
    assert new_state.hands[1, suit] == buyer_cards_before + 1
    assert new_state.cash[0] == seller_cash_before + bid_price
    assert new_state.cash[1] == buyer_cash_before - bid_price
    assert np.all(new_state.bids == -1)
    assert np.all(new_state.asks == -1)


def test_step_invalid_action_raises():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BUY, SPADES, 0)
    with pytest.raises(ValueError):
        step(state, action)
