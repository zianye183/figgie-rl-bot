import numpy as np
from figgie.state import GameState, create_initial_state
from figgie.constants import NUM_PLAYERS, NUM_SUITS, STARTING_CASH, ANTE_PER_PLAYER


def test_create_initial_state():
    rng = np.random.default_rng(42)
    state = create_initial_state(rng)

    # Hands: 4 players x 4 suits, all non-negative, each player has 10 cards
    assert state.hands.shape == (NUM_PLAYERS, NUM_SUITS)
    assert np.all(state.hands >= 0)
    assert np.all(state.hands.sum(axis=1) == 10)
    assert state.hands.sum() == 40

    # Cash: all start at 350 - ante
    expected_cash = STARTING_CASH - ANTE_PER_PLAYER
    assert np.all(state.cash == expected_cash)

    # Bids/asks: all -1 (no quotes)
    assert state.bids.shape == (NUM_PLAYERS, NUM_SUITS)
    assert np.all(state.bids == -1)
    assert state.asks.shape == (NUM_PLAYERS, NUM_SUITS)
    assert np.all(state.asks == -1)

    # Config is valid (0-11)
    assert 0 <= state.config_id < 12

    # Goal suit is derived from config
    assert 0 <= state.goal_suit < NUM_SUITS

    # Pot starts at 200
    assert state.pot == 200

    # Action counter starts at 0
    assert state.actions_taken == 0

    # Current player starts at 0
    assert state.current_player == 0


def test_different_seeds_different_states():
    state1 = create_initial_state(np.random.default_rng(1))
    state2 = create_initial_state(np.random.default_rng(2))
    assert not np.array_equal(state1.hands, state2.hands)


def test_state_has_trade_history():
    state = create_initial_state(np.random.default_rng(42))
    assert state.trade_count == 0
