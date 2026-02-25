import numpy as np
from figgie.observation import get_observation
from figgie.state import create_initial_state
from figgie.constants import NUM_SUITS, NUM_PLAYERS


def test_observation_contains_own_hand():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    np.testing.assert_array_equal(obs["hand"], state.hands[0])


def test_observation_hides_other_hands():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    assert "opponent_card_counts" in obs
    assert obs["opponent_card_counts"].shape == (NUM_PLAYERS - 1,)
    for i, p in enumerate([1, 2, 3]):
        assert obs["opponent_card_counts"][i] == state.hands[p].sum()


def test_observation_includes_market():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    assert obs["bids"].shape == (NUM_PLAYERS, NUM_SUITS)
    assert obs["asks"].shape == (NUM_PLAYERS, NUM_SUITS)


def test_observation_includes_cash():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    assert obs["cash"] == state.cash[0]


def test_observation_includes_meta():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    assert obs["actions_taken"] == state.actions_taken
    assert obs["trade_count"] == state.trade_count
