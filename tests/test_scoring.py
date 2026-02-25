import numpy as np
from figgie.engine import score_round
from figgie.state import GameState, create_initial_state
from figgie.constants import STARTING_CASH, ANTE_PER_PLAYER, CLUBS, SPADES, NUM_PLAYERS


def _make_state_with_hands(hands: np.ndarray, goal_suit: int) -> GameState:
    """Helper to create a state with specific hands for scoring tests."""
    return GameState(
        hands=hands,
        cash=np.full(4, STARTING_CASH - ANTE_PER_PLAYER, dtype=np.int32),
        bids=np.full((4, 4), -1, dtype=np.int16),
        asks=np.full((4, 4), -1, dtype=np.int16),
        config_id=0,
        goal_suit=goal_suit,
        pot=200,
        actions_taken=100,
        current_player=0,
        trades=np.zeros((200, 4), dtype=np.int16),
        trade_count=0,
    )


def test_score_basic_payout():
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 4
    hands[1, CLUBS] = 3
    hands[2, CLUBS] = 2
    hands[3, CLUBS] = 1
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    assert payouts[0] == 140  # $40 bonus + $100 remainder
    assert payouts[1] == 30
    assert payouts[2] == 20
    assert payouts[3] == 10


def test_score_tie_splits_remainder():
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 3
    hands[1, CLUBS] = 3
    hands[2, CLUBS] = 2
    hands[3, CLUBS] = 2
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    assert payouts[0] == 30 + 50
    assert payouts[1] == 30 + 50
    assert payouts[2] == 20
    assert payouts[3] == 20


def test_score_8_goal_cards():
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, SPADES] = 4
    hands[1, SPADES] = 2
    hands[2, SPADES] = 1
    hands[3, SPADES] = 1
    state = _make_state_with_hands(hands, SPADES)

    payouts = score_round(state)

    assert payouts[0] == 160  # $40 bonus + $120 remainder
    assert payouts[1] == 20
    assert payouts[2] == 10
    assert payouts[3] == 10


def test_score_no_goal_cards():
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 5
    hands[1, CLUBS] = 5
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    assert payouts[2] == 0
    assert payouts[3] == 0
    assert payouts[0] == 50 + 50
    assert payouts[1] == 50 + 50


def test_payouts_sum_to_pot():
    rng = np.random.default_rng(42)
    for _ in range(100):
        state = create_initial_state(rng)
        payouts = score_round(state)
        assert sum(payouts) == state.pot
