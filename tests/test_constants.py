import numpy as np
from figgie.constants import (
    NUM_PLAYERS, NUM_SUITS, TOTAL_CARDS, STARTING_CASH, POT,
    SPADES, CLUBS, HEARTS, DIAMONDS,
    SUIT_NAMES, COLOR_PAIRS,
    DECK_CONFIGS, GOAL_SUITS,
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    MIN_PRICE, MAX_PRICE,
)


def test_basic_constants():
    assert NUM_PLAYERS == 4
    assert NUM_SUITS == 4
    assert TOTAL_CARDS == 40
    assert STARTING_CASH == 350
    assert POT == 200


def test_suit_indices():
    assert SPADES == 0
    assert CLUBS == 1
    assert HEARTS == 2
    assert DIAMONDS == 3
    assert SUIT_NAMES == ("spades", "clubs", "hearts", "diamonds")


def test_color_pairs():
    assert COLOR_PAIRS[SPADES] == CLUBS
    assert COLOR_PAIRS[CLUBS] == SPADES
    assert COLOR_PAIRS[HEARTS] == DIAMONDS
    assert COLOR_PAIRS[DIAMONDS] == HEARTS


def test_deck_configs():
    assert DECK_CONFIGS.shape == (12, 4)
    assert np.all(DECK_CONFIGS.sum(axis=1) == TOTAL_CARDS)
    for i in range(12):
        counts = sorted(DECK_CONFIGS[i])
        assert counts == [8, 10, 10, 12], f"Config {i} invalid: {counts}"


def test_goal_suits():
    assert len(GOAL_SUITS) == 12
    for i in range(12):
        twelve_suit = np.argmax(DECK_CONFIGS[i] == 12)
        assert GOAL_SUITS[i] == COLOR_PAIRS[twelve_suit]


def test_action_types():
    actions = [ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL]
    assert len(set(actions)) == 5


def test_price_range():
    assert MIN_PRICE == 1
    assert MAX_PRICE == 50
