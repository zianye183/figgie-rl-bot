"""Immutable game state for Figgie."""

from dataclasses import dataclass

import numpy as np

from figgie.constants import (
    NUM_PLAYERS, NUM_SUITS, TOTAL_CARDS, STARTING_CASH, ANTE_PER_PLAYER, POT,
    DECK_CONFIGS, GOAL_SUITS,
)

MAX_TRADES: int = 200


@dataclass
class GameState:
    """All state for one Figgie round.

    Treat as immutable — never mutate fields. All transitions
    return new GameState instances.
    """

    hands: np.ndarray          # (4, 4) int8 — cards per player per suit
    cash: np.ndarray           # (4,) int32 — current cash
    bids: np.ndarray           # (4, 4) int16 — best bid per player per suit, -1=none
    asks: np.ndarray           # (4, 4) int16 — best ask per player per suit, -1=none
    config_id: int             # 0-11 deck configuration index
    goal_suit: int             # 0-3 suit index
    pot: int                   # remaining pot dollars
    actions_taken: int         # total actions so far
    current_player: int        # whose turn it is (0-3)
    trades: np.ndarray         # (MAX_TRADES, 4) int16 — [buyer, seller, suit, price]
    trade_count: int           # number of trades executed


def create_initial_state(rng: np.random.Generator) -> GameState:
    """Create a new round with random config and deal."""
    config_id = int(rng.integers(0, 12))
    goal_suit = GOAL_SUITS[config_id]
    suit_counts = DECK_CONFIGS[config_id]

    # Build deck as array of suit indices, shuffle, deal
    deck = np.repeat(np.arange(NUM_SUITS, dtype=np.int8), suit_counts)
    rng.shuffle(deck)

    cards_per_player = TOTAL_CARDS // NUM_PLAYERS
    hands = np.zeros((NUM_PLAYERS, NUM_SUITS), dtype=np.int8)
    for p in range(NUM_PLAYERS):
        start = p * cards_per_player
        end = start + cards_per_player
        for suit in deck[start:end]:
            hands[p, suit] += 1

    return GameState(
        hands=hands,
        cash=np.full(NUM_PLAYERS, STARTING_CASH - ANTE_PER_PLAYER, dtype=np.int32),
        bids=np.full((NUM_PLAYERS, NUM_SUITS), -1, dtype=np.int16),
        asks=np.full((NUM_PLAYERS, NUM_SUITS), -1, dtype=np.int16),
        config_id=config_id,
        goal_suit=goal_suit,
        pot=POT,
        actions_taken=0,
        current_player=0,
        trades=np.zeros((MAX_TRADES, 4), dtype=np.int16),
        trade_count=0,
    )
