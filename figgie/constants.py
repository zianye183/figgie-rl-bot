"""Game constants for Figgie."""

import numpy as np

# Players
NUM_PLAYERS: int = 4

# Suits
NUM_SUITS: int = 4
SPADES: int = 0
CLUBS: int = 1
HEARTS: int = 2
DIAMONDS: int = 3
SUIT_NAMES: tuple[str, ...] = ("spades", "clubs", "hearts", "diamonds")

# Same-color partner for each suit index
COLOR_PAIRS: tuple[int, ...] = (CLUBS, SPADES, DIAMONDS, HEARTS)

# Cards
TOTAL_CARDS: int = 40
CARDS_PER_PLAYER: int = TOTAL_CARDS // NUM_PLAYERS  # 10

# Money
STARTING_CASH: int = 350
ANTE_PER_PLAYER: int = 50
POT: int = ANTE_PER_PLAYER * NUM_PLAYERS  # 200

# All 12 deck configurations from docs/rules.md: [spades, clubs, hearts, diamonds]
DECK_CONFIGS: np.ndarray = np.array([
    [12,  8, 10, 10],  # config 0 (rules config 1)
    [12, 10,  8, 10],  # config 1 (rules config 2)
    [12, 10, 10,  8],  # config 2 (rules config 3)
    [ 8, 12, 10, 10],  # config 3 (rules config 4)
    [10, 12,  8, 10],  # config 4 (rules config 5)
    [10, 12, 10,  8],  # config 5 (rules config 6)
    [10,  8, 12, 10],  # config 6 (rules config 7)
    [ 8, 10, 12, 10],  # config 7 (rules config 8)
    [10, 10, 12,  8],  # config 8 (rules config 9)
    [10,  8, 10, 12],  # config 9 (rules config 10)
    [ 8, 10, 10, 12],  # config 10 (rules config 11)
    [10, 10,  8, 12],  # config 11 (rules config 12)
], dtype=np.int8)

# Precompute goal suit for each config
# Goal suit = same-color partner of the 12-card suit
GOAL_SUITS: tuple[int, ...] = tuple(
    COLOR_PAIRS[int(np.argmax(DECK_CONFIGS[i] == 12))]
    for i in range(12)
)

# Action types
ACTION_PASS: int = 0
ACTION_BID: int = 1
ACTION_ASK: int = 2
ACTION_BUY: int = 3
ACTION_SELL: int = 4
NUM_ACTION_TYPES: int = 5

# Price range (integer dollars)
MIN_PRICE: int = 1
MAX_PRICE: int = 50
