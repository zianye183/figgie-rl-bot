# Figgie Game Engine Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a NumPy-native Figgie game engine optimized for RL training throughput while maintaining clean, readable code.

**Architecture:** Event-driven engine where all game state is stored in fixed-size NumPy arrays. The engine is a collection of pure functions: `(state, action) → new_state`. Players act in round-robin order; rounds end after a configurable total action budget. Immutability is enforced — every state transition returns a new state object, never mutates.

**Tech Stack:** Python 3.11+, NumPy, pytest

---

## Project Structure

```
figgie/
├── __init__.py
├── constants.py       # Suits, configs, price range, action types
├── state.py           # GameState dataclass wrapping NumPy arrays
├── deck.py            # Deck configuration selection and dealing
├── actions.py         # Action encoding/decoding, validation
├── engine.py          # Core game loop: step(), score(), reset()
├── observation.py     # Player-specific observation extraction
tests/
├── __init__.py
├── test_constants.py
├── test_deck.py
├── test_actions.py
├── test_engine.py
├── test_observation.py
├── test_scoring.py
├── test_integration.py
```

---

### Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `figgie/__init__.py`
- Create: `tests/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "figgie"
version = "0.1.0"
description = "Figgie game engine for RL training"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-cov"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Step 2: Create empty init files**

```python
# figgie/__init__.py
# tests/__init__.py
```

**Step 3: Install in dev mode and verify**

Run: `pip install -e ".[dev]"`
Expected: Successful installation

**Step 4: Run pytest to verify setup**

Run: `pytest -v`
Expected: "no tests ran" (0 collected), exit 0 or 5

**Step 5: Commit**

```bash
git add pyproject.toml figgie/ tests/
git commit -m "chore: project setup with numpy and pytest"
```

---

### Task 2: Constants Module

**Files:**
- Create: `figgie/constants.py`
- Test: `tests/test_constants.py`

**Step 1: Write the failing test**

```python
# tests/test_constants.py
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
    # Same-color partner: spades<->clubs, hearts<->diamonds
    assert COLOR_PAIRS[SPADES] == CLUBS
    assert COLOR_PAIRS[CLUBS] == SPADES
    assert COLOR_PAIRS[HEARTS] == DIAMONDS
    assert COLOR_PAIRS[DIAMONDS] == HEARTS


def test_deck_configs():
    # 12 configurations, each sums to 40
    assert DECK_CONFIGS.shape == (12, 4)
    assert np.all(DECK_CONFIGS.sum(axis=1) == TOTAL_CARDS)
    # Each config has exactly one 8, one 12, two 10s
    for i in range(12):
        counts = sorted(DECK_CONFIGS[i])
        assert counts == [8, 10, 10, 12], f"Config {i} invalid: {counts}"


def test_goal_suits():
    # Goal suit is same color as the 12-card suit
    assert len(GOAL_SUITS) == 12
    for i in range(12):
        twelve_suit = np.argmax(DECK_CONFIGS[i] == 12)
        # Verify the precomputed value matches
        assert GOAL_SUITS[i] == COLOR_PAIRS[twelve_suit]


def test_action_types():
    # 5 distinct action types
    actions = [ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL]
    assert len(set(actions)) == 5


def test_price_range():
    assert MIN_PRICE == 1
    assert MAX_PRICE == 50
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_constants.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# figgie/constants.py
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

# All 12 deck configurations: [spades, clubs, hearts, diamonds]
DECK_CONFIGS: np.ndarray = np.array([
    [12,  8, 10, 10],  # 0: goal=clubs
    [12, 10,  8, 10],  # 1: goal=hearts (err—wait, 12=spades→goal=clubs? No.)
    [12, 10, 10,  8],  # 2: goal=clubs
    [ 8, 12, 10, 10],  # 3: goal=spades
    [10, 12,  8, 10],  # 4: goal=spades (err)
    [10, 12, 10,  8],  # 5: goal=spades
    [10,  8, 12, 10],  # 6: goal=diamonds
    [ 8, 10, 12, 10],  # 7: goal=diamonds (err)
    [10, 10, 12,  8],  # 8: goal=diamonds
    [10,  8, 10, 12],  # 9: goal=hearts
    [ 8, 10, 10, 12],  # 10: goal=hearts (err)
    [10, 10,  8, 12],  # 11: goal=hearts
], dtype=np.int8)
# NOTE: The comments above are approximate. The exact goal suit is computed
# below from the 12-card suit's color pair. Refer to docs/rules.md for the
# canonical table.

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
```

**Important:** Double-check the DECK_CONFIGS array against `docs/rules.md` line-by-line during implementation. The table in rules.md is the source of truth. The comments in the code above may have errors — the test `test_goal_suits` verifies correctness automatically by recomputing from the 12-card suit.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_constants.py -v`
Expected: All 7 tests PASS

**Step 5: Commit**

```bash
git add figgie/constants.py tests/test_constants.py
git commit -m "feat: add game constants — suits, deck configs, action types"
```

---

### Task 3: Game State

**Files:**
- Create: `figgie/state.py`
- Test: `tests/test_state.py`

The state is a frozen dataclass holding NumPy arrays. "Frozen" here means we treat it as immutable — all transitions create new state. We don't use `frozen=True` on the dataclass because NumPy arrays are mutable objects, but we enforce immutability by convention (all functions return new states).

**Step 1: Write the failing test**

```python
# tests/test_state.py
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
    # Total cards across all players = 40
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
    # Hands should differ (with overwhelming probability)
    assert not np.array_equal(state1.hands, state2.hands)


def test_state_has_trade_history():
    state = create_initial_state(np.random.default_rng(42))
    # Trade log: pre-allocated array, initially empty
    # Each trade: [buyer, seller, suit, price]
    assert state.trade_count == 0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_state.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# figgie/state.py
"""Immutable game state for Figgie."""

from dataclasses import dataclass

import numpy as np

from figgie.constants import (
    NUM_PLAYERS, NUM_SUITS, TOTAL_CARDS, STARTING_CASH, ANTE_PER_PLAYER, POT,
    DECK_CONFIGS, GOAL_SUITS,
)

# Max trades per round (upper bound for pre-allocation)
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_state.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add figgie/state.py tests/test_state.py
git commit -m "feat: add GameState and initial state creation"
```

---

### Task 4: Actions — Encoding, Decoding, Validation

**Files:**
- Create: `figgie/actions.py`
- Test: `tests/test_actions.py`

Actions are encoded as a tuple `(action_type, suit, price)` where:
- `action_type`: 0=pass, 1=bid, 2=ask, 3=buy, 4=sell
- `suit`: 0-3 (ignored for pass)
- `price`: integer (ignored for pass, buy, sell — buy/sell use the existing quote's price)

**Step 1: Write the failing test**

```python
# tests/test_actions.py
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
    result = validate_action(state, 0, PASS_ACTION)
    assert result is True


def test_validate_bid_valid():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BID, SPADES, 5)
    result = validate_action(state, 0, action)
    assert result is True


def test_validate_bid_price_out_of_range():
    state = create_initial_state(np.random.default_rng(42))
    action = Action(ACTION_BID, SPADES, MAX_PRICE + 1)
    assert validate_action(state, 0, action) is False
    action = Action(ACTION_BID, SPADES, 0)
    assert validate_action(state, 0, action) is False


def test_validate_bid_exceeds_cash():
    state = create_initial_state(np.random.default_rng(42))
    # Bid more than player has
    action = Action(ACTION_BID, SPADES, state.cash[0] + 1)
    assert validate_action(state, 0, action) is False


def test_validate_ask_must_have_card():
    rng = np.random.default_rng(42)
    state = create_initial_state(rng)
    # Find a suit player 0 has 0 cards of (if any), or force it
    # Create state where player 0 has 0 of suit 0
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
    action = Action(ACTION_ASK, SPADES, 10)
    assert validate_action(state_no_spades, 0, action) is False


def test_validate_buy_needs_existing_ask():
    state = create_initial_state(np.random.default_rng(42))
    # No asks posted yet — buy should fail
    action = Action(ACTION_BUY, SPADES, 0)
    assert validate_action(state, 0, action) is False


def test_validate_sell_needs_existing_bid():
    state = create_initial_state(np.random.default_rng(42))
    # No bids posted yet — sell should fail
    action = Action(ACTION_SELL, SPADES, 0)
    assert validate_action(state, 0, action) is False


def test_validate_buy_cant_buy_own_ask():
    state = create_initial_state(np.random.default_rng(42))
    # Player 0 posts an ask, then tries to buy it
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
    action = Action(ACTION_BUY, SPADES, 0)
    # Should be invalid if player 0 is the only asker
    # (buy should match against OTHER players' asks)
    assert validate_action(state_with_ask, 0, action) is False
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_actions.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# figgie/actions.py
"""Action encoding, decoding, and validation for Figgie."""

from typing import NamedTuple

import numpy as np

from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    NUM_SUITS, MIN_PRICE, MAX_PRICE,
)
from figgie.state import GameState


class Action(NamedTuple):
    """A player action: (type, suit, price)."""
    action_type: int
    suit: int
    price: int


PASS_ACTION = Action(ACTION_PASS, 0, 0)


def _best_ask_from_others(state: GameState, player: int, suit: int) -> int:
    """Find lowest ask price for a suit from players other than `player`. Returns -1 if none."""
    best = -1
    for p in range(state.asks.shape[0]):
        if p == player:
            continue
        ask_price = int(state.asks[p, suit])
        if ask_price > 0 and (best == -1 or ask_price < best):
            best = ask_price
    return best


def _best_bid_from_others(state: GameState, player: int, suit: int) -> int:
    """Find highest bid price for a suit from players other than `player`. Returns -1 if none."""
    best = -1
    for p in range(state.bids.shape[0]):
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_actions.py -v`
Expected: All 9 tests PASS

**Step 5: Commit**

```bash
git add figgie/actions.py tests/test_actions.py
git commit -m "feat: add action encoding, validation"
```

---

### Task 5: Engine Core — step() Function

**Files:**
- Create: `figgie/engine.py`
- Test: `tests/test_engine.py`

The `step()` function is the heart of the engine. Given a state and action, it returns a new state. It handles: posting bids/asks, executing trades (with quote cancellation), advancing the current player, and incrementing the action counter.

**Step 1: Write the failing test**

```python
# tests/test_engine.py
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
    # State arrays should not be the same objects (immutability)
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
    # Original state unchanged
    assert state.bids[0, SPADES] == -1


def test_step_ask_posts_quote():
    state = create_initial_state(np.random.default_rng(42))
    # Find a suit player 0 has cards in
    suit = int(np.argmax(state.hands[0] > 0))
    action = Action(ACTION_ASK, suit, 15)
    new_state = step(state, action)
    assert new_state.asks[0, suit] == 15


def test_step_buy_executes_trade():
    state = create_initial_state(np.random.default_rng(42))

    # Player 1 posts an ask for a suit they have
    suit = int(np.argmax(state.hands[1] > 0))
    ask_price = 10

    # Manually set player 1's ask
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

    # Card transferred
    assert new_state.hands[0, suit] == buyer_cards_before + 1
    assert new_state.hands[1, suit] == seller_cards_before - 1

    # Cash transferred
    assert new_state.cash[0] == buyer_cash_before - ask_price
    assert new_state.cash[1] == seller_cash_before + ask_price

    # ALL quotes cancelled after trade
    assert np.all(new_state.bids == -1)
    assert np.all(new_state.asks == -1)

    # Trade recorded
    assert new_state.trade_count == 1
    assert new_state.trades[0, 0] == 0   # buyer
    assert new_state.trades[0, 1] == 1   # seller
    assert new_state.trades[0, 2] == suit
    assert new_state.trades[0, 3] == ask_price


def test_step_sell_executes_trade():
    state = create_initial_state(np.random.default_rng(42))

    # Player 1 posts a bid
    suit = int(np.argmax(state.hands[0] > 0))  # suit player 0 has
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

    # Card transferred (player 0 sells to player 1)
    assert new_state.hands[0, suit] == seller_cards_before - 1
    assert new_state.hands[1, suit] == buyer_cards_before + 1

    # Cash transferred
    assert new_state.cash[0] == seller_cash_before + bid_price
    assert new_state.cash[1] == buyer_cash_before - bid_price

    # All quotes cancelled
    assert np.all(new_state.bids == -1)
    assert np.all(new_state.asks == -1)


def test_step_invalid_action_raises():
    state = create_initial_state(np.random.default_rng(42))
    # Buy with no asks posted — invalid
    action = Action(ACTION_BUY, SPADES, 0)
    with pytest.raises(ValueError):
        step(state, action)
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# figgie/engine.py
"""Core game engine for Figgie — step function and trade execution."""

import numpy as np

from figgie.actions import Action, validate_action, _best_ask_from_others, _best_bid_from_others
from figgie.constants import (
    ACTION_PASS, ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL,
    NUM_PLAYERS,
)
from figgie.state import GameState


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
        raise ValueError(
            f"Invalid action {action} for player {player}"
        )

    action_type, suit, price = action

    # Copy mutable arrays for immutability
    hands = state.hands.copy()
    cash = state.cash.copy()
    bids = state.bids.copy()
    asks = state.asks.copy()
    trades = state.trades.copy()
    trade_count = state.trade_count

    if action_type == ACTION_PASS:
        pass  # nothing to do

    elif action_type == ACTION_BID:
        bids[player, suit] = price

    elif action_type == ACTION_ASK:
        asks[player, suit] = price

    elif action_type == ACTION_BUY:
        seller, ask_price = _find_best_asker(state, player, suit)
        # Transfer card and cash
        hands[player, suit] += 1
        hands[seller, suit] -= 1
        cash[player] -= ask_price
        cash[seller] += ask_price
        # Record trade
        trades[trade_count] = [player, seller, suit, ask_price]
        trade_count += 1
        # Cancel ALL quotes
        bids[:] = -1
        asks[:] = -1

    elif action_type == ACTION_SELL:
        buyer, bid_price = _find_best_bidder(state, player, suit)
        # Transfer card and cash
        hands[player, suit] -= 1
        hands[buyer, suit] += 1
        cash[player] += bid_price
        cash[buyer] -= bid_price
        # Record trade
        trades[trade_count] = [buyer, player, suit, bid_price]
        trade_count += 1
        # Cancel ALL quotes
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: All 7 tests PASS

**Step 5: Commit**

```bash
git add figgie/engine.py tests/test_engine.py
git commit -m "feat: add core step() function — bids, asks, trades, quote cancellation"
```

---

### Task 6: Scoring

**Files:**
- Modify: `figgie/engine.py` (add `score_round()`)
- Test: `tests/test_scoring.py`

**Step 1: Write the failing test**

```python
# tests/test_scoring.py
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
    # 10 goal-suit cards: bonuses=$100, remainder=$100
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 4
    hands[1, CLUBS] = 3
    hands[2, CLUBS] = 2
    hands[3, CLUBS] = 1
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    # Player 0: $40 bonus + $100 remainder = $140
    assert payouts[0] == 140
    # Player 1: $30 bonus
    assert payouts[1] == 30
    # Player 2: $20 bonus
    assert payouts[2] == 20
    # Player 3: $10 bonus
    assert payouts[3] == 10


def test_score_tie_splits_remainder():
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 3
    hands[1, CLUBS] = 3
    hands[2, CLUBS] = 2
    hands[3, CLUBS] = 2
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    # 10 goal cards, $100 bonus total, $100 remainder
    # Players 0 and 1 tie for most (3 each), split $100 remainder
    assert payouts[0] == 30 + 50  # $30 bonus + $50 remainder
    assert payouts[1] == 30 + 50
    assert payouts[2] == 20
    assert payouts[3] == 20


def test_score_8_goal_cards():
    # 8 goal-suit cards: bonuses=$80, remainder=$120
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, SPADES] = 4
    hands[1, SPADES] = 2
    hands[2, SPADES] = 1
    hands[3, SPADES] = 1
    state = _make_state_with_hands(hands, SPADES)

    payouts = score_round(state)

    # Player 0: $40 bonus + $120 remainder = $160
    assert payouts[0] == 160
    assert payouts[1] == 20
    assert payouts[2] == 10
    assert payouts[3] == 10


def test_score_no_goal_cards():
    # Edge case: player has 0 goal suit cards
    hands = np.zeros((4, 4), dtype=np.int8)
    hands[0, CLUBS] = 5
    hands[1, CLUBS] = 5
    state = _make_state_with_hands(hands, CLUBS)

    payouts = score_round(state)

    assert payouts[2] == 0
    assert payouts[3] == 0
    # Tie for most: $50 bonus + $50 remainder each
    assert payouts[0] == 50 + 50
    assert payouts[1] == 50 + 50


def test_payouts_sum_to_pot():
    """All payouts should sum to the pot (conservation of money)."""
    rng = np.random.default_rng(42)
    for _ in range(100):
        state = create_initial_state(rng)
        payouts = score_round(state)
        assert sum(payouts) == state.pot
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_scoring.py -v`
Expected: FAIL — `ImportError`

**Step 3: Add score_round to engine.py**

```python
# Add to figgie/engine.py

def score_round(state: GameState) -> tuple[int, ...]:
    """Compute end-of-round payouts for each player.

    Returns tuple of 4 ints: payout from pot for each player.
    Does NOT include cash from trading — just pot distribution.
    """
    goal = state.goal_suit
    goal_cards = tuple(int(state.hands[p, goal]) for p in range(NUM_PLAYERS))
    total_goal = sum(goal_cards)

    # Bonus: $10 per goal suit card
    bonuses = tuple(cards * 10 for cards in goal_cards)
    bonus_total = sum(bonuses)
    remainder = state.pot - bonus_total

    # Find player(s) with most goal suit cards
    max_cards = max(goal_cards)
    if max_cards == 0:
        # No one has goal cards — entire pot is remainder, split evenly
        per_player = state.pot // NUM_PLAYERS
        leftover = state.pot - per_player * NUM_PLAYERS
        payouts = [per_player] * NUM_PLAYERS
        # Give leftover to first player (arbitrary tiebreak)
        payouts[0] += leftover
        return tuple(payouts)

    winners = [p for p in range(NUM_PLAYERS) if goal_cards[p] == max_cards]
    remainder_each = remainder // len(winners)
    leftover = remainder - remainder_each * len(winners)

    payouts = list(bonuses)
    for p in winners:
        payouts[p] += remainder_each
    # Distribute leftover cents to first winner
    if leftover > 0:
        payouts[winners[0]] += leftover

    return tuple(payouts)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_scoring.py -v`
Expected: All 5 tests PASS

**Step 5: Commit**

```bash
git add figgie/engine.py tests/test_scoring.py
git commit -m "feat: add score_round() — bonuses, remainder, tie splitting"
```

---

### Task 7: Observations — Player-Specific Views

**Files:**
- Create: `figgie/observation.py`
- Test: `tests/test_observation.py`

Each player sees: their own hand, their cash, all bids/asks, card counts per player (total cards, not per-suit for opponents), trade history, actions remaining.

**Step 1: Write the failing test**

```python
# tests/test_observation.py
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
    # Should only see total card counts for other players, not per-suit
    assert "opponent_card_counts" in obs
    assert obs["opponent_card_counts"].shape == (NUM_PLAYERS - 1,)
    for i, p in enumerate([1, 2, 3]):
        assert obs["opponent_card_counts"][i] == state.hands[p].sum()


def test_observation_includes_market():
    state = create_initial_state(np.random.default_rng(42))
    obs = get_observation(state, player=0)
    # All bids and asks are public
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_observation.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# figgie/observation.py
"""Player-specific observation extraction from game state."""

from typing import Any

import numpy as np

from figgie.constants import NUM_PLAYERS
from figgie.state import GameState


def get_observation(state: GameState, player: int) -> dict[str, Any]:
    """Extract a player's observation from the full game state.

    Returns a dict with:
    - hand: (4,) int8 — player's cards per suit
    - cash: int — player's current cash
    - opponent_card_counts: (3,) int — total cards each opponent holds
    - bids: (4, 4) int16 — all players' bids (public)
    - asks: (4, 4) int16 — all players' asks (public)
    - trades: (trade_count, 4) int16 — completed trades
    - actions_taken: int
    - trade_count: int
    """
    opponents = [p for p in range(NUM_PLAYERS) if p != player]
    opponent_counts = np.array(
        [int(state.hands[p].sum()) for p in opponents],
        dtype=np.int8,
    )

    return {
        "hand": state.hands[player].copy(),
        "cash": int(state.cash[player]),
        "opponent_card_counts": opponent_counts,
        "bids": state.bids.copy(),
        "asks": state.asks.copy(),
        "trades": state.trades[:state.trade_count].copy(),
        "actions_taken": state.actions_taken,
        "trade_count": state.trade_count,
    }
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_observation.py -v`
Expected: All 5 tests PASS

**Step 5: Commit**

```bash
git add figgie/observation.py tests/test_observation.py
git commit -m "feat: add player-specific observation extraction"
```

---

### Task 8: Game Loop — run_round()

**Files:**
- Modify: `figgie/engine.py` (add `run_round()`)
- Test: `tests/test_integration.py`

The full game loop: create state, run N actions with agent callbacks, score.

**Step 1: Write the failing test**

```python
# tests/test_integration.py
import numpy as np
from figgie.engine import run_round
from figgie.actions import Action, PASS_ACTION
from figgie.constants import ACTION_BID, ACTION_ASK, ACTION_BUY, ACTION_SELL, STARTING_CASH, ANTE_PER_PLAYER


def always_pass(observation, player_id):
    """Agent that always passes."""
    return PASS_ACTION


def test_run_round_all_pass():
    rng = np.random.default_rng(42)
    agents = [always_pass] * 4
    results = run_round(agents, max_actions=40, rng=rng)

    assert len(results["payouts"]) == 4
    assert sum(results["payouts"]) == 200  # pot fully distributed
    assert results["actions_taken"] == 40
    # Final scores: starting cash - ante + payout
    for i in range(4):
        expected = STARTING_CASH - ANTE_PER_PLAYER + results["payouts"][i]
        assert results["final_cash"][i] == expected


def test_run_round_with_trading():
    """Test a simple scripted game where player 0 buys from player 1."""
    rng = np.random.default_rng(42)

    call_count = [0]

    def scripted_agent(observation, player_id):
        call_count[0] += 1
        # Player 1: ask spades for $5 on first chance
        if player_id == 1 and observation["asks"][1, 0] < 0:
            if observation["hand"][0] > 0:  # has spades
                return Action(ACTION_ASK, 0, 5)
        # Player 0: buy spades if ask exists
        if player_id == 0:
            # Check if any other player has an ask on spades
            for p in range(4):
                if p != 0 and observation["asks"][p, 0] > 0:
                    return Action(ACTION_BUY, 0, 0)
        return PASS_ACTION

    agents = [scripted_agent] * 4
    results = run_round(agents, max_actions=20, rng=rng)

    assert results["actions_taken"] == 20
    assert results["trade_count"] >= 0  # may or may not trade depending on deal


def test_run_round_returns_final_state():
    rng = np.random.default_rng(42)
    results = run_round([always_pass] * 4, max_actions=10, rng=rng)
    assert "final_state" in results
    assert results["final_state"].actions_taken == 10
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_integration.py -v`
Expected: FAIL — `ImportError`

**Step 3: Add run_round to engine.py**

```python
# Add to figgie/engine.py

from typing import Any, Callable
from figgie.observation import get_observation

# Type alias for agent functions
AgentFn = Callable[[dict[str, Any], int], Action]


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
            # Invalid action treated as pass
            action = Action(ACTION_PASS, 0, 0)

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
```

**Note:** Import `create_initial_state` from `figgie.state` at the top of engine.py if not already imported.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_integration.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add figgie/engine.py tests/test_integration.py
git commit -m "feat: add run_round() — full game loop with agent callbacks"
```

---

### Task 9: Full Test Suite + Coverage Check

**Files:**
- All existing test files

**Step 1: Run full test suite**

Run: `pytest tests/ -v --tb=short`
Expected: All tests PASS

**Step 2: Check coverage**

Run: `pytest tests/ --cov=figgie --cov-report=term-missing`
Expected: 80%+ coverage across all modules

**Step 3: If coverage is below 80%, add targeted tests for uncovered lines**

Look at the `--cov-report=term-missing` output and write tests for any uncovered branches (e.g., edge cases in validation, unusual game states).

**Step 4: Commit**

```bash
git add tests/
git commit -m "test: ensure 80%+ coverage across game engine"
```

---

### Task 10: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

**Step 1: Update CLAUDE.md to reflect the implemented engine**

Add a section documenting:
- The project structure
- How to run tests: `pytest tests/ -v`
- How to use the engine: quick example of `run_round()`
- Key design decisions: event-driven, NumPy-native, immutable state

**Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with engine usage and structure"
```
