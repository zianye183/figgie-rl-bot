# Figgie RL Bot

Reinforcement learning bot for [Jane Street's Figgie](https://www.figgie.com/) — an open-outcry trading card game that simulates commodities markets.

## Game Overview

Figgie is a 4–5 player real-time trading card game simulating open-outcry commodities markets. Players trade cards across four suits to accumulate the hidden **goal suit** for end-of-round payouts.

**See [docs/rules.md](docs/rules.md) for complete game rules, all 12 deck configurations, payout formulas, and strategic considerations.**

### Key Mechanics (Summary)

- **Deck**: 40 cards — two 10-card suits, one 8-card suit, one 12-card suit
- **Goal suit**: Same color as the 12-card suit, worth $10/card + pot remainder for most cards
- **Trading**: Real-time (no turns), one card per transaction, **all quotes cancel after each trade**
- **Information**: Players only see their own hand; suit distributions are hidden
- **Starting capital**: $350/player, $200 pot from antes

### Strategic Depth

- **Bayesian inference** — deduce suit distribution from hand + market activity
- **Market making** — set bid/ask spreads to profit from information asymmetry
- **Position management** — accumulate goal suit cards while managing cash
- **Opponent modeling** — interpret trading patterns to infer others' hands

## Project Goal

Build an RL agent that learns to play Figgie competitively by:
1. Estimating hidden suit distributions from observable information
2. Making profitable trading decisions (bid, ask, buy, sell, pass)
3. Adapting strategy based on game state and opponent behavior

## Tech Stack

- **Language**: Python
- **RL Framework**: TBD (likely Stable-Baselines3 or custom PPO/DQN)
- **Game Engine**: Custom Figgie environment (OpenAI Gym interface)

## Project Structure

```
figgie/
├── __init__.py
├── constants.py       # Suits, deck configs, action types, price range
├── state.py           # GameState dataclass wrapping NumPy arrays
├── actions.py         # Action encoding/decoding, validation
├── engine.py          # Core game loop: step(), score_round(), run_round()
├── observation.py     # Player-specific observation extraction
tests/
├── test_constants.py
├── test_state.py
├── test_actions.py
├── test_engine.py
├── test_scoring.py
├── test_observation.py
├── test_integration.py
docs/
├── rules.md           # Complete Figgie rules reference
├── plans/             # Design and implementation plans
```

## Running Tests

```bash
pytest tests/ -v                              # run all tests
pytest tests/ --cov=figgie --cov-report=term  # with coverage
```

## Engine Usage

```python
from figgie.engine import run_round
from figgie.actions import Action, PASS_ACTION
import numpy as np

def my_agent(observation, player_id):
    # observation has: hand, cash, opponent_card_counts, bids, asks, trades, ...
    return PASS_ACTION

results = run_round(
    agents=[my_agent] * 4,
    max_actions=200,
    rng=np.random.default_rng(42),
)
# results: payouts, final_cash, actions_taken, trade_count, final_state
```

## Key Design Decisions

- **Event-driven**: Round-robin player actions, no wall clock. Configurable action budget per round.
- **NumPy-native**: All game state in fixed-size NumPy arrays for fast simulation.
- **Immutable state**: Every `step()` returns a new `GameState`, never mutates.
- **4 players only**: Fixed player count simplifies state representation.
- **Discrete prices**: Integer prices in range $1–$50.

## Engine Conventions

- **Sentinel values**: `-1` in bids/asks arrays means "no quote"
- **Immutability**: `GameState` is a dataclass (not frozen) — immutability enforced by `.copy()` in `step()`. Never mutate state in-place.
- **Agent interface**: `def agent(observation: dict, player_id: int) -> Action`
- **Invalid actions**: `step()` raises `ValueError`; `run_round()` silently converts to PASS
- **Trade log format**: `trades[i] = [buyer, seller, suit, price]`
- **Design doc**: See [docs/engine-design.md](docs/engine-design.md) for full architecture

## Development Phases

1. **Game engine** — implement Figgie rules as a Gym-compatible environment
2. **Baseline agents** — heuristic bots (random, simple Bayesian, market-maker)
3. **RL training** — train agents via self-play
4. **Evaluation** — benchmark RL agents against baselines and each other
