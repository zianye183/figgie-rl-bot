# Game Engine Design

## Architecture Overview

The engine is a **pure-functional state machine**. All game state lives in a single `GameState` object backed by NumPy arrays. Every state transition (`step()`) returns a new state — nothing is mutated. This makes the engine deterministic, replayable, and safe for concurrent use.

```
                    ┌─────────────┐
                    │ GameState   │
                    │ (immutable) │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         get_observation  step()   score_round()
         (per-player)   (action)   (end-of-round)
              │            │            │
              ▼            ▼            ▼
         dict[str,Any]  GameState   tuple[int,...]
         (partial view) (new state) (payouts)
```

## Data Model

### GameState

All state for one round. Backed by fixed-size NumPy arrays for fast access and zero-cost conversion to RL observations.

| Field | Shape / Type | Description |
|-------|-------------|-------------|
| `hands` | `(4, 4) int8` | Cards per player per suit |
| `cash` | `(4,) int32` | Current cash per player |
| `bids` | `(4, 4) int16` | Best bid per player per suit, `-1` = none |
| `asks` | `(4, 4) int16` | Best ask per player per suit, `-1` = none |
| `config_id` | `int` | Deck configuration index (0–11) |
| `goal_suit` | `int` | Goal suit index (0–3), hidden until scoring |
| `pot` | `int` | Remaining pot ($200 at start) |
| `actions_taken` | `int` | Total actions executed so far |
| `current_player` | `int` | Whose turn it is (0–3) |
| `trades` | `(200, 4) int16` | Trade log: `[buyer, seller, suit, price]` |
| `trade_count` | `int` | Number of trades executed |

### Action

A `NamedTuple(action_type, suit, price)` where:

| action_type | Meaning | suit used? | price used? |
|-------------|---------|------------|-------------|
| 0 (PASS) | Do nothing | no | no |
| 1 (BID) | Post buy quote | yes | yes (bid price) |
| 2 (ASK) | Post sell quote | yes | yes (ask price) |
| 3 (BUY) | Accept best ask | yes | no (uses existing ask) |
| 4 (SELL) | Accept best bid | yes | no (uses existing bid) |

### Observation

What each player sees (returned by `get_observation()`):

| Field | Shape | Notes |
|-------|-------|-------|
| `hand` | `(4,) int8` | Own cards per suit |
| `cash` | `int` | Own cash |
| `opponent_card_counts` | `(3,) int8` | Total cards per opponent (not per-suit) |
| `bids` | `(4, 4) int16` | All players' bids (public) |
| `asks` | `(4, 4) int16` | All players' asks (public) |
| `trades` | `(N, 4) int16` | Full trade history |
| `actions_taken` | `int` | Round progress |
| `trade_count` | `int` | Number of trades |

**Hidden from players**: `config_id`, `goal_suit`, other players' per-suit hand breakdown.

## State Transitions

### step(state, action) → GameState

The core function. Given current state and a valid action from `current_player`:

1. **PASS** — no state change (except advancing player)
2. **BID/ASK** — posts a quote in the order book
3. **BUY** — matches against lowest ask from another player:
   - Transfers 1 card (seller → buyer)
   - Transfers cash (buyer → seller) at ask price
   - **Cancels ALL quotes in ALL suits** (Figgie's critical rule)
   - Records trade in log
4. **SELL** — mirrors BUY against highest bid

Every call advances `current_player` to `(player + 1) % 4` and increments `actions_taken`.

Invalid actions raise `ValueError`. In `run_round()`, invalid actions are silently converted to PASS (for agent robustness during training).

### score_round(state) → payouts

Called once when the round ends:

1. Each goal suit card earns `$10` from the pot
2. Remaining pot goes to player(s) with most goal suit cards (ties split evenly)
3. Returns tuple of 4 payout amounts (always sums to $200)

Final player wealth = `cash[p] + payouts[p]`.

## Game Loop

`run_round(agents, max_actions, rng)` orchestrates a full round:

```
create_initial_state(rng)
    │
    ▼
┌──────────────────────────────┐
│  for _ in range(max_actions): │
│    obs = get_observation()    │
│    action = agent(obs, id)    │
│    state = step(state, action)│
└──────────────┬───────────────┘
               │
               ▼
         score_round(state)
               │
               ▼
         return results
```

Players act in **round-robin order** (0 → 1 → 2 → 3 → 0 → ...). The round ends after `max_actions` total actions.

## Agent Interface

An agent is any callable with signature:

```python
def agent(observation: dict[str, Any], player_id: int) -> Action
```

This is the only interface agents need to implement. The observation dict provides all legally-available information. The agent returns an `Action` tuple.

## Time Model

The engine is **event-driven** — no wall clock. Players act in fixed round-robin order, and the round ends after a configurable action budget. This maximizes simulation throughput for RL training.

**Migration to real-time**: The agent interface is identical. For real-time play, replace the round-robin loop with an event loop that calls agents on a timer or in response to market events. The `step()` function, validation, and scoring are unchanged.

## Design Decisions and Rationale

| Decision | Rationale |
|----------|-----------|
| NumPy arrays for state | State *is* the observation — no conversion needed. Fast, compact, batch-friendly. |
| Immutable state transitions | Deterministic, replayable, safe. Enables tree search or rollback if needed later. |
| 4 players only | Fixed array sizes, simpler code. 5-player support can be added by parameterizing `NUM_PLAYERS`. |
| Discrete integer prices ($1–$50) | Matches real Figgie. Clean finite action space for RL. |
| Round-robin (not simultaneous) | Simpler than resolving concurrent actions. Strategic content is preserved since Figgie's depth is in inference, not reaction speed. |
| Pre-allocated trade log | Fixed `(200, 4)` array avoids dynamic allocation. 200 trades is a generous upper bound. |
| `-1` sentinel for empty quotes | Avoids Optional/None in arrays. Simple, fast to check. |

## Extension Points

**For baseline agents** (next phase):
- Implement the `agent(observation, player_id) -> Action` interface
- Use `validate_action()` to filter legal actions before choosing

**For RL training**:
- `get_observation()` output can be flattened to a fixed-size vector for neural network input
- `run_round()` returns everything needed for reward computation
- `rng` parameter ensures reproducibility and parallel-safe seeding

**For Gym/Gymnasium wrapper**:
- Wrap `step()` as `env.step(action) -> (obs, reward, done, info)`
- Map `GameState` to Gym observation/action spaces
- The engine's pure-functional design makes this straightforward
