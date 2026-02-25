# RL Design Notes for Figgie

## Why RL (and why not pure RL)

Figgie's core challenge — deducing the hidden deck configuration — has a clean Bayesian solution. Pure RL would waste training time rediscovering Bayes' theorem from scratch. However, RL is well-suited for the **trading policy**: when to buy/sell, at what price, and how aggressively to accumulate.

Chosen approach: **Bayesian brain + RL hands**. Feed precomputed belief states as observations; let RL learn the trading decisions.

### What RL handles well here

- Sequential trading decisions with delayed reward
- Adapting to opponent behavior
- Learning timing and price sensitivity
- Discovering non-obvious strategies (e.g., bluffing, information hiding)

### What RL handles poorly here

- Bayesian inference over deck configurations (just compute it)
- Fair value estimation given beliefs (expected value calculation)

## Key Challenges

### 1. Multi-Agent Non-Stationarity

In self-play, opponents co-evolve with the training agent. Every policy update changes the effective environment for all other agents. This causes:

- **Cycling**: strategies rotate (aggressive → defensive → exploitative → aggressive) without converging
- **Catastrophic forgetting**: agent unlearns good strategies that stopped working against the *current* opponent version, even though they'd work against other versions
- **Degenerate equilibria**: all agents collapse to trivial behavior (e.g., never trading)

With 4-5 agents, the problem is worse — each faces a combinatorial space of opponent mixtures.

**Mitigations (in order of complexity):**

| Technique | How it works | When to use |
|-----------|-------------|-------------|
| Frozen opponents | Train one agent vs fixed copies; periodically update copies | Start here (Phase 2) |
| Population-based training | Maintain pool of past agent versions; sample opponents from pool | If cycling is observed |
| Fictitious self-play (FSP) | Train against the *average* of all past opponent policies | More principled than population pool |
| Neural Fictitious Self-Play (NFSP) | Neural network approximation of FSP | Scales to complex games |
| CTDE | Centralized critic with global state during training; decentralized actors at test time | If partial observability is a bottleneck |

### 2. Sparse Reward

Payout only happens at round end. Individual trades get no direct signal.

**Mitigations:**
- **Reward shaping**: give intermediate rewards based on estimated portfolio value changes (using Bayesian beliefs)
- **Hindsight relabeling**: after the round, retroactively label each trade as good/bad given the revealed deck config
- **Dense auxiliary rewards**: reward the agent for improving its belief accuracy, accumulating probable goal suit cards, etc.

### 3. Action Space Design

Real-time with no turns, and a complex action space (bid/ask on 4 suits × price range, buy/sell existing quotes, pass).

**Simplification strategy:**
- Phase 1: turn-based, binary actions (buy/sell/pass at fixed prices)
- Phase 2: turn-based, variable prices (discretized)
- Phase 3: real-time with time discretization (act every N seconds)

### 4. Partial Observability

Players see only their own hand. The agent needs memory to track trade history and update beliefs.

**Options:**
- Feed Bayesian belief vector as part of observation (recommended — offload inference)
- Use recurrent policy (LSTM/GRU) to implicitly learn belief tracking
- Transformer-based policy over trade history sequence

### 5. Observation Space Design

Minimum viable observation:
- Own hand (4 integers: count per suit)
- Bayesian beliefs (12 floats: P(config) for each deck configuration)
- Cash remaining
- Cards held per player per suit (public after trades)
- Current best bid/ask per suit
- Time remaining

## Algorithm Choice

| Algorithm | Pros | Cons | Verdict |
|-----------|------|------|---------|
| DQN | Simple, good for discrete actions | Struggles with large action spaces | Good for Phase 1 |
| PPO | Stable, handles continuous/discrete, widely used | Sample inefficient | Good default for Phase 2+ |
| SAC | Sample efficient, handles continuous actions | More complex to implement | If action space stays continuous |
| NFSP | Designed for imperfect information games | More complex, less library support | Phase 3 if needed |

**Recommendation:** Start with DQN (Phase 1), move to PPO (Phase 2+).

## Training Plan

1. **Phase 1**: Single agent vs random opponents. Verify learning signal exists.
2. **Phase 2**: Self-play with frozen opponents. Train one agent, freeze, repeat.
3. **Phase 3**: Population-based training or NFSP if cycling occurs.

## Tech Stack

- **Gymnasium** — environment interface
- **Stable-Baselines3** — PPO/DQN implementations
- **PettingZoo** — multi-agent extension of Gymnasium
- **Wandb** — experiment tracking

## References

- DiSilvio et al., ["Traders in a Strange Land"](https://arxiv.org/abs/2110.00879) (2021) — agent-based Figgie simulation; fundamentalist strategy dominates
- [Logan Seaburg's Figgie analysis](https://www.loganseaburg.com/blog/figgie-1-background) — notes on limited existing AI work
- Lanctot et al., "OpenSpiel" — framework for research in games (includes NFSP)
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games" — NFSP paper
