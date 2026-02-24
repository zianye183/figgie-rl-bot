# Figgie RL Bot

Reinforcement learning bot for [Jane Street's Figgie](https://www.figgie.com/) — an open-outcry trading card game that simulates commodities markets.

## Game Overview

Figgie is a 4–5 player trading game where players buy and sell cards across four suits (spades, clubs, hearts, diamonds) to accumulate the hidden **goal suit**.

### Key Mechanics

- **Deck**: 40 cards — two 10-card suits, one 8-card suit, one 12-card suit
- **Goal suit**: Same color as the 12-card suit, worth $10/card from a $200 pot; player with the most goal suit cards wins the pot remainder
- **Trading**: 4-minute rounds, one card per transaction, all quotes cancel after each trade
- **Information**: Players only see their own hand; suit distributions are hidden
- **Starting capital**: $350 per player, $200 pot from antes

### Strategic Depth

The game requires:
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

## Development Phases

1. **Game engine** — implement Figgie rules as a Gym-compatible environment
2. **Baseline agents** — heuristic bots (random, simple Bayesian, market-maker)
3. **RL training** — train agents via self-play
4. **Evaluation** — benchmark RL agents against baselines and each other
