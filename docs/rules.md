# Figgie: Complete Game Rules

> Figgie is a card game invented at Jane Street in 2013 to simulate open-outcry commodities trading.

## Players

- **4 or 5 players** (bots can fill empty seats)
- Each player starts with **$350**
- Players can go negative; chips replenish when joining a new game

## Deck

- **40 cards** across 4 suits: Spades, Clubs, Hearts, Diamonds
- Card numbers are irrelevant — only the **suit** matters
- Each round, the deck is randomly configured as one of **12 possible distributions**:

| Config | Spades | Clubs | Hearts | Diamonds | Goal Suit |
|--------|--------|-------|--------|----------|-----------|
| 1      | 12     | 8     | 10     | 10       | Clubs     |
| 2      | 12     | 10    | 8      | 10       | Hearts    |
| 3      | 12     | 10    | 10     | 8        | Diamonds  |
| 4      | 8      | 12    | 10     | 10       | Spades    |
| 5      | 10     | 12    | 8      | 10       | Hearts    |
| 6      | 10     | 12    | 10     | 8        | Diamonds  |
| 7      | 10     | 8     | 12     | 10       | Diamonds  |
| 8      | 8      | 10    | 12     | 10       | Spades    |
| 9      | 10     | 10    | 12     | 8        | Clubs     |
| 10     | 10     | 8     | 10     | 12       | Clubs     |
| 11     | 8      | 10    | 10     | 12       | Spades    |
| 12     | 10     | 10    | 8      | 12       | Hearts    |

### Goal Suit Rule

The **goal suit** is the suit of the **same color** (black/red) as the 12-card suit:
- If the 12-card suit is **Spades** (black) → goal suit is **Clubs** (black)
- If the 12-card suit is **Clubs** (black) → goal suit is **Spades** (black)
- If the 12-card suit is **Hearts** (red) → goal suit is **Diamonds** (red)
- If the 12-card suit is **Diamonds** (red) → goal suit is **Hearts** (red)

The goal suit always has **8 or 10 cards** (never 12).

### Color Pairs

| Color | Suits            |
|-------|------------------|
| Black | Spades, Clubs    |
| Red   | Hearts, Diamonds |

## Round Structure

### 1. Ante Phase

Each player antes equally to create a **$200 pot**:
- 4 players: $50 each
- 5 players: $40 each

The ante is deducted before trading begins.

### 2. Deal

All 40 cards are dealt **evenly** among players:
- 4 players: 10 cards each
- 5 players: 8 cards each

Players can **only see their own hand**.

### 3. Trading Phase

- **Duration**: 4 minutes (standard mode) or 20 minutes (learning mode)
- **No turn structure** — any player can act at any time (real-time)
- Players trade **one card at a time**

#### Actions

| Action | Description |
|--------|-------------|
| **Bid** | Post a buy price for a suit (you want to acquire a card) |
| **Ask/Offer** | Post a sell price for a suit (you want to sell a card) |
| **Buy** | Accept an existing ask — you pay the ask price, receive the card |
| **Sell** | Accept an existing bid — you receive the bid price, give up the card |
| **Penny** | Improve an existing quote by 1 (bid +1 or ask -1) |

#### Critical Trading Rule

> **After each trade, ALL quotes in ALL suits are automatically cancelled.**

Players must re-enter fresh quotes after every transaction. This is a key mechanic — it prevents stale orders and forces continuous engagement.

#### Other Trading Notes

- Players may end with **more or fewer cards** than they started with
- A player can hold **0 cards** of a suit (can't sell what they don't have)
- Trading is voluntary — players can choose to do nothing

### 4. Scoring Phase

After the timer expires:

1. **Bonus payout**: Each goal suit card is worth **$10** from the pot
   - If a player holds N goal suit cards → they receive $10 × N from the pot

2. **Pot remainder**: After bonuses are paid, the remaining pot goes to whoever holds the **most goal suit cards**
   - Ties split the remainder evenly
   - With 4 players and 10 goal-suit cards: $200 - $100 bonuses = $100 remainder
   - With 4 players and 8 goal-suit cards: $200 - $80 bonuses = $120 remainder

3. **Non-goal suits are worth $0** — cards of other suits have no payout value

### Payout Example (4 players, goal suit has 10 cards)

| Player | Goal Cards | Bonus ($10 each) | Pot Remainder | Total from Pot |
|--------|-----------|-------------------|---------------|----------------|
| A      | 4         | $40               | $100 (most)   | $140           |
| B      | 3         | $30               | $0            | $30            |
| C      | 2         | $20               | $0            | $20            |
| D      | 1         | $10               | $0            | $10            |

Each player's final score = $350 (starting) - ante - net trading costs + pot payout.

## Key Strategic Considerations

### Information Available to Players

- Your own hand (suit counts)
- All public bids, asks, and completed trades (prices + suits)
- Who traded with whom
- Current card counts per player (publicly visible after trades)
- Time remaining

### Information Hidden from Players

- The deck configuration (which suit has 8/10/10/12)
- Other players' hands
- The goal suit (until round end)

### The Inference Problem

Since the goal suit is the same color as the 12-card suit, observing your hand gives probabilistic information:
- If you hold many cards of one suit, that suit is more likely to be the 12-card (or 10-card) suit
- If you hold few cards of a suit, it might be the 8-card suit
- The 12-card suit is **NOT** the goal suit — its same-color partner is
- So finding the 12-card suit reveals the goal suit

### Fair Value Estimation

For a goal suit card with G total goal cards in the deck:
- Bonus value: $10
- Pot remainder value: depends on how many goal cards you (and opponents) hold
- Approximate fair value: ~$10-20 per goal suit card (varies by game state)

For a non-goal card: $0 at end of game, but has **information value** during trading.

## Sources

- [Figgie Official Site](https://www.figgie.com/)
- [How to Play](https://www.figgie.com/how-to-play.html)
- [DiSilvio et al., "Traders in a Strange Land" (2021)](https://arxiv.org/abs/2110.00879)
- [Logan Seaburg's Figgie Analysis](https://www.loganseaburg.com/blog/figgie-1-background)
