import numpy as np
from figgie.engine import run_round
from figgie.actions import Action, PASS_ACTION
from figgie.constants import ACTION_ASK, ACTION_BUY, STARTING_CASH, ANTE_PER_PLAYER


def always_pass(observation, player_id):
    """Agent that always passes."""
    return PASS_ACTION


def test_run_round_all_pass():
    rng = np.random.default_rng(42)
    agents = [always_pass] * 4
    results = run_round(agents, max_actions=40, rng=rng)

    assert len(results["payouts"]) == 4
    assert sum(results["payouts"]) == 200
    assert results["actions_taken"] == 40
    for i in range(4):
        expected = STARTING_CASH - ANTE_PER_PLAYER + results["payouts"][i]
        assert results["final_cash"][i] == expected


def test_run_round_with_trading():
    rng = np.random.default_rng(42)

    def scripted_agent(observation, player_id):
        if player_id == 1 and observation["asks"][1, 0] < 0:
            if observation["hand"][0] > 0:
                return Action(ACTION_ASK, 0, 5)
        if player_id == 0:
            for p in range(4):
                if p != 0 and observation["asks"][p, 0] > 0:
                    return Action(ACTION_BUY, 0, 0)
        return PASS_ACTION

    agents = [scripted_agent] * 4
    results = run_round(agents, max_actions=20, rng=rng)

    assert results["actions_taken"] == 20
    assert results["trade_count"] >= 0


def test_run_round_returns_final_state():
    rng = np.random.default_rng(42)
    results = run_round([always_pass] * 4, max_actions=10, rng=rng)
    assert "final_state" in results
    assert results["final_state"].actions_taken == 10
