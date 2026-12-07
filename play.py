
"""AgentWars Python competitive entry point."""

from __future__ import annotations

from typing import Any

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    run_agent,
)
from strategy import choose_action, init_match_state

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    return init_match_state(
        match_id=start.match_id,
        you=start.you,
        opp_start=start.opp_start,
    )


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    return choose_action(state, match_state)


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    tournament_state["matches"] += 1

    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
