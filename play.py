"""AgentWars Python starter entry point.

Edit `setup_match`, `on_turn`, and `on_match_end` below to implement your bot.
Configure SERVER_URL, TEAM_NAME, TEAM_TOKEN, and VIEWER_PORT via env vars.
Do NOT modify anything inside `client/`.

Available Actions (returned by `on_turn`):

1. `move(direction)`
    Moves your agent 1 tile in the given compass direction:
    `'N'`, `'NE'`, `'E'`, `'SE'`, `'S'`, `'SW'`, `'W'`, or `'NW'`.
    - Leaves a permanent trail on the tile you moved from.
    - Cannot move out of bounds, into obstacles, into existing trails,
      or onto the opponent's current tile (`state.board.legal_moves()` lists valid moves).
    - Stepping onto the center tile `(4, 4)` when `state.pickup` is `True`
      picks up the bomb (`state.has_bomb` becomes `True`).

2. `place_bomb(countdown)`
    Places a bomb on your current tile with a fuse of `2`, `3`, `4`, or `5` turns.
    - Requires `state.has_bomb` to be `True` (otherwise the server rejects it).
    - Consumes your turn: you stay in place and do not leave a new trail.
    - When the countdown reaches `0`, it detonates in a 3x3 blast centered on
      the bomb's tile, destroying trails and obstacles and eliminating any agent
      caught inside (hitting both agents results in a draw).
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any

from client import (
    Action,
    DIRECTIONS,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    run_agent,
)

# Persistent state shared across all matches in a session.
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
    """Called once when a match starts. Return your per-match state."""
    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    board = state.board
    sdk_legal = board.legal_moves()
    if not sdk_legal:
        # The protocol expects a move even in a trapped position. This is the
        # deterministic fallback; the server will resolve its illegality.
        return move("N")

    current = board.pos
    bomb_pos = state.placed.pos if state.placed is not None else None
    bomb_elapsed = state.t - state.placed.pt if state.placed is not None else -1
    bomb_in_detonation_window = state.placed is not None and 2 <= bomb_elapsed <= 5
    # The SDK's generic move simulator does not account for an active bomb.
    # Filter it explicitly, retaining its normal legal fallback if trapped.
    legal = [
        direction for direction in sdk_legal
        if board.simulate_move(direction) != bomb_pos
    ]
    if not legal:
        legal = sdk_legal

    # Unknown cells are deliberately excluded from the reachable-space map.
    # Only cells observed by the SDK and not known to be blocked count as safe.
    known_open = board.visited_vision - board.obstacles - board.trails
    if board.opp is not None:
        known_open.discard(board.opp)
    if bomb_pos is not None:
        known_open.discard(bomb_pos)

    opponent_reach: set[tuple[int, int]] = set()
    if board.opp is not None:
        for direction in board.legal_moves(pos=board.opp):
            target = board.simulate_move(direction, pos=board.opp)
            if target is not None and target != current and target != bomb_pos:
                opponent_reach.add(target)

    # Reachable territory is only useful for survival when the opponent
    # cannot step onto it on this turn.
    safe_open = known_open - opponent_reach

    def reachable_count(start: tuple[int, int]) -> int:
        # Moving leaves the current tile as a trail, so it cannot be counted
        # as a future destination.
        blocked = set(board.trails)
        blocked.add(current)
        seen = {start}
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for direction in DIRECTIONS:
                target = board.simulate_move(direction, pos=pos)
                if (target is None or target == bomb_pos or target in blocked
                        or target not in safe_open
                        or target in seen):
                    continue
                seen.add(target)
                queue.append(target)
        return len(seen)

    def in_blast(coord: tuple[int, int]) -> bool:
        if not bomb_in_detonation_window or state.placed is None:
            return False
        return max(abs(coord[0] - state.placed.pos[0]),
                   abs(coord[1] - state.placed.pos[1])) <= 1

    scored: list[tuple[tuple[int, int, int, int, int, int], Any]] = []
    for direction in legal:
        destination = board.simulate_move(direction)
        if destination is None:
            continue
        contested = int(destination in opponent_reach)
        # A contested move can leave us on the origin if the opponent also
        # reaches the destination; account for that possibility near a bomb.
        bomb_risk = int(in_blast(destination) or (contested and in_blast(current)))
        actual_next_exits = 0
        safe_next_exits = 0
        for next_direction in DIRECTIONS:
            target = board.simulate_move(next_direction, pos=destination)
            if (target is None or target == current or target == bomb_pos
                    or target not in known_open or target in board.trails):
                continue
            actual_next_exits += 1
            if target in safe_open:
                safe_next_exits += 1
        space = reachable_count(destination)
        # Avoid a likely detonation, then avoid zero-exit traps before applying
        # the conservative opponent-reach penalty to non-trapped choices.
        scored.append(((-bomb_risk, int(actual_next_exits > 0), -contested,
                        space, safe_next_exits, actual_next_exits), direction))

    chosen = max(scored, key=lambda item: item[0])[1] if scored else legal[0]
    return move(chosen)  # type: ignore[arg-type]


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Update `tournament_state` across matches."""
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
