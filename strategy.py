
"""Competitive strategy engine for AgentWars: Isolation Arena."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from client import (
    BOARD_SIZE,
    CENTRE,
    DIR_DELTAS,
    DIRECTIONS,
    Action,
    BoardState,
    Coord,
    Direction,
    PlacedBomb,
    TurnState,
    move,
    place_bomb,
)


_DIRS_LIST: tuple[tuple[Direction, int, int], ...] = tuple(
    (d, DIR_DELTAS[d][0], DIR_DELTAS[d][1]) for d in DIRECTIONS
)


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def _cheb(a: Coord, b: Coord) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _blast_cells(center: Coord) -> set[Coord]:
    cr, cc = center
    return {
        (cr + dr, cc + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if _in_bounds(cr + dr, cc + dc)
    }


def init_match_state(
    match_id: str,
    you: str,
    opp_start: Coord | None = None,
) -> dict[str, Any]:
    """Create initial per-match state dictionary."""
    return {
        "match_id": match_id,
        "you": you,
        "opp_last_seen": opp_start,
        "opp_last_seen_turn": 0,
        "opp_belief": {opp_start} if opp_start is not None else set(),
        "opp_has_bomb": False,
        "prev_pickup": False,
        "prev_has_bomb": False,
        "prev_placed": None,
        "cleared_obstacles": set(),
        "last_turn": -1,
    }


def sync_match_state(
    state: TurnState,
    match_state: dict[str, Any],
) -> dict[str, Any]:
    """Synchronize opponent belief and bomb ownership."""
    if "cleared_obstacles" not in match_state:
        match_state.update(
            init_match_state(
                match_id=str(match_state.get("match_id", "")),
                you=str(match_state.get("you", state.board.you)),
                opp_start=state.board.opp_last_seen,
            )
        )

    if match_state.get("last_turn") == state.t:
        return match_state

    board = state.board
    prev_placed: PlacedBomb | None = match_state["prev_placed"]

    # Explosions clear trails, never permanent obstacles.

    prev_pickup: bool = match_state["prev_pickup"]
    prev_has_bomb: bool = match_state["prev_has_bomb"]

    if prev_pickup and not state.pickup and not state.has_bomb and not prev_has_bomb:
        match_state["opp_has_bomb"] = True

    if state.placed is not None and (
        prev_placed is None or state.placed.pt != prev_placed.pt
    ):
        if not prev_has_bomb or state.has_bomb:
            match_state["opp_has_bomb"] = False

    if state.opp is not None:
        match_state["opp_last_seen"] = state.opp
        match_state["opp_last_seen_turn"] = state.t
        match_state["opp_belief"] = {state.opp}
    else:
        belief: set[Coord] = set(match_state.get("opp_belief", set()))

        if not belief and board.opp_last_seen is not None:
            belief = {board.opp_last_seen}
            steps = min(
                4,
                max(
                    0,
                    state.t - int(match_state.get("opp_last_seen_turn", 0)),
                ),
            )

            for _ in range(steps):
                nxt_b: set[Coord] = set(belief)

                for r, c in belief:
                    for _, dr, dc in _DIRS_LIST:
                        nr, nc = r + dr, c + dc

                        if _in_bounds(nr, nc):
                            cell = (nr, nc)

                            if (
                                cell not in board.obstacles
                                and cell not in board.trails
                                and cell != state.pos
                            ):
                                nxt_b.add(cell)

                belief = nxt_b

        elif belief:
            nxt_b = set()

            for r, c in belief:
                if (
                    match_state.get("opp_has_bomb", False)
                    and not board.in_vision(r, c)
                ):
                    nxt_b.add((r, c))

                for _, dr, dc in _DIRS_LIST:
                    nr, nc = r + dr, c + dc

                    if _in_bounds(nr, nc):
                        cell = (nr, nc)

                        if (
                            cell not in board.obstacles
                            and cell not in board.trails
                            and cell != state.pos
                            and not board.in_vision(nr, nc)
                        ):
                            nxt_b.add(cell)

            belief = nxt_b

        match_state["opp_belief"] = belief

    match_state["prev_pickup"] = state.pickup
    match_state["prev_has_bomb"] = state.has_bomb
    match_state["prev_placed"] = state.placed
    match_state["last_turn"] = state.t

    return match_state


def _legal_moves_from(
    pos: Coord,
    blocked: set[Coord],
    opp_pos: Coord | None,
    bomb_pos: Coord | None,
) -> list[tuple[Direction, Coord]]:
    r, c = pos
    res: list[tuple[Direction, Coord]] = []

    for d, dr, dc in _DIRS_LIST:
        nr, nc = r + dr, c + dc

        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            nxt = (nr, nc)

            if nxt not in blocked and nxt != opp_pos and nxt != bomb_pos:
                res.append((d, nxt))

    return res


def _bomb_in_danger(
    placed: PlacedBomb | None,
    turn_idx: int,
) -> bool:
    if placed is None:
        return False

    elapsed = turn_idx - placed.pt

    if placed.cd is not None:
        return elapsed >= placed.cd

    return 2 <= elapsed <= 5


def _voronoi_eval(
    my_pos: Coord,
    opp_pos: Coord | None,
    opp_seeds: set[Coord],
    blocked: set[Coord],
    visited_vision: set[Coord],
    bomb_pos: Coord | None,
) -> tuple[float, float, int, bool, int]:
    """Simultaneous Voronoi BFS."""
    my_dist: dict[Coord, int] = {my_pos: 0}
    q_me: deque[Coord] = deque([my_pos])

    seeds = (
        [opp_pos]
        if opp_pos is not None
        else (
            [min(opp_seeds, key=lambda c: _cheb(c, CENTRE))]
            if opp_seeds
            else []
        )
    )

    opp_dist: dict[Coord, int] = {}
    q_opp: deque[Coord] = deque()

    for s in seeds:
        if s not in blocked and s != my_pos and s != bomb_pos:
            opp_dist[s] = 0
            q_opp.append(s)

    while q_me:
        cur = q_me.popleft()
        d = my_dist[cur] + 1
        r, c = cur

        for _, dr, dc in _DIRS_LIST:
            nr, nc = r + dr, c + dc

            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                nxt = (nr, nc)

                if (
                    nxt not in my_dist
                    and nxt not in blocked
                    and nxt != opp_pos
                    and nxt != bomb_pos
                ):
                    my_dist[nxt] = d
                    q_me.append(nxt)

    while q_opp:
        cur = q_opp.popleft()
        d = opp_dist[cur] + 1
        r, c = cur

        for _, dr, dc in _DIRS_LIST:
            nr, nc = r + dr, c + dc

            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                nxt = (nr, nc)

                if (
                    nxt not in opp_dist
                    and nxt not in blocked
                    and nxt != my_pos
                    and nxt != bomb_pos
                ):
                    opp_dist[nxt] = d
                    q_opp.append(nxt)

    my_score = 0.0
    opp_score = 0.0
    my_degree_sum = 0
    connected = False

    for cell, dm in my_dist.items():
        if cell == my_pos:
            continue

        w = 1.0 if cell in visited_vision else 0.72
        do = opp_dist.get(cell)

        if do is not None:
            connected = True

        if do is None or dm < do:
            my_score += w

            cr, cc = cell
            deg = 0

            for _, dr, dc in _DIRS_LIST:
                nr, nc = cr + dr, cc + dc

                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    nb = (nr, nc)

                    if nb not in blocked and nb != bomb_pos:
                        deg += 1

            my_degree_sum += deg

        elif dm == do:
            my_score += 0.35 * w
            opp_score += 0.35 * w

    for cell, do in opp_dist.items():
        if cell == opp_pos:
            continue

        w = 1.0 if cell in visited_vision else 0.72
        dm = my_dist.get(cell)

        if dm is None or do < dm:
            opp_score += w

    opp_centre_dist = opp_dist.get(CENTRE, 99)

    return (
        my_score,
        opp_score,
        my_degree_sum,
        connected,
        opp_centre_dist,
    )


def _max_pocket_after_step(
    dest: Coord,
    blocked: set[Coord],
    opp_pos: Coord | None,
    bomb_pos: Coord | None,
) -> int:
    """Estimate the largest connected region after moving to dest."""
    wall = blocked | {dest}
    r0, c0 = dest
    neighbors: list[Coord] = []

    for _, dr, dc in _DIRS_LIST:
        nr, nc = r0 + dr, c0 + dc

        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            nb = (nr, nc)

            if nb not in wall and nb != opp_pos and nb != bomb_pos:
                neighbors.append(nb)

    if not neighbors:
        return 0

    best_pocket = 0
    visited_all: set[Coord] = set()

    for nb in neighbors:
        if nb in visited_all:
            continue

        comp = {nb}
        q: deque[Coord] = deque([nb])

        while q:
            r, c = q.popleft()

            for _, dr, dc in _DIRS_LIST:
                nr, nc = r + dr, c + dc

                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    nxt = (nr, nc)

                    if (
                        nxt not in comp
                        and nxt not in wall
                        and nxt != opp_pos
                        and nxt != bomb_pos
                    ):
                        comp.add(nxt)
                        q.append(nxt)

        visited_all.update(comp)
        best_pocket = max(best_pocket, len(comp))

    return best_pocket


def _can_escape_blast(
    start: Coord,
    blast_center: Coord,
    steps: int,
    blocked: set[Coord],
    opp_pos: Coord | None,
    require_uncontested: bool = False,
) -> int:
    """Count distinct safe tiles reachable outside the blast."""
    if _cheb(start, blast_center) > 1:
        return 2

    escapes: set[Coord] = set()
    seen = {start}
    q: deque[tuple[Coord, int]] = deque([(start, 0)])

    while q:
        pos, dist = q.popleft()

        if dist >= steps:
            continue

        r, c = pos

        for _, dr, dc in _DIRS_LIST:
            nr, nc = r + dr, c + dc

            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                nxt = (nr, nc)

                if (
                    nxt in seen
                    or nxt in blocked
                    or nxt == opp_pos
                    or nxt == blast_center
                ):
                    continue

                if _cheb(nxt, blast_center) > 1:
                    if (
                        not require_uncontested
                        or opp_pos is None
                        or _cheb(nxt, opp_pos) > 1
                    ):
                        escapes.add(nxt)

                        if len(escapes) >= 3:
                            return len(escapes)
                else:
                    seen.add(nxt)
                    q.append((nxt, dist + 1))

    return len(escapes)


def _frontier_gain(
    dest: Coord,
    visited_vision: set[Coord],
    blocked: set[Coord],
) -> int:
    r0, c0 = dest
    gain = 0

    for r in range(max(0, r0 - 2), min(BOARD_SIZE, r0 + 3)):
        for c in range(max(0, c0 - 2), min(BOARD_SIZE, c0 + 3)):
            cell = (r, c)

            if cell not in visited_vision and cell not in blocked:
                gain += 1

    return gain


def _evaluate_leaf(
    my_pos: Coord,
    opp_pos: Coord | None,
    opp_seeds: set[Coord],
    blocked: set[Coord],
    visited_vision: set[Coord],
    placed: PlacedBomb | None,
    turn_idx: int,
    pickup: bool,
    has_bomb: bool,
    check_pocket: bool = True,
) -> float:
    """Heuristic board evaluation from our perspective."""
    bomb_pos = placed.pos if placed is not None else None

    my_moves = _legal_moves_from(
        my_pos,
        blocked,
        opp_pos,
        bomb_pos,
    )

    if not my_moves:
        return -10000.0

    if (
        placed is not None
        and _bomb_in_danger(placed, turn_idx)
        and _cheb(my_pos, placed.pos) <= 1
    ):
        return -5000.0

    my_v, opp_v, deg_sum, connected, opp_centre_dist = _voronoi_eval(
        my_pos,
        opp_pos,
        opp_seeds,
        blocked,
        visited_vision,
        bomb_pos,
    )

    if check_pocket or not connected:
        pocket = _max_pocket_after_step(
            my_pos,
            blocked,
            opp_pos,
            bomb_pos,
        )
    else:
        pocket = int(my_v)

    if connected:
        score = (
            (my_v - opp_v) * 12.0
            + min(my_v, float(pocket + 1)) * 3.5
            + deg_sum * 0.18
        )
    else:
        score = (
            float(pocket) * 15.0
            + my_v * 2.0
            + deg_sum * 0.25
        )

    exits = len(my_moves)

    if exits == 1:
        score -= 18.0
    else:
        score += exits * 1.5

    if pickup and not has_bomb:
        d_me = _cheb(my_pos, CENTRE)

        if d_me <= opp_centre_dist + 1:
            score += max(0, 8 - d_me) * 2.2

    if has_bomb:
        score += 14.0

    if placed is not None and _cheb(my_pos, placed.pos) <= 1:
        elapsed = turn_idx - placed.pt

        if placed.cd is not None:
            rem = placed.cd - elapsed

            if rem <= 1:
                score -= 7000.0
            elif rem == 2:
                score -= 80.0
        elif elapsed >= 1:
            score -= 6000.0

    if len(visited_vision) < 70:
        score += (
            _frontier_gain(my_pos, visited_vision, blocked) * 0.45
        )

    return score


def _search_minimax(
    my_pos: Coord,
    opp_pos: Coord,
    blocked: set[Coord],
    visited_vision: set[Coord],
    placed: PlacedBomb | None,
    turn_idx: int,
    pickup: bool,
    has_bomb: bool,
    depth: int,
    deadline: float,
) -> tuple[float, Direction | None]:
    """Simultaneous-move paranoid minimax search."""
    bomb_pos = placed.pos if placed is not None else None

    my_moves = _legal_moves_from(
        my_pos,
        blocked,
        opp_pos,
        bomb_pos,
    )

    if not my_moves:
        return -10000.0, None

    if (
        placed is not None
        and _bomb_in_danger(placed, turn_idx)
        and _cheb(my_pos, placed.pos) <= 1
    ):
        return -5000.0, my_moves[0][0]

    if depth <= 0 or time.perf_counter() >= deadline:
        return (
            _evaluate_leaf(
                my_pos,
                opp_pos,
                {opp_pos},
                blocked,
                visited_vision,
                placed,
                turn_idx,
                pickup,
                has_bomb,
                check_pocket=True,
            ),
            my_moves[0][0],
        )

    opp_moves = _legal_moves_from(
        opp_pos,
        blocked,
        my_pos,
        bomb_pos,
    )

    if not opp_moves:
        return 9000.0, my_moves[0][0]

    if len(my_moves) > 1:
        my_moves.sort(
            key=lambda m: len(
                _legal_moves_from(
                    m[1],
                    blocked | {my_pos},
                    opp_pos,
                    bomb_pos,
                )
            ),
            reverse=True,
        )

    if len(opp_moves) > 4:
        opp_moves.sort(key=lambda m: _cheb(m[1], my_pos))
        opp_moves = opp_moves[:4]

    best_score = -1e9
    best_dir = my_moves[0][0]

    for d_me, nxt_me in my_moves:
        if time.perf_counter() >= deadline:
            break

        worst_for_me = 1e9

        for _, nxt_opp in opp_moves:
            if nxt_me == nxt_opp:
                new_blocked = blocked
                n_me, n_opp = my_pos, opp_pos
                n_pickup, n_bomb = pickup, has_bomb
            else:
                new_blocked = blocked | {my_pos, opp_pos}
                n_me, n_opp = nxt_me, nxt_opp
                n_pickup = (
                    pickup
                    and n_me != CENTRE
                    and n_opp != CENTRE
                )
                n_bomb = has_bomb or (
                    pickup and n_me == CENTRE
                )

            val, _ = _search_minimax(
                n_me,
                n_opp,
                new_blocked,
                visited_vision,
                placed,
                turn_idx + 1,
                n_pickup,
                n_bomb,
                depth - 1,
                deadline,
            )

            if val < worst_for_me:
                worst_for_me = val

            if worst_for_me <= best_score:
                break

        if worst_for_me > best_score:
            best_score = worst_for_me
            best_dir = d_me

    return best_score, best_dir


def _maybe_place_bomb(
    state: TurnState,
    blocked: set[Coord],
    opp_seeds: set[Coord],
    best_move_score: float,
) -> Action | None:
    """Decide whether placing a bomb is tactically superior to moving."""
    if not state.has_bomb or state.placed is not None:
        return None

    pos = state.board.pos
    opp = state.board.opp
    blast = _blast_cells(pos)

    if (
        _can_escape_blast(
            pos,
            pos,
            2,
            blocked,
            opp,
            require_uncontested=True,
        )
        < 1
    ):
        return None

    if opp is not None and _cheb(pos, opp) <= 2:
        opp_escapes = 0

        for _, nxt in _legal_moves_from(
            opp,
            blocked,
            pos,
            pos,
        ):
            if (
                _can_escape_blast(
                    nxt,
                    pos,
                    1,
                    blocked | {opp},
                    pos,
                )
                > 0
            ):
                opp_escapes += 1

        if opp_escapes <= 1 and _cheb(pos, opp) <= 1:
            return place_bomb(2)

    my_v, opp_v, _, connected, _ = _voronoi_eval(
        pos,
        opp,
        opp_seeds,
        blocked,
        state.board.visited_vision,
        None,
    )

    if my_v <= 10 or (connected and my_v + 6 < opp_v):
        cleared_blocked = (
            (blocked - blast)
            | (state.board.obstacles & blast)
        )

        new_v, _, _, _, _ = _voronoi_eval(
            pos,
            opp,
            opp_seeds,
            cleared_blocked,
            state.board.visited_vision,
            None,
        )

        if new_v >= my_v + 6 and best_move_score < 80.0:
            return place_bomb(2)

    return None


def choose_action(
    state: TurnState,
    match_state: dict[str, Any],
) -> Action:
    """Select the best Action for the current turn."""
    sync_match_state(state, match_state)

    board: BoardState = state.board
    sdk_legal = board.legal_moves()

    if not sdk_legal:
        return move("N")

    current = board.pos
    bomb_pos = state.placed.pos if state.placed is not None else None

    legal = [
        d
        for d in sdk_legal
        if board.simulate_move(d) != bomb_pos
    ]

    if not legal:
        legal = sdk_legal

    blocked = board.obstacles | board.trails
    opp_seeds: set[Coord] = match_state.get("opp_belief", set())

    opponent_reach: set[Coord] = set()

    if board.opp is not None:
        for d in board.legal_moves(pos=board.opp):
            t_pos = board.simulate_move(
                d,
                pos=board.opp,
            )

            if (
                t_pos is not None
                and t_pos != current
                and t_pos != bomb_pos
            ):
                opponent_reach.add(t_pos)

    bomb_danger_now = _bomb_in_danger(
        state.placed,
        state.t,
    )

    scored: list[tuple[float, Direction]] = []

    for d in legal:
        dest = board.simulate_move(d)

        if dest is None:
            continue

        contested = dest in opponent_reach

        in_blast_dest = (
            bomb_danger_now
            and state.placed is not None
            and _cheb(dest, state.placed.pos) <= 1
        )

        in_blast_cur = (
            bomb_danger_now
            and state.placed is not None
            and _cheb(current, state.placed.pos) <= 1
        )

        bomb_risk = in_blast_dest or (
            contested and in_blast_cur
        )

        n_blocked = blocked | {current}

        val = _evaluate_leaf(
            dest,
            board.opp,
            opp_seeds,
            n_blocked,
            board.visited_vision,
            state.placed,
            state.t + 1,
            state.pickup and dest != CENTRE,
            state.has_bomb or (
                state.pickup and dest == CENTRE
            ),
        )

        if contested:
            dest_exits = len(
                _legal_moves_from(
                    dest,
                    n_blocked,
                    board.opp,
                    bomb_pos,
                )
            )

            val -= 45.0 if dest_exits > 0 else 200.0

        if (
            state.pickup
            and not state.has_bomb
            and dest == CENTRE
            and not contested
        ):
            val += 100.0

        if bomb_risk:
            val -= 8000.0

        val += (
            _frontier_gain(
                dest,
                board.visited_vision,
                blocked,
            )
            * 0.35
        )

        scored.append((val, d))

    if not scored:
        return move(sdk_legal[0])

    scored.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    best_val, best_dir = scored[0]

    # Critical pickup priority: do not let minimax override a safe,
    # uncontested move directly onto the available centre pickup.
    if state.pickup and not state.has_bomb and board.opp != CENTRE:
        for d in legal:
            dest = board.simulate_move(d)

            if dest != CENTRE or CENTRE in opponent_reach:
                continue

            centre_is_dangerous = (
                bomb_danger_now
                and state.placed is not None
                and _cheb(CENTRE, state.placed.pos) <= 1
            )

            if not centre_is_dangerous:
                return move(d)

    has_live_move = any(
        len(
            _legal_moves_from(
                board.simulate_move(d),
                blocked | {current},
                board.opp,
                bomb_pos,
            )
        ) > 0
        for d in legal
        if board.simulate_move(d) is not None
    )

    if (
        has_live_move
        and board.opp is not None
        and _cheb(current, board.opp) <= 5
        and len(legal) > 1
    ):
        budget_s = min(
            0.08,
            max(
                0.015,
                (state.deadline_ms or 3000) * 0.00003,
            ),
        )

        deadline = time.perf_counter() + budget_s

        for depth in (2,):
            if time.perf_counter() >= deadline:
                break

            s_val, s_dir = _search_minimax(
                current,
                board.opp,
                blocked,
                board.visited_vision,
                state.placed,
                state.t,
                state.pickup,
                state.has_bomb,
                depth,
                deadline,
            )

            if (
                s_dir is not None
                and s_dir in legal
                and time.perf_counter() < deadline
            ):
                s_dest = board.simulate_move(s_dir)

                if s_dest is not None and not (
                    bomb_danger_now
                    and state.placed is not None
                    and _cheb(s_dest, state.placed.pos) <= 1
                ):
                    best_dir = s_dir
                    best_val = s_val

    bomb_action = _maybe_place_bomb(
        state,
        blocked,
        opp_seeds,
        best_val,
    )

    if bomb_action is not None:
        return bomb_action

    return move(best_dir)
