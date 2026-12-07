"""Small offline strategy checks using the repository's actual SDK types.

Run with: python3 -m unittest offline_tests
"""

import unittest

from client import BoardState, PlacedBomb, TurnState
from play import on_turn


def make_state(pos=(4, 4), opp=None, obstacles=(), trails=(), observed=None,
               placed=None, t=0):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
        placed=placed,
        visited_vision=set(observed) if observed is not None else {
            (r, c) for r in range(9) for c in range(9)
        },
    )
    return TurnState(
        t=t, pos=pos, opp=opp, trails=list(trails), pickup=False,
        has_bomb=False, placed=placed, strikes=0, deadline_ms=3000, board=board,
    )


class SurvivalStrategyTests(unittest.TestCase):
    def choose(self, state):
        action = on_turn(state, {}, {})
        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())
        return action.dir

    def test_returns_a_legal_sdk_move(self):
        self.assertIn(self.choose(make_state()), make_state().board.legal_moves())

    def test_prefers_open_space_over_dead_end(self):
        # From the center only north and east are open. North is a pocket;
        # east connects to a broad area.
        open_cells = {(4, 4), (3, 4)}
        open_cells.update((r, c) for r in range(1, 8) for c in range(5, 9))
        open_cells.difference_update({(3, 5), (5, 5)})  # only N/E initially
        blocked = {
            (r, c) for r in range(9) for c in range(9)
            if (r, c) not in open_cells
        }
        state = make_state(obstacles=blocked)
        self.assertEqual(set(state.board.legal_moves()), {"N", "E"})
        self.assertEqual(self.choose(state), "E")

    def test_avoids_visible_opponent_contested_square_when_safe(self):
        blocked = {(r, c) for r in range(9) for c in range(9)}
        # Permit our east and west moves; east is adjacent to the opponent.
        blocked.difference_update({(4, 5), (4, 3)})
        state = make_state(pos=(4, 4), opp=(4, 6), obstacles=blocked)
        self.assertEqual(set(state.board.legal_moves()), {"E", "W"})
        self.assertEqual(self.choose(state), "W")

    def test_does_not_count_opponent_reachable_cells_as_safe_space(self):
        # The northern route has a large region, but most of it is currently
        # reachable by the visible opponent. The smaller southern room is safer.
        open_cells = {
            (4, 4), (3, 4), (2, 4), (1, 5), (1, 6),
            (5, 4), (6, 4), (7, 4), (7, 3), (6, 3),
        }
        open_cells.update({
            (0, 6), (0, 7), (0, 8), (1, 8), (2, 6), (2, 7), (2, 8),
        })
        blocked = {
            (r, c) for r in range(9) for c in range(9)
            if (r, c) not in open_cells
        }
        blocked.discard((1, 7))  # visible opponent position
        state = make_state(pos=(4, 4), opp=(1, 7), obstacles=blocked)
        self.assertEqual(set(state.board.legal_moves()), {"N", "S"})
        self.assertEqual(self.choose(state), "S")

    def test_active_bomb_blocks_candidate_destination(self):
        open_cells = {(4, 4), (3, 4), (4, 5)}
        blocked = {(r, c) for r in range(9) for c in range(9)
                   if (r, c) not in open_cells}
        bomb = PlacedBomb(pos=(3, 4), pt=9, cd=3)
        state = make_state(obstacles=blocked, placed=bomb, t=10)
        self.assertEqual(set(state.board.legal_moves()), {"N", "E"})
        self.assertEqual(self.choose(state), "E")

    def test_evades_opponent_bomb_detonation_window(self):
        open_cells = {(4, 4), (4, 5), (5, 4)}
        blocked = {(r, c) for r in range(9) for c in range(9)
                   if (r, c) not in open_cells}
        bomb = PlacedBomb(pos=(3, 4), pt=9, cd=None)
        state = make_state(obstacles=blocked, placed=bomb, t=11)
        self.assertEqual(set(state.board.legal_moves()), {"E", "S"})
        self.assertEqual(self.choose(state), "S")

    def test_preserves_a_contested_exit_over_guaranteed_dead_end(self):
        open_cells = {(4, 4), (3, 4), (5, 4), (2, 5), (2, 3)}
        blocked = {(r, c) for r in range(9) for c in range(9)
                   if (r, c) not in open_cells}
        state = make_state(pos=(4, 4), opp=(2, 5), obstacles=blocked)
        self.assertEqual(set(state.board.legal_moves()), {"N", "S"})
        self.assertEqual(self.choose(state), "N")

if __name__ == "__main__":
    unittest.main()
