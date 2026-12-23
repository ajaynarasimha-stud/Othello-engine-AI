import random
import unittest

from othello.engine import ArrayMoveGenerator, BitboardMoveGenerator, GameEngine
from othello.model import Board, BoardRepresentationType, CellState, Player, Position, ScoringMode


class TestRandomPlayInvariants(unittest.TestCase):
    def test_500_random_games_invariants_and_array_bitboard_equivalence(self) -> None:
        array_engine = GameEngine(ArrayMoveGenerator())
        bit_engine = GameEngine(BitboardMoveGenerator())
        rng = random.Random(20261203)

        games = 500
        total_plies = 0
        total_passes = 0

        for g in range(games):
            a_state = array_engine.create_initial_game(
                BoardRepresentationType.ARRAY, ScoringMode.STANDARD_DISC_COUNT
            )
            b_state = bit_engine.create_initial_game(
                BoardRepresentationType.BITBOARD, ScoringMode.STANDARD_DISC_COUNT
            )

            guard = 0
            while not a_state.game_over:
                guard += 1
                self.assertLess(guard, 200, "Game did not terminate within safety bound")
                self.assertEqual(a_state.game_over, b_state.game_over)
                self.assertEqual(a_state.current_player, b_state.current_player)
                self.assertTrue(a_state.board.same_position(b_state.board))

                cur = a_state.current_player
                a_moves = array_engine.get_legal_moves(a_state.board, cur)
                b_moves = bit_engine.get_legal_moves(b_state.board, cur)
                self.assertEqual(set(a_moves), set(b_moves), f"Divergence at game {g}")

                prev = a_state.board
                prev_occ = 64 - prev.empty_count()

                if not a_moves:
                    self.assertTrue(array_engine.must_pass(a_state))
                    self.assertTrue(bit_engine.must_pass(b_state))
                    a_state = array_engine.pass_turn(a_state)
                    b_state = bit_engine.pass_turn(b_state)
                    total_passes += 1
                    self.assertTrue(prev.same_position(a_state.board))
                else:
                    chosen = rng.choice(a_moves)
                    a_caps = array_engine.get_captured_discs(prev, chosen, cur)
                    b_caps = bit_engine.get_captured_discs(b_state.board, chosen, cur)
                    self.assertTrue(len(a_caps) > 0)
                    self.assertEqual(set(a_caps), set(b_caps))

                    a_state = array_engine.play_move(a_state, chosen)
                    b_state = bit_engine.play_move(b_state, chosen)
                    nxt = a_state.board
                    nxt_occ = 64 - nxt.empty_count()

                    # Every legal move increases occupied squares by exactly 1
                    self.assertEqual(prev_occ + 1, nxt_occ)

                    new_occupied = 0
                    for r in range(Board.SIZE):
                        for c in range(Board.SIZE):
                            before = prev.get(r, c)
                            after = nxt.get(r, c)
                            if before is not CellState.EMPTY:
                                self.assertNotEqual(CellState.EMPTY, after)
                            elif after is not CellState.EMPTY:
                                new_occupied += 1
                                self.assertEqual(chosen.position, Position.of(r, c))
                                self.assertEqual(cur.to_cell_state(), after)
                    self.assertEqual(1, new_occupied)

                    for cap in a_caps:
                        self.assertEqual(cur.opponent().to_cell_state(), prev.get_pos(cap))
                        self.assertEqual(cur.to_cell_state(), nxt.get_pos(cap))

                    self.assertEqual(
                        64,
                        nxt.black_count()
                        + nxt.white_count()
                        + a_state.disc_supply.black_reserve
                        + a_state.disc_supply.white_reserve,
                    )

                total_plies += 1

            self.assertTrue(array_engine.is_game_over(a_state.board))
            self.assertTrue(bit_engine.is_game_over(b_state.board))
            self.assertFalse(array_engine.has_legal_moves(a_state.board, Player.BLACK))
            self.assertFalse(array_engine.has_legal_moves(a_state.board, Player.WHITE))

        self.assertGreater(total_plies, games * 30)
        self.assertGreater(total_passes, 0)


if __name__ == "__main__":
    unittest.main()
