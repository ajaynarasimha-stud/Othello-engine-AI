import unittest

from othello.engine import (
    ArrayMoveGenerator,
    BitboardMoveGenerator,
    GameEngine,
    IllegalMoveError,
)
from othello.model import (
    ArrayBoard,
    Bitboard,
    BoardRepresentationType,
    CellState,
    DiscSupply,
    Move,
    Player,
    Position,
    ScoringMode,
)


class _EngineRulesMixin:
    rep_type: BoardRepresentationType
    engine: GameEngine

    def wrap(self, ab: ArrayBoard):
        return (
            Bitboard.from_board(ab)
            if self.rep_type is BoardRepresentationType.BITBOARD
            else ab
        )

    def test_01_initial_board_configuration(self) -> None:
        state = self.engine.create_initial_game(self.rep_type, ScoringMode.STANDARD_DISC_COUNT)
        b = state.board
        self.assertEqual(2, b.black_count())
        self.assertEqual(2, b.white_count())
        self.assertEqual(60, b.empty_count())
        self.assertEqual(CellState.WHITE, b.get_pos(Position.from_algebraic("D4")))
        self.assertEqual(CellState.BLACK, b.get_pos(Position.from_algebraic("E4")))
        self.assertEqual(CellState.BLACK, b.get_pos(Position.from_algebraic("D5")))
        self.assertEqual(CellState.WHITE, b.get_pos(Position.from_algebraic("E5")))
        self.assertEqual(30, state.disc_supply.black_reserve)
        self.assertEqual(30, state.disc_supply.white_reserve)
        self.assertFalse(state.game_over)

    def test_02_black_always_moves_first(self) -> None:
        state = self.engine.create_initial_game(self.rep_type)
        self.assertEqual(Player.BLACK, state.current_player)

    def test_03_initial_legal_moves_are_c4_d3_e6_f5(self) -> None:
        state = self.engine.create_initial_game(self.rep_type)
        legal = {m.to_algebraic() for m in self.engine.get_legal_moves(state.board, Player.BLACK)}
        self.assertEqual({"C4", "D3", "E6", "F5"}, legal)

    def test_04_valid_horizontal_capture(self) -> None:
        board = self.wrap(ArrayBoard.initial())
        move = Move.from_algebraic("C4")
        captured = self.engine.get_captured_discs(board, move, Player.BLACK)
        self.assertEqual([Position.from_algebraic("D4")], captured)
        nxt = self.engine.apply_move(board, move, Player.BLACK)
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("C4")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("D4")))
        self.assertEqual(4, nxt.black_count())
        self.assertEqual(1, nxt.white_count())

    def test_05_valid_vertical_capture(self) -> None:
        board = self.wrap(ArrayBoard.initial())
        move = Move.from_algebraic("D3")
        captured = self.engine.get_captured_discs(board, move, Player.BLACK)
        self.assertEqual([Position.from_algebraic("D4")], captured)
        nxt = self.engine.apply_move(board, move, Player.BLACK)
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("D3")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("D4")))

    def test_06_valid_diagonal_capture(self) -> None:
        board = self.wrap(
            ArrayBoard.from_rows(
                "........",
                "........",
                "..B.....",
                "...W....",
                "....W...",
                "........",
                "........",
                "........",
            )
        )
        move = Move.from_algebraic("F6")
        captured = set(self.engine.get_captured_discs(board, move, Player.BLACK))
        self.assertEqual(
            {Position.from_algebraic("D4"), Position.from_algebraic("E5")},
            captured,
        )
        nxt = self.engine.apply_move(board, move, Player.BLACK)
        self.assertEqual(4, nxt.black_count())
        self.assertEqual(0, nxt.white_count())

    def test_07_multiple_simultaneous_captures_across_directions(self) -> None:
        board = self.wrap(
            ArrayBoard.from_rows(
                "B.......",
                ".W......",
                "..W.....",
                "....WB..",
                "...WW...",
                "...B.B..",
                "........",
                "........",
            )
        )
        expected = {
            Position.from_algebraic("E4"),
            Position.from_algebraic("D5"),
            Position.from_algebraic("E5"),
            Position.from_algebraic("C3"),
            Position.from_algebraic("B2"),
        }
        actual = set(
            self.engine.get_captured_discs(board, Move.from_algebraic("D4"), Player.BLACK)
        )
        self.assertEqual(expected, actual)
        nxt = self.engine.apply_move(board, Move.from_algebraic("D4"), Player.BLACK)
        for p in expected:
            self.assertEqual(CellState.BLACK, nxt.get_pos(p))

    def test_08_illegal_move_capturing_nothing_rejected(self) -> None:
        board = self.wrap(ArrayBoard.initial())
        for coord in ("A1", "C3", "D4"):
            with self.assertRaises(IllegalMoveError):
                self.engine.apply_move(board, Move.from_algebraic(coord), Player.BLACK)

    def test_09_cannot_jump_over_empty_square(self) -> None:
        board = self.wrap(
            ArrayBoard.from_rows(
                "..W.B...",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
            )
        )
        self.assertEqual(
            [], self.engine.get_captured_discs(board, Move.from_algebraic("B1"), Player.BLACK)
        )
        with self.assertRaises(IllegalMoveError):
            self.engine.apply_move(board, Move.from_algebraic("B1"), Player.BLACK)

    def test_10_cannot_jump_over_friendly_disc(self) -> None:
        board = self.wrap(
            ArrayBoard.from_rows(
                ".BWB....",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
            )
        )
        self.assertEqual(
            [], self.engine.get_captured_discs(board, Move.from_algebraic("A1"), Player.BLACK)
        )
        with self.assertRaises(IllegalMoveError):
            self.engine.apply_move(board, Move.from_algebraic("A1"), Player.BLACK)

    def test_11_and_12_all_captured_flipped_without_cascading_captures(self) -> None:
        board = self.wrap(
            ArrayBoard.from_rows(
                ".WWBWWB.",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
            )
        )
        nxt = self.engine.apply_move(board, Move.from_algebraic("A1"), Player.BLACK)
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("A1")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("B1")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("C1")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("D1")))
        self.assertEqual(CellState.WHITE, nxt.get_pos(Position.from_algebraic("E1")))
        self.assertEqual(CellState.WHITE, nxt.get_pos(Position.from_algebraic("F1")))
        self.assertEqual(CellState.BLACK, nxt.get_pos(Position.from_algebraic("G1")))

    def test_13_cannot_voluntarily_pass_when_legal_moves_exist(self) -> None:
        state = self.engine.create_initial_game(self.rep_type)
        self.assertFalse(self.engine.must_pass(state))
        with self.assertRaises(IllegalMoveError):
            self.engine.pass_turn(state)
        with self.assertRaises(IllegalMoveError):
            self.engine.play_move(state, Move.pass_move())

    def test_14_and_15_forced_pass_and_resumed_opportunity(self) -> None:
        pass_board = self.wrap(
            ArrayBoard.from_rows(
                "..BB....",
                "..W.....",
                ".BB.....",
                "........",
                "........",
                "........",
                "........",
                "........",
            )
        )
        state = self.engine.create_custom_game(pass_board, Player.BLACK)
        self.assertFalse(state.game_over)
        self.assertTrue(self.engine.must_pass(state))

        after_pass = self.engine.pass_turn(state)
        self.assertEqual(Player.WHITE, after_pass.current_player)
        self.assertEqual(1, after_pass.consecutive_passes)
        self.assertTrue(after_pass.board.same_position(pass_board))

        after_white = self.engine.play_move(after_pass, Move.from_algebraic("C4"))
        self.assertEqual(Player.BLACK, after_white.current_player)
        self.assertFalse(after_white.game_over)
        self.assertIn(
            Move.from_algebraic("D3"),
            self.engine.get_legal_moves(after_white.board, Player.BLACK),
        )

    def test_16_and_18_game_ends_early_with_empty_squares_when_neither_has_moves(self) -> None:
        dead = self.wrap(
            ArrayBoard.from_rows(
                "B.......",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                ".......W",
            )
        )
        self.assertTrue(self.engine.is_game_over(dead))

        pre_end = self.wrap(
            ArrayBoard.from_rows(
                "BW......",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
            )
        )
        s = self.engine.create_custom_game(pre_end, Player.BLACK)
        ended = self.engine.play_move(s, Move.from_algebraic("C1"))
        self.assertTrue(ended.game_over)
        self.assertEqual(61, ended.board.empty_count())
        self.assertTrue(ended.result().wipeout)
        self.assertEqual(Player.BLACK, ended.result().winner)

    def test_17_game_ends_when_board_is_full(self) -> None:
        full = self.wrap(
            ArrayBoard.from_rows(
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBBBBBB",
                "WWWWWWWW",
                "WWWWWWWW",
                "WWWWWWWW",
                "WWWWWWWW",
            )
        )
        self.assertTrue(full.is_full())
        self.assertTrue(self.engine.is_game_over(full))

    def test_19_draw_and_wof_32_32_draw(self) -> None:
        draw32 = self.wrap(
            ArrayBoard.from_rows(
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBBBBBB",
                "WWWWWWWW",
                "WWWWWWWW",
                "WWWWWWWW",
                "WWWWWWWW",
            )
        )
        res = self.engine.get_game_result(draw32, ScoringMode.STANDARD_DISC_COUNT)
        self.assertTrue(res.draw)
        self.assertIsNone(res.winner)
        self.assertEqual(0, res.score_difference)

        early_draw = self.wrap(
            ArrayBoard.from_rows(
                "BB......",
                "........",
                "........",
                "........",
                "........",
                "........",
                "........",
                "......WW",
            )
        )
        wof_draw = self.engine.get_game_result(
            early_draw, ScoringMode.WORLD_OTHELLO_CHAMPIONSHIP
        )
        self.assertTrue(wof_draw.draw)
        self.assertEqual(32, wof_draw.wof_black_score)
        self.assertEqual(32, wof_draw.wof_white_score)

    def test_20_final_counts_and_wof_scoring_mode(self) -> None:
        early_win = self.wrap(
            ArrayBoard.from_rows(
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBBBBBB",
                "BBBB....",
                "........",
                "........",
                "WWWWWWWW",
                "WWWWWWWW",
            )
        )
        std = self.engine.get_game_result(early_win, ScoringMode.STANDARD_DISC_COUNT)
        self.assertEqual(28, std.black_count)
        self.assertEqual(16, std.white_count)
        self.assertEqual(20, std.empty_count)
        self.assertEqual(12, std.score_difference)

        wof = self.engine.get_game_result(
            early_win, ScoringMode.WORLD_OTHELLO_CHAMPIONSHIP
        )
        self.assertEqual(48, wof.wof_black_score)
        self.assertEqual(16, wof.wof_white_score)
        self.assertEqual(32, wof.wof_score_difference)
        self.assertEqual(28, wof.black_count)

    def test_21_disc_supply_borrowing_wof_rule_1_4(self) -> None:
        supply = DiscSupply.initial()
        for _ in range(30):
            supply = supply.consume_for_placement(Player.BLACK)
        self.assertEqual(0, supply.black_reserve)
        self.assertEqual(30, supply.white_reserve)
        supply = supply.consume_for_placement(Player.BLACK)
        self.assertEqual(0, supply.black_reserve)
        self.assertEqual(29, supply.white_reserve)
        self.assertEqual(1, supply.black_borrowed)


class TestArrayEngineRules(_EngineRulesMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.rep_type = BoardRepresentationType.ARRAY
        self.engine = GameEngine(ArrayMoveGenerator())


class TestBitboardEngineRules(_EngineRulesMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.rep_type = BoardRepresentationType.BITBOARD
        self.engine = GameEngine(BitboardMoveGenerator())


if __name__ == "__main__":
    unittest.main()
