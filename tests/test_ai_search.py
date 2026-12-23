import unittest

from othello.ai.benchmark_runner import BenchmarkRunner
from othello.ai.eval import EvaluationConfig, StrategicEvaluator
from othello.ai.match_simulator import MatchSimulator
from othello.ai.search import (
    CompositeSearchEngine,
    SearchAlgorithmType,
    SearchConfig,
    StrategyClassification,
)
from othello.engine import ArrayMoveGenerator, BitboardMoveGenerator, GameEngine
from othello.model import ArrayBoard, Bitboard, Move, Player
from othello.web.scenarios import ScenarioCatalog


class TestFourSearchAlgorithms(unittest.TestCase):
    def test_only_four_algorithms_registered(self) -> None:
        self.assertEqual(
            [
                SearchAlgorithmType.GREEDY,
                SearchAlgorithmType.MINIMAX,
                SearchAlgorithmType.ALPHA_BETA,
                SearchAlgorithmType.PROBCUT,
            ],
            list(SearchAlgorithmType),
        )

    def test_greedy_behavior_and_xsquare_trap(self) -> None:
        by_id = {s.id: s for s in ScenarioCatalog.all()}
        gen = ArrayMoveGenerator()
        search = CompositeSearchEngine()

        ideal = by_id["greedy-ideal-corner"]
        r_ideal = search.search(
            ArrayBoard.from_compact_string(ideal.compact_board),
            ideal.side_to_move,
            gen,
            SearchConfig.defaults(SearchAlgorithmType.GREEDY),
        )
        self.assertEqual("A1", r_ideal.selected_move.to_algebraic())
        self.assertEqual(StrategyClassification.GREEDY_MYOPIC, r_ideal.classification)

        trap = by_id["greedy-xsquare-trap"]
        trap_board = ArrayBoard.from_compact_string(trap.compact_board)
        r_trap = search.search(
            trap_board,
            trap.side_to_move,
            gen,
            SearchConfig.defaults(SearchAlgorithmType.GREEDY),
        )
        self.assertEqual("B2", r_trap.selected_move.to_algebraic())

        r_ab = search.search(
            trap_board,
            trap.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, 3),
        )
        self.assertEqual("E1", r_ab.selected_move.to_algebraic())

    def test_minimax_and_alphabeta_exact_equivalence_with_pruning(self) -> None:
        by_id = {s.id: s for s in ScenarioCatalog.all()}
        sc = by_id["alphabeta-pruning-tree"]
        board = ArrayBoard.from_compact_string(sc.compact_board)
        gen = ArrayMoveGenerator()

        mm = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.MINIMAX, 3),
        )
        ab = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, 3),
        )

        self.assertEqual(mm.selected_move, ab.selected_move)
        self.assertEqual(mm.evaluation_score, ab.evaluation_score)
        self.assertEqual(0, mm.alpha_beta_cutoffs)
        self.assertGreater(ab.alpha_beta_cutoffs, 0)
        self.assertLess(ab.nodes_explored, mm.nodes_explored)

    def test_minimax_handles_forced_pass_tactics(self) -> None:
        by_id = {s.id: s for s in ScenarioCatalog.all()}
        sc = by_id["minimax-forced-pass-lookahead"]
        board = ArrayBoard.from_compact_string(sc.compact_board)
        gen = ArrayMoveGenerator()

        greedy = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.defaults(SearchAlgorithmType.GREEDY),
        )
        ab = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, 4),
        )
        self.assertEqual("G7", greedy.selected_move.to_algebraic())
        self.assertEqual("E8", ab.selected_move.to_algebraic())
        self.assertIn(Move.pass_move(), ab.principal_variation)

    def test_probcut_forward_prunes_and_speeds_up_deep_search(self) -> None:
        by_id = {s.id: s for s in ScenarioCatalog.all()}
        sc = by_id["probcut-deep-speedup"]
        board = Bitboard.from_compact_string(sc.compact_board)
        gen = BitboardMoveGenerator()

        ab = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, 5),
        )
        pc = CompositeSearchEngine().search(
            board,
            sc.side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.PROBCUT, 5),
        )

        self.assertEqual("F8", ab.selected_move.to_algebraic())
        self.assertEqual("F8", pc.selected_move.to_algebraic())
        self.assertGreater(pc.probcut_prunes, 0)
        self.assertLess(pc.nodes_explored, ab.nodes_explored)

    def test_strategic_evaluator_corners_xsquare_and_stability(self) -> None:
        ev = StrategicEvaluator(EvaluationConfig.default_balanced())
        corner_owned = ArrayBoard.from_rows(
            "BB......",
            "B.......",
            "........",
            "...WB...",
            "...BW...",
            "........",
            "........",
            "........",
        )
        corner_bd = ev.evaluate_detailed(corner_owned, Player.BLACK, Player.WHITE)
        self.assertEqual(1, corner_bd.own_corners)
        self.assertGreaterEqual(corner_bd.own_stable_discs, 3)
        self.assertEqual(0, corner_bd.corner_adjacent_score)

        x_trap = ArrayBoard.from_rows(
            "........",
            ".B......",
            "........",
            "...WB...",
            "...BW...",
            "........",
            "........",
            "........",
        )
        x_bd = ev.evaluate_detailed(x_trap, Player.BLACK, Player.WHITE)
        self.assertLess(x_bd.corner_adjacent_score, 0)
        self.assertGreater(corner_bd.total_score, x_bd.total_score)

    def test_benchmark_runner_and_match_simulator(self) -> None:
        engine = GameEngine(BitboardMoveGenerator())
        state = engine.create_initial_game()
        state = engine.play_move(state, Move.from_algebraic("C4"))
        state = engine.play_move(state, Move.from_algebraic("C3"))

        entries = BenchmarkRunner.compare_all_algorithms(
            state.board, state.current_player, fixed_depth=3
        )
        self.assertEqual(4, len(entries))

        ab_cfg = SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, 3)
        greedy_cfg = SearchConfig.defaults(SearchAlgorithmType.GREEDY)

        vs_greedy = MatchSimulator.run_series(
            ab_cfg, greedy_cfg, num_games=4, random_opening_plies=2, swap_colors_halfway=True
        )
        self.assertGreaterEqual(vs_greedy.player_a_wins, 3)


if __name__ == "__main__":
    unittest.main()
