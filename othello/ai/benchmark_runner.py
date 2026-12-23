from __future__ import annotations

from dataclasses import dataclass

from othello.ai.search.composite import CompositeSearchEngine
from othello.ai.search.search_types import SearchAlgorithmType, SearchConfig
from othello.engine.move_generator import BitboardMoveGenerator
from othello.model.board import Bitboard, Board
from othello.model.types import Player, ScoringMode


@dataclass(frozen=True, slots=True)
class AlgorithmComparisonEntry:
    stage: int
    algorithm: str
    title: str
    selected_move: str
    depth_reached: int
    nodes_explored: int
    alpha_beta_cutoffs: int
    probcut_prunes: int
    time_ms: float
    nodes_per_sec: int
    evaluation_score: int
    node_reduction_vs_minimax_pct: float
    node_reduction_vs_ab_pct: float
    outcome_description: str


class BenchmarkRunner:
    """
    Benchmarks all 4 algorithms (Greedy, Minimax, Alpha-Beta Pruning, ProbCut)
    side-by-side on the exact same board position.
    """

    @staticmethod
    def compare_all_algorithms(
        board: Board,
        side_to_move: Player,
        fixed_depth: int = 4,
        probcut_margin: int = 160,
        scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    ) -> list[AlgorithmComparisonEntry]:
        clamped = max(1, min(6, fixed_depth))
        minimax_depth = min(clamped, 4)  # Guard exhaustive Minimax against timeouts

        entries: list[AlgorithmComparisonEntry] = []
        bit_gen = BitboardMoveGenerator()
        bitboard = Bitboard.from_board(board)

        minimax_nodes = 0
        ab_nodes = 0

        for algo in SearchAlgorithmType:
            engine = CompositeSearchEngine()
            eff_depth = (
                1
                if algo is SearchAlgorithmType.GREEDY
                else (minimax_depth if algo is SearchAlgorithmType.MINIMAX else clamped)
            )
            cfg = SearchConfig.fixed_depth(algo, eff_depth).with_updates(
                probcut_margin=probcut_margin,
                scoring_mode=scoring_mode,
            )

            res = engine.search(bitboard, side_to_move, bit_gen, cfg)
            if algo is SearchAlgorithmType.MINIMAX:
                minimax_nodes = res.nodes_explored
            elif algo is SearchAlgorithmType.ALPHA_BETA:
                ab_nodes = res.nodes_explored

            red_mm = 0.0
            if (
                minimax_nodes > 0
                and algo in (SearchAlgorithmType.ALPHA_BETA, SearchAlgorithmType.PROBCUT)
                and eff_depth == minimax_depth
            ):
                red_mm = 100.0 * (1.0 - (res.nodes_explored / minimax_nodes))

            red_ab = 0.0
            if ab_nodes > 0 and algo is SearchAlgorithmType.PROBCUT:
                red_ab = 100.0 * (1.0 - (res.nodes_explored / ab_nodes))

            entries.append(
                AlgorithmComparisonEntry(
                    stage=algo.stage,
                    algorithm=algo.name,
                    title=algo.title,
                    selected_move=res.selected_move.to_algebraic()
                    if res.selected_move
                    else "-",
                    depth_reached=res.depth_reached,
                    nodes_explored=res.nodes_explored,
                    alpha_beta_cutoffs=res.alpha_beta_cutoffs,
                    probcut_prunes=res.probcut_prunes,
                    time_ms=res.search_time_ms,
                    nodes_per_sec=res.nodes_per_second,
                    evaluation_score=res.evaluation_score,
                    node_reduction_vs_minimax_pct=red_mm,
                    node_reduction_vs_ab_pct=red_ab,
                    outcome_description=res.outcome_description,
                )
            )
        return entries
