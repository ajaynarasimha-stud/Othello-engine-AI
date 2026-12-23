from __future__ import annotations

import time

from othello.ai.eval.evaluators import StrategicEvaluator
from othello.ai.search.search_types import (
    CandidateMoveScore,
    SearchAlgorithmType,
    SearchConfig,
    SearchEngine,
    SearchResult,
    StrategyClassification,
    move_role_note,
)
from othello.engine.move_generator import MoveGenerator
from othello.model.board import Board
from othello.model.move import Move
from othello.model.types import Player


class GreedySearchEngine(SearchEngine):
    """
    Algorithm 1: Greedy Search.
    Looks only 1 move ahead and picks the legal move that flips the most
    opponent discs right now, without considering how the opponent will reply.
    """

    def search(
        self,
        board: Board,
        side_to_move: Player,
        move_generator: MoveGenerator,
        config: SearchConfig,
    ) -> SearchResult:
        start_ns = time.perf_counter_ns()
        legal_moves = move_generator.get_legal_moves(board, side_to_move)
        evaluator = StrategicEvaluator(config.evaluation_config)

        if not legal_moves:
            breakdown = evaluator.evaluate_detailed(board, side_to_move, side_to_move)
            return SearchResult(
                selected_move=Move.pass_move(),
                algorithm=SearchAlgorithmType.GREEDY,
                representation_used=board.representation_type(),
                classification=StrategyClassification.GREEDY_MYOPIC,
                depth_reached=0,
                nodes_explored=1,
                alpha_beta_cutoffs=0,
                probcut_prunes=0,
                legal_moves_count=0,
                search_time_nanos=time.perf_counter_ns() - start_ns,
                evaluation_score=breakdown.total_score,
                evaluation_breakdown=breakdown,
                principal_variation=(Move.pass_move(),),
                root_candidates=(),
                outcome_description="No legal moves available - forced PASS",
            )

        best_move = legal_moves[0]
        best_flips = -1
        candidates: list[CandidateMoveScore] = []

        for move in legal_moves:
            flips = len(move_generator.get_captured_discs(board, move, side_to_move))
            candidates.append(
                CandidateMoveScore(
                    move=move,
                    score=flips,
                    immediate_flips=flips,
                    note=move_role_note(board, move),
                )
            )
            if flips > best_flips:
                best_flips = flips
                best_move = move

        candidates.sort(key=lambda c: c.score, reverse=True)
        after_board = move_generator.apply_move(board, best_move, side_to_move)
        breakdown = evaluator.evaluate_detailed(
            after_board, side_to_move, side_to_move.opponent()
        )

        return SearchResult(
            selected_move=best_move,
            algorithm=SearchAlgorithmType.GREEDY,
            representation_used=board.representation_type(),
            classification=StrategyClassification.GREEDY_MYOPIC,
            depth_reached=1,
            nodes_explored=len(legal_moves),
            alpha_beta_cutoffs=0,
            probcut_prunes=0,
            legal_moves_count=len(legal_moves),
            search_time_nanos=time.perf_counter_ns() - start_ns,
            evaluation_score=best_flips,
            evaluation_breakdown=breakdown,
            principal_variation=(best_move,),
            root_candidates=tuple(candidates),
            outcome_description=f"Greedy picked max immediate flips: +{best_flips} discs",
        )
