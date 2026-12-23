from __future__ import annotations

import time
from dataclasses import dataclass

from othello.ai.eval.evaluators import StrategicEvaluator
from othello.ai.search.search_types import (
    CandidateMoveScore,
    SearchAlgorithmType,
    SearchConfig,
    SearchEngine,
    SearchResult,
    move_role_note,
)
from othello.engine.move_generator import MoveGenerator
from othello.model.board import Board
from othello.model.move import Move
from othello.model.types import Player

_INF = 10_000_000


@dataclass
class _SearchStats:
    nodes: int = 0
    ab_cutoffs: int = 0
    probcut_prunes: int = 0


class _LookaheadSearchBase(SearchEngine):
    """
    Shared explicit MAX/MIN lookahead tree kernel for:
      - Algorithm 2: Minimax (exhaustive, no pruning)
      - Algorithm 3: Alpha-Beta Pruning (exact [alpha, beta] cutoffs)
      - Algorithm 4: ProbCut (Alpha-Beta + shallow-window probabilistic forward pruning)

    Every score is computed from the root player's perspective so MAX nodes
    maximize the score and MIN nodes (opponent) minimize it.
    """

    _use_alpha_beta: bool = False
    _use_probcut: bool = False

    def search(
        self,
        board: Board,
        side_to_move: Player,
        move_generator: MoveGenerator,
        config: SearchConfig,
    ) -> SearchResult:
        start_ns = time.perf_counter_ns()
        evaluator = StrategicEvaluator(config.evaluation_config)
        legal_moves = move_generator.get_legal_moves(board, side_to_move)

        if not legal_moves:
            breakdown = evaluator.evaluate_detailed(board, side_to_move, side_to_move)
            return SearchResult(
                selected_move=Move.pass_move(),
                algorithm=config.algorithm,
                representation_used=board.representation_type(),
                classification=config.algorithm.default_classification,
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

        stats = _SearchStats(nodes=1)
        alpha = -_INF
        beta = _INF
        best_move = legal_moves[0]
        best_score = -_INF
        best_pv: tuple[Move, ...] = (best_move,)
        candidates: list[CandidateMoveScore] = []

        for move in legal_moves:
            next_board = move_generator.apply_move(board, move, side_to_move)
            score, child_pv = self._minimax(
                board=next_board,
                side_to_move=side_to_move.opponent(),
                root_player=side_to_move,
                depth=config.max_depth - 1,
                maximizing=False,
                alpha=alpha,
                beta=beta,
                previous_passed=False,
                allow_probcut=self._use_probcut,
                probcut_margin=config.probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            flips = len(move_generator.get_captured_discs(board, move, side_to_move))
            candidates.append(
                CandidateMoveScore(
                    move=move,
                    score=score,
                    immediate_flips=flips,
                    note=move_role_note(board, move),
                )
            )
            if score > best_score:
                best_score = score
                best_move = move
                best_pv = (move,) + child_pv
            if self._use_alpha_beta and score > alpha:
                alpha = score

        candidates.sort(key=lambda c: c.score, reverse=True)
        after_best = move_generator.apply_move(board, best_move, side_to_move)
        breakdown = evaluator.evaluate_detailed(
            after_best, side_to_move, side_to_move.opponent()
        )

        outcome = (
            f"{config.algorithm.title} score {best_score:+d} at depth {config.max_depth}"
        )
        return SearchResult(
            selected_move=best_move,
            algorithm=config.algorithm,
            representation_used=board.representation_type(),
            classification=config.algorithm.default_classification,
            depth_reached=config.max_depth,
            nodes_explored=stats.nodes,
            alpha_beta_cutoffs=stats.ab_cutoffs,
            probcut_prunes=stats.probcut_prunes,
            legal_moves_count=len(legal_moves),
            search_time_nanos=time.perf_counter_ns() - start_ns,
            evaluation_score=best_score,
            evaluation_breakdown=breakdown,
            principal_variation=best_pv,
            root_candidates=tuple(candidates),
            outcome_description=outcome,
        )

    def _minimax(
        self,
        board: Board,
        side_to_move: Player,
        root_player: Player,
        depth: int,
        maximizing: bool,
        alpha: int,
        beta: int,
        previous_passed: bool,
        allow_probcut: bool,
        probcut_margin: int,
        move_generator: MoveGenerator,
        evaluator: StrategicEvaluator,
        stats: _SearchStats,
    ) -> tuple[int, tuple[Move, ...]]:
        stats.nodes += 1

        if depth <= 0 or board.is_full():
            return evaluator.evaluate(board, root_player, side_to_move), ()

        legal_moves = move_generator.get_legal_moves(board, side_to_move)
        if not legal_moves:
            if previous_passed or not move_generator.has_legal_moves(
                board, side_to_move.opponent()
            ):
                return evaluator.evaluate(board, root_player, side_to_move), ()
            score, pv = self._minimax(
                board=board,
                side_to_move=side_to_move.opponent(),
                root_player=root_player,
                depth=depth,
                maximizing=not maximizing,
                alpha=alpha,
                beta=beta,
                previous_passed=True,
                allow_probcut=allow_probcut,
                probcut_margin=probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            return score, (Move.pass_move(),) + pv

        if allow_probcut and depth >= 2:
            pruned_score = self._try_probcut(
                board=board,
                side_to_move=side_to_move,
                root_player=root_player,
                depth=depth,
                maximizing=maximizing,
                alpha=alpha,
                beta=beta,
                previous_passed=previous_passed,
                probcut_margin=probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            if pruned_score is not None:
                return pruned_score, ()

        best_score = -_INF if maximizing else _INF
        best_pv: tuple[Move, ...] = ()

        for move in legal_moves:
            next_board = move_generator.apply_move(board, move, side_to_move)
            score, child_pv = self._minimax(
                board=next_board,
                side_to_move=side_to_move.opponent(),
                root_player=root_player,
                depth=depth - 1,
                maximizing=not maximizing,
                alpha=alpha,
                beta=beta,
                previous_passed=False,
                allow_probcut=allow_probcut,
                probcut_margin=probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            if maximizing:
                if score > best_score:
                    best_score = score
                    best_pv = (move,) + child_pv
                if self._use_alpha_beta:
                    if score > alpha:
                        alpha = score
                    if alpha >= beta:
                        stats.ab_cutoffs += 1
                        break
            else:
                if score < best_score:
                    best_score = score
                    best_pv = (move,) + child_pv
                if self._use_alpha_beta:
                    if score < beta:
                        beta = score
                    if alpha >= beta:
                        stats.ab_cutoffs += 1
                        break

        return best_score, best_pv

    def _try_probcut(
        self,
        board: Board,
        side_to_move: Player,
        root_player: Player,
        depth: int,
        maximizing: bool,
        alpha: int,
        beta: int,
        previous_passed: bool,
        probcut_margin: int,
        move_generator: MoveGenerator,
        evaluator: StrategicEvaluator,
        stats: _SearchStats,
    ) -> int | None:
        """
        Runs a cheap shallow Alpha-Beta search to test whether this subtree is
        statistically very likely to fall outside [alpha, beta].
        """
        shallow_depth = 1 if depth <= 3 else 2

        if beta < _INF // 2:
            beta_bound = beta + probcut_margin
            shallow_score, _ = self._minimax(
                board=board,
                side_to_move=side_to_move,
                root_player=root_player,
                depth=shallow_depth,
                maximizing=maximizing,
                alpha=beta_bound - 1,
                beta=beta_bound,
                previous_passed=previous_passed,
                allow_probcut=False,
                probcut_margin=probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            if shallow_score >= beta_bound:
                stats.probcut_prunes += 1
                return beta

        if alpha > -(_INF // 2):
            alpha_bound = alpha - probcut_margin
            shallow_score, _ = self._minimax(
                board=board,
                side_to_move=side_to_move,
                root_player=root_player,
                depth=shallow_depth,
                maximizing=maximizing,
                alpha=alpha_bound,
                beta=alpha_bound + 1,
                previous_passed=previous_passed,
                allow_probcut=False,
                probcut_margin=probcut_margin,
                move_generator=move_generator,
                evaluator=evaluator,
                stats=stats,
            )
            if shallow_score <= alpha_bound:
                stats.probcut_prunes += 1
                return alpha

        return None


class MinimaxSearchEngine(_LookaheadSearchBase):
    """Algorithm 2: Exhaustive Minimax search (0 pruning)."""

    _use_alpha_beta = False
    _use_probcut = False


class AlphaBetaSearchEngine(_LookaheadSearchBase):
    """Algorithm 3: Alpha-Beta Pruning (exact same decision as Minimax, fewer nodes)."""

    _use_alpha_beta = True
    _use_probcut = False


class ProbCutSearchEngine(_LookaheadSearchBase):
    """Algorithm 4: ProbCut (Alpha-Beta + shallow-search forward pruning)."""

    _use_alpha_beta = True
    _use_probcut = True
