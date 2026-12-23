from __future__ import annotations

from abc import ABC, abstractmethod

from othello.ai.eval.evaluation_config import (
    EvaluationBreakdown,
    EvaluationConfig,
    GamePhase,
)
from othello.engine.move_generator import BitboardMoveGenerator
from othello.model.board import MASK_64, Board
from othello.model.types import Player

TERMINAL_WIN_BASE = 1_000_000

_FILE_A = 0x0101010101010101
_FILE_H = 0x8080808080808080
_RANK_1 = 0x00000000000000FF
_RANK_8 = 0xFF00000000000000
_NOT_A_FILE = MASK_64 ^ _FILE_A
_NOT_H_FILE = MASK_64 ^ _FILE_H

_CORNERS_MASK = 0x8100000000000081
_EDGES_NON_CORNER = (_RANK_1 | _RANK_8 | _FILE_A | _FILE_H) & (MASK_64 ^ _CORNERS_MASK)

_QUAD_NW = 0x000000000F0F0F0F
_QUAD_NE = 0x00000000F0F0F0F0
_QUAD_SW = 0x0F0F0F0F00000000
_QUAD_SE = 0xF0F0F0F000000000

_CORNER_GROUPS = (
    (1 << 0, (1 << 1) | (1 << 8), 1 << 9),
    (1 << 7, (1 << 6) | (1 << 15), 1 << 14),
    (1 << 56, (1 << 48) | (1 << 57), 1 << 49),
    (1 << 63, (1 << 55) | (1 << 62), 1 << 54),
)

_SQUARE_TABLE = (
    20, -3, 11, 8, 8, 11, -3, 20,
    -3, -7, -4, 1, 1, -4, -7, -3,
    11, -4, 2, 2, 2, 2, -4, 11,
    8, 1, 2, -3, -3, 2, 1, 8,
    8, 1, 2, -3, -3, 2, 1, 8,
    11, -4, 2, 2, 2, 2, -4, 11,
    -3, -7, -4, 1, 1, -4, -7, -3,
    20, -3, 11, 8, 8, 11, -3, 20,
)


def _build_line_masks():
    rows = tuple(0xFF << (r * 8) for r in range(8))
    cols = tuple(_FILE_A << c for c in range(8))
    d1 = [0] * 15
    d2 = [0] * 15
    for r in range(8):
        for c in range(8):
            bit = 1 << (r * 8 + c)
            d1[r - c + 7] |= bit
            d2[r + c] |= bit
    return rows, cols, tuple(d1), tuple(d2)


_ROW_MASKS, _COL_MASKS, _DIAG1_MASKS, _DIAG2_MASKS = _build_line_masks()


class Evaluator(ABC):
    """Evaluates a board position from a player's perspective."""

    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def evaluate(
        self, board: Board, perspective: Player, side_to_move: Player | None = None
    ) -> int:
        ...

    @abstractmethod
    def evaluate_detailed(
        self, board: Board, perspective: Player, side_to_move: Player | None = None
    ) -> EvaluationBreakdown:
        ...


class StrategicEvaluator(Evaluator):
    """
    Phase-aware strategic Othello evaluation function.
    Combines corner control, dynamic empty-corner X/C-square safety, actual mobility,
    exact corner-propagated & full-line disc stability, frontier minimization,
    edge stability, odd/even parity, positional weights, and phase-scaled disc count.
    """

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig.default_balanced()

    def name(self) -> str:
        return f"Strategic Phase-Aware ({self.config.name})"

    def evaluate(
        self, board: Board, perspective: Player, side_to_move: Player | None = None
    ) -> int:
        stm = side_to_move or perspective
        own = (
            board.to_black_bitboard()
            if perspective is Player.BLACK
            else board.to_white_bitboard()
        )
        opp = (
            board.to_white_bitboard()
            if perspective is Player.BLACK
            else board.to_black_bitboard()
        )
        return self.evaluate_bitboards(own, opp, perspective is stm, self.config)

    def evaluate_detailed(
        self, board: Board, perspective: Player, side_to_move: Player | None = None
    ) -> EvaluationBreakdown:
        stm = side_to_move or perspective
        own = (
            board.to_black_bitboard()
            if perspective is Player.BLACK
            else board.to_white_bitboard()
        )
        opp = (
            board.to_white_bitboard()
            if perspective is Player.BLACK
            else board.to_black_bitboard()
        )
        return self.evaluate_bitboards_detailed(own, opp, perspective is stm, self.config)

    @classmethod
    def evaluate_bitboards(
        cls,
        own: int,
        opp: int,
        perspective_is_side_to_move: bool,
        cfg: EvaluationConfig,
    ) -> int:
        own_moves = BitboardMoveGenerator.legal_moves_mask(own, opp)
        opp_moves = BitboardMoveGenerator.legal_moves_mask(opp, own)
        if own_moves == 0 and opp_moves == 0:
            diff = own.bit_count() - opp.bit_count()
            if diff > 0:
                return TERMINAL_WIN_BASE + diff
            if diff < 0:
                return -TERMINAL_WIN_BASE + diff
            return 0
        return cls._compute_components(
            own, opp, own_moves, opp_moves, perspective_is_side_to_move, cfg, False
        ).total_score

    @classmethod
    def evaluate_bitboards_detailed(
        cls,
        own: int,
        opp: int,
        perspective_is_side_to_move: bool,
        cfg: EvaluationConfig,
    ) -> EvaluationBreakdown:
        own_moves = BitboardMoveGenerator.legal_moves_mask(own, opp)
        opp_moves = BitboardMoveGenerator.legal_moves_mask(opp, own)
        if own_moves == 0 and opp_moves == 0:
            own_discs = own.bit_count()
            opp_discs = opp.bit_count()
            diff = own_discs - opp_discs
            total = (
                TERMINAL_WIN_BASE + diff
                if diff > 0
                else (-TERMINAL_WIN_BASE + diff if diff < 0 else 0)
            )
            return EvaluationBreakdown.terminal_result(
                total, 64 - own_discs - opp_discs, own_discs, opp_discs
            )
        return cls._compute_components(
            own, opp, own_moves, opp_moves, perspective_is_side_to_move, cfg, True
        )

    @classmethod
    def _compute_components(
        cls,
        own: int,
        opp: int,
        own_moves: int,
        opp_moves: int,
        perspective_is_stm: bool,
        cfg: EvaluationConfig,
        detailed: bool,
    ) -> EvaluationBreakdown:
        occupied = own | opp
        empty = MASK_64 ^ occupied
        empty_count = empty.bit_count()
        phase = GamePhase.from_empty_count(empty_count)

        # 1. Corner control
        own_corners = (own & _CORNERS_MASK).bit_count()
        opp_corners = (opp & _CORNERS_MASK).bit_count()
        corner_score = (own_corners - opp_corners) * cfg.corner_weight

        # 2. Corner-adjacent danger (ONLY penalized while the adjacent corner is EMPTY)
        c_net = 0
        x_net = 0
        for corner_bit, c_mask, x_mask in _CORNER_GROUPS:
            if (occupied & corner_bit) == 0:
                c_net += (opp & c_mask).bit_count() - (own & c_mask).bit_count()
                x_net += (opp & x_mask).bit_count() - (own & x_mask).bit_count()
        corner_adj_score = (x_net * 2 + c_net) * (cfg.corner_adjacent_weight // 2)

        # 3. Actual mobility
        own_mob = own_moves.bit_count()
        opp_mob = opp_moves.bit_count()
        mob_raw = (
            0
            if (own_mob + opp_mob) == 0
            else int((100 * (own_mob - opp_mob)) / (own_mob + opp_mob + 1))
        )
        mobility_score = int((mob_raw * cfg.mobility_weight(phase)) / 20)

        # 4. Exact corner-propagated & full-line stability
        own_stable_mask = cls.compute_stable_mask(own, occupied)
        opp_stable_mask = cls.compute_stable_mask(opp, occupied)
        own_stable = own_stable_mask.bit_count()
        opp_stable = opp_stable_mask.bit_count()
        stability_score = (own_stable - opp_stable) * (cfg.stability_weight // 4)

        # 5. Frontier discs
        empty_adj = cls._expand_one_step(empty)
        own_frontier = (own & empty_adj).bit_count()
        opp_frontier = (opp & empty_adj).bit_count()
        frontier_raw = (
            0
            if (own_frontier + opp_frontier) == 0
            else int((100 * (opp_frontier - own_frontier)) / (own_frontier + opp_frontier + 1))
        )
        frontier_score = int((frontier_raw * cfg.frontier_weight(phase)) / 25)

        # 6. Edge stability
        own_stable_edge = (own_stable_mask & _EDGES_NON_CORNER).bit_count()
        opp_stable_edge = (opp_stable_mask & _EDGES_NON_CORNER).bit_count()
        edge_score = (own_stable_edge - opp_stable_edge) * (cfg.edge_stability_weight // 2)

        # 7. Parity (global odd/even empty + local odd quadrants)
        global_parity = 1 if (empty_count & 1) == 1 else -1
        if not perspective_is_stm:
            global_parity = -global_parity
        odd_quads = 0
        if ((empty & _QUAD_NW).bit_count() & 1) == 1:
            odd_quads += 1
        if ((empty & _QUAD_NE).bit_count() & 1) == 1:
            odd_quads += 1
        if ((empty & _QUAD_SW).bit_count() & 1) == 1:
            odd_quads += 1
        if ((empty & _QUAD_SE).bit_count() & 1) == 1:
            odd_quads += 1
        parity_sig = global_parity * 2 + (odd_quads if perspective_is_stm else -odd_quads)
        parity_scale = 2 if phase is GamePhase.ENDGAME else (1 if phase is GamePhase.MIDGAME else 0)
        parity_score = int((parity_sig * cfg.parity_weight * parity_scale) / 4)

        # 8. Disc count difference (phase-scaled)
        own_cnt = own.bit_count()
        opp_cnt = opp.bit_count()
        disc_raw = int((100 * (own_cnt - opp_cnt)) / (own_cnt + opp_cnt + 1))
        disc_score = int((disc_raw * cfg.disc_weight(phase)) / 20)

        # 9. Static positional square table
        pos_raw = 0
        o = own
        while o:
            lsb = o & -o
            pos_raw += _SQUARE_TABLE[lsb.bit_length() - 1]
            o ^= lsb
        p = opp
        while p:
            lsb = p & -p
            pos_raw -= _SQUARE_TABLE[lsb.bit_length() - 1]
            p ^= lsb
        positional_score = pos_raw * cfg.positional_weight

        total = (
            corner_score
            + corner_adj_score
            + mobility_score
            + stability_score
            + frontier_score
            + edge_score
            + parity_score
            + disc_score
            + positional_score
        )

        if not detailed:
            return EvaluationBreakdown(
                total_score=total,
                terminal=False,
                phase=phase,
                empty_squares=empty_count,
                corner_score=0,
                corner_adjacent_score=0,
                mobility_score=0,
                stability_score=0,
                frontier_score=0,
                edge_score=0,
                parity_score=0,
                disc_count_score=0,
                positional_score=0,
                own_corners=0,
                opp_corners=0,
                own_mobility=0,
                opp_mobility=0,
                own_stable_discs=0,
                opp_stable_discs=0,
                own_frontier_discs=0,
                opp_frontier_discs=0,
            )

        return EvaluationBreakdown(
            total_score=total,
            terminal=False,
            phase=phase,
            empty_squares=empty_count,
            corner_score=corner_score,
            corner_adjacent_score=corner_adj_score,
            mobility_score=mobility_score,
            stability_score=stability_score,
            frontier_score=frontier_score,
            edge_score=edge_score,
            parity_score=parity_score,
            disc_count_score=disc_score,
            positional_score=positional_score,
            own_corners=own_corners,
            opp_corners=opp_corners,
            own_mobility=own_mob,
            opp_mobility=opp_mob,
            own_stable_discs=own_stable,
            opp_stable_discs=opp_stable,
            own_frontier_discs=own_frontier,
            opp_frontier_discs=opp_frontier,
        )

    @staticmethod
    def compute_stable_mask(discs: int, occupied: int) -> int:
        if discs == 0:
            return 0
        full_h = 0
        full_v = 0
        for rm in _ROW_MASKS:
            if (occupied & rm) == rm:
                full_h |= rm
        for cm in _COL_MASKS:
            if (occupied & cm) == cm:
                full_v |= cm
        full_d1 = 0
        full_d2 = 0
        for d1 in _DIAG1_MASKS:
            if (occupied & d1) == d1:
                full_d1 |= d1
        for d2 in _DIAG2_MASKS:
            if (occupied & d2) == d2:
                full_d2 |= d2

        border_h = _FILE_A | _FILE_H | full_h
        border_v = _RANK_1 | _RANK_8 | full_v
        border_d1 = _RANK_1 | _RANK_8 | _FILE_A | _FILE_H | full_d1
        border_d2 = _RANK_1 | _RANK_8 | _FILE_A | _FILE_H | full_d2

        stable = 0
        while True:
            safe_h = (((stable & _NOT_H_FILE) << 1) & MASK_64) | ((stable & _NOT_A_FILE) >> 1) | border_h
            safe_v = ((stable << 8) & MASK_64) | (stable >> 8) | border_v
            safe_d1 = (((stable & _NOT_H_FILE) << 9) & MASK_64) | ((stable & _NOT_A_FILE) >> 9) | border_d1
            safe_d2 = (((stable & _NOT_A_FILE) << 7) & MASK_64) | ((stable & _NOT_H_FILE) >> 7) | border_d2
            nxt = discs & safe_h & safe_v & safe_d1 & safe_d2
            if nxt == stable:
                return stable
            stable = nxt

    @staticmethod
    def _expand_one_step(mask: int) -> int:
        h = (((mask & _NOT_H_FILE) << 1) & MASK_64) | ((mask & _NOT_A_FILE) >> 1)
        v = ((mask << 8) & MASK_64) | (mask >> 8)
        d = (
            (((mask & _NOT_H_FILE) << 9) & MASK_64)
            | ((mask & _NOT_A_FILE) >> 9)
            | (((mask & _NOT_A_FILE) << 7) & MASK_64)
            | ((mask & _NOT_H_FILE) >> 7)
        )
        return h | v | d
