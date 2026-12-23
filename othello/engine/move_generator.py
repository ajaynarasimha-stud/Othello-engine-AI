from __future__ import annotations

from abc import ABC, abstractmethod

from othello.model.board import MASK_64, Bitboard, Board
from othello.model.move import Move
from othello.model.position import BOARD_SIZE, Position
from othello.model.types import CellState, Player

_DIRECTIONS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)

_INNER_FILES = 0x7E7E7E7E7E7E7E7E  # Columns B..G


class IllegalMoveError(ValueError):
    """Raised when a move or pass violates official Othello rules."""


class MoveGenerator(ABC):
    """Responsible solely for legal move generation, captures, and move application."""

    @abstractmethod
    def get_legal_moves(self, board: Board, player: Player) -> list[Move]:
        ...

    @abstractmethod
    def get_captured_discs(
        self, board: Board, move: Move, player: Player
    ) -> list[Position]:
        ...

    @abstractmethod
    def apply_move(self, board: Board, move: Move, player: Player) -> Board:
        ...

    def has_legal_moves(self, board: Board, player: Player) -> bool:
        return len(self.get_legal_moves(board, player)) > 0

    def is_legal_move(self, board: Board, move: Move, player: Player) -> bool:
        if move is None or move.is_pass():
            return False
        return len(self.get_captured_discs(board, move, player)) > 0


class ArrayMoveGenerator(MoveGenerator):
    """
    Reference 8x8 array-scanning MoveGenerator implementing official Othello outflank rules.
    Scans all 64 squares and all 8 straight directions.
    """

    def get_legal_moves(self, board: Board, player: Player) -> list[Move]:
        legal: list[Move] = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board.get(r, c) is not CellState.EMPTY:
                    continue
                if self._captures_any_direction(board, r, c, player):
                    legal.append(Move.at(r, c))
        return legal

    def get_captured_discs(
        self, board: Board, move: Move, player: Player
    ) -> list[Position]:
        if move.is_pass():
            return []
        pos = move.position
        if board.get(pos.row, pos.col) is not CellState.EMPTY:
            return []

        captured: list[Position] = []
        for dr, dc in _DIRECTIONS:
            line: list[Position] = []
            r = pos.row + dr
            c = pos.col + dc
            while Position.is_valid(r, c) and board.get(r, c).is_opponent_of(player):
                line.append(Position.of(r, c))
                r += dr
                c += dc
            if line and Position.is_valid(r, c) and board.get(r, c).is_owned_by(player):
                captured.extend(line)
        return captured

    def apply_move(self, board: Board, move: Move, player: Player) -> Board:
        if move.is_pass():
            raise IllegalMoveError("Cannot apply a PASS move as a board placement")
        pos = move.position
        if board.get(pos.row, pos.col) is not CellState.EMPTY:
            raise IllegalMoveError(f"Square {pos.algebraic} is already occupied")
        captured = self.get_captured_discs(board, move, player)
        if not captured:
            raise IllegalMoveError(
                f"Move {pos.algebraic} for {player.display_name} does not capture any discs"
            )
        return board.apply_flips(pos, player, captured)

    def has_legal_moves(self, board: Board, player: Player) -> bool:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if (
                    board.get(r, c) is CellState.EMPTY
                    and self._captures_any_direction(board, r, c, player)
                ):
                    return True
        return False

    @staticmethod
    def _captures_any_direction(
        board: Board, row: int, col: int, player: Player
    ) -> bool:
        for dr, dc in _DIRECTIONS:
            r = row + dr
            c = col + dc
            seen_opp = False
            while Position.is_valid(r, c) and board.get(r, c).is_opponent_of(player):
                seen_opp = True
                r += dr
                c += dc
            if seen_opp and Position.is_valid(r, c) and board.get(r, c).is_owned_by(player):
                return True
        return False


class BitboardMoveGenerator(MoveGenerator):
    """
    High-speed 64-bit bitboard MoveGenerator using Kogge-Stone parallel propagation.
    Static bitmask primitives are shared directly with Stage 10 BitboardSearchEngine.
    """

    @staticmethod
    def legal_moves_mask(own: int, opp: int) -> int:
        empty = MASK_64 ^ (own | opp)
        opp_inner = opp & _INNER_FILES
        moves = 0

        # East (+1)
        t = (own << 1) & opp_inner
        t |= (t << 1) & opp_inner
        t |= (t << 1) & opp_inner
        t |= (t << 1) & opp_inner
        t |= (t << 1) & opp_inner
        t |= (t << 1) & opp_inner
        moves |= t << 1

        # West (-1)
        t = (own >> 1) & opp_inner
        t |= (t >> 1) & opp_inner
        t |= (t >> 1) & opp_inner
        t |= (t >> 1) & opp_inner
        t |= (t >> 1) & opp_inner
        t |= (t >> 1) & opp_inner
        moves |= t >> 1

        # South (+8)
        t = (own << 8) & opp
        t |= (t << 8) & opp
        t |= (t << 8) & opp
        t |= (t << 8) & opp
        t |= (t << 8) & opp
        t |= (t << 8) & opp
        moves |= t << 8

        # North (-8)
        t = (own >> 8) & opp
        t |= (t >> 8) & opp
        t |= (t >> 8) & opp
        t |= (t >> 8) & opp
        t |= (t >> 8) & opp
        t |= (t >> 8) & opp
        moves |= t >> 8

        # South-East (+9)
        t = (own << 9) & opp_inner
        t |= (t << 9) & opp_inner
        t |= (t << 9) & opp_inner
        t |= (t << 9) & opp_inner
        t |= (t << 9) & opp_inner
        t |= (t << 9) & opp_inner
        moves |= t << 9

        # South-West (+7)
        t = (own << 7) & opp_inner
        t |= (t << 7) & opp_inner
        t |= (t << 7) & opp_inner
        t |= (t << 7) & opp_inner
        t |= (t << 7) & opp_inner
        t |= (t << 7) & opp_inner
        moves |= t << 7

        # North-East (-7)
        t = (own >> 7) & opp_inner
        t |= (t >> 7) & opp_inner
        t |= (t >> 7) & opp_inner
        t |= (t >> 7) & opp_inner
        t |= (t >> 7) & opp_inner
        t |= (t >> 7) & opp_inner
        moves |= t >> 7

        # North-West (-9)
        t = (own >> 9) & opp_inner
        t |= (t >> 9) & opp_inner
        t |= (t >> 9) & opp_inner
        t |= (t >> 9) & opp_inner
        t |= (t >> 9) & opp_inner
        t |= (t >> 9) & opp_inner
        moves |= t >> 9

        return moves & empty

    @staticmethod
    def captures_mask(own: int, opp: int, square_index: int) -> int:
        move_bit = 1 << square_index
        if (own | opp) & move_bit:
            return 0
        opp_inner = opp & _INNER_FILES
        captured = 0

        for shift, masked_opp in (
            (1, opp_inner),
            (8, opp),
            (9, opp_inner),
            (7, opp_inner),
        ):
            cand = 0
            cursor = (move_bit << shift) & masked_opp
            while cursor:
                cand |= cursor
                cursor = (cursor << shift) & masked_opp
            if ((cand << shift) & MASK_64) & own:
                captured |= cand

        for shift, masked_opp in (
            (1, opp_inner),
            (8, opp),
            (7, opp_inner),
            (9, opp_inner),
        ):
            cand = 0
            cursor = (move_bit >> shift) & masked_opp
            while cursor:
                cand |= cursor
                cursor = (cursor >> shift) & masked_opp
            if (cand >> shift) & own:
                captured |= cand

        return captured

    def get_legal_moves(self, board: Board, player: Player) -> list[Move]:
        own = (
            board.to_black_bitboard()
            if player is Player.BLACK
            else board.to_white_bitboard()
        )
        opp = (
            board.to_white_bitboard()
            if player is Player.BLACK
            else board.to_black_bitboard()
        )
        mask = self.legal_moves_mask(own, opp)
        moves: list[Move] = []
        while mask:
            lsb = mask & -mask
            moves.append(Move.from_index(lsb.bit_length() - 1))
            mask ^= lsb
        return moves

    def get_captured_discs(
        self, board: Board, move: Move, player: Player
    ) -> list[Position]:
        if move.is_pass():
            return []
        own = (
            board.to_black_bitboard()
            if player is Player.BLACK
            else board.to_white_bitboard()
        )
        opp = (
            board.to_white_bitboard()
            if player is Player.BLACK
            else board.to_black_bitboard()
        )
        cap_mask = self.captures_mask(own, opp, move.index)
        captured: list[Position] = []
        while cap_mask:
            lsb = cap_mask & -cap_mask
            captured.append(Position.from_index(lsb.bit_length() - 1))
            cap_mask ^= lsb
        return captured

    def apply_move(self, board: Board, move: Move, player: Player) -> Board:
        if move.is_pass():
            raise IllegalMoveError("Cannot apply a PASS move as a board placement")
        black = board.to_black_bitboard()
        white = board.to_white_bitboard()
        move_bit = 1 << move.index
        if (black | white) & move_bit:
            raise IllegalMoveError(f"Square {move.to_algebraic()} is already occupied")
        own = black if player is Player.BLACK else white
        opp = white if player is Player.BLACK else black
        cap_mask = self.captures_mask(own, opp, move.index)
        if not cap_mask:
            raise IllegalMoveError(
                f"Move {move.to_algebraic()} for {player.display_name} does not capture any discs"
            )
        next_own = own | move_bit | cap_mask
        next_opp = opp & (MASK_64 ^ cap_mask)
        if isinstance(board, Bitboard):
            return (
                Bitboard.of(next_own, next_opp)
                if player is Player.BLACK
                else Bitboard.of(next_opp, next_own)
            )
        caps: list[Position] = []
        c = cap_mask
        while c:
            lsb = c & -c
            caps.append(Position.from_index(lsb.bit_length() - 1))
            c ^= lsb
        return board.apply_flips(move.position, player, caps)

    def has_legal_moves(self, board: Board, player: Player) -> bool:
        own = (
            board.to_black_bitboard()
            if player is Player.BLACK
            else board.to_white_bitboard()
        )
        opp = (
            board.to_white_bitboard()
            if player is Player.BLACK
            else board.to_black_bitboard()
        )
        return self.legal_moves_mask(own, opp) != 0
