from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from othello.model.types import Player

if TYPE_CHECKING:
    from othello.model.board import Board


@dataclass(frozen=True, slots=True)
class DiscSupply:
    """
    Tracks the physical 64-disc reserve supply per official WOF Rule 1.4.
    Each player begins with 32 discs (2 placed on the board, 30 in reserve).
    If a player depletes their reserve, they borrow from the opponent's reserve.
    """

    black_reserve: int
    white_reserve: int
    black_borrowed: int = 0
    white_borrowed: int = 0

    INITIAL_DISCS_PER_PLAYER = 32
    INITIAL_RESERVE_PER_PLAYER = 30

    @classmethod
    def initial(cls) -> DiscSupply:
        return cls(cls.INITIAL_RESERVE_PER_PLAYER, cls.INITIAL_RESERVE_PER_PLAYER, 0, 0)

    @classmethod
    def for_board(cls, board: Board) -> DiscSupply:
        empty = board.empty_count()
        if board.black_count() == 2 and board.white_count() == 2 and empty == 60:
            return cls.initial()
        black_res = min(cls.INITIAL_DISCS_PER_PLAYER, (empty + 1) // 2)
        white_res = empty - black_res
        if white_res > cls.INITIAL_DISCS_PER_PLAYER:
            overflow = white_res - cls.INITIAL_DISCS_PER_PLAYER
            white_res = cls.INITIAL_DISCS_PER_PLAYER
            black_res += overflow
        return cls(black_res, white_res, 0, 0)

    def reserve_for(self, player: Player) -> int:
        return self.black_reserve if player is Player.BLACK else self.white_reserve

    def borrowed_by(self, player: Player) -> int:
        return self.black_borrowed if player is Player.BLACK else self.white_borrowed

    def total_remaining(self) -> int:
        return self.black_reserve + self.white_reserve

    def consume_for_placement(self, player: Player) -> DiscSupply:
        if self.total_remaining() <= 0:
            raise RuntimeError("All 64 physical discs have already been placed")
        if player is Player.BLACK:
            if self.black_reserve > 0:
                return DiscSupply(
                    self.black_reserve - 1,
                    self.white_reserve,
                    self.black_borrowed,
                    self.white_borrowed,
                )
            return DiscSupply(
                0,
                self.white_reserve - 1,
                self.black_borrowed + 1,
                self.white_borrowed,
            )
        else:
            if self.white_reserve > 0:
                return DiscSupply(
                    self.black_reserve,
                    self.white_reserve - 1,
                    self.black_borrowed,
                    self.white_borrowed,
                )
            return DiscSupply(
                self.black_reserve - 1,
                0,
                self.black_borrowed,
                self.white_borrowed + 1,
            )
