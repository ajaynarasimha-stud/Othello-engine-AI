from __future__ import annotations

from enum import Enum


class Player(Enum):
    BLACK = ("B", "Black")
    WHITE = ("W", "White")

    def __init__(self, symbol: str, display_name: str) -> None:
        self.symbol = symbol
        self.display_name = display_name

    def opponent(self) -> Player:
        return Player.WHITE if self is Player.BLACK else Player.BLACK

    def to_cell_state(self) -> CellState:
        return CellState.BLACK if self is Player.BLACK else CellState.WHITE

    @classmethod
    def from_symbol(cls, ch: str) -> Player:
        up = ch.strip().upper()
        if up == "B":
            return cls.BLACK
        if up == "W":
            return cls.WHITE
        raise ValueError(f"Unknown player symbol: {ch!r}")


class CellState(Enum):
    EMPTY = "."
    BLACK = "B"
    WHITE = "W"

    def is_empty(self) -> bool:
        return self is CellState.EMPTY

    def is_owned_by(self, player: Player) -> bool:
        return (player is Player.BLACK and self is CellState.BLACK) or (
            player is Player.WHITE and self is CellState.WHITE
        )

    def is_opponent_of(self, player: Player) -> bool:
        return (player is Player.BLACK and self is CellState.WHITE) or (
            player is Player.WHITE and self is CellState.BLACK
        )

    def owner(self) -> Player | None:
        if self is CellState.BLACK:
            return Player.BLACK
        if self is CellState.WHITE:
            return Player.WHITE
        return None

    @classmethod
    def from_symbol(cls, ch: str) -> CellState:
        up = ch.upper()
        if up in (".", "_"):
            return cls.EMPTY
        if up in ("B", "X"):
            return cls.BLACK
        if up in ("W", "O"):
            return cls.WHITE
        raise ValueError(f"Invalid cell symbol: {ch!r}")


class ScoringMode(Enum):
    STANDARD_DISC_COUNT = "Standard Disc Count"
    WORLD_OTHELLO_CHAMPIONSHIP = "World Othello Championship (Empty Squares to Winner)"


class BoardRepresentationType(Enum):
    ARRAY = "Array (8x8 Grid)"
    BITBOARD = "Bitboard (2x 64-bit int)"
