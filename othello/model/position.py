from __future__ import annotations

BOARD_SIZE = 8
TOTAL_SQUARES = 64


class Position:
    """
    Immutable coordinate on the 8x8 Othello board.
    Columns are A-H (0-7) and rows are 1-8 (0-7), with A1 at (0, 0) and H8 at (7, 7).
    All 64 instances are pre-allocated as flyweights.
    """

    __slots__ = ("row", "col", "index", "bit_mask", "algebraic")

    _CACHE: tuple[Position, ...] = ()

    def __init__(self, row: int, col: int) -> None:
        self.row = row
        self.col = col
        self.index = row * BOARD_SIZE + col
        self.bit_mask = 1 << self.index
        self.algebraic = f"{chr(ord('A') + col)}{row + 1}"

    @classmethod
    def is_valid(cls, row: int, col: int) -> bool:
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    @classmethod
    def of(cls, row: int, col: int) -> Position:
        if not cls.is_valid(row, col):
            raise ValueError(f"Position out of bounds: ({row}, {col})")
        return cls._CACHE[row * BOARD_SIZE + col]

    @classmethod
    def from_index(cls, index: int) -> Position:
        if not (0 <= index < TOTAL_SQUARES):
            raise ValueError(f"Square index out of bounds: {index}")
        return cls._CACHE[index]

    @classmethod
    def from_algebraic(cls, coord: str) -> Position:
        if coord is None:
            raise ValueError("Coordinate must not be None")
        trimmed = coord.strip().upper()
        if len(trimmed) != 2:
            raise ValueError(f"Invalid algebraic coordinate: {coord!r}")
        col = ord(trimmed[0]) - ord("A")
        row = ord(trimmed[1]) - ord("1")
        if not cls.is_valid(row, col):
            raise ValueError(f"Algebraic coordinate out of bounds: {coord!r}")
        return cls._CACHE[row * BOARD_SIZE + col]

    @classmethod
    def all_positions(cls) -> tuple[Position, ...]:
        return cls._CACHE

    def is_corner(self) -> bool:
        return self.row in (0, 7) and self.col in (0, 7)

    def is_x_square(self) -> bool:
        return self.row in (1, 6) and self.col in (1, 6)

    def is_c_square(self) -> bool:
        return (self.row in (0, 7) and self.col in (1, 6)) or (
            self.col in (0, 7) and self.row in (1, 6)
        )

    def is_edge(self) -> bool:
        return self.row in (0, 7) or self.col in (0, 7)

    def __repr__(self) -> str:
        return self.algebraic

    def __str__(self) -> str:
        return self.algebraic

    def __hash__(self) -> int:
        return self.index


Position._CACHE = tuple(
    Position(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
)
