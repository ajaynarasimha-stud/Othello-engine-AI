from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from othello.model.position import BOARD_SIZE, TOTAL_SQUARES, Position
from othello.model.types import BoardRepresentationType, CellState, Player

MASK_64 = 0xFFFFFFFFFFFFFFFF


class Board(ABC):
    """
    Immutable abstraction for an 8x8 Othello board.
    Implemented by ArrayBoard (clarity/reference) and Bitboard (high-speed search).
    """

    SIZE = BOARD_SIZE
    SQUARES = TOTAL_SQUARES

    @abstractmethod
    def get(self, row: int, col: int) -> CellState:
        ...

    def get_pos(self, position: Position) -> CellState:
        return self.get(position.row, position.col)

    def count(self, player: Player) -> int:
        return self.black_count() if player is Player.BLACK else self.white_count()

    @abstractmethod
    def black_count(self) -> int:
        ...

    @abstractmethod
    def white_count(self) -> int:
        ...

    def empty_count(self) -> int:
        return TOTAL_SQUARES - self.black_count() - self.white_count()

    def is_full(self) -> bool:
        return self.empty_count() == 0

    @abstractmethod
    def apply_flips(
        self, placement: Position, player: Player, captured: Sequence[Position]
    ) -> Board:
        ...

    @abstractmethod
    def to_black_bitboard(self) -> int:
        ...

    @abstractmethod
    def to_white_bitboard(self) -> int:
        ...

    @abstractmethod
    def representation_type(self) -> BoardRepresentationType:
        ...

    def same_position(self, other: Board | None) -> bool:
        if other is None:
            return False
        return (
            self.to_black_bitboard() == other.to_black_bitboard()
            and self.to_white_bitboard() == other.to_white_bitboard()
        )

    def to_compact_string(self) -> str:
        chars: list[str] = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                chars.append(self.get(r, c).value)
        return "".join(chars)

    def to_ascii_board(self) -> str:
        lines = ["    A B C D E F G H", "  +-----------------+"]
        for r in range(BOARD_SIZE):
            row_cells = " ".join(self.get(r, c).value for c in range(BOARD_SIZE))
            lines.append(f"{r + 1} | {row_cells} |")
        lines.append("  +-----------------+")
        return "\n".join(lines)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Board):
            return False
        return self.same_position(other)

    def __hash__(self) -> int:
        return hash((self.to_black_bitboard(), self.to_white_bitboard()))

    def __str__(self) -> str:
        return self.to_ascii_board()


class ArrayBoard(Board):
    """
    Immutable 2D array representation (8x8 tuple of CellState) of an Othello board.
    """

    __slots__ = ("_grid", "_black_count", "_white_count")

    def __init__(
        self,
        grid: tuple[tuple[CellState, ...], ...],
        black_count: int,
        white_count: int,
    ) -> None:
        self._grid = grid
        self._black_count = black_count
        self._white_count = white_count

    @classmethod
    def empty(cls) -> ArrayBoard:
        row = tuple(CellState.EMPTY for _ in range(BOARD_SIZE))
        return cls(tuple(row for _ in range(BOARD_SIZE)), 0, 0)

    @classmethod
    def initial(cls) -> ArrayBoard:
        grid = [[CellState.EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        grid[3][3] = CellState.WHITE  # D4
        grid[3][4] = CellState.BLACK  # E4
        grid[4][3] = CellState.BLACK  # D5
        grid[4][4] = CellState.WHITE  # E5
        return cls(tuple(tuple(r) for r in grid), 2, 2)

    @classmethod
    def from_compact_string(cls, compact: str) -> ArrayBoard:
        if compact is None:
            raise ValueError("Compact board string must not be None")
        cleaned = "".join(compact.split())
        if len(cleaned) != TOTAL_SQUARES:
            raise ValueError(f"Expected 64 board squares, got {len(cleaned)}")
        grid = [[CellState.EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        black = 0
        white = 0
        for i, ch in enumerate(cleaned):
            cell = CellState.from_symbol(ch)
            grid[i // BOARD_SIZE][i % BOARD_SIZE] = cell
            if cell is CellState.BLACK:
                black += 1
            elif cell is CellState.WHITE:
                white += 1
        return cls(tuple(tuple(r) for r in grid), black, white)

    @classmethod
    def from_rows(cls, *rows: str) -> ArrayBoard:
        if len(rows) != BOARD_SIZE:
            raise ValueError("Expected exactly 8 board rows")
        return cls.from_compact_string("".join(rows))

    @classmethod
    def from_board(cls, board: Board) -> ArrayBoard:
        if isinstance(board, ArrayBoard):
            return board
        grid = [[CellState.EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        black = 0
        white = 0
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                cell = board.get(r, c)
                grid[r][c] = cell
                if cell is CellState.BLACK:
                    black += 1
                elif cell is CellState.WHITE:
                    white += 1
        return cls(tuple(tuple(r) for r in grid), black, white)

    def get(self, row: int, col: int) -> CellState:
        if not Position.is_valid(row, col):
            raise ValueError(f"Square out of bounds: ({row}, {col})")
        return self._grid[row][col]

    def black_count(self) -> int:
        return self._black_count

    def white_count(self) -> int:
        return self._white_count

    def apply_flips(
        self, placement: Position, player: Player, captured: Sequence[Position]
    ) -> ArrayBoard:
        next_grid = [list(row) for row in self._grid]
        own = player.to_cell_state()
        next_grid[placement.row][placement.col] = own
        for cap in captured:
            next_grid[cap.row][cap.col] = own
        delta = len(captured)
        next_black = (
            self._black_count + 1 + delta
            if player is Player.BLACK
            else self._black_count - delta
        )
        next_white = (
            self._white_count + 1 + delta
            if player is Player.WHITE
            else self._white_count - delta
        )
        return ArrayBoard(tuple(tuple(r) for r in next_grid), next_black, next_white)

    def to_black_bitboard(self) -> int:
        bits = 0
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self._grid[r][c] is CellState.BLACK:
                    bits |= 1 << (r * BOARD_SIZE + c)
        return bits

    def to_white_bitboard(self) -> int:
        bits = 0
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self._grid[r][c] is CellState.WHITE:
                    bits |= 1 << (r * BOARD_SIZE + c)
        return bits

    def representation_type(self) -> BoardRepresentationType:
        return BoardRepresentationType.ARRAY


class Bitboard(Board):
    """
    High-speed 64-bit bitboard representation using two unsigned 64-bit Python ints (black, white).
    Square index = row * 8 + col, where A1 = bit 0 and H8 = bit 63.
    """

    __slots__ = ("black", "white")

    def __init__(self, black: int, white: int) -> None:
        if (black & ~MASK_64) != 0 or (white & ~MASK_64) != 0:
            raise ValueError("Bitboard masks must fit in unsigned 64 bits")
        if (black & white) != 0:
            raise ValueError("Bitboard overlap: black and white share squares")
        self.black = black
        self.white = white

    @classmethod
    def of(cls, black: int, white: int) -> Bitboard:
        return cls(black, white)

    @classmethod
    def empty(cls) -> Bitboard:
        return cls(0, 0)

    @classmethod
    def initial(cls) -> Bitboard:
        black = (
            Position.from_algebraic("E4").bit_mask
            | Position.from_algebraic("D5").bit_mask
        )
        white = (
            Position.from_algebraic("D4").bit_mask
            | Position.from_algebraic("E5").bit_mask
        )
        return cls(black, white)

    @classmethod
    def from_board(cls, board: Board) -> Bitboard:
        if isinstance(board, Bitboard):
            return board
        return cls(board.to_black_bitboard(), board.to_white_bitboard())

    @classmethod
    def from_compact_string(cls, compact: str) -> Bitboard:
        return cls.from_board(ArrayBoard.from_compact_string(compact))

    def own(self, player: Player) -> int:
        return self.black if player is Player.BLACK else self.white

    def opponent(self, player: Player) -> int:
        return self.white if player is Player.BLACK else self.black

    def occupied(self) -> int:
        return self.black | self.white

    def empty_mask(self) -> int:
        return MASK_64 ^ (self.black | self.white)

    def get(self, row: int, col: int) -> CellState:
        if not Position.is_valid(row, col):
            raise ValueError(f"Square out of bounds: ({row}, {col})")
        mask = 1 << (row * BOARD_SIZE + col)
        if self.black & mask:
            return CellState.BLACK
        if self.white & mask:
            return CellState.WHITE
        return CellState.EMPTY

    def black_count(self) -> int:
        return self.black.bit_count()

    def white_count(self) -> int:
        return self.white.bit_count()

    def apply_flips(
        self, placement: Position, player: Player, captured: Sequence[Position]
    ) -> Bitboard:
        mask = placement.bit_mask
        for cap in captured:
            mask |= cap.bit_mask
        if player is Player.BLACK:
            return Bitboard(self.black | mask, self.white & (MASK_64 ^ mask))
        return Bitboard(self.black & (MASK_64 ^ mask), self.white | mask)

    def to_black_bitboard(self) -> int:
        return self.black

    def to_white_bitboard(self) -> int:
        return self.white

    def representation_type(self) -> BoardRepresentationType:
        return BoardRepresentationType.BITBOARD
