from __future__ import annotations

from othello.model.position import TOTAL_SQUARES, Position


class Move:
    """
    Represents a move in Othello: either placing a disc at a Position,
    or an explicit PASS when no legal placement exists.
    """

    __slots__ = ("_position",)

    _PASS: Move | None = None
    _CACHE: tuple[Move, ...] = ()

    def __init__(self, position: Position | None) -> None:
        self._position = position

    @classmethod
    def of(cls, position: Position) -> Move:
        if position is None:
            raise ValueError("Position must not be None for a placement move")
        return cls._CACHE[position.index]

    @classmethod
    def at(cls, row: int, col: int) -> Move:
        return cls._CACHE[Position.of(row, col).index]

    @classmethod
    def from_index(cls, index: int) -> Move:
        return cls._CACHE[Position.from_index(index).index]

    @classmethod
    def from_algebraic(cls, notation: str) -> Move:
        if notation is None:
            raise ValueError("Move notation must not be None")
        trimmed = notation.strip()
        if trimmed.upper() == "PASS":
            return cls.pass_move()
        return cls._CACHE[Position.from_algebraic(trimmed).index]

    @classmethod
    def pass_move(cls) -> Move:
        assert cls._PASS is not None
        return cls._PASS

    def is_pass(self) -> bool:
        return self._position is None

    @property
    def position(self) -> Position:
        if self._position is None:
            raise ValueError("PASS move has no board position")
        return self._position

    @property
    def row(self) -> int:
        return self.position.row

    @property
    def col(self) -> int:
        return self.position.col

    @property
    def index(self) -> int:
        return self.position.index

    def to_algebraic(self) -> str:
        return "PASS" if self._position is None else self._position.algebraic

    def __repr__(self) -> str:
        return self.to_algebraic()

    def __str__(self) -> str:
        return self.to_algebraic()

    def __hash__(self) -> int:
        return -1 if self._position is None else self._position.index


Move._PASS = Move(None)
Move._CACHE = tuple(Move(Position.from_index(i)) for i in range(TOTAL_SQUARES))
