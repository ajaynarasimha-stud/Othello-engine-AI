"""Core domain models for Othello."""

from othello.model.board import ArrayBoard, Bitboard, Board
from othello.model.disc_supply import DiscSupply
from othello.model.game_result import GameResult
from othello.model.move import Move
from othello.model.position import Position
from othello.model.types import BoardRepresentationType, CellState, Player, ScoringMode

__all__ = [
    "Player",
    "CellState",
    "ScoringMode",
    "BoardRepresentationType",
    "Position",
    "Move",
    "DiscSupply",
    "GameResult",
    "Board",
    "ArrayBoard",
    "Bitboard",
]
