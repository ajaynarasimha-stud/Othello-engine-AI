from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from othello.model.types import Player, ScoringMode

if TYPE_CHECKING:
    from othello.model.board import Board


@dataclass(frozen=True, slots=True)
class GameResult:
    """
    Immutable summary of a board's score and winner.
    Exposes standard disc-count scoring separately from World Othello Championship scoring.
    """

    game_over: bool
    black_count: int
    white_count: int
    empty_count: int
    score_difference: int
    winner: Player | None
    draw: bool
    wipeout: bool
    scoring_mode: ScoringMode
    wof_black_score: int
    wof_white_score: int
    wof_score_difference: int

    @classmethod
    def evaluate(cls, board: Board, game_over: bool, scoring_mode: ScoringMode) -> GameResult:
        black = board.black_count()
        white = board.white_count()
        empty = board.empty_count()
        diff = black - white

        winner: Player | None = None
        draw = False
        if black > white:
            winner = Player.BLACK
            wof_black = black + empty
            wof_white = white
        elif white > black:
            winner = Player.WHITE
            wof_black = black
            wof_white = white + empty
        else:
            draw = True
            # Official WOF rule: draws are recorded as 32-32.
            wof_black = 32
            wof_white = 32

        wipeout = (black == 0 and white > 0) or (white == 0 and black > 0)
        return cls(
            game_over=game_over,
            black_count=black,
            white_count=white,
            empty_count=empty,
            score_difference=diff,
            winner=winner,
            draw=draw,
            wipeout=wipeout,
            scoring_mode=scoring_mode,
            wof_black_score=wof_black,
            wof_white_score=wof_white,
            wof_score_difference=wof_black - wof_white,
        )

    @property
    def effective_black_score(self) -> int:
        return (
            self.wof_black_score
            if self.scoring_mode is ScoringMode.WORLD_OTHELLO_CHAMPIONSHIP
            else self.black_count
        )

    @property
    def effective_white_score(self) -> int:
        return (
            self.wof_white_score
            if self.scoring_mode is ScoringMode.WORLD_OTHELLO_CHAMPIONSHIP
            else self.white_count
        )

    @property
    def effective_score_difference(self) -> int:
        return (
            self.wof_score_difference
            if self.scoring_mode is ScoringMode.WORLD_OTHELLO_CHAMPIONSHIP
            else self.score_difference
        )
