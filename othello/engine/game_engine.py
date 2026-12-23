from __future__ import annotations

from dataclasses import dataclass

from othello.engine.move_generator import (
    ArrayMoveGenerator,
    IllegalMoveError,
    MoveGenerator,
)
from othello.model.board import ArrayBoard, Bitboard, Board
from othello.model.disc_supply import DiscSupply
from othello.model.game_result import GameResult
from othello.model.move import Move
from othello.model.position import Position
from othello.model.types import BoardRepresentationType, Player, ScoringMode


@dataclass(frozen=True, slots=True)
class MoveRecord:
    """Immutable historical record of a single ply (placement or forced pass)."""

    ply: int
    player: Player
    move: Move
    captured_discs: tuple[Position, ...]
    black_count_after: int
    white_count_after: int
    disc_supply_after: DiscSupply
    board_snapshot_compact: str
    ai_summary: str | None = None

    @property
    def is_pass(self) -> bool:
        return self.move.is_pass()


@dataclass(frozen=True, slots=True)
class GameState:
    """Immutable snapshot of an entire in-progress or completed Othello game."""

    board: Board
    current_player: Player
    disc_supply: DiscSupply
    scoring_mode: ScoringMode
    consecutive_passes: int
    game_over: bool
    history: tuple[MoveRecord, ...] = ()

    @property
    def ply_count(self) -> int:
        return len(self.history)

    def result(self) -> GameResult:
        return GameResult.evaluate(self.board, self.game_over, self.scoring_mode)

    def with_scoring_mode(self, mode: ScoringMode) -> GameState:
        return GameState(
            board=self.board,
            current_player=self.current_player,
            disc_supply=self.disc_supply,
            scoring_mode=mode,
            consecutive_passes=self.consecutive_passes,
            game_over=self.game_over,
            history=self.history,
        )


class GameEngine:
    """
    Authoritative Othello rules engine.
    Enforces legal moves, outflank captures, forced passes, physical disc supply borrowing,
    termination conditions, and scoring. Completely decoupled from AI search and UI.
    """

    def __init__(self, move_generator: MoveGenerator | None = None) -> None:
        self._move_generator = move_generator or ArrayMoveGenerator()

    @property
    def move_generator(self) -> MoveGenerator:
        return self._move_generator

    def create_initial_game(
        self,
        rep_type: BoardRepresentationType = BoardRepresentationType.ARRAY,
        scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    ) -> GameState:
        board: Board = (
            Bitboard.initial()
            if rep_type is BoardRepresentationType.BITBOARD
            else ArrayBoard.initial()
        )
        return GameState(
            board=board,
            current_player=Player.BLACK,
            disc_supply=DiscSupply.initial(),
            scoring_mode=scoring_mode,
            consecutive_passes=0,
            game_over=False,
            history=(),
        )

    def create_custom_game(
        self,
        board: Board,
        current_player: Player,
        scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
        disc_supply: DiscSupply | None = None,
    ) -> GameState:
        supply = disc_supply if disc_supply is not None else DiscSupply.for_board(board)
        return GameState(
            board=board,
            current_player=current_player,
            disc_supply=supply,
            scoring_mode=scoring_mode,
            consecutive_passes=0,
            game_over=self.is_game_over(board),
            history=(),
        )

    # --- Core stateless operations (Section 11) ---

    def get_legal_moves(self, board: Board, player: Player) -> list[Move]:
        return self._move_generator.get_legal_moves(board, player)

    def get_captured_discs(
        self, board: Board, move: Move, player: Player
    ) -> list[Position]:
        return self._move_generator.get_captured_discs(board, move, player)

    def apply_move(self, board: Board, move: Move, player: Player) -> Board:
        return self._move_generator.apply_move(board, move, player)

    def has_legal_moves(self, board: Board, player: Player) -> bool:
        return self._move_generator.has_legal_moves(board, player)

    def is_game_over(self, board: Board) -> bool:
        if board.is_full():
            return True
        return (not self.has_legal_moves(board, Player.BLACK)) and (
            not self.has_legal_moves(board, Player.WHITE)
        )

    def get_game_result(
        self,
        board: Board,
        scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    ) -> GameResult:
        return GameResult.evaluate(board, self.is_game_over(board), scoring_mode)

    # --- Turn / GameState transitions ---

    def must_pass(self, state: GameState) -> bool:
        return (not state.game_over) and (
            not self.has_legal_moves(state.board, state.current_player)
        )

    def play_move(
        self, state: GameState, move: Move, ai_summary: str | None = None
    ) -> GameState:
        if state.game_over:
            raise RuntimeError("Cannot make a move after the game has ended")
        if move.is_pass():
            return self.pass_turn(state, ai_summary)

        player = state.current_player
        board = state.board
        captured = tuple(self.get_captured_discs(board, move, player))
        next_board = self.apply_move(board, move, player)
        next_supply = state.disc_supply.consume_for_placement(player)
        next_over = self.is_game_over(next_board)

        record = MoveRecord(
            ply=state.ply_count + 1,
            player=player,
            move=move,
            captured_discs=captured,
            black_count_after=next_board.black_count(),
            white_count_after=next_board.white_count(),
            disc_supply_after=next_supply,
            board_snapshot_compact=next_board.to_compact_string(),
            ai_summary=ai_summary,
        )
        return GameState(
            board=next_board,
            current_player=player.opponent(),
            disc_supply=next_supply,
            scoring_mode=state.scoring_mode,
            consecutive_passes=0,
            game_over=next_over,
            history=state.history + (record,),
        )

    def pass_turn(
        self, state: GameState, ai_summary: str | None = None
    ) -> GameState:
        if state.game_over:
            raise RuntimeError("Cannot pass after the game has ended")
        player = state.current_player
        if self.has_legal_moves(state.board, player):
            raise IllegalMoveError(
                f"{player.display_name} has legal moves available and cannot pass"
            )

        next_passes = state.consecutive_passes + 1
        next_over = next_passes >= 2 or self.is_game_over(state.board)

        record = MoveRecord(
            ply=state.ply_count + 1,
            player=player,
            move=Move.pass_move(),
            captured_discs=(),
            black_count_after=state.board.black_count(),
            white_count_after=state.board.white_count(),
            disc_supply_after=state.disc_supply,
            board_snapshot_compact=state.board.to_compact_string(),
            ai_summary=ai_summary,
        )
        return GameState(
            board=state.board,
            current_player=player.opponent(),
            disc_supply=state.disc_supply,
            scoring_mode=state.scoring_mode,
            consecutive_passes=next_passes,
            game_over=next_over,
            history=state.history + (record,),
        )
