from __future__ import annotations

import threading
from enum import Enum

from othello.ai.eval.evaluation_config import EvaluationBreakdown, EvaluationConfig
from othello.ai.eval.evaluators import StrategicEvaluator
from othello.ai.player import AIPlayer
from othello.ai.search.search_types import (
    SearchAlgorithmType,
    SearchConfig,
    SearchResult,
)
from othello.engine.game_engine import GameEngine, GameState
from othello.engine.move_generator import ArrayMoveGenerator, BitboardMoveGenerator, MoveGenerator
from othello.model.board import ArrayBoard, Bitboard, Board
from othello.model.disc_supply import DiscSupply
from othello.model.move import Move
from othello.model.position import Position
from othello.model.types import BoardRepresentationType, Player, ScoringMode


class GameMode(Enum):
    HUMAN_VS_AI = "HUMAN_VS_AI"
    LOCAL_TWO_PLAYER = "LOCAL_TWO_PLAYER"
    AI_VS_AI = "AI_VS_AI"


class GameController:
    """
    Thread-safe controller coordinating human players, AI opponents,
    rules engine execution, undo stack, and interface queries.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.representation_type = BoardRepresentationType.BITBOARD
        self.engine = self._create_engine(self.representation_type)
        self.game_mode = GameMode.HUMAN_VS_AI
        self.human_color = Player.BLACK
        self.scoring_mode = ScoringMode.STANDARD_DISC_COUNT

        self.black_ai = AIPlayer(
            SearchConfig.defaults(SearchAlgorithmType.ALPHA_BETA).with_updates(max_depth=4)
        )
        self.white_ai = AIPlayer(
            SearchConfig.defaults(SearchAlgorithmType.PROBCUT).with_updates(max_depth=5)
        )

        self._undo_stack: list[GameState] = []
        self.last_ai_search: SearchResult | None = None
        self.status_message = ""
        self.state: GameState = self.engine.create_initial_game(
            self.representation_type, self.scoring_mode
        )
        self.reset_game()

    @staticmethod
    def _create_engine(rep_type: BoardRepresentationType) -> GameEngine:
        mg: MoveGenerator = (
            BitboardMoveGenerator()
            if rep_type is BoardRepresentationType.BITBOARD
            else ArrayMoveGenerator()
        )
        return GameEngine(mg)

    def reset_game(self) -> None:
        with self._lock:
            self._undo_stack.clear()
            self.last_ai_search = None
            self.state = self.engine.create_initial_game(
                self.representation_type, self.scoring_mode
            )
            self.status_message = "New game started. Black moves first."

    def configure_game(
        self,
        mode: GameMode,
        human_color: Player,
        rep_type: BoardRepresentationType,
        scoring_mode: ScoringMode,
        black_ai_config: SearchConfig | None = None,
        white_ai_config: SearchConfig | None = None,
        reset_board: bool = False,
    ) -> None:
        with self._lock:
            self.game_mode = mode
            self.human_color = human_color
            self.scoring_mode = scoring_mode

            if self.representation_type is not rep_type:
                self.representation_type = rep_type
                self.engine = self._create_engine(rep_type)
                converted = (
                    Bitboard.from_board(self.state.board)
                    if rep_type is BoardRepresentationType.BITBOARD
                    else ArrayBoard.from_board(self.state.board)
                )
                self.state = GameState(
                    board=converted,
                    current_player=self.state.current_player,
                    disc_supply=self.state.disc_supply,
                    scoring_mode=scoring_mode,
                    consecutive_passes=self.state.consecutive_passes,
                    game_over=self.state.game_over,
                    history=self.state.history,
                )
            else:
                self.state = self.state.with_scoring_mode(scoring_mode)

            if black_ai_config is not None:
                self.black_ai.config = black_ai_config
            if white_ai_config is not None:
                self.white_ai.config = white_ai_config

            if reset_board:
                self.reset_game()

    def load_custom_board(
        self,
        board: Board,
        next_to_move: Player,
        custom_supply: DiscSupply | None = None,
    ) -> None:
        with self._lock:
            self._undo_stack.append(self.state)
            adapted = (
                Bitboard.from_board(board)
                if self.representation_type is BoardRepresentationType.BITBOARD
                else ArrayBoard.from_board(board)
            )
            self.last_ai_search = None
            self.state = self.engine.create_custom_game(
                adapted, next_to_move, self.scoring_mode, custom_supply
            )
            if self.state.game_over:
                self.status_message = (
                    "Loaded custom position (Game Over - neither side has legal moves)."
                )
            elif self.engine.must_pass(self.state):
                self.status_message = (
                    f"Loaded custom position. {next_to_move.display_name} has no legal moves and must pass."
                )
            else:
                self.status_message = (
                    f"Loaded custom position. {next_to_move.display_name} to move."
                )

    def play_human_move(self, move: Move) -> GameState:
        with self._lock:
            self._undo_stack.append(self.state)
            self.state = self.engine.play_move(self.state, move, "Human move")
            self.last_ai_search = None
            actor = self.state.history[-1].player
            self._update_status_after_move(move, actor, False)
            return self.state

    def pass_turn(self) -> GameState:
        with self._lock:
            self._undo_stack.append(self.state)
            passer = self.state.current_player
            self.state = self.engine.pass_turn(self.state, "Forced pass")
            self._update_status_after_move(Move.pass_move(), passer, False)
            return self.state

    def step_ai_move(self) -> SearchResult:
        with self._lock:
            if self.state.game_over:
                raise RuntimeError("Game is already over")
            ai_side = self.state.current_player
            ai = self.black_ai if ai_side is Player.BLACK else self.white_ai

            if self.engine.must_pass(self.state):
                self._undo_stack.append(self.state)
                self.state = self.engine.pass_turn(
                    self.state, "AI forced pass (0 legal moves)"
                )
                own = (
                    self.state.board.to_black_bitboard()
                    if ai_side is Player.BLACK
                    else self.state.board.to_white_bitboard()
                )
                opp = (
                    self.state.board.to_white_bitboard()
                    if ai_side is Player.BLACK
                    else self.state.board.to_black_bitboard()
                )
                bd = StrategicEvaluator.evaluate_bitboards_detailed(
                    own, opp, False, ai.config.evaluation_config
                )
                res = SearchResult(
                    selected_move=Move.pass_move(),
                    algorithm=ai.config.algorithm,
                    representation_used=self.representation_type,
                    classification=ai.config.algorithm.default_classification,
                    depth_reached=0,
                    nodes_explored=1,
                    alpha_beta_cutoffs=0,
                    probcut_prunes=0,
                    legal_moves_count=0,
                    search_time_nanos=0,
                    evaluation_score=bd.total_score,
                    evaluation_breakdown=bd,
                    principal_variation=(Move.pass_move(),),
                    root_candidates=(),
                    outcome_description=f"{ai_side.display_name} has no legal moves — forced PASS",
                )
                self.last_ai_search = res
                self._update_status_after_move(Move.pass_move(), ai_side, True)
                return res

            res = ai.choose_move(self.state, self.engine.move_generator)
            self._undo_stack.append(self.state)
            self.state = self.engine.play_move(
                self.state, res.selected_move, res.summary_line()
            )
            self.last_ai_search = res
            self._update_status_after_move(res.selected_move, ai_side, True)
            return res

    def undo(self) -> bool:
        with self._lock:
            if not self._undo_stack:
                return False
            self.state = self._undo_stack.pop()
            self.last_ai_search = None
            self.status_message = (
                f"Undid last ply. {self.state.current_player.display_name} to move."
            )
            return True

    def current_evaluation_breakdown(self, cfg: EvaluationConfig) -> EvaluationBreakdown:
        with self._lock:
            b = self.state.board
            p = self.state.current_player
            own = (
                b.to_black_bitboard() if p is Player.BLACK else b.to_white_bitboard()
            )
            opp = (
                b.to_white_bitboard() if p is Player.BLACK else b.to_black_bitboard()
            )
            return StrategicEvaluator.evaluate_bitboards_detailed(own, opp, True, cfg)

    def legal_moves(self) -> list[Move]:
        with self._lock:
            if self.state.game_over:
                return []
            return self.engine.get_legal_moves(
                self.state.board, self.state.current_player
            )

    def preview_captures(self, move: Move) -> list[Position]:
        with self._lock:
            if self.state.game_over or move.is_pass():
                return []
            return self.engine.get_captured_discs(
                self.state.board, move, self.state.current_player
            )

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def is_ai_turn(self) -> bool:
        if self.state.game_over:
            return False
        if self.game_mode is GameMode.LOCAL_TWO_PLAYER:
            return False
        if self.game_mode is GameMode.AI_VS_AI:
            return True
        return self.state.current_player is not self.human_color

    def _update_status_after_move(
        self, move: Move, actor: Player, by_ai: bool
    ) -> None:
        if self.state.game_over:
            res = self.state.result()
            if res.draw:
                self.status_message = (
                    f"Game Over — Draw ({res.black_count} - {res.white_count})."
                )
            else:
                assert res.winner is not None
                self.status_message = (
                    f"Game Over — {res.winner.display_name} wins "
                    f"({res.black_count} - {res.white_count})."
                )
            return
        who = f"{actor.display_name} (AI)" if by_ai else actor.display_name
        if self.engine.must_pass(self.state):
            self.status_message = (
                f"{who} played {move.to_algebraic()}. "
                f"{self.state.current_player.display_name} has NO legal moves and must PASS."
            )
        else:
            self.status_message = (
                f"{who} played {move.to_algebraic()}. "
                f"{self.state.current_player.display_name} to move."
            )
