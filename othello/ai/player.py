from __future__ import annotations

from othello.ai.search.composite import CompositeSearchEngine
from othello.ai.search.search_types import SearchConfig, SearchEngine, SearchResult
from othello.engine.game_engine import GameState
from othello.engine.move_generator import MoveGenerator
from othello.model.board import Board
from othello.model.types import Player


class AIPlayer:
    """High-level AI opponent pairing a SearchEngine with a SearchConfig."""

    def __init__(
        self,
        config: SearchConfig,
        search_engine: SearchEngine | None = None,
    ) -> None:
        self.config = config
        self.search_engine: SearchEngine = search_engine or CompositeSearchEngine()

    def choose_move(self, state: GameState, move_generator: MoveGenerator) -> SearchResult:
        cfg = self.config.with_updates(scoring_mode=state.scoring_mode)
        return self.search_engine.search(state.board, state.current_player, move_generator, cfg)

    def choose_move_on_board(
        self, board: Board, side_to_move: Player, move_generator: MoveGenerator
    ) -> SearchResult:
        return self.search_engine.search(board, side_to_move, move_generator, self.config)
