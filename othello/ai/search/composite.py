from __future__ import annotations

from othello.ai.search.greedy import GreedySearchEngine
from othello.ai.search.search_types import (
    SearchAlgorithmType,
    SearchConfig,
    SearchEngine,
    SearchResult,
)
from othello.ai.search.tree_search import (
    AlphaBetaSearchEngine,
    MinimaxSearchEngine,
    ProbCutSearchEngine,
)
from othello.engine.move_generator import MoveGenerator
from othello.model.board import Board
from othello.model.types import Player


class CompositeSearchEngine(SearchEngine):
    """Dispatches search requests to the 4 supported algorithms."""

    def __init__(self) -> None:
        self._engines: dict[SearchAlgorithmType, SearchEngine] = {
            SearchAlgorithmType.GREEDY: GreedySearchEngine(),
            SearchAlgorithmType.MINIMAX: MinimaxSearchEngine(),
            SearchAlgorithmType.ALPHA_BETA: AlphaBetaSearchEngine(),
            SearchAlgorithmType.PROBCUT: ProbCutSearchEngine(),
        }

    def search(
        self,
        board: Board,
        side_to_move: Player,
        move_generator: MoveGenerator,
        config: SearchConfig,
    ) -> SearchResult:
        engine = self._engines[config.algorithm]
        return engine.search(board, side_to_move, move_generator, config)
