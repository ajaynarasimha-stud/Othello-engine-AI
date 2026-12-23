from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum

from othello.ai.eval.evaluation_config import EvaluationBreakdown, EvaluationConfig
from othello.engine.move_generator import MoveGenerator
from othello.model.board import Board
from othello.model.move import Move
from othello.model.position import Position
from othello.model.types import BoardRepresentationType, CellState, Player, ScoringMode

_ADJ_CORNER = {
    1: 0, 8: 0, 9: 0,
    6: 7, 14: 7, 15: 7,
    48: 56, 49: 56, 57: 56,
    54: 63, 55: 63, 62: 63,
}


def move_role_note(board: Board, move: Move) -> str:
    """Returns a beginner-friendly strategic label for a square on the current board."""
    if move.is_pass():
        return "Forced Pass"
    pos = move.position
    if pos.is_corner():
        return "Corner capture"
    corner_idx = _ADJ_CORNER.get(pos.index, -1)
    if corner_idx >= 0:
        corner_pos = Position.from_index(corner_idx)
        if board.get_pos(corner_pos) is CellState.EMPTY:
            return (
                "X-square (empty corner risk)"
                if pos.is_x_square()
                else "C-square (empty corner risk)"
            )
        return "Corner-anchored square"
    if pos.is_edge():
        return "Edge square"
    return "Interior square"


class StrategyClassification(Enum):
    """Describes the decision strategy used by each of the 4 AI algorithms."""

    GREEDY_MYOPIC = "1-Ply Greedy (No Lookahead)"
    EXACT_MINIMAX = "Exhaustive Lookahead (No Pruning)"
    EXACT_ALPHA_BETA = "Exact Pruned Lookahead (Same Result as Minimax)"
    PROBABILISTIC_PRUNING = "Probabilistic Forward Pruning (Speed vs Certainty)"


class SearchAlgorithmType(Enum):
    GREEDY = (
        1,
        "1. Greedy",
        "Picks the move that flips the most opponent discs right now (1-ply, no lookahead).",
        StrategyClassification.GREEDY_MYOPIC,
    )
    MINIMAX = (
        2,
        "2. Minimax",
        "Looks N moves ahead assuming both players play optimally; explores every branch.",
        StrategyClassification.EXACT_MINIMAX,
    )
    ALPHA_BETA = (
        3,
        "3. Alpha-Beta Pruning",
        "Identical answer to Minimax at the same depth while pruning branches that cannot change the choice.",
        StrategyClassification.EXACT_ALPHA_BETA,
    )
    PROBCUT = (
        4,
        "4. ProbCut",
        "Runs fast shallow searches to forward-prune unlikely deep branches, trading a tiny risk for big speedups.",
        StrategyClassification.PROBABILISTIC_PRUNING,
    )

    def __init__(
        self,
        stage: int,
        title: str,
        description: str,
        default_classification: StrategyClassification,
    ) -> None:
        self.stage = stage
        self.title = title
        self.description = description
        self.default_classification = default_classification

    @classmethod
    def from_stage(cls, stage: int) -> SearchAlgorithmType:
        for item in cls:
            if item.stage == stage:
                return item
        raise ValueError(f"Unknown AI algorithm index: {stage}")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    algorithm: SearchAlgorithmType
    max_depth: int = 4
    probcut_margin: int = 160
    scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT
    evaluation_config: EvaluationConfig = EvaluationConfig.default_balanced()

    def __post_init__(self) -> None:
        if not (1 <= self.max_depth <= 12):
            raise ValueError("max_depth must be between 1 and 12")
        if self.probcut_margin < 0:
            raise ValueError("probcut_margin must be >= 0")

    @classmethod
    def defaults(cls, algorithm: SearchAlgorithmType) -> SearchConfig:
        depth_map = {
            SearchAlgorithmType.GREEDY: 1,
            SearchAlgorithmType.MINIMAX: 3,
            SearchAlgorithmType.ALPHA_BETA: 4,
            SearchAlgorithmType.PROBCUT: 5,
        }
        return cls(algorithm=algorithm, max_depth=depth_map[algorithm])

    @classmethod
    def fixed_depth(cls, algorithm: SearchAlgorithmType, depth: int) -> SearchConfig:
        return cls(algorithm=algorithm, max_depth=depth)

    def with_updates(self, **kwargs) -> SearchConfig:
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class CandidateMoveScore:
    move: Move
    score: int
    immediate_flips: int
    note: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    selected_move: Move
    algorithm: SearchAlgorithmType
    representation_used: BoardRepresentationType
    classification: StrategyClassification
    depth_reached: int
    nodes_explored: int
    alpha_beta_cutoffs: int
    probcut_prunes: int
    legal_moves_count: int
    search_time_nanos: int
    evaluation_score: int
    evaluation_breakdown: EvaluationBreakdown | None
    principal_variation: tuple[Move, ...]
    root_candidates: tuple[CandidateMoveScore, ...]
    outcome_description: str

    @property
    def search_time_ms(self) -> float:
        return self.search_time_nanos / 1_000_000.0

    @property
    def nodes_per_second(self) -> int:
        if self.search_time_nanos <= 0:
            return 0
        return int((self.nodes_explored * 1_000_000_000) / self.search_time_nanos)

    def summary_line(self) -> str:
        mv = self.selected_move.to_algebraic() if self.selected_move else "-"
        return (
            f"{self.algorithm.title} | move={mv} | depth={self.depth_reached} | "
            f"nodes={self.nodes_explored} | abCuts={self.alpha_beta_cutoffs} | "
            f"probCuts={self.probcut_prunes} | eval={self.evaluation_score} | "
            f"{self.search_time_ms:.2f} ms"
        )


class SearchEngine(ABC):
    @abstractmethod
    def search(
        self,
        board: Board,
        side_to_move: Player,
        move_generator: MoveGenerator,
        config: SearchConfig,
    ) -> SearchResult:
        ...
