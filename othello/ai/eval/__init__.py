"""Board evaluation configuration and strategic position evaluator."""

from othello.ai.eval.evaluation_config import (
    EvaluationBreakdown,
    EvaluationConfig,
    GamePhase,
)
from othello.ai.eval.evaluators import Evaluator, StrategicEvaluator

__all__ = [
    "GamePhase",
    "EvaluationConfig",
    "EvaluationBreakdown",
    "Evaluator",
    "StrategicEvaluator",
]
