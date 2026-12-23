from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GamePhase(Enum):
    OPENING = "Opening (45-60 empty)"
    MIDGAME = "Midgame (17-44 empty)"
    ENDGAME = "Endgame (0-16 empty)"

    @classmethod
    def from_empty_count(cls, empty_count: int) -> GamePhase:
        if empty_count > 44:
            return cls.OPENING
        if empty_count > 16:
            return cls.MIDGAME
        return cls.ENDGAME


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Configurable strategic evaluation weights across game phases."""

    name: str
    corner_weight: int
    corner_adjacent_weight: int
    mobility_opening_weight: int
    mobility_midgame_weight: int
    mobility_endgame_weight: int
    stability_weight: int
    frontier_opening_weight: int
    frontier_midgame_weight: int
    frontier_endgame_weight: int
    edge_stability_weight: int
    parity_weight: int
    disc_opening_weight: int
    disc_midgame_weight: int
    disc_endgame_weight: int
    positional_weight: int

    @classmethod
    def default_balanced(cls) -> EvaluationConfig:
        return cls(
            name="Balanced Grandmaster",
            corner_weight=800,
            corner_adjacent_weight=380,
            mobility_opening_weight=160,
            mobility_midgame_weight=130,
            mobility_endgame_weight=60,
            stability_weight=260,
            frontier_opening_weight=110,
            frontier_midgame_weight=95,
            frontier_endgame_weight=35,
            edge_stability_weight=110,
            parity_weight=85,
            disc_opening_weight=-15,
            disc_midgame_weight=25,
            disc_endgame_weight=180,
            positional_weight=12,
        )

    @classmethod
    def mobility_focused(cls) -> EvaluationConfig:
        return cls(
            name="Mobility & Tempo Specialist",
            corner_weight=750,
            corner_adjacent_weight=400,
            mobility_opening_weight=230,
            mobility_midgame_weight=210,
            mobility_endgame_weight=90,
            stability_weight=220,
            frontier_opening_weight=150,
            frontier_midgame_weight=140,
            frontier_endgame_weight=50,
            edge_stability_weight=90,
            parity_weight=100,
            disc_opening_weight=-30,
            disc_midgame_weight=10,
            disc_endgame_weight=160,
            positional_weight=8,
        )

    @classmethod
    def positional_heavy(cls) -> EvaluationConfig:
        return cls(
            name="Corner & Stability Fortress",
            corner_weight=1000,
            corner_adjacent_weight=480,
            mobility_opening_weight=110,
            mobility_midgame_weight=100,
            mobility_endgame_weight=50,
            stability_weight=350,
            frontier_opening_weight=85,
            frontier_midgame_weight=80,
            frontier_endgame_weight=30,
            edge_stability_weight=180,
            parity_weight=80,
            disc_opening_weight=0,
            disc_midgame_weight=40,
            disc_endgame_weight=220,
            positional_weight=20,
        )

    @classmethod
    def disc_greedy(cls) -> EvaluationConfig:
        return cls(
            name="Material-Heavy Heuristic",
            corner_weight=450,
            corner_adjacent_weight=150,
            mobility_opening_weight=50,
            mobility_midgame_weight=40,
            mobility_endgame_weight=30,
            stability_weight=100,
            frontier_opening_weight=30,
            frontier_midgame_weight=30,
            frontier_endgame_weight=20,
            edge_stability_weight=50,
            parity_weight=40,
            disc_opening_weight=120,
            disc_midgame_weight=180,
            disc_endgame_weight=280,
            positional_weight=5,
        )

    @classmethod
    def all_profiles(cls) -> tuple[EvaluationConfig, ...]:
        return (
            cls.default_balanced(),
            cls.mobility_focused(),
            cls.positional_heavy(),
            cls.disc_greedy(),
        )

    @classmethod
    def resolve(cls, name: str | None) -> EvaluationConfig:
        for prof in cls.all_profiles():
            if prof.name == name:
                return prof
        return cls.default_balanced()

    def mobility_weight(self, phase: GamePhase) -> int:
        if phase is GamePhase.OPENING:
            return self.mobility_opening_weight
        if phase is GamePhase.MIDGAME:
            return self.mobility_midgame_weight
        return self.mobility_endgame_weight

    def frontier_weight(self, phase: GamePhase) -> int:
        if phase is GamePhase.OPENING:
            return self.frontier_opening_weight
        if phase is GamePhase.MIDGAME:
            return self.frontier_midgame_weight
        return self.frontier_endgame_weight

    def disc_weight(self, phase: GamePhase) -> int:
        if phase is GamePhase.OPENING:
            return self.disc_opening_weight
        if phase is GamePhase.MIDGAME:
            return self.disc_midgame_weight
        return self.disc_endgame_weight


@dataclass(frozen=True, slots=True)
class EvaluationBreakdown:
    """Transparent breakdown of all strategic factors contributing to a board score."""

    total_score: int
    terminal: bool
    phase: GamePhase
    empty_squares: int
    corner_score: int
    corner_adjacent_score: int
    mobility_score: int
    stability_score: int
    frontier_score: int
    edge_score: int
    parity_score: int
    disc_count_score: int
    positional_score: int
    own_corners: int
    opp_corners: int
    own_mobility: int
    opp_mobility: int
    own_stable_discs: int
    opp_stable_discs: int
    own_frontier_discs: int
    opp_frontier_discs: int

    @classmethod
    def terminal_result(
        cls, total_score: int, empty_squares: int, own_discs: int, opp_discs: int
    ) -> EvaluationBreakdown:
        return cls(
            total_score=total_score,
            terminal=True,
            phase=GamePhase.from_empty_count(empty_squares),
            empty_squares=empty_squares,
            corner_score=0,
            corner_adjacent_score=0,
            mobility_score=0,
            stability_score=0,
            frontier_score=0,
            edge_score=0,
            parity_score=0,
            disc_count_score=own_discs - opp_discs,
            positional_score=0,
            own_corners=0,
            opp_corners=0,
            own_mobility=0,
            opp_mobility=0,
            own_stable_discs=0,
            opp_stable_discs=0,
            own_frontier_discs=0,
            opp_frontier_discs=0,
        )
