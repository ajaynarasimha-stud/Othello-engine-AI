from __future__ import annotations

import random
import time
from dataclasses import dataclass

from othello.ai.search.composite import CompositeSearchEngine
from othello.ai.search.search_types import SearchConfig
from othello.engine.game_engine import GameEngine, MoveRecord
from othello.engine.move_generator import ArrayMoveGenerator, BitboardMoveGenerator
from othello.model.game_result import GameResult
from othello.model.types import BoardRepresentationType, Player, ScoringMode


@dataclass(frozen=True, slots=True)
class RecordedMatch:
    game_index: int
    black_ai_title: str
    white_ai_title: str
    result: GameResult
    duration_ms: float
    black_nodes: int
    white_nodes: int
    black_moves_count: int
    white_moves_count: int
    moves: tuple[MoveRecord, ...]


@dataclass(frozen=True, slots=True)
class MatchSeriesSummary:
    player_a_title: str
    player_b_title: str
    total_games: int
    player_a_wins: int
    player_b_wins: int
    draws: int
    player_a_win_rate_pct: float
    player_b_win_rate_pct: float
    draw_rate_pct: float
    avg_game_duration_ms: float
    avg_plies_per_game: float
    player_a_avg_nodes_per_move: float
    player_b_avg_nodes_per_move: float
    avg_final_abs_disc_margin: float
    matches: tuple[RecordedMatch, ...]


class MatchSimulator:
    """
    Runs AI-vs-AI match series and collects win/draw rates, game duration,
    search node averages, and full inspectable game transcripts.
    """

    @staticmethod
    def run_series(
        player_a_config: SearchConfig,
        player_b_config: SearchConfig,
        num_games: int = 6,
        random_opening_plies: int = 2,
        swap_colors_halfway: bool = True,
        scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    ) -> MatchSeriesSummary:
        if not (1 <= num_games <= 200):
            raise ValueError("num_games must be between 1 and 200")

        a_wins = 0
        b_wins = 0
        draws = 0
        total_duration = 0.0
        total_plies = 0
        a_nodes_total = 0
        a_moves_total = 0
        b_nodes_total = 0
        b_moves_total = 0
        abs_margin_total = 0

        matches: list[RecordedMatch] = []
        rng = random.Random(987654321)

        for g in range(num_games):
            a_is_black = (not swap_colors_halfway) or (g % 2 == 0)
            black_cfg = player_a_config if a_is_black else player_b_config
            white_cfg = player_b_config if a_is_black else player_a_config

            rec = MatchSimulator.play_single_match(
                g + 1, black_cfg, white_cfg, random_opening_plies, rng, scoring_mode
            )
            matches.append(rec)

            total_duration += rec.duration_ms
            total_plies += len(rec.moves)
            abs_margin_total += abs(rec.result.effective_score_difference)

            if a_is_black:
                a_nodes_total += rec.black_nodes
                a_moves_total += rec.black_moves_count
                b_nodes_total += rec.white_nodes
                b_moves_total += rec.white_moves_count
                if rec.result.draw:
                    draws += 1
                elif rec.result.winner is Player.BLACK:
                    a_wins += 1
                else:
                    b_wins += 1
            else:
                b_nodes_total += rec.black_nodes
                b_moves_total += rec.black_moves_count
                a_nodes_total += rec.white_nodes
                a_moves_total += rec.white_moves_count
                if rec.result.draw:
                    draws += 1
                elif rec.result.winner is Player.WHITE:
                    a_wins += 1
                else:
                    b_wins += 1

        return MatchSeriesSummary(
            player_a_title=player_a_config.algorithm.title,
            player_b_title=player_b_config.algorithm.title,
            total_games=num_games,
            player_a_wins=a_wins,
            player_b_wins=b_wins,
            draws=draws,
            player_a_win_rate_pct=(100.0 * a_wins) / num_games,
            player_b_win_rate_pct=(100.0 * b_wins) / num_games,
            draw_rate_pct=(100.0 * draws) / num_games,
            avg_game_duration_ms=total_duration / num_games,
            avg_plies_per_game=total_plies / num_games,
            player_a_avg_nodes_per_move=(
                a_nodes_total / a_moves_total if a_moves_total > 0 else 0.0
            ),
            player_b_avg_nodes_per_move=(
                b_nodes_total / b_moves_total if b_moves_total > 0 else 0.0
            ),
            avg_final_abs_disc_margin=abs_margin_total / num_games,
            matches=tuple(matches),
        )

    @staticmethod
    def play_single_match(
        game_index: int,
        black_config: SearchConfig,
        white_config: SearchConfig,
        random_opening_plies: int,
        rng: random.Random,
        scoring_mode: ScoringMode,
    ) -> RecordedMatch:
        engine = GameEngine(BitboardMoveGenerator())
        state = engine.create_initial_game(BoardRepresentationType.BITBOARD, scoring_mode)

        black_search = CompositeSearchEngine()
        white_search = CompositeSearchEngine()

        black_nodes = 0
        white_nodes = 0
        black_moves = 0
        white_moves = 0

        start_ns = time.perf_counter_ns()
        ply = 0

        while not state.game_over:
            cur = state.current_player
            if engine.must_pass(state):
                state = engine.pass_turn(state, "Forced pass")
                ply += 1
                continue

            if ply < random_opening_plies:
                legal = engine.get_legal_moves(state.board, cur)
                open_mv = rng.choice(legal)
                state = engine.play_move(state, open_mv, "Random opening diversification")
                ply += 1
                continue

            cfg = (black_config if cur is Player.BLACK else white_config).with_updates(
                scoring_mode=scoring_mode
            )
            se = black_search if cur is Player.BLACK else white_search

            res = se.search(state.board, cur, engine.move_generator, cfg)
            if cur is Player.BLACK:
                black_nodes += res.nodes_explored
                black_moves += 1
            else:
                white_nodes += res.nodes_explored
                white_moves += 1

            state = engine.play_move(state, res.selected_move, res.summary_line())
            ply += 1

        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return RecordedMatch(
            game_index=game_index,
            black_ai_title=black_config.algorithm.title,
            white_ai_title=white_config.algorithm.title,
            result=state.result(),
            duration_ms=duration_ms,
            black_nodes=black_nodes,
            white_nodes=white_nodes,
            black_moves_count=black_moves,
            white_moves_count=white_moves,
            moves=state.history,
        )
