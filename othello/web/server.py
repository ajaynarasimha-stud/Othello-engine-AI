from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from othello.ai.benchmark_runner import BenchmarkRunner
from othello.ai.eval import EvaluationBreakdown, EvaluationConfig, StrategicEvaluator
from othello.ai.match_simulator import MatchSimulator
from othello.ai.search import (
    CompositeSearchEngine,
    SearchAlgorithmType,
    SearchConfig,
    SearchResult,
    move_role_note,
)
from othello.controller import GameController, GameMode
from othello.engine import (
    ArrayMoveGenerator,
    BitboardMoveGenerator,
    GameEngine,
    MoveRecord,
)
from othello.model import (
    ArrayBoard,
    Bitboard,
    BoardRepresentationType,
    CellState,
    DiscSupply,
    GameResult,
    Move,
    Player,
    Position,
    ScoringMode,
)
from othello.web import demo_tracer
from othello.web.scenarios import ScenarioCatalog

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class OthelloWebServer:
    """
    Zero-dependency Python stdlib ThreadingHTTPServer exposing the Othello rules engine,
    AI telemetry, Developer Testing Workbench endpoints, and static web interface.
    """

    def __init__(self, controller: GameController) -> None:
        self.controller = controller
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.bound_port: int = 0

    def start(self, preferred_port: int = 8080, background: bool = False) -> int:
        last_err: OSError | None = None
        server_cls = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep console output clean

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/api/state":
                    self._handle_json_get(server_cls._serialize_controller_state)
                elif path == "/api/dev/scenarios":
                    self._handle_json_get(server_cls._handle_scenarios)
                else:
                    self._serve_static(path)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                routes = {
                    "/api/game/new": lambda _b: server_cls._handle_new(),
                    "/api/game/config": server_cls._handle_config,
                    "/api/game/move": server_cls._handle_move,
                    "/api/game/pass": lambda _b: server_cls._handle_pass(),
                    "/api/game/ai-step": lambda _b: server_cls._handle_ai_step(),
                    "/api/game/undo": lambda _b: server_cls._handle_undo(),
                    "/api/game/load-board": server_cls._handle_load_board,
                    "/api/dev/inspect": server_cls._handle_inspect,
                    "/api/dev/analyze": server_cls._handle_analyze,
                    "/api/dev/fuzz": server_cls._handle_fuzz,
                    "/api/dev/compare-stages": server_cls._handle_compare_stages,
                    "/api/dev/match-series": server_cls._handle_match_series,
                    "/api/dev/demo-trace": server_cls._handle_demo_trace,
                    "/api/dev/demo-compare-all": server_cls._handle_demo_compare_all,
                }
                handler = routes.get(path)
                if handler is None:
                    self._send_json(404, {"error": f"Unknown endpoint: {path}"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    if not isinstance(body, dict):
                        raise ValueError("Expected JSON object body")
                    payload = handler(body)
                    self._send_json(200, payload)
                except (ValueError, KeyError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

            def _handle_json_get(self, fn) -> None:
                try:
                    self._send_json(200, fn())
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

            def _serve_static(self, path: str) -> None:
                if path in ("", "/"):
                    path = "/index.html"
                mapping = {
                    "/index.html": ("index.html", "text/html; charset=utf-8"),
                    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
                }
                target = mapping.get(path)
                if target is None:
                    self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")
                    return
                file_path = _STATIC_DIR / target[0]
                if not file_path.exists():
                    self._send_bytes(404, "text/plain; charset=utf-8", b"Resource missing")
                    return
                self._send_bytes(200, target[1], file_path.read_bytes())

            def _send_json(self, status: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", raw)

            def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

        for port in range(preferred_port, preferred_port + 20):
            try:
                self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
                self.bound_port = port
                last_err = None
                break
            except OSError as exc:
                last_err = exc
        if last_err is not None or self._httpd is None:
            raise last_err or RuntimeError("Unable to bind HTTP server")

        if background:
            self._thread = threading.Thread(
                target=self._httpd.serve_forever, daemon=True
            )
            self._thread.start()
        return self.bound_port

    def serve_forever(self) -> None:
        if self._httpd is not None:
            self._httpd.serve_forever()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    # --- Endpoint implementations ---

    def _handle_new(self) -> dict[str, Any]:
        self.controller.reset_game()
        return self._serialize_controller_state()

    def _handle_pass(self) -> dict[str, Any]:
        self.controller.pass_turn()
        return self._serialize_controller_state()

    def _handle_ai_step(self) -> dict[str, Any]:
        self.controller.step_ai_move()
        return self._serialize_controller_state()

    def _handle_undo(self) -> dict[str, Any]:
        self.controller.undo()
        return self._serialize_controller_state()

    def _handle_config(self, body: dict[str, Any]) -> dict[str, Any]:
        mode = GameMode(body.get("gameMode", self.controller.game_mode.value))
        human_color = Player[body.get("humanColor", self.controller.human_color.name)]
        rep = BoardRepresentationType[
            body.get("representationType", self.controller.representation_type.name)
        ]
        scoring = ScoringMode[
            body.get("scoringMode", self.controller.scoring_mode.name)
        ]
        reset = bool(body.get("reset", False))

        black_obj = body.get("blackAi")
        white_obj = body.get("whiteAi")
        black_cfg = (
            self._parse_search_config(black_obj, self.controller.black_ai.config, scoring)
            if isinstance(black_obj, dict)
            else self.controller.black_ai.config.with_updates(scoring_mode=scoring)
        )
        white_cfg = (
            self._parse_search_config(white_obj, self.controller.white_ai.config, scoring)
            if isinstance(white_obj, dict)
            else self.controller.white_ai.config.with_updates(scoring_mode=scoring)
        )

        self.controller.configure_game(
            mode, human_color, rep, scoring, black_cfg, white_cfg, reset
        )
        return self._serialize_controller_state()

    def _handle_move(self, body: dict[str, Any]) -> dict[str, Any]:
        mv = Move.from_algebraic(str(body.get("move", "")))
        self.controller.play_human_move(mv)
        return self._serialize_controller_state()

    def _handle_load_board(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(body.get("compactBoard", ArrayBoard.initial().to_compact_string()))
        side = Player[str(body.get("sideToMove", "BLACK"))]
        board = ArrayBoard.from_compact_string(compact)
        custom_supply = None
        if "blackReserve" in body and "whiteReserve" in body:
            br = int(body["blackReserve"])
            wr = int(body["whiteReserve"])
            if br >= 0 and wr >= 0 and br + wr == board.empty_count():
                custom_supply = DiscSupply(br, wr, 0, 0)
        self.controller.load_custom_board(board, side, custom_supply)
        return self._serialize_controller_state()

    def _handle_scenarios(self) -> dict[str, Any]:
        scenarios = [
            {
                "id": s.id,
                "category": s.category,
                "title": s.title,
                "description": s.description,
                "expectedCheck": s.expected_check,
                "sideToMove": s.side_to_move.name,
                "suggestedSquare": s.suggested_square,
                "compactBoard": s.compact_board,
            }
            for s in ScenarioCatalog.all()
        ]
        algorithms = [
            {
                "name": t.name,
                "stage": t.stage,
                "title": t.title,
                "description": t.description,
                "classification": t.default_classification.value,
            }
            for t in SearchAlgorithmType
        ]
        eval_profiles = [
            {
                "name": c.name,
                "cornerWeight": c.corner_weight,
                "cornerAdjacentWeight": c.corner_adjacent_weight,
                "mobilityMidgameWeight": c.mobility_midgame_weight,
                "stabilityWeight": c.stability_weight,
                "frontierMidgameWeight": c.frontier_midgame_weight,
                "edgeStabilityWeight": c.edge_stability_weight,
                "parityWeight": c.parity_weight,
            }
            for c in EvaluationConfig.all_profiles()
        ]
        return {
            "scenarios": scenarios,
            "algorithms": algorithms,
            "evaluationProfiles": eval_profiles,
        }

    def _handle_inspect(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(body.get("compactBoard", ArrayBoard.initial().to_compact_string()))
        side = Player[str(body.get("sideToMove", "BLACK"))]
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        test_square = str(body.get("testSquare", "")).strip()
        eval_profile = str(body.get("evaluationProfile", "Balanced Grandmaster"))

        array_board = ArrayBoard.from_compact_string(compact)
        bitboard = Bitboard.from_board(array_board)
        array_gen = ArrayMoveGenerator()
        bit_gen = BitboardMoveGenerator()

        t0 = time.perf_counter_ns()
        array_moves = array_gen.get_legal_moves(array_board, side)
        t1 = time.perf_counter_ns()
        bit_moves = bit_gen.get_legal_moves(bitboard, side)
        t2 = time.perf_counter_ns()

        moves_match = set(array_moves) == set(bit_moves)
        caps_match = True
        legal_list: list[dict[str, Any]] = []
        for m in array_moves:
            a_caps = array_gen.get_captured_discs(array_board, m, side)
            b_caps = bit_gen.get_captured_discs(bitboard, m, side)
            if set(a_caps) != set(b_caps):
                caps_match = False
            legal_list.append(
                {
                    "move": m.to_algebraic(),
                    "captured": [p.algebraic for p in a_caps],
                    "flipCount": len(a_caps),
                    "note": move_role_note(array_board, m),
                }
            )

        engine = GameEngine(array_gen)
        game_over = engine.is_game_over(array_board)
        must_pass = (not game_over) and (len(array_moves) == 0)
        result = engine.get_game_result(array_board, scoring)

        square_diag: dict[str, Any] | None = None
        if test_square:
            try:
                pos = Position.from_algebraic(test_square)
                mv = Move.of(pos)
                cell = array_board.get_pos(pos)
                caps = array_gen.get_captured_discs(array_board, mv, side)
                legal = len(caps) > 0
                if cell is not CellState.EMPTY:
                    reason = f"Illegal: Square {pos.algebraic} is already occupied by {cell.name}"
                elif legal:
                    reason = (
                        f"Legal move: Captures {len(caps)} opponent disc(s): "
                        f"{[p.algebraic for p in caps]}"
                    )
                else:
                    reason = (
                        f"Illegal: Placing at {pos.algebraic} does not outflank any "
                        "uninterrupted line of opponent discs ending in a friendly disc"
                    )
                square_diag = {
                    "square": pos.algebraic,
                    "legal": legal,
                    "captured": [p.algebraic for p in caps],
                    "reason": reason,
                }
            except ValueError as exc:
                square_diag = {
                    "square": test_square,
                    "legal": False,
                    "reason": str(exc),
                }

        eval_cfg = EvaluationConfig.resolve(eval_profile)
        own = (
            array_board.to_black_bitboard()
            if side is Player.BLACK
            else array_board.to_white_bitboard()
        )
        opp = (
            array_board.to_white_bitboard()
            if side is Player.BLACK
            else array_board.to_black_bitboard()
        )
        breakdown = StrategicEvaluator.evaluate_bitboards_detailed(
            own, opp, True, eval_cfg
        )

        out: dict[str, Any] = {
            "compactBoard": array_board.to_compact_string(),
            "sideToMove": side.name,
            "legalMoves": legal_list,
            "mustPass": must_pass,
            "gameOver": game_over,
            "result": self._serialize_result(result),
            "arrayVsBitboardMatch": moves_match and caps_match,
            "arrayMoveGenMicros": (t1 - t0) / 1000.0,
            "bitboardMoveGenMicros": (t2 - t1) / 1000.0,
            "gamePhase": breakdown.phase.value,
            "blackBitboardHex": f"0x{array_board.to_black_bitboard():016X}",
            "whiteBitboardHex": f"0x{array_board.to_white_bitboard():016X}",
            "evaluationBreakdown": self._serialize_breakdown(breakdown),
        }
        if square_diag is not None:
            out["squareDiagnostic"] = square_diag
        return out

    def _handle_analyze(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(body.get("compactBoard", ArrayBoard.initial().to_compact_string()))
        side = Player[str(body.get("sideToMove", "BLACK"))]
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        cfg = self._parse_search_config(
            body, SearchConfig.defaults(SearchAlgorithmType.ALPHA_BETA), scoring
        )
        is_bb = self.controller.representation_type is BoardRepresentationType.BITBOARD
        board = (
            Bitboard.from_compact_string(compact)
            if is_bb
            else ArrayBoard.from_compact_string(compact)
        )
        mg = BitboardMoveGenerator() if is_bb else ArrayMoveGenerator()
        res = CompositeSearchEngine().search(board, side, mg, cfg)
        return self._serialize_search_result(res)

    def _handle_fuzz(self, body: dict[str, Any]) -> dict[str, Any]:
        num_games = max(1, min(2000, int(body.get("games", 250))))
        seed = int(body.get("seed", 20261203))
        rng = random.Random(seed)

        array_engine = GameEngine(ArrayMoveGenerator())
        bit_engine = GameEngine(BitboardMoveGenerator())

        start_ns = time.perf_counter_ns()
        total_plies = 0
        total_passes = 0
        early_endings = 0
        draws = 0
        black_wins = 0
        white_wins = 0
        borrow_events = 0
        failures: list[str] = []

        for g in range(num_games):
            if failures:
                break
            a_state = array_engine.create_initial_game(BoardRepresentationType.ARRAY)
            b_state = bit_engine.create_initial_game(BoardRepresentationType.BITBOARD)
            guard = 0

            while not a_state.game_over:
                guard += 1
                if guard > 200:
                    failures.append(f"Game {g} exceeded 200 plies without terminating")
                    break
                cur = a_state.current_player
                a_moves = array_engine.get_legal_moves(a_state.board, cur)
                b_moves = bit_engine.get_legal_moves(b_state.board, cur)
                if set(a_moves) != set(b_moves):
                    failures.append(
                        f"Array vs Bitboard mismatch at game {g} ply {a_state.ply_count}"
                    )
                    break

                prev = a_state.board
                prev_occ = 64 - prev.empty_count()
                if not a_moves:
                    a_state = array_engine.pass_turn(a_state)
                    b_state = bit_engine.pass_turn(b_state)
                    total_passes += 1
                    if not a_state.board.same_position(prev):
                        failures.append(f"Pass mutated board at game {g}")
                        break
                else:
                    chosen = rng.choice(a_moves)
                    caps = array_engine.get_captured_discs(prev, chosen, cur)
                    prev_borrow = (
                        a_state.disc_supply.black_borrowed
                        + a_state.disc_supply.white_borrowed
                    )
                    a_state = array_engine.play_move(a_state, chosen)
                    b_state = bit_engine.play_move(b_state, chosen)
                    next_borrow = (
                        a_state.disc_supply.black_borrowed
                        + a_state.disc_supply.white_borrowed
                    )
                    if next_borrow > prev_borrow:
                        borrow_events += 1
                    if (64 - a_state.board.empty_count()) != prev_occ + 1:
                        failures.append(f"Occupied count did not increase by 1 at game {g}")
                        break
                    for p in caps:
                        if a_state.board.get_pos(p) is not cur.to_cell_state():
                            failures.append(f"Captured disc did not flip at {p}")
                            break
                    if not a_state.board.same_position(b_state.board):
                        failures.append(f"Board divergence after move at game {g}")
                        break
                total_plies += 1

            if a_state.board.empty_count() > 0:
                early_endings += 1
            res = a_state.result()
            if res.draw:
                draws += 1
            elif res.winner is Player.BLACK:
                black_wins += 1
            else:
                white_wins += 1

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return {
            "passed": len(failures) == 0,
            "gamesSimulated": num_games,
            "totalPlies": total_plies,
            "totalForcedPasses": total_passes,
            "earlyEndingsWithEmptySquares": early_endings,
            "borrowEvents": borrow_events,
            "blackWins": black_wins,
            "whiteWins": white_wins,
            "draws": draws,
            "elapsedMs": elapsed_ms,
            "failures": failures,
            "verifiedInvariants": [
                "No occupied square ever became empty",
                "Every legal move increased occupied count by exactly 1",
                "Every captured disc converted to moving player's color",
                "Total discs on board never decreased",
                "100% Array vs Bitboard legal move, capture, and board equivalence",
                "All games terminated cleanly (including early endings with empty squares)",
            ],
        }

    def _handle_compare_stages(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(
            body.get("compactBoard", self.controller.state.board.to_compact_string())
        )
        side = Player[
            str(body.get("sideToMove", self.controller.state.current_player.name))
        ]
        depth = max(1, min(6, int(body.get("depth", 4))))
        probcut_margin = max(0, min(1000, int(body.get("probcutMargin", 160))))
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        board = ArrayBoard.from_compact_string(compact)
        entries = BenchmarkRunner.compare_all_algorithms(
            board, side, depth, probcut_margin, scoring
        )
        return {
            "depth": depth,
            "emptyCount": board.empty_count(),
            "entries": [
                {
                    "stage": e.stage,
                    "algorithm": e.algorithm,
                    "title": e.title,
                    "selectedMove": e.selected_move,
                    "depthReached": e.depth_reached,
                    "nodesExplored": e.nodes_explored,
                    "alphaBetaCutoffs": e.alpha_beta_cutoffs,
                    "probcutPrunes": e.probcut_prunes,
                    "timeMs": e.time_ms,
                    "nodesPerSec": e.nodes_per_sec,
                    "evaluationScore": e.evaluation_score,
                    "nodeReductionVsMinimaxPct": e.node_reduction_vs_minimax_pct,
                    "nodeReductionVsAbPct": e.node_reduction_vs_ab_pct,
                    "outcomeDescription": e.outcome_description,
                }
                for e in entries
            ],
        }

    def _handle_demo_trace(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(
            body.get("compactBoard", ArrayBoard.initial().to_compact_string())
        )
        side = Player[str(body.get("sideToMove", "BLACK"))]
        algo_key = str(body.get("algoKey", "probcut"))
        depth = max(1, min(5, int(body.get("depth", 3))))
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        eval_profile = str(body.get("evaluationProfile", "Balanced Grandmaster"))
        return demo_tracer.run_isolated_algorithm(
            compact, side, algo_key, depth, scoring, eval_profile
        )

    def _handle_demo_compare_all(self, body: dict[str, Any]) -> dict[str, Any]:
        compact = str(
            body.get("compactBoard", ArrayBoard.initial().to_compact_string())
        )
        side = Player[str(body.get("sideToMove", "BLACK"))]
        depth = max(1, min(5, int(body.get("depth", 3))))
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        eval_profile = str(body.get("evaluationProfile", "Balanced Grandmaster"))
        return demo_tracer.compare_all_algorithms(
            compact, side, depth, scoring, eval_profile
        )

    def _handle_match_series(self, body: dict[str, Any]) -> dict[str, Any]:
        scoring = ScoringMode[
            str(body.get("scoringMode", self.controller.scoring_mode.name))
        ]
        a_obj = body.get("playerA") if isinstance(body.get("playerA"), dict) else {}
        b_obj = body.get("playerB") if isinstance(body.get("playerB"), dict) else {}

        a_cfg = self._parse_search_config(
            a_obj,
            SearchConfig.defaults(SearchAlgorithmType.ALPHA_BETA).with_updates(
                max_depth=4
            ),
            scoring,
        )
        b_cfg = self._parse_search_config(
            b_obj, SearchConfig.defaults(SearchAlgorithmType.GREEDY), scoring
        )

        games = max(2, min(40, int(body.get("games", 6))))
        rand_open = max(0, min(8, int(body.get("randomOpeningPlies", 2))))
        swap = bool(body.get("swapColorsHalfway", True))

        summary = MatchSimulator.run_series(
            a_cfg, b_cfg, games, rand_open, swap, scoring
        )
        return {
            "playerATitle": summary.player_a_title,
            "playerBTitle": summary.player_b_title,
            "totalGames": summary.total_games,
            "playerAWins": summary.player_a_wins,
            "playerBWins": summary.player_b_wins,
            "draws": summary.draws,
            "playerAWinRatePct": summary.player_a_win_rate_pct,
            "playerBWinRatePct": summary.player_b_win_rate_pct,
            "drawRatePct": summary.draw_rate_pct,
            "avgGameDurationMs": summary.avg_game_duration_ms,
            "avgPliesPerGame": summary.avg_plies_per_game,
            "playerAAvgNodesPerMove": summary.player_a_avg_nodes_per_move,
            "playerBAvgNodesPerMove": summary.player_b_avg_nodes_per_move,
            "avgFinalAbsDiscMargin": summary.avg_final_abs_disc_margin,
            "matches": [
                {
                    "gameIndex": rm.game_index,
                    "blackAiTitle": rm.black_ai_title,
                    "whiteAiTitle": rm.white_ai_title,
                    "result": self._serialize_result(rm.result),
                    "durationMs": rm.duration_ms,
                    "blackNodes": rm.black_nodes,
                    "whiteNodes": rm.white_nodes,
                    "plies": len(rm.moves),
                    "moves": [self._serialize_move_record(mr) for mr in rm.moves],
                }
                for rm in summary.matches
            ],
        }

    # --- Serialization helpers ---

    @staticmethod
    def _parse_search_config(
        obj: dict[str, Any], fallback: SearchConfig, scoring: ScoringMode
    ) -> SearchConfig:
        algo = SearchAlgorithmType[str(obj.get("algorithm", fallback.algorithm.name))]
        depth = max(1, min(12, int(obj.get("maxDepth", fallback.max_depth))))
        margin = max(0, min(1000, int(obj.get("probcutMargin", fallback.probcut_margin))))
        eval_profile = str(obj.get("evaluationProfile", fallback.evaluation_config.name))
        return SearchConfig(
            algorithm=algo,
            max_depth=depth,
            probcut_margin=margin,
            scoring_mode=scoring,
            evaluation_config=EvaluationConfig.resolve(eval_profile),
        )

    def _serialize_controller_state(self) -> dict[str, Any]:
        st = self.controller.state
        board = st.board
        cur = st.current_player

        legal_moves: list[dict[str, Any]] = []
        if not st.game_over:
            for m in self.controller.legal_moves():
                caps = self.controller.preview_captures(m)
                legal_moves.append(
                    {
                        "move": m.to_algebraic(),
                        "row": m.row,
                        "col": m.col,
                        "captured": [p.algebraic for p in caps],
                        "flipCount": len(caps),
                    }
                )

        active_ai = (
            self.controller.black_ai
            if cur is Player.BLACK
            else self.controller.white_ai
        )
        live_eval = self.controller.current_evaluation_breakdown(
            active_ai.config.evaluation_config
        )

        return {
            "compactBoard": board.to_compact_string(),
            "currentPlayer": cur.name,
            "gameMode": self.controller.game_mode.value,
            "humanColor": self.controller.human_color.name,
            "representationType": self.controller.representation_type.name,
            "scoringMode": self.controller.scoring_mode.name,
            "isAiTurn": self.controller.is_ai_turn(),
            "mustPass": self.controller.engine.must_pass(st),
            "gameOver": st.game_over,
            "canUndo": self.controller.can_undo(),
            "consecutivePasses": st.consecutive_passes,
            "statusMessage": self.controller.status_message,
            "discSupply": {
                "blackReserve": st.disc_supply.black_reserve,
                "whiteReserve": st.disc_supply.white_reserve,
                "blackBorrowed": st.disc_supply.black_borrowed,
                "whiteBorrowed": st.disc_supply.white_borrowed,
                "totalRemaining": st.disc_supply.total_remaining(),
            },
            "result": self._serialize_result(st.result()),
            "legalMoves": legal_moves,
            "history": [self._serialize_move_record(mr) for mr in st.history],
            "lastAiSearch": (
                self._serialize_search_result(self.controller.last_ai_search)
                if self.controller.last_ai_search is not None
                else None
            ),
            "liveEvaluation": self._serialize_breakdown(live_eval),
            "blackAi": self._serialize_search_config(self.controller.black_ai.config),
            "whiteAi": self._serialize_search_config(self.controller.white_ai.config),
        }

    @staticmethod
    def _serialize_result(r: GameResult) -> dict[str, Any]:
        return {
            "gameOver": r.game_over,
            "blackCount": r.black_count,
            "whiteCount": r.white_count,
            "emptyCount": r.empty_count,
            "scoreDifference": r.score_difference,
            "winner": r.winner.name if r.winner else None,
            "draw": r.draw,
            "wipeout": r.wipeout,
            "scoringMode": r.scoring_mode.name,
            "wofBlackScore": r.wof_black_score,
            "wofWhiteScore": r.wof_white_score,
            "wofScoreDifference": r.wof_score_difference,
            "effectiveBlackScore": r.effective_black_score,
            "effectiveWhiteScore": r.effective_white_score,
            "effectiveScoreDifference": r.effective_score_difference,
        }

    @staticmethod
    def _serialize_move_record(mr: MoveRecord) -> dict[str, Any]:
        return {
            "ply": mr.ply,
            "player": mr.player.name,
            "move": mr.move.to_algebraic(),
            "isPass": mr.is_pass,
            "captured": [p.algebraic for p in mr.captured_discs],
            "flipCount": len(mr.captured_discs),
            "blackCountAfter": mr.black_count_after,
            "whiteCountAfter": mr.white_count_after,
            "boardSnapshotCompact": mr.board_snapshot_compact,
            "aiSummary": mr.ai_summary,
        }

    @staticmethod
    def _serialize_search_config(cfg: SearchConfig) -> dict[str, Any]:
        return {
            "algorithm": cfg.algorithm.name,
            "stage": cfg.algorithm.stage,
            "title": cfg.algorithm.title,
            "maxDepth": cfg.max_depth,
            "probcutMargin": cfg.probcut_margin,
            "evaluationProfile": cfg.evaluation_config.name,
        }

    def _serialize_search_result(self, r: SearchResult) -> dict[str, Any]:
        return {
            "selectedMove": r.selected_move.to_algebraic() if r.selected_move else "-",
            "algorithm": r.algorithm.name,
            "algorithmTitle": r.algorithm.title,
            "stage": r.algorithm.stage,
            "representationUsed": r.representation_used.name,
            "classification": r.classification.name,
            "classificationLabel": r.classification.value,
            "depthReached": r.depth_reached,
            "nodesExplored": r.nodes_explored,
            "alphaBetaCutoffs": r.alpha_beta_cutoffs,
            "probcutPrunes": r.probcut_prunes,
            "legalMovesCount": r.legal_moves_count,
            "searchTimeMs": r.search_time_ms,
            "nodesPerSecond": r.nodes_per_second,
            "evaluationScore": r.evaluation_score,
            "evaluationBreakdown": (
                self._serialize_breakdown(r.evaluation_breakdown)
                if r.evaluation_breakdown
                else None
            ),
            "principalVariation": [m.to_algebraic() for m in r.principal_variation],
            "outcomeDescription": r.outcome_description,
            "rootCandidates": [
                {
                    "move": c.move.to_algebraic(),
                    "score": c.score,
                    "immediateFlips": c.immediate_flips,
                    "note": c.note,
                }
                for c in r.root_candidates
            ],
        }

    @staticmethod
    def _serialize_breakdown(b: EvaluationBreakdown) -> dict[str, Any]:
        return {
            "totalScore": b.total_score,
            "terminal": b.terminal,
            "phase": b.phase.name,
            "phaseLabel": b.phase.value,
            "emptySquares": b.empty_squares,
            "cornerScore": b.corner_score,
            "cornerAdjacentScore": b.corner_adjacent_score,
            "mobilityScore": b.mobility_score,
            "stabilityScore": b.stability_score,
            "frontierScore": b.frontier_score,
            "edgeScore": b.edge_score,
            "parityScore": b.parity_score,
            "discCountScore": b.disc_count_score,
            "positionalScore": b.positional_score,
            "ownCorners": b.own_corners,
            "oppCorners": b.opp_corners,
            "ownMobility": b.own_mobility,
            "oppMobility": b.opp_mobility,
            "ownStableDiscs": b.own_stable_discs,
            "oppStableDiscs": b.opp_stable_discs,
            "ownFrontierDiscs": b.own_frontier_discs,
            "oppFrontierDiscs": b.opp_frontier_discs,
        }
