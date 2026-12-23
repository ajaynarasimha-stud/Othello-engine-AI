from __future__ import annotations

import argparse
import webbrowser

from othello.ai.benchmark_runner import BenchmarkRunner
from othello.controller import GameController
from othello.engine import BitboardMoveGenerator, GameEngine
from othello.model import Move, ScoringMode
from othello.web import OthelloWebServer


def run_cli_benchmark() -> None:
    engine = GameEngine(BitboardMoveGenerator())
    state = engine.create_initial_game()
    state = engine.play_move(state, Move.from_algebraic("C4"))
    state = engine.play_move(state, Move.from_algebraic("C3"))
    state = engine.play_move(state, Move.from_algebraic("D3"))

    print("4-Algorithm Comparison (Depth 4):")
    print(state.board.to_ascii_board())
    for e in BenchmarkRunner.compare_all_algorithms(
        state.board,
        state.current_player,
        fixed_depth=4,
        probcut_margin=160,
        scoring_mode=ScoringMode.STANDARD_DISC_COUNT,
    ):
        print(
            f"{e.stage}. {e.title:<24} | Move={e.selected_move:<4} | "
            f"Nodes={e.nodes_explored:7d} | AB_Cuts={e.alpha_beta_cutoffs:5d} | "
            f"ProbCuts={e.probcut_prunes:4d} | {e.time_ms:6.2f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Othello Game Engine & Classical AI Lab (Python)"
    )
    parser.add_argument("--port", type=int, default=8080, help="Preferred HTTP port")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a 4-algorithm CLI comparison benchmark and exit",
    )
    args = parser.parse_args()

    if args.benchmark:
        run_cli_benchmark()
        return

    controller = GameController()
    server = OthelloWebServer(controller)
    port = server.start(args.port, background=False)
    url = f"http://localhost:{port}"

    print("=" * 60)
    print("  Othello Game Engine & Classical AI Lab (Python)")
    print(f"  Server listening at: {url}")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Othello server...")
        server.stop()


if __name__ == "__main__":
    main()
