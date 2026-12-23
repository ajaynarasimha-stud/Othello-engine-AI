from __future__ import annotations

import time
from typing import Any

from othello.ai.eval import EvaluationConfig, StrategicEvaluator
from othello.ai.search import (
    CompositeSearchEngine,
    SearchAlgorithmType,
    SearchConfig,
    move_role_note,
)
from othello.engine import ArrayMoveGenerator, MoveGenerator
from othello.model import ArrayBoard, Board, Move, Player, ScoringMode

_INF = 10_000_000
_MAX_TREE_NODES = 70


def _make_tree_node(
    node_id: int,
    parent_id: int | None,
    move_label: str,
    player: str,
    role: str,
    depth: int,
    status: str,
    score: int | None = None,
    alpha: int | None = None,
    beta: int | None = None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "id": node_id,
        "parentId": parent_id,
        "move": move_label,
        "player": player,
        "role": role,
        "depth": depth,
        "status": status,  # "root", "evaluated", "pv", "pruned", "probcut", "pass", "terminal"
        "score": score,
        "alpha": alpha,
        "beta": beta,
        "note": note,
    }


def _mark_pv_path(nodes: list[dict[str, Any]], best_root_move: str | None) -> None:
    if not nodes or not best_root_move:
        return
    nodes[0]["status"] = "root"
    by_parent: dict[int, list[dict[str, Any]]] = {}
    for n in nodes:
        pid = n["parentId"]
        if pid is not None:
            by_parent.setdefault(pid, []).append(n)

    chosen = next(
        (c for c in by_parent.get(0, []) if c["move"] == best_root_move), None
    )
    cur = chosen
    while cur is not None:
        if cur["status"] in ("evaluated", "terminal", "pass"):
            cur["status"] = "pv"
        children = [
            c
            for c in by_parent.get(cur["id"], [])
            if c["status"] in ("evaluated", "terminal", "pass")
            and c["score"] is not None
        ]
        if not children:
            break
        # MAX node chooses highest child score; MIN node chooses lowest child score
        if cur["role"] == "MAX":
            cur = max(children, key=lambda c: c["score"])
        else:
            cur = min(children, key=lambda c: c["score"])


def _traced_lookahead_tree(
    board: Board,
    side_to_move: Player,
    move_generator: MoveGenerator,
    evaluator: StrategicEvaluator,
    max_depth: int,
    use_alpha_beta: bool,
    use_probcut: bool,
    probcut_margin: int = 160,
) -> dict[str, Any]:
    nodes_list: list[dict[str, Any]] = []
    node_counter = 0
    total_visited = 0
    total_ab_cutoffs = 0
    total_probcut_prunes = 0
    probcut_events: list[dict[str, Any]] = []
    root_best_move = "PASS"

    def add_node(
        parent_id: int | None,
        move_label: str,
        player: str,
        role: str,
        depth: int,
        status: str,
        score: int | None = None,
        alpha: int | None = None,
        beta: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        nonlocal node_counter
        node = _make_tree_node(
            node_counter, parent_id, move_label, player, role, depth, status, score, alpha, beta, note
        )
        node_counter += 1
        nodes_list.append(node)
        return node

    root_node = add_node(
        None,
        "ROOT",
        side_to_move.name,
        "MAX",
        0,
        "root",
        note=f"{side_to_move.display_name} (MAX) to move",
    )

    def shallow_probe(
        cur_board: Board,
        cur_player: Player,
        depth_rem: int,
        maximizing: bool,
        alpha: int,
        beta: int,
        prev_passed: bool,
    ) -> int:
        nonlocal total_visited, total_ab_cutoffs
        total_visited += 1
        if depth_rem <= 0 or cur_board.is_full():
            return evaluator.evaluate(cur_board, side_to_move, cur_player)
        legal = move_generator.get_legal_moves(cur_board, cur_player)
        if not legal:
            if prev_passed or not move_generator.has_legal_moves(
                cur_board, cur_player.opponent()
            ):
                return evaluator.evaluate(cur_board, side_to_move, cur_player)
            return shallow_probe(
                cur_board,
                cur_player.opponent(),
                depth_rem,
                not maximizing,
                alpha,
                beta,
                True,
            )
        best = -_INF if maximizing else _INF
        for mv in legal:
            nxt = move_generator.apply_move(cur_board, mv, cur_player)
            sc = shallow_probe(
                nxt, cur_player.opponent(), depth_rem - 1, not maximizing, alpha, beta, False
            )
            if maximizing:
                if sc > best:
                    best = sc
                if sc > alpha:
                    alpha = sc
                if alpha >= beta:
                    total_ab_cutoffs += 1
                    break
            else:
                if sc < best:
                    best = sc
                if sc < beta:
                    beta = sc
                if alpha >= beta:
                    total_ab_cutoffs += 1
                    break
        return best

    def rec(
        cur_board: Board,
        cur_player: Player,
        depth_rem: int,
        ply: int,
        maximizing: bool,
        alpha: int,
        beta: int,
        prev_passed: bool,
        parent_node: dict[str, Any] | None,
        incoming_move: str,
    ) -> int:
        nonlocal total_visited, total_ab_cutoffs, total_probcut_prunes, root_best_move
        total_visited += 1
        role = "MAX" if maximizing else "MIN"

        vis_node: dict[str, Any] | None = None
        if parent_node is None:
            vis_node = root_node
        elif len(nodes_list) < _MAX_TREE_NODES or ply == 1:
            vis_node = add_node(
                parent_node["id"],
                incoming_move,
                cur_player.name,
                role,
                ply,
                "evaluated",
                alpha=alpha if use_alpha_beta else None,
                beta=beta if use_alpha_beta else None,
            )

        if depth_rem <= 0 or cur_board.is_full():
            sc = evaluator.evaluate(cur_board, side_to_move, cur_player)
            if vis_node is not None:
                vis_node["score"] = sc
                vis_node["note"] = f"Leaf eval ({side_to_move.display_name} view)"
            return sc

        legal = move_generator.get_legal_moves(cur_board, cur_player)
        if not legal:
            if prev_passed or not move_generator.has_legal_moves(
                cur_board, cur_player.opponent()
            ):
                sc = evaluator.evaluate(cur_board, side_to_move, cur_player)
                if vis_node is not None:
                    vis_node["score"] = sc
                    vis_node["status"] = "terminal"
                    vis_node["note"] = "Double-pass terminal"
                return sc

            sc = rec(
                cur_board,
                cur_player.opponent(),
                depth_rem,
                ply + 1,
                not maximizing,
                alpha,
                beta,
                True,
                vis_node,
                "PASS",
            )
            if vis_node is not None:
                vis_node["score"] = sc
                if vis_node is not root_node:
                    vis_node["status"] = "pass"
                    vis_node["note"] = "Forced PASS"
            return sc

        if use_probcut and ply > 0 and depth_rem >= 2:
            sd = 1 if depth_rem <= 3 else 2
            if beta < _INF // 2:
                bbound = beta + probcut_margin
                sc = shallow_probe(
                    cur_board, cur_player, sd, maximizing, bbound - 1, bbound, prev_passed
                )
                if sc >= bbound:
                    total_probcut_prunes += 1
                    if len(probcut_events) < 8:
                        probcut_events.append(
                            {
                                "move": incoming_move,
                                "ply": ply,
                                "shallowDepth": sd,
                                "shallowScore": sc,
                                "threshold": bbound,
                                "cutType": "BETA (Fail-High)",
                                "returned": beta,
                            }
                        )
                    if vis_node is not None:
                        vis_node["score"] = beta
                        vis_node["status"] = "probcut"
                        vis_node["note"] = (
                            f"ProbCut BETA prune: d{sd} score {sc} >= {bbound}"
                        )
                    return beta
            if alpha > -(_INF // 2):
                abound = alpha - probcut_margin
                sc = shallow_probe(
                    cur_board, cur_player, sd, maximizing, abound, abound + 1, prev_passed
                )
                if sc <= abound:
                    total_probcut_prunes += 1
                    if len(probcut_events) < 8:
                        probcut_events.append(
                            {
                                "move": incoming_move,
                                "ply": ply,
                                "shallowDepth": sd,
                                "shallowScore": sc,
                                "threshold": abound,
                                "cutType": "ALPHA (Fail-Low)",
                                "returned": alpha,
                            }
                        )
                    if vis_node is not None:
                        vis_node["score"] = alpha
                        vis_node["status"] = "probcut"
                        vis_node["note"] = (
                            f"ProbCut ALPHA prune: d{sd} score {sc} <= {abound}"
                        )
                    return alpha

        best_score = -_INF if maximizing else _INF
        best_move = legal[0]
        pruned_rest = False

        for mv in legal:
            if pruned_rest:
                if vis_node is not None and (len(nodes_list) < _MAX_TREE_NODES or ply == 0):
                    add_node(
                        vis_node["id"],
                        mv.to_algebraic(),
                        cur_player.opponent().name,
                        "MIN" if maximizing else "MAX",
                        ply + 1,
                        "pruned",
                        alpha=alpha,
                        beta=beta,
                        note=f"Alpha-Beta pruned (alpha={alpha} >= beta={beta})",
                    )
                continue

            nxt_board = move_generator.apply_move(cur_board, mv, cur_player)
            sc = rec(
                nxt_board,
                cur_player.opponent(),
                depth_rem - 1,
                ply + 1,
                not maximizing,
                alpha,
                beta,
                False,
                vis_node,
                mv.to_algebraic(),
            )
            if maximizing:
                if sc > best_score:
                    best_score = sc
                    best_move = mv
                if use_alpha_beta:
                    if sc > alpha:
                        alpha = sc
                    if alpha >= beta:
                        total_ab_cutoffs += 1
                        pruned_rest = True
            else:
                if sc < best_score:
                    best_score = sc
                    best_move = mv
                if use_alpha_beta:
                    if sc < beta:
                        beta = sc
                    if alpha >= beta:
                        total_ab_cutoffs += 1
                        pruned_rest = True

        if ply == 0:
            root_best_move = best_move.to_algebraic()

        if vis_node is not None:
            vis_node["score"] = best_score
            if vis_node is root_node:
                vis_node["note"] = f"Best: {best_move.to_algebraic()} ({best_score:+d})"
        return best_score

    root_score = rec(board, side_to_move, max_depth, 0, True, -_INF, _INF, False, None, "ROOT")
    _mark_pv_path(nodes_list, root_best_move)

    return {
        "bestMove": root_best_move,
        "score": root_score,
        "nodesVisited": total_visited,
        "cutoffs": total_ab_cutoffs,
        "probcutPrunes": total_probcut_prunes,
        "probcutEvents": probcut_events,
        "treeNodes": nodes_list,
        "treeTruncated": total_visited > len(nodes_list),
    }


def run_isolated_algorithm(
    compact_board: str,
    side_to_move: Player,
    algo_key: str,
    depth: int = 3,
    scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    eval_profile: str = "Balanced Grandmaster",
) -> dict[str, Any]:
    """
    Runs one of the 4 core algorithms (Greedy, Minimax, Alpha-Beta Pruning, ProbCut)
    and returns its chosen move, tree visualization, and educational breakdown.
    """
    board = ArrayBoard.from_compact_string(compact_board)
    gen = ArrayMoveGenerator()
    eval_cfg = EvaluationConfig.resolve(eval_profile)
    strategic_eval = StrategicEvaluator(eval_cfg)
    legal = gen.get_legal_moves(board, side_to_move)
    vis_depth = max(1, min(5, depth))

    start_ns = time.perf_counter_ns()

    if not legal:
        return {
            "algoKey": algo_key,
            "title": algo_key,
            "selectedMove": "PASS",
            "score": 0,
            "nodesExplored": 1,
            "cutoffs": 0,
            "probcutPrunes": 0,
            "timeMs": (time.perf_counter_ns() - start_ns) / 1_000_000.0,
            "explanation": f"{side_to_move.display_name} has 0 legal moves and must PASS.",
            "tree": None,
            "visualType": "pass",
            "visualData": {},
        }

    if algo_key == "greedy":
        rows = []
        best_m = legal[0]
        best_flips = -1
        for m in legal:
            flips = len(gen.get_captured_discs(board, m, side_to_move))
            note = move_role_note(board, m)
            rows.append({"move": m.to_algebraic(), "flips": flips, "note": note})
            if flips > best_flips:
                best_flips = flips
                best_m = m
        rows.sort(key=lambda r: r["flips"], reverse=True)
        return {
            "algoKey": algo_key,
            "title": "1. Greedy (Immediate Flips, 1-Ply)",
            "selectedMove": best_m.to_algebraic(),
            "score": best_flips,
            "nodesExplored": len(legal),
            "cutoffs": 0,
            "probcutPrunes": 0,
            "timeMs": (time.perf_counter_ns() - start_ns) / 1_000_000.0,
            "explanation": (
                f"Looks 1 move ahead and picks {best_m.to_algebraic()} because it flips "
                f"{best_flips} opponent disc(s) right now, ignoring the opponent's reply."
            ),
            "tree": None,
            "visualType": "greedy",
            "visualData": {"candidates": rows},
        }

    if algo_key == "minimax":
        mm_depth = min(vis_depth, 4)
        traced = _traced_lookahead_tree(
            board, side_to_move, gen, strategic_eval, mm_depth, False, False
        )
        return {
            "algoKey": algo_key,
            "title": f"2. Minimax (Exhaustive Lookahead, Depth {mm_depth})",
            "selectedMove": traced["bestMove"],
            "score": traced["score"],
            "nodesExplored": traced["nodesVisited"],
            "cutoffs": 0,
            "probcutPrunes": 0,
            "timeMs": (time.perf_counter_ns() - start_ns) / 1_000_000.0,
            "explanation": (
                f"Explores EVERY branch down to depth {mm_depth} ({traced['nodesVisited']:,} nodes, 0 pruning). "
                f"MAX nodes (our turn) choose the highest score; MIN nodes (opponent) choose the lowest score."
            ),
            "tree": traced,
            "visualType": "minimax",
            "visualData": {"depth": mm_depth},
        }

    if algo_key == "alpha_beta":
        ab = _traced_lookahead_tree(
            board, side_to_move, gen, strategic_eval, vis_depth, True, False
        )
        mm_depth = min(vis_depth, 4)
        mm_res = CompositeSearchEngine().search(
            board,
            side_to_move,
            gen,
            SearchConfig.fixed_depth(SearchAlgorithmType.MINIMAX, mm_depth).with_updates(
                evaluation_config=eval_cfg, scoring_mode=scoring_mode
            ),
        )
        pct = (
            100.0 * (1.0 - (ab["nodesVisited"] / max(1, mm_res.nodes_explored)))
            if mm_depth == vis_depth
            else 0.0
        )
        return {
            "algoKey": algo_key,
            "title": f"3. Alpha-Beta Pruning (Depth {vis_depth})",
            "selectedMove": ab["bestMove"],
            "score": ab["score"],
            "nodesExplored": ab["nodesVisited"],
            "cutoffs": ab["cutoffs"],
            "probcutPrunes": 0,
            "timeMs": (time.perf_counter_ns() - start_ns) / 1_000_000.0,
            "explanation": (
                f"Produces the EXACT same decision ({ab['bestMove']}, score {ab['score']}) as Minimax "
                f"while pruning {ab['cutoffs']} branches ({ab['nodesVisited']:,} nodes vs Minimax's {mm_res.nodes_explored:,}"
                + (f", {pct:.1f}% saved" if mm_depth == vis_depth else " at depth 4 cap")
                + ")."
            ),
            "tree": ab,
            "visualType": "alpha_beta",
            "visualData": {
                "minimaxNodes": mm_res.nodes_explored,
                "minimaxDepth": mm_depth,
                "alphaBetaNodes": ab["nodesVisited"],
                "reductionPct": pct,
                "sameDepth": mm_depth == vis_depth,
            },
        }

    # Algorithm 4: ProbCut
    pc_depth = max(3, vis_depth)
    pc = _traced_lookahead_tree(
        board, side_to_move, gen, strategic_eval, pc_depth, True, True, 160
    )
    ab_res = CompositeSearchEngine().search(
        board,
        side_to_move,
        gen,
        SearchConfig.fixed_depth(SearchAlgorithmType.ALPHA_BETA, pc_depth).with_updates(
            evaluation_config=eval_cfg, scoring_mode=scoring_mode
        ),
    )
    pct_vs_ab = 100.0 * (1.0 - (pc["nodesVisited"] / max(1, ab_res.nodes_explored)))
    return {
        "algoKey": "probcut",
        "title": f"4. ProbCut (Probabilistic Forward Pruning, Depth {pc_depth})",
        "selectedMove": pc["bestMove"],
        "score": pc["score"],
        "nodesExplored": pc["nodesVisited"],
        "cutoffs": pc["cutoffs"],
        "probcutPrunes": pc["probcutPrunes"],
        "timeMs": (time.perf_counter_ns() - start_ns) / 1_000_000.0,
        "explanation": (
            f"Runs shallow Alpha-Beta checks (margin=160) to forward-prune {pc['probcutPrunes']} unlikely subtrees early: "
            f"explored {pc['nodesVisited']:,} nodes vs Alpha-Beta's {ab_res.nodes_explored:,} "
            f"({pct_vs_ab:+.1f}% node change)."
        ),
        "tree": pc,
        "visualType": "probcut",
        "visualData": {
            "alphaBetaNodes": ab_res.nodes_explored,
            "alphaBetaMove": ab_res.selected_move.to_algebraic(),
            "alphaBetaScore": ab_res.evaluation_score,
            "probcutNodes": pc["nodesVisited"],
            "probcutPrunes": pc["probcutPrunes"],
            "reductionVsAbPct": pct_vs_ab,
            "margin": 160,
            "events": pc["probcutEvents"],
        },
    }


def compare_all_algorithms(
    compact_board: str,
    side_to_move: Player,
    depth: int = 3,
    scoring_mode: ScoringMode = ScoringMode.STANDARD_DISC_COUNT,
    eval_profile: str = "Balanced Grandmaster",
) -> dict[str, Any]:
    """
    Runs all 4 algorithms (Greedy, Minimax, Alpha-Beta Pruning, ProbCut) side-by-side
    on the current Developer Board so users can compare moves, nodes, and cutoffs directly.
    """
    board = ArrayBoard.from_compact_string(compact_board)
    gen = ArrayMoveGenerator()
    eval_cfg = EvaluationConfig.resolve(eval_profile)
    d = max(1, min(5, depth))

    rows: list[dict[str, Any]] = []
    for algo in SearchAlgorithmType:
        eff_depth = (
            1
            if algo is SearchAlgorithmType.GREEDY
            else (min(d, 4) if algo is SearchAlgorithmType.MINIMAX else d)
        )
        cfg = SearchConfig.fixed_depth(algo, eff_depth).with_updates(
            scoring_mode=scoring_mode,
            evaluation_config=eval_cfg,
        )
        res = CompositeSearchEngine().search(board, side_to_move, gen, cfg)
        mv = res.selected_move.to_algebraic() if res.selected_move else "-"
        flips = (
            len(gen.get_captured_discs(board, res.selected_move, side_to_move))
            if (res.selected_move and not res.selected_move.is_pass())
            else 0
        )
        rows.append(
            {
                "stage": algo.stage,
                "algorithm": algo.name,
                "title": algo.title,
                "selectedMove": mv,
                "immediateFlips": flips,
                "moveRole": move_role_note(board, res.selected_move)
                if res.selected_move
                else "-",
                "depthReached": res.depth_reached,
                "nodesExplored": res.nodes_explored,
                "cutoffs": res.alpha_beta_cutoffs,
                "probcutPrunes": res.probcut_prunes,
                "timeMs": res.search_time_ms,
                "score": res.evaluation_score,
                "summary": res.outcome_description,
            }
        )
    return {
        "compactBoard": compact_board,
        "sideToMove": side_to_move.name,
        "emptyCount": board.empty_count(),
        "depthUsed": d,
        "rows": rows,
    }
