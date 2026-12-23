import json
import unittest
import urllib.request

from othello.controller import GameController
from othello.web import OthelloWebServer


class TestWebApi(unittest.TestCase):
    server: OthelloWebServer
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = OthelloWebServer(GameController())
        port = cls.server.start(preferred_port=18180, background=True)
        cls.base_url = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop()

    def _get_json(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path) as resp:
            self.assertEqual(200, resp.status)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(200, resp.status)
            return json.loads(resp.read().decode("utf-8"))

    def test_static_ui_and_end_to_end_api(self) -> None:
        with urllib.request.urlopen(self.base_url + "/") as resp:
            self.assertEqual(200, resp.status)
            self.assertIn("Othello Game Engine", resp.read().decode("utf-8"))

        state = self._get_json("/api/state")
        self.assertEqual("BLACK", state["currentPlayer"])

        after_move = self._post_json("/api/game/move", {"move": "C4"})
        self.assertEqual("WHITE", after_move["currentPlayer"])

        after_ai = self._post_json("/api/game/ai-step", {})
        self.assertEqual("BLACK", after_ai["currentPlayer"])
        self.assertIsNotNone(after_ai["lastAiSearch"])

        fuzz = self._post_json("/api/dev/fuzz", {"games": 25})
        self.assertTrue(fuzz["passed"])

        sc = self._get_json("/api/dev/scenarios")
        self.assertEqual(4, len(sc["algorithms"]))
        self.assertGreaterEqual(len(sc["scenarios"]), 20)
        by_id = {s["id"]: s for s in sc["scenarios"]}

        mid = by_id["alphabeta-pruning-tree"]["compactBoard"]
        stages = self._post_json(
            "/api/dev/compare-stages",
            {"compactBoard": mid, "sideToMove": "BLACK", "depth": 3},
        )
        self.assertEqual(4, len(stages["entries"]))

    def test_four_algorithm_demo_visualizer_and_scenarios(self) -> None:
        sc = self._get_json("/api/dev/scenarios")
        by_id = {s["id"]: s for s in sc["scenarios"]}

        # 1. Greedy picks B2 on the X-square trap
        s_greedy = by_id["greedy-xsquare-trap"]
        r1 = self._post_json(
            "/api/dev/demo-trace",
            {
                "compactBoard": s_greedy["compactBoard"],
                "sideToMove": s_greedy["sideToMove"],
                "algoKey": "greedy",
                "depth": 3,
            },
        )
        self.assertEqual("B2", r1["selectedMove"])

        # 2. Minimax vs 3. Alpha-Beta Pruning agree with pruned SVG nodes
        s_ab = by_id["alphabeta-pruning-tree"]
        r2 = self._post_json(
            "/api/dev/demo-trace",
            {
                "compactBoard": s_ab["compactBoard"],
                "sideToMove": s_ab["sideToMove"],
                "algoKey": "minimax",
                "depth": 3,
            },
        )
        r3 = self._post_json(
            "/api/dev/demo-trace",
            {
                "compactBoard": s_ab["compactBoard"],
                "sideToMove": s_ab["sideToMove"],
                "algoKey": "alpha_beta",
                "depth": 3,
            },
        )
        self.assertEqual(r2["selectedMove"], r3["selectedMove"])
        self.assertEqual(r2["score"], r3["score"])
        self.assertLess(r3["nodesExplored"], r2["nodesExplored"])
        self.assertTrue(any(n["status"] == "pruned" for n in r3["tree"]["treeNodes"]))

        # 4. ProbCut forward-prunes nodes in the SVG tree and cuts nodes vs Alpha-Beta
        r4 = self._post_json(
            "/api/dev/demo-trace",
            {
                "compactBoard": s_ab["compactBoard"],
                "sideToMove": s_ab["sideToMove"],
                "algoKey": "probcut",
                "depth": 3,
            },
        )
        self.assertGreater(r4["probcutPrunes"], 0)
        self.assertLess(r4["nodesExplored"], r3["nodesExplored"])
        self.assertTrue(any(n["status"] == "probcut" for n in r4["tree"]["treeNodes"]))

        # Compare All 4 Moves endpoint returns 4 rows
        comp = self._post_json(
            "/api/dev/demo-compare-all",
            {
                "compactBoard": s_greedy["compactBoard"],
                "sideToMove": s_greedy["sideToMove"],
                "depth": 3,
            },
        )
        self.assertEqual(4, len(comp["rows"]))
        self.assertEqual("B2", comp["rows"][0]["selectedMove"])
        self.assertEqual("E1", comp["rows"][1]["selectedMove"])
        self.assertEqual("E1", comp["rows"][2]["selectedMove"])
        self.assertEqual("E1", comp["rows"][3]["selectedMove"])


if __name__ == "__main__":
    unittest.main()
