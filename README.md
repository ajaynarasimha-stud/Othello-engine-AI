# Othello (Reversi) Game Engine & 4-Algorithm AI Lab (Python)

An educational, zero-dependency Python 3.10+ Othello game engine, **4-algorithm classical game-search laboratory**, dual board representation (`ArrayBoard` + 64-bit `Bitboard`), and interactive web application (**Play Arena** + **Developer & Testing Workbench**).

> **Note on "AI" in this project:** All AI opponents are pure **deterministic classical search & heuristic algorithms** — **1. Greedy**, **2. Minimax**, **3. Alpha-Beta Pruning**, and **4. ProbCut**. No machine learning or cloud/local LLM models are used, and zero external Python packages are required.

---

## Table of Contents

1. [The 4 AI Algorithms at a Glance](#1-the-4-ai-algorithms-at-a-glance)
2. [Detailed Beginner-Friendly Guide to Each Algorithm](#2-detailed-beginner-friendly-guide-to-each-algorithm)
3. [Project Architecture & File Map](#3-project-architecture--file-map)
4. [Official World Othello Federation (WOF) Rules Implemented](#4-official-world-othello-federation-wof-rules-implemented)
5. [Strategic Board Evaluator (`StrategicEvaluator`)](#5-strategic-board-evaluator-strategicevaluator)
6. [How to Run & Test (Zero External Dependencies)](#6-how-to-run--test-zero-external-dependencies)
7. [Developer & Testing Workbench Scenarios](#7-developer--testing-workbench-scenarios)

---

## 1. The 4 AI Algorithms at a Glance

These 4 algorithms form a clear, step-by-step progression where **each new algorithm solves the exact limitation of the previous one**:

| # | Algorithm | Lookahead | Exact vs Approximate | Core Idea | Problem It Solves | Code Location |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Greedy** | 1 move ahead | Myopic (1-ply) | Pick the move that flips the most opponent discs right now. | Instant decision (`O(b)`) when immediate flips are safe. | [`greedy.py`](othello/ai/search/greedy.py) |
| **2** | **Minimax** | `N` moves ahead | **Exact** (for depth `N`) | Simulate alternating **MAX** (our best) and **MIN** (opponent's best) turns down to depth `N`. | Avoids traps, sacrifices flips for corners, exploits forced passes. | [`tree_search.py`](othello/ai/search/tree_search.py) |
| **3** | **Alpha-Beta Pruning** | `N` moves ahead | **Exact** (100% identical to Minimax) | Track `[alpha, beta]` bounds and stop searching any branch that cannot affect the root choice. | Eliminates Minimax's wasted branches (cuts **70%–92%** of nodes!). | [`tree_search.py`](othello/ai/search/tree_search.py) |
| **4** | **ProbCut** | `N` moves ahead | **Probabilistic** (Approximate forward pruning) | Run a fast shallow Alpha-Beta preview first; if a branch is far outside `[alpha, beta]`, prune it early. | Cuts another **40%–80%** of nodes beyond Alpha-Beta to search deeper. | [`tree_search.py`](othello/ai/search/tree_search.py) |

---

## 2. Detailed Beginner-Friendly Guide to Each Algorithm

*(If you know nothing about game-tree search algorithms, start here. For a visual tour of the web UI and Developer Workbench walkthroughs, see [UI_AND_ALGORITHMS_GUIDE.md](UI_AND_ALGORITHMS_GUIDE.md).)*

### Algorithm 1: Greedy (`GreedySearchEngine`)

#### What is it?
Imagine playing a board game where you only think about **this exact turn**: *"Which legal square flips the most enemy pieces right now?"* You count the flips for each option, pick the biggest number, and play it immediately without asking *"Wait — what will my opponent do next?"*

#### Why is it useful (what problem does it solve)?
- **Speed & simplicity:** If there are 10 legal moves, Greedy checks just those 10 moves (`O(b)` time, usually `< 0.05 ms`).
- **Works well when immediate gain is safe:** If capturing a permanent corner also flips the most discs (`greedy-ideal-corner`), Greedy finds the winning move almost instantly.
- **Educational baseline:** It proves why Othello is **not** simply "whoever has the most discs on turn 10 wins."

#### How is it implemented in our project?
In [`othello/ai/search/greedy.py`](othello/ai/search/greedy.py) (`GreedySearchEngine.search`):
1. Calls `move_generator.get_legal_moves(board, side_to_move)` to get all legal squares (or returns `Move.pass_move()` if none exist).
2. Loops over every legal move and counts `flips = len(move_generator.get_captured_discs(board, move, side_to_move))`.
3. Picks the move with the highest `flips` count and records all candidates sorted by flip count.

#### Limitation (why we need Minimax)
Because Greedy ignores the opponent's reply (**horizon blindness**), it happily grabs an X-square like `B2 (+3 flips)` even though that immediately hands the priceless `A1` corner to the opponent on the very next turn (`greedy-xsquare-trap`).

---

### Algorithm 2: Minimax (`MinimaxSearchEngine`)

#### What is it?
**Minimax** solves Greedy's short-sightedness by **looking `N` moves into the future** and assuming your opponent is just as smart as you are:
- On **your** turn (**MAX** node), you pick the move that leads to the **highest** board score.
- On your **opponent's** turn (**MIN** node), the opponent picks the move that leaves you with the **lowest** board score.
- At depth `0` (the leaves of the search tree), `StrategicEvaluator` scores the board from the root player's perspective (weighing corners, X/C-square safety, mobility, stability, frontier, edges, parity, and disc count). Those scores bubble back up the tree (`MIN` takes minimum, `MAX` takes maximum) to choose the safest, strongest move!

#### Why is it useful (what problem does it solve)?
- **Avoids traps:** It sees 1 turn ahead that playing `B2` lets White capture `A1` (`-800` corner penalty!), so it rejects `B2` and plays a safe move instead.
- **Multi-step planning & sacrifices:** It can give up immediate flips (`+1` instead of `+3`) to secure a permanent corner (`minimax-sacrifice-payoff`) or force the opponent to **PASS** (`minimax-forced-pass-lookahead`).

#### How is it implemented in our project?
In [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`_LookaheadSearchBase._minimax` with `_use_alpha_beta = False`):
1. If `depth <= 0` or the board is full (or neither player has legal moves), it scores the board using `StrategicEvaluator.evaluate(board, root_player, side_to_move)`.
2. If the current player has `0` legal moves (but the game isn't over), it passes the turn (`previous_passed=True`) to the opponent and flips `maximizing = not maximizing`.
3. Otherwise, it tries **every single legal move**, recurses with `depth - 1`, and picks `max` (if `maximizing=True`) or `min` (if `maximizing=False`).

#### Limitation (why we need Alpha-Beta Pruning)
Minimax explores **every** branch (`O(b^d)`). With ~12–16 legal moves per turn:
- Depth 3 checks `~2,900` boards.
- Depth 4 checks `~40,000–51,000` boards.
- Depth 6 would check tens of millions of boards and freeze!

---

### Algorithm 3: Alpha-Beta Pruning (`AlphaBetaSearchEngine`)

#### What is it?
Suppose you are **MAX** and Move A already guarantees you at least **`alpha = +200`** points. Now you start checking Move B. On Move B's very first reply, your opponent (**MIN**) finds a counter-move that drops your score to **`-500`**.

Do you need to check Move B's other 14 replies? **NO!** Because a smart opponent can already force you down to `-500` (or worse), Move B can *never* beat Move A's guaranteed `+200`. You **prune** (skip) the rest of Move B immediately!

Alpha-Beta Pruning tracks two numbers as it walks the tree:
- **`alpha`**: the best (highest) score **MAX** is already guaranteed along the current path.
- **`beta`**: the best (lowest) score **MIN** is already guaranteed along the current path.
- Whenever **`alpha >= beta`**, the current branch can never influence the final choice, so the loop `break`s right away!

#### Why is it useful (what problem does it solve)?
- **Zero loss of accuracy:** It returns the **100% exact same best move and exact same score** as Minimax at the same depth.
- **Massive speedup:** On our `alphabeta-pruning-tree` scenario at Depth 4, Minimax explores **39,486 nodes**, while Alpha-Beta explores **3,433 nodes** (**91.3% pruned!**).

#### How is it implemented in our project?
In [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`AlphaBetaSearchEngine`, `_use_alpha_beta = True`):
- Uses the exact same `_minimax` function as Minimax, passing `(alpha, beta)` down each recursive call:
  - At a **MAX** node: updates `alpha = max(alpha, score)`; if `alpha >= beta`, increments `stats.ab_cutoffs` and `break`s.
  - At a **MIN** node: updates `beta = min(beta, score)`; if `alpha >= beta`, increments `stats.ab_cutoffs` and `break`s.

#### Limitation (why we need ProbCut)
Even with exact Alpha-Beta pruning, searching deeper (Depth 5, 6, 7+) in rich midgame positions still explores tens or hundreds of thousands of nodes because Alpha-Beta can only prune *after* proving a branch is mathematically impossible.

---

### Algorithm 4: ProbCut (`ProbCutSearchEngine`)

#### What is it?
**ProbCut** (short for *Probabilistic Cut*) was invented **specifically for Othello** by Michael Buro in 1995 (powering his world-champion Othello program *Logistello*).

Think of how human masters analyze: *"Before I spend 5 minutes calculating 6 moves deep on this awful-looking move, let me glance 1 or 2 moves ahead. If even a quick glance says it's way worse than my best option so far, I'll drop it right now!"*

ProbCut automates that intuition using a **shallow search preview** and a **confidence margin**:
1. Suppose we are about to search a subtree at depth `d >= 2` against window `[alpha, beta]`.
2. First, ProbCut runs a **cheap shallow Alpha-Beta search** (`shallow_depth = 1` if `d <= 3`, or `2` if `d >= 4`) with a raised/lowered threshold:
   - **Fail-High (Beta) Check:** Is the shallow score `>= beta + margin`? If yes, even allowing for shallow evaluation noise (`margin = 160`), the deep score is very likely `>= beta` too -> **forward-prune** and immediately return `beta`!
   - **Fail-Low (Alpha) Check:** Is the shallow score `<= alpha - margin`? If yes, the deep score is very likely `<= alpha` too -> **forward-prune** and immediately return `alpha`!
3. Only if the shallow preview lands inside the uncertain band `(alpha - margin, beta + margin)` does ProbCut spend the effort to run the full depth-`d` search!

#### Why is it useful (what problem does it solve)?
- **Breaks through Alpha-Beta's depth ceiling:** On our `probcut-deep-speedup` midgame board at Depth 5, Alpha-Beta explores **64,698 nodes** while ProbCut explores **13,141 nodes** (**79.7% fewer nodes than Alpha-Beta!**) and still picks the exact same winning move `F8 (+1,173)`.
- **Honest speed-vs-certainty trade-off:** Unlike Alpha-Beta (which is mathematically exact), ProbCut is **probabilistic** — occasionally a sudden tactic beyond the shallow preview can be trimmed (`probcut-tradeoff-risk`, `probcut-endgame-risk`), which we explicitly demonstrate in the Developer Workbench!

#### How is it implemented in our project?
In [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`ProbCutSearchEngine`, `_try_probcut`):
- Activates at internal nodes with `depth >= 2` (with `allow_probcut=False` inside the shallow probe so probes don't recurse into ProbCut themselves).
- Uses `shallow_depth = 1 if depth <= 3 else 2` and `probcut_margin = 160` (configurable in the Play Arena UI).
- Uses tight 1-point null windows (`[beta_bound - 1, beta_bound]` and `[alpha_bound, alpha_bound + 1]`) for maximum speed, incrementing `stats.probcut_prunes` whenever a subtree is cut early.

---

## 3. Project Architecture & File Map

| Layer | Module / File | Responsibilities |
| :--- | :--- | :--- |
| **Board & Domain Models** | `othello/model/` | Immutable `ArrayBoard` (`8×8` grid) & `Bitboard` (`2×64-bit` ints), `Move`, `Position`, `DiscSupply` (WOF Rule 1.4), `GameResult`. |
| **Authoritative Rules Engine** | `othello/engine/` | `ArrayMoveGenerator`, `BitboardMoveGenerator` (Kogge-Stone bitwise shifts), `GameEngine`, `GameState`, `IllegalMoveError`. Search never duplicates game rules. |
| **Strategic Evaluator** | `othello/ai/eval/` | `StrategicEvaluator` (9-factor phase-aware board evaluator) & `EvaluationConfig` (4 selectable personality profiles). |
| **The 4 AI Search Algorithms** | `othello/ai/search/` | `GreedySearchEngine` (`greedy.py`), `MinimaxSearchEngine` / `AlphaBetaSearchEngine` / `ProbCutSearchEngine` (`tree_search.py`), `CompositeSearchEngine` (`composite.py`), `SearchAlgorithmType` (`search_types.py`). |
| **Benchmarks & Match Runner** | `othello/ai/` | `AIPlayer`, `BenchmarkRunner` (4-algorithm side-by-side comparison), `MatchSimulator` (AI-vs-AI series). |
| **Controller & Web UI** | `othello/controller/`, `othello/web/` | `GameController`, `ScenarioCatalog` (`scenarios.py`), `demo_tracer.py` (SVG tree visualizer), `OthelloWebServer` (`server.py`), and frontend (`index.html`, `app.js`, `styles.css`). |
| **Entry Point** | `main.py` | Launches the web UI (`--port`, `--no-browser`) or CLI 4-algorithm benchmark (`--benchmark`). |

---

## 4. Official World Othello Federation (WOF) Rules Implemented

1. **Initial Setup:** `8×8` board (`A–H`, `1–8`); `D4=White`, `E4=Black`, `D5=Black`, `E5=White`; Black plays first (`C4`, `D3`, `E6`, `F5`).
2. **Physical Disc Supply (WOF Rule 1.4):** Each player starts with `32` discs (`2` on board, `30` in reserve). Exhausting one's reserve automatically borrows from the opponent's reserve so a legal move is never blocked.
3. **Outflanking & No Cascading Flips:** A move must bracket one or more uninterrupted opponent discs against an existing friendly disc along at least one of 8 directions — no jumping over empty squares or friendly discs, and flipped discs never trigger secondary flips.
4. **Forced Passing:** Passing when any legal move exists raises `IllegalMoveError`; passing when zero legal moves exist is mandatory, and the passed player resumes playing if the opponent opens a new capture.
5. **Termination & Scoring:** Ends when all 64 squares are filled OR neither player has a legal move. Supports **Standard Disc Count** (`black - white`) and **WOF Championship** (empty squares awarded to winner; `64–0` wipeouts; `32–32` draws).

---

## 5. Strategic Board Evaluator (`StrategicEvaluator`)

Algorithms 2, 3, and 4 (`Minimax`, `Alpha-Beta`, `ProbCut`) evaluate leaf positions using [`StrategicEvaluator`](othello/ai/eval/evaluators.py), which adapts weights across `Opening` (`>44` empty), `Midgame` (`17–44` empty), and `Endgame` (`<=16` empty):
1. **Corner Control** (`A1, H1, A8, H8`)
2. **Dynamic X/C-Square Corner Safety** (penalized *only* while that adjacent corner is empty)
3. **Actual Mobility** (legal moves count ratio)
4. **Exact Corner-Propagated & Full-Line Stability** (permanently unflippable discs)
5. **Frontier Discs** (exposed discs adjacent to empty squares — fewer is better)
6. **Edge Stability**
7. **Parity** (odd/even empty square & quadrant tempo)
8. **Phase-Scaled Disc Count** (quiet/fewer discs early, maximum discs in endgame)
9. **Positional Square Table**

---

## 6. How to Run & Test (Zero External Dependencies)

Requires **Python 3.10+**.

```bash
# Launch the Web Application (Play Arena + Developer & Testing Workbench)
python main.py

# Print the 4-algorithm comparison benchmark in the terminal
python main.py --benchmark

# Run all automated tests
python -m unittest discover -s tests -v
```

---

## 7. Developer & Testing Workbench Scenarios

Open the **Developer & Testing Workbench** tab in the web UI to explore **21 built-in scenarios** (`othello/web/scenarios.py`):
- **10 Canonical WOF Rule Scenarios:** Initial Setup, Multi-Direction Capture, No Cascading Captures, Illegal Empty Jump, Illegal Friendly Jump, Forced Pass & Recovery, Early Termination, Wipeout (`64-0`), Early Draw (`32-32`), and Disc Reserve Exhaustion (`WOF 1.4`).
- **11 Algorithm Scenarios (with live SVG trees & node comparisons):**
  - **Greedy:** `greedy-ideal-corner`, `greedy-xsquare-trap`, `greedy-frontier-trap`
  - **Minimax:** `minimax-sacrifice-payoff`, `minimax-forced-pass-lookahead`, `minimax-depth-reversal`
  - **Alpha-Beta Pruning:** `alphabeta-pruning-tree`, `alphabeta-early-refutation`
  - **ProbCut:** `probcut-deep-speedup`, `probcut-tradeoff-risk`, `probcut-endgame-risk`
