# OTHELLO (REVERSI) AI GAME ENGINE USING GREEDY, MINIMAX, ALPHA-BETA PRUNING AND PROBCUT ALGORITHMS

**Course / Event:** For the fulfillment of Event-2 in Artificial Intelligence (`24CS540`)  
**Program:** Bachelor of Engineering (B. E.) in Computer Science and Engineering  
**Institution:** JSS Science and Technology University (SJCE), Mysuru - 570 006  

### Submitted by
| Sl No. | NAME | USN | MARKS |
| :---: | :--- | :---: | :---: |
| 1. | [Member 1 Name] | [USN 1] | |
| 2. | [Member 2 Name] | [USN 2] | |
| 3. | [Member 3 Name] | [USN 3] | |
| 4. | [Member 4 Name] | [USN 4] | |

**Submitted to:** [Faculty Name / Varsha V.], Assistant Professor, Department of Computer Science and Engineering, JSS STU, Mysuru

---

## TABLE OF CONTENTS

| SLNO. | CONTENTS |
| :---: | :--- |
| 1 | [PROBLEM STATEMENT](#1-problem-statement) |
| 2 | [INTRODUCTION](#2-introduction) |
| 3 | [IMPLEMENTATION / ACTIONS TAKEN](#3-implementation--actions-taken) |
| 4 | [RESULT](#4-result) |
| 5 | [LIMITATIONS](#5-limitations) |
| 6 | [CONCLUSION](#6-conclusion) |

---

## 1. PROBLEM STATEMENT

- **Game:** Othello (Reversi)
- **Algorithms:** Greedy, Minimax, Alpha-Beta Pruning, and ProbCut

The objective of this project is to develop an Artificial Intelligence-based Othello (Reversi) game engine in pure Python (zero external dependencies) that strictly follows official World Othello Federation (WOF) rules and implements, visualizes, and compares **four progressive classical AI search algorithms** — **Greedy**, **Minimax**, **Alpha-Beta Pruning**, and **ProbCut** — inside an interactive web **Play Arena** and **Developer & Testing Workbench**.

---

## 2. INTRODUCTION

Othello (Reversi) is a two-player deterministic, zero-sum strategy game played on an 8×8 grid (`A–H`, `1–8`) using 64 double-sided discs (Black and White). The board starts with four center discs (`D4=White`, `E4=Black`, `D5=Black`, `E5=White`), and Black always moves first. A move is legal only when placing a disc on an empty square brackets one or more uninterrupted opponent discs along at least one of the 8 straight directions against an existing friendly disc. All bracketed discs flip simultaneously without cascading captures. If a player has no legal moves, they must pass; the game ends when all 64 squares are occupied or when neither player has a legal move.

Unlike simple grid games, Othello has a high branching factor (~10–16 moves per midgame ply across ~60 plies) and counter-intuitive strategy: capturing more discs early often damages mobility and surrenders permanent corner squares (`A1`, `H1`, `A8`, `H8`). Our project connects a verified WOF Rules Engine (`ArrayBoard` + 64-bit `Bitboard`) to four classical AI search algorithms and a 9-factor phase-aware `StrategicEvaluator`.

```mermaid
flowchart LR
    M["Board Models\nArrayBoard (8x8) & Bitboard (2x64-bit)"] --> R["WOF Rules Engine\nLegal Moves, Captures, Forced Pass"]
    R --> G["1. Greedy\n1-Ply Max Flips"]
    G --> MM["2. Minimax\nExact Lookahead Depth N"]
    MM --> AB["3. Alpha-Beta Pruning\nExact [alpha, beta] Cuts"]
    AB --> PC["4. ProbCut\nShallow Preview Prune"]
    MM --> EV["StrategicEvaluator (9 Phase-Aware Factors)"]
    AB --> EV
    PC --> EV
```

![System Architecture](docs/diagrams/diagram_0_architecture.png)

---

## 3. IMPLEMENTATION / ACTIONS TAKEN

### STEP-BY-STEP ALGORITHM

1. **Initialize Game State:** Create the 8×8 starting board (`D4=W, E4=B, D5=B, E5=W`), allocate 30 reserve discs per player (WOF Rule 1.4), and assign the first turn to Black.
2. **Generate Legal Moves:** Query the single-source `MoveGenerator` (`ArrayMoveGenerator` or `BitboardMoveGenerator`) for all squares outflanking 1+ opponent discs without jumping empty or friendly discs.
3. **Check Forced Pass or Termination:** If `legal_moves` is empty, end the game if the opponent also has no moves (or the board is full); otherwise enforce a mandatory `PASS`.
4. **Human Move Execution:** Display legal moves with immediate flip counts (`+N`), preview captured discs on hover, and apply the selected move.
5. **AI Turn Dispatch:** Route the AI turn through `CompositeSearchEngine` to the selected algorithm (`Greedy`, `Minimax`, `Alpha-Beta Pruning`, or `ProbCut`).
6. **Greedy Selection (Algorithm 1):** Count immediate captured discs for every legal move and return the maximum 1-ply gain.
7. **Recursive Lookahead Tree (Algorithms 2, 3, 4):** Alternate **MAX** (root AI maximizing score) and **MIN** (opponent minimizing score) down to `max_depth`, including internal forced passes.
8. **Alpha-Beta & ProbCut Pruning:** Alpha-Beta cuts off remaining siblings whenever `alpha >= beta`. ProbCut tests a shallow 1- or 2-ply Alpha-Beta probe against `[alpha - M, beta + M]` (`M = 160`) to forward-prune obvious subtrees early.
9. **Leaf Evaluation:** At `depth == 0` or terminal states, score the board from the root AI's perspective using `StrategicEvaluator`.
10. **Commit Move & Telemetry:** Flip captured discs simultaneously, update Standard and WOF Championship scores, and display nodes explored, cutoffs, ProbCut prunes, and Principal Variation.

---

### ALGORITHMS USED & DIAGRAMS

#### Algorithm 1: Greedy (`GreedySearchEngine`)
- **What it is:** Looks only 1 ply ahead and selects the move that flips the greatest number of opponent discs right now, ignoring future replies:
  $$\text{Move} = \arg\max_{m \in \text{LegalMoves}(s)} |\text{CapturedDiscs}(s, m)|$$
- **Problem it solves:** Delivers instant `O(b)` decisions (`< 0.1 ms`) when immediate capture aligns with safety (e.g., `greedy-ideal-corner`: capturing corner `A1` +6 flips in 8 nodes).
- **Limitation:** Suffers from **horizon blindness** — in `greedy-xsquare-trap`, Greedy picks `B2 (+3)` and immediately gives corner `A1` to White on the next move!

```mermaid
flowchart TD
    S["Root: Black to Move (greedy-xsquare-trap)"] -->|"Greedy Picks (+3 flips)"| B2["Play B2 (X-Square)"]
    S -->|"Ignored (+1 flip)"| E1["Play E1 (Safe Edge)"]
    B2 -->|"White Reply"| A1["White Captures Corner A1! (-800 pts)"]
    E1 -->|"White Reply"| OK["White Has No Corner Entry (+189 pts)"]
```

![Greedy Search Diagram](docs/diagrams/diagram_1_greedy.png)

#### Algorithm 2: Minimax (`MinimaxSearchEngine`)
- **What it is:** Looks `N` moves ahead by assuming **MAX** (the AI) chooses the highest-scoring branch and **MIN** (the opponent) chooses the lowest-scoring branch.
- **Problem it solves:** Solves trap avoidance (`E1` over `B2`), multi-step sacrifices (`A1` over `D1` in `minimax-sacrifice-payoff`), and forced-pass tactics (`E8 -> PASS -> H8` in `minimax-forced-pass-lookahead`).
- **Limitation:** Explores every node (`O(b^d)`): `2,899` nodes at Depth 3 and `39,486–51,617` nodes at Depth 4 on midgame boards.

```mermaid
flowchart TD
    R["ROOT (MAX) -> Picks E1 (+189)"] --> B2["Move B2 (MIN) = -420"]
    R --> E1["Move E1 (MIN) = +189"]
    R --> C1["Move C1 (MIN) = +95"]
    B2 --> L1["Reply A1: -420"]
    B2 --> L2["Reply D3: -110"]
    E1 --> L3["Reply D3: +189"]
    E1 --> L4["Reply F5: +240"]
    C1 --> L5["Reply F5: +95"]
    C1 --> L6["Reply G4: +210"]
```

![Minimax Search Tree](docs/diagrams/diagram_2_minimax.png)

#### Algorithm 3: Alpha-Beta Pruning (`AlphaBetaSearchEngine`)
- **What it is:** Tracks `alpha` (best guaranteed MAX score) and `beta` (best guaranteed MIN score). Whenever `alpha >= beta`, remaining sibling moves are guaranteed not to influence the root choice and are skipped (`break`).
- **Problem it solves:** Produces the **100% identical move and score as Minimax** while pruning `77.2%` of nodes at Depth 3 (`2,899 -> 662`) and `91.3%` at Depth 4 (`39,486 -> 3,433`) in `alphabeta-pruning-tree`.

```mermaid
flowchart TD
    R["ROOT (MAX): alpha = +189, beta = +inf"] --> E1["1st Move E1 (MIN) -> +189 (sets alpha=+189)"]
    R --> B2["2nd Move B2 (MIN): beta drops to -420 <= alpha"]
    E1 --> R1["Reply 1: +189"]
    E1 --> R2["Reply 2: +240"]
    B2 --> R3["Reply 1 (A1): -420"]
    B2 -.->|"CUT! alpha >= beta"| R4["Reply 2..N PRUNED"]
```

![Alpha-Beta Pruning Tree](docs/diagrams/diagram_3_alphabeta.png)

#### Algorithm 4: ProbCut (`ProbCutSearchEngine`)
- **What it is:** Invented for Othello by Michael Buro (1995). At `depth >= 2`, ProbCut runs a fast shallow Alpha-Beta preview (`d' = 1` for `d <= 3`, `d' = 2` for `d >= 4`) with a confidence margin (`M = 160`):
  - **Fail-High Check:** If shallow search on `[beta + M - 1, beta + M]` returns `>= beta + M`, prune and return `beta`.
  - **Fail-Low Check:** If shallow search on `[alpha - M, alpha - M + 1]` returns `<= alpha - M`, prune and return `alpha`.
- **Problem it solves:** Cuts `79.7%` more nodes beyond Alpha-Beta at Depth 5 in `probcut-deep-speedup` (`64,698 -> 13,141` nodes, `512` ProbCut prunes) while finding the exact same winning move `F8 (+1,173)`. Honest trade-off: probabilistic forward pruning can occasionally mispredict sharp tactical lines (`probcut-tradeoff-risk`, `probcut-endgame-risk`).

```mermaid
flowchart TD
    N["Node Depth d >= 2, Window [alpha, beta], Margin M=160"] --> B["Beta Check: shallow AB @ d' on [beta+M-1, beta+M]"]
    N --> A["Alpha Check: shallow AB @ d' on [alpha-M, alpha-M+1]"]
    B -->|"score >= beta + M"| PB["PROBCUT BETA PRUNE (return beta)"]
    A -->|"score <= alpha - M"| PA["PROBCUT ALPHA PRUNE (return alpha)"]
    B -->|"Uncertain"| FULL["Run FULL depth-d Alpha-Beta Search"]
    A -->|"Uncertain"| FULL
```

![ProbCut Decision Flow](docs/diagrams/diagram_4_probcut.png)

![4-Algorithm Empirical Benchmark](docs/diagrams/diagram_5_benchmark.png)

---

### CODING & MAIN IMPLEMENTATION FUNCTIONS

Key source files:
- [`othello/ai/search/greedy.py`](othello/ai/search/greedy.py) — `GreedySearchEngine.search()`
- [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) — `_LookaheadSearchBase._minimax()`, `_try_probcut()`, `MinimaxSearchEngine`, `AlphaBetaSearchEngine`, `ProbCutSearchEngine`
- [`othello/ai/eval/evaluators.py`](othello/ai/eval/evaluators.py) — `StrategicEvaluator.evaluate()` (9 phase-aware strategic factors)
- [`othello/engine/move_generator.py`](othello/engine/move_generator.py) — `get_legal_moves()`, `apply_move()`
- [`othello/engine/game_engine.py`](othello/engine/game_engine.py) — `is_game_over()`, `play_move()`, `pass_turn()`

---

## 4. RESULT

### 1. Game in Progress (Play Arena & Live Telemetry)
> **[ INSERT IMAGE 1 HERE: Screenshot of Play Arena mid-game showing legal move hints (`+N`), disc reserves, and Strategic Position Breakdown ]**

- Shows live Black/White disc counts, WOF Rule 1.4 physical reserves (`30`), legal move capture previews, and the 9-factor Strategic Position Breakdown.

### 2. Match Outcome — AI Wins / Match Draw
> **[ INSERT IMAGE 2 HERE: Screenshot of completed game showing Game Over winner/draw banner and Standard vs WOF Championship scores ]**

- Verifies full-board and early-termination winner/draw detection plus clickable move-history replay.

### 3. Developer Workbench — Greedy Trap vs Lookahead Comparison
> **[ INSERT IMAGE 3 HERE: Screenshot of Developer Mode `Compare All 4 Moves` on `greedy-xsquare-trap` (`B2` vs `E1`) ]**

| Scenario ID | Greedy | Minimax | Alpha-Beta | ProbCut | Concept Demonstrated |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `greedy-ideal-corner` (D3) | `A1` (8) | `A1` (920) | `A1` (104) | `A1` (61) | Immediate gain aligns with safe corner |
| `greedy-xsquare-trap` (D3) | `B2` (8) | `E1` (356) | `E1` (161) | `E1` (173) | Greedy falls into `B2` trap; lookahead picks `E1` |
| `minimax-sacrifice-payoff` (D4) | `D1` (11) | `A1` (13,022) | `A1` (583) | `A1` (355) | Sacrifice early flips to win corner `A1` |
| `minimax-forced-pass` (D4) | `G7` (2) | `E8` (5) | `E8` (5) | `E8` (7) | Force opponent `PASS` to win `H8` |

### 4. Developer Workbench — Alpha-Beta & ProbCut SVG Search Trees
> **[ INSERT IMAGE 4 HERE: Screenshot of Developer Mode SVG Search Tree highlighting red dashed Alpha-Beta prunes and purple dashed ProbCut prunes ]**

| Scenario & Depth | Minimax Nodes | Alpha-Beta Nodes (Cuts) | ProbCut Nodes (Cuts) | Node Reduction |
| :--- | :---: | :---: | :---: | :--- |
| `alphabeta-pruning-tree` (D3) | 2,899 | 662 (49 AB) | 466 (42 AB, 10 PC) | AB: 77.2% vs MM \| PC: 29.6% vs AB |
| `alphabeta-pruning-tree` (D4) | 39,486 | 3,433 (541 AB) | 2,758 (23 PC) | AB: 91.3% vs MM \| PC: 19.6% vs AB |
| `probcut-deep-speedup` (D4) | 51,617 | 4,184 (1,045 AB) | 2,053 (319 AB, 38 PC) | AB: 91.9% vs MM \| PC: 50.9% vs AB |
| `probcut-deep-speedup` (D5) | Infeasible | 64,698 (4,521 AB) | 13,141 (2,096 AB, 512 PC) | ProbCut: 79.7% fewer nodes vs AB |

### 5. Automated Test Suite & Invariant Verification
> **[ INSERT IMAGE 5 HERE: Screenshot of `unittest` output (`46/46 OK`) or Automated Random-Play Invariant Fuzzer ]**

---

## 5. LIMITATIONS

1. **Greedy's Horizon Blindness:** Examines only 1 ply and regularly surrenders corners for temporary disc gains.
2. **Minimax Exponential Growth (`O(b^d)`):** Exhaustive search becomes slow above Depth 4 on high-branching midgame boards.
3. **Intentionally Stateless Search:** Move ordering tables, transposition tables, and exact terminal endgame solvers are omitted so the 4 core algorithms remain simple and isolated.
4. **ProbCut's Probabilistic Trade-Off:** Shallow previews (`M = 160`) can occasionally prune away a sharp tactical surprise deeper in the tree (`probcut-tradeoff-risk`, `probcut-endgame-risk`).
5. **Dependence on Hand-Tuned Evaluation Weights:** Leaf accuracy relies on `StrategicEvaluator`'s manually tuned phase weights rather than machine-learned parameters.

---

## 6. CONCLUSION

This project successfully implements an official WOF-compliant Othello engine in zero-dependency Python with equivalent `ArrayBoard` and `Bitboard` engines, a 9-factor `StrategicEvaluator`, and interactive Play Arena and Developer Workbench interfaces. Through concrete scenarios and empirical benchmarks, it demonstrates the full algorithmic progression from myopic 1-ply **Greedy**, to exact **Minimax** lookahead, to exact **Alpha-Beta Pruning** (`77.2%–91.9%` node savings), and finally to **ProbCut** (`79.7%` additional node reduction at Depth 5), with all 46 automated unit, invariant, and web API tests passing.
