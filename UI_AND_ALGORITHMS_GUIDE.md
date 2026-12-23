# Complete Beginner's Guide: The 4 Othello AI Algorithms, Scenarios & Web Interface

> **Assume you know nothing about game-search algorithms:** This guide explains **Greedy**, **Minimax**, **Alpha-Beta Pruning**, and **ProbCut** from scratch in plain English — what problem each algorithm solves, how it works step-by-step, how it is implemented in our Python code, which **Developer Workbench scenarios** demonstrate it best, and how to use every screen in the web UI.

---

## 1. The Big Picture: Why Are There 4 Algorithms?

When an AI plays Othello, it faces a fundamental challenge: **how do you pick the best move without running out of time?**

On a typical midgame board, there are ~10–16 legal moves per turn, and a full game lasts ~60 turns. Checking every possible sequence of moves to the end of the game would require roughly $10^{50+}$ calculations — impossible for any computer!

Our 4 algorithms show the **exact evolution of classical game AI** to solve this problem:

1. **Greedy** $\rightarrow$ *"Don't think ahead at all; just grab the most discs right now."* (Super fast, but falls straight into traps.)
2. **Minimax** $\rightarrow$ *"Think N moves ahead assuming the opponent also plays their best moves."* (Smart, avoids traps, but explores way too many branches.)
3. **Alpha-Beta Pruning** $\rightarrow$ *"Do Minimax, but skip branches that mathematically cannot change the final decision."* (Exact same answer as Minimax, **70%–92% fewer nodes**!)
4. **ProbCut** $\rightarrow$ *"Before searching a branch deeply, run a tiny shallow preview; if it looks clearly hopeless or clearly winning, prune it early."* (**40%–80% fewer nodes** than Alpha-Beta, letting us search deeper at the cost of a small heuristic risk.)

---

## 2. Deep-Dive Explanation of Each Algorithm (Zero Prior Knowledge Assumed)

---

### Algorithm 1: Greedy (`GreedySearchEngine`)

#### A. What is it? (Everyday Intuition)
Imagine you are offered 5 boxes of coins, and you are only allowed to look inside each box once and pick the box with the highest number right now — without checking whether opening that box lets your opponent steal your treasure on the very next turn. That is **Greedy**.

In Othello, a **Greedy** player looks at every legal square on the board right now, counts how many opponent discs that single move will flip (`+1`, `+2`, `+3`, ...), and immediately picks the largest number.

#### B. What problem does it solve?
- **Ultra-fast decision making:** Checking `b` legal moves takes `O(b)` time (less than `0.05 ms`!).
- **Good when immediate gain is aligned with safety:** If a corner like `A1` is open and also flips the most discs (`+6`), Greedy picks `A1` immediately without needing any deep search tree.
- **Baseline for comparison:** It proves why counting discs early in Othello is dangerous and why lookahead search is necessary.

#### C. How is it implemented in our codebase?
File: [`othello/ai/search/greedy.py`](othello/ai/search/greedy.py) (`GreedySearchEngine.search`)
1. Ask the rules engine for all legal moves: `legal_moves = move_generator.get_legal_moves(board, side_to_move)`.
2. If none exist, return `Move.pass_move()`.
3. Loop through each `move` in `legal_moves`:
   ```python
   flips = len(move_generator.get_captured_discs(board, move, side_to_move))
   ```
4. Pick the `move` with the maximum `flips` (`nodes_explored = len(legal_moves)`, `depth_reached = 1`).
5. Compute the 9-factor `StrategicEvaluator` breakdown *only afterward* so the Play Arena UI can still display why the resulting board is healthy or risky.

#### D. Developer Mode Scenarios for Greedy
1. **`[1. Greedy] Greedy Works: Immediate Gain Matches Safe Corner (A1 +6)`** (`greedy-ideal-corner`)
   - *Situation:* `A1` flips 6 discs AND secures a permanent corner.
   - *Result:* All 4 algorithms pick `A1`, and Greedy finds it in just **8 nodes**!
2. **`[1. Greedy] Greedy Fails: X-Square Corner Giveaway Trap (B2 vs E1)`** (`greedy-xsquare-trap`)
   - *Situation:* `B2` flips **3** discs right now, while safe `E1` flips only **1** disc.
   - *What happens:* Greedy grabs `B2 (+3)`, which opens the diagonal directly into corner `A1` for White on the next move! Minimax, Alpha-Beta, and ProbCut look ahead, see White taking `A1`, and play `E1` instead.
3. **`[1. Greedy] Greedy Fails: High-Flip Frontier Bloat (B4 vs Quiet G5)`** (`greedy-frontier-trap`)
   - *Situation:* `B4` flips 3 discs (`+3`), leaving many exposed discs bordering empty squares, while `G5` flips just 1 disc quietly.
   - *What happens:* Greedy picks `B4` and loses future mobility; lookahead algorithms pick quiet `G5`.

---

### Algorithm 2: Minimax (`MinimaxSearchEngine`)

#### A. What is it? (Everyday Intuition)
Think of **Minimax** as playing chess or Othello in your head:
> *"If I play here, then my opponent will play their **best** reply against me. Then I'll play my **best** reply, and after `N` turns we'll see who ended up better off."*

To turn this into an algorithm, we build a **search tree** of future boards down to `max_depth` (`N` plies):
- Every turn where **you** move is called a **MAX** level (you want to **maximize** your score).
- Every turn where your **opponent** moves is called a **MIN** level (your opponent wants to **minimize** your score).
- At the bottom of the tree (`depth == 0`), we can't look any deeper, so our **Strategic Evaluator** gives the board a numerical score (e.g. `+189` means good for you, `-500` means bad for you).
- Then scores bubble up from bottom to top:
  - A **MIN** parent takes the **smallest** score among its children (assuming the opponent hurts you as much as possible).
  - A **MAX** parent takes the **largest** score among its children (assuming you pick your best safe option).

#### B. What problem does it solve?
Minimax solves **horizon blindness** and **multi-step adversarial planning**:
- **Trap avoidance:** It won't touch `B2` if White can immediately reply with `A1` (`-800` corner loss).
- **Short-term sacrifices:** It happily plays a 1-flip move now if that secures a corner or forces a pass 2–3 moves later.
- **Exactness within its horizon:** Within `max_depth`, Minimax never misses any line because it checks *every single legal move*.

#### C. How is it implemented in our codebase?
File: [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`MinimaxSearchEngine` $\rightarrow$ `_LookaheadSearchBase._minimax` with `_use_alpha_beta=False`)
1. **Base case (`depth <= 0` or board full / double-pass):** Return `evaluator.evaluate(board, root_player, side_to_move)` — always scored from `root_player`'s point of view!
2. **Forced pass handling:** If `legal_moves` is empty (and the opponent still has moves), pass the turn (`previous_passed=True`, `maximizing = not maximizing`) without losing the branch.
3. **Recursive expansion:** Loop over **all** `legal_moves`:
   - Apply move $\rightarrow$ `next_board`
   - Recurse with `depth - 1` and `maximizing = not maximizing`
   - If `maximizing`: keep the highest score (`score > best_score`).
   - If not `maximizing`: keep the lowest score (`score < best_score`).

#### D. Developer Mode Scenarios for Minimax
1. **`[2. Minimax] Minimax Solves: Low-Flip Corner & Multi-Step Planning (A1 vs D1)`** (`minimax-sacrifice-payoff`)
   - *Situation:* `D1` flips 3 discs right now (`Greedy` picks `D1`), while `A1` flips only 1 disc.
   - *Result:* Minimax (depth 4) searches **13,022 nodes** and picks **`A1` (`+1,031`)** because securing a corner dominates raw early flips.
2. **`[2. Minimax] Minimax Solves: Exploiting Forced Opponent Pass (E8 -> PASS -> H8)`** (`minimax-forced-pass-lookahead`)
   - *Situation:* Near the end of the game (3 empty squares), both `G7` and `E8` flip 2 discs (`Greedy` picks `G7`, ending the game early).
   - *Result:* Minimax sees that playing `E8` leaves White with **0 legal moves** (`Forced PASS` node visible right in the SVG tree!), letting Black play `H8` too for a massive `63–0` win!
3. **`[2. Minimax] Minimax Solves: Deeper Horizon Flips Choice (D1 -> B4 -> C1 -> F8)`** (`minimax-depth-reversal`)
   - *Situation:* Run this board at Depth 1, 2, 3, and 4 to watch the best move change (`B4` $\rightarrow$ `C1` $\rightarrow$ `F8` $\rightarrow$ `C1`) as deeper counterplay becomes visible!
   - *Limitation shown:* At Depth 4, Minimax needs **16,759 nodes** (and **51,617 nodes** on 16-move midgame boards!) — proving why we need Alpha-Beta Pruning.

---

### Algorithm 3: Alpha-Beta Pruning (`AlphaBetaSearchEngine`)

#### A. What is it? (Everyday Intuition)
Imagine you are a **MAX** player choosing between two moves:
- You finish analyzing **Move 1** and know for sure it gets you at least **`+150` points** (`alpha = 150`).
- Now you look at **Move 2**. On the very first reply to Move 2, your opponent (**MIN**) has a devastating counter-move that scores **`-400`**.

Ask yourself: **Can Move 2 ever be better than Move 1?**
**No!** Because your opponent gets to pick at that MIN node, they can already force you down to `-400` (or even lower). Checking Move 2's other 10 replies is **100% pointless** — even if one of them scores `+999`, your opponent would never let you play it; they would play the `-400` reply!

**Alpha-Beta Pruning** formalizes this common-sense shortcut with two bounds:
- **`alpha` (MAX's floor):** The highest score MAX is *already guaranteed* somewhere in the tree.
- **`beta` (MIN's ceiling):** The lowest score MIN is *already guaranteed* somewhere in the tree.
- **Cutoff rule:** Whenever **`alpha >= beta`**, stop checking remaining moves in the current loop immediately!

#### B. What problem does it solve?
- **Solves Minimax's exponential explosion with ZERO loss of accuracy:**
  - It is a **mathematically proven optimization**: at the same search depth, Alpha-Beta Pruning returns the **exact same move and exact same evaluation score** as Minimax.
  - Yet instead of exploring `O(b^d)` nodes, it skips **70% to 92%+** of the tree!

#### C. How is it implemented in our codebase?
File: [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`AlphaBetaSearchEngine` $\rightarrow$ `_LookaheadSearchBase._minimax` with `_use_alpha_beta=True`)
```python
if maximizing:
    alpha = max(alpha, score)
    if alpha >= beta:
        stats.ab_cutoffs += 1
        break  # Beta cutoff: MIN would never allow MAX to reach this branch!
else:
    beta = min(beta, score)
    if alpha >= beta:
        stats.ab_cutoffs += 1
        break  # Alpha cutoff: MAX already has a better option earlier in the tree!
```

#### D. Developer Mode Scenarios for Alpha-Beta Pruning
1. **`[3. Alpha-Beta] Alpha-Beta Solves: Identical Decision With 77%–91% Fewer Nodes`** (`alphabeta-pruning-tree`)
   - *Situation:* Compact midgame board.
   - *Result:* At **Depth 3**, Minimax and Alpha-Beta both pick **`H3` (`+132`)**, while nodes drop from **2,899 $\rightarrow$ 662** (`77.2%` pruned, **49 cutoffs** — clearly visible as red dashed **`✂ AB PRUNED`** branches in the SVG tree!). At **Depth 4**, nodes drop from **39,486 $\rightarrow$ 3,433** (`91.3%` pruned!).
2. **`[3. Alpha-Beta] Alpha-Beta Solves: Instant Cutoff After Strong Corner (A1)`** (`alphabeta-early-refutation`)
   - *Situation:* `A1` is available right at the start of the move list (`+3,722`), establishing a huge `alpha` bound immediately.
   - *Result:* Alpha-Beta cuts **1,251** Minimax nodes down to **402** nodes (`67.9%` saved) because sibling branches fail against `A1`'s massive score right away.

---

### Algorithm 4: ProbCut (`ProbCutSearchEngine`)

#### A. What is it? (Everyday Intuition)
Even with Alpha-Beta Pruning, searching 5 or 6 moves ahead in a complex midgame board can still examine **60,000+ nodes** because Alpha-Beta is *strict*: it refuses to prune a branch unless it has **100% mathematical proof** that the branch cannot beat `[alpha, beta]`.

**ProbCut** (*Probabilistic Cut*), invented by Michael Buro in 1995 specifically for Othello, asks a smarter engineering question:
> *"Before I search this subtree 4 or 5 moves deep, what if I run a super-cheap **1- or 2-move preview** first? If even after adding a generous safety cushion (`margin`), the preview is STILL far worse than `alpha` (or far better than `beta`), it is overwhelmingly likely the deep search will agree — so let's prune it right now!"*

Think of it like auditioning musicians: instead of letting every applicant play a 3-hour symphony, you listen to a 2-minute sample first; only the candidates close to the cut-off get the full 3-hour evaluation.

#### B. What problem does it solve?
- **Solves Alpha-Beta's deep-search speed wall:** Cuts another **40%–80%** of nodes *beyond* Alpha-Beta Pruning!
- **Enables deeper lookahead in real time:** Lets the AI reach Depth 5+ cleanly in Python where pure Minimax would freeze and even Alpha-Beta takes 4–5x longer.

#### C. How is it implemented in our codebase?
File: [`othello/ai/search/tree_search.py`](othello/ai/search/tree_search.py) (`ProbCutSearchEngine` $\rightarrow$ `_try_probcut`)

At any internal node with `depth >= 2` (`allow_probcut=True`):
1. Pick a cheap shallow preview depth:
   ```python
   shallow_depth = 1 if depth <= 3 else 2
   ```
2. **Upper-Bound (Beta) ProbCut Check** (when `beta` is finite):
   - Add our statistical safety margin (`probcut_margin = 160` by default): `beta_bound = beta + probcut_margin`.
   - Run a fast shallow Alpha-Beta search (`allow_probcut=False`) with the tightest possible 1-point window `[beta_bound - 1, beta_bound]`.
   - If `shallow_score >= beta_bound`: even a shallow preview easily beats `beta + margin`, so we **forward-prune** (`probcut_prunes += 1`) and return `beta`.
3. **Lower-Bound (Alpha) ProbCut Check** (when `alpha` is finite):
   - Subtract the safety margin: `alpha_bound = alpha - probcut_margin`.
   - Run a fast shallow Alpha-Beta search with window `[alpha_bound, alpha_bound + 1]`.
   - If `shallow_score <= alpha_bound`: even with the safety cushion, this subtree looks way below `alpha`, so we **forward-prune** (`probcut_prunes += 1`) and return `alpha`.
4. If the shallow preview falls inside `(alpha - margin, beta + margin)` (meaning the position is close or uncertain), ProbCut proceeds with the full depth-`d` Alpha-Beta search!

#### D. Honest Trade-Off (Speed vs. Mathematical Certainty)
Unlike Alpha-Beta Pruning, **ProbCut is NOT guaranteed to match Minimax 100% of the time**. Because it trusts a shallow preview (even with a `margin = 160` cushion), a sharp tactical surprise that only appears 4 or 5 moves deep can occasionally be pruned away if the 1- or 2-ply preview looks flat. That is why we include **both** a ProbCut victory scenario AND two ProbCut trade-off scenarios in Developer Mode!

#### E. Developer Mode Scenarios for ProbCut
1. **`[4. ProbCut] ProbCut Solves: Deep Midgame Explosion (79.7% Fewer Nodes Than Alpha-Beta)`** (`probcut-deep-speedup`)
   - *Situation:* 16-move complex midgame board searched at **Depth 5**.
   - *Result:* Alpha-Beta explores **64,698 nodes** (`F8`, `+1,173`), while ProbCut explores only **13,141 nodes** (**512 forward prunes**, **79.7% fewer nodes than Alpha-Beta!**) and picks the exact same winning move **`F8` (`+1,173`)**!
2. **`[4. ProbCut] ProbCut Trade-off: Speed vs. Certainty (Depth 4: F8 vs D6)`** (`probcut-tradeoff-risk`)
   - *Situation:* The same 16-move midgame board at **Depth 4**.
   - *Result:* Minimax = `F8 (771)` in **51,617 nodes**; Alpha-Beta = `F8 (771)` in **4,184 nodes**; ProbCut = `D6 (733)` in **2,053 nodes** (**50.9% fewer nodes than Alpha-Beta**, 38 forward prunes) — cleanly showing how ProbCut can trade a small score difference for >2x speed.
3. **`[4. ProbCut] ProbCut Trade-off: Tactical Endgame Sensitivity (8 Empty Squares)`** (`probcut-endgame-risk`)
   - *Situation:* Sharp 8-empty endgame at **Depth 5** where a deep move-order swing changes the game outcome.
   - *Result:* Minimax & Alpha-Beta find `C8 (+5,721)`, while ProbCut prunes the `C8` subtree based on its shallow preview and picks `F1`. Shows why exact Alpha-Beta is preferred in sharp tactical endgames while ProbCut shines in deep midgame search!

---

## 3. Web Interface Tour (How to Use & Demonstrate Everything)

Run `python main.py` and open **http://localhost:8080**.

### Tab 1: Play Arena
- **Match Configuration (Left):**
  - **Game Mode:** `Human vs AI`, `Local 2-Player`, or `AI vs AI (Auto / Step)`.
  - **Engine Backend:** Switch between `Bitboard (2×64-bit)` and `Array (8×8 Grid)` to verify both enforce identical WOF rules.
  - **Scoring Mode:** `Standard Disc Count` vs `WOF Championship`.
  - **White AI / Black AI:** Pick any of the 4 algorithms (`Greedy`, `Minimax`, `Alpha-Beta Pruning`, `ProbCut`), set `Search Depth` (`1–8`), `ProbCut Margin` (default `160`), and `Eval Profile`.
- **Board & Scoreboard (Center):**
  - Hover over yellow legal move hints (`+N`) to preview every opponent disc that will flip in cyan before clicking.
  - Tracks WOF Rule 1.4 physical reserves (`30` each + `+N borrowed` badges), forced passes, and clickable move-history replay.
- **AI Decision & Telemetry (Right):**
  - Shows `Selected Move`, `Nodes Explored`, `Alpha-Beta Cutoffs`, `ProbCut Prunes`, `Search Time` (NPS), `Principal Variation (PV)`, the **9-factor Strategic Position Breakdown** bars, and the ranked **Candidate Move Evaluation** table.

### Tab 2: Developer & Testing Workbench
1. **Canonical Rule & AI Scenarios (Left):** 21 one-click presets (10 WOF rules + 11 algorithm showcases), custom `B`/`W`/`.` board editor with `Undo Last Disk Edit`, and `Inspect Square` legality tester.
2. **Algorithm Demo & Live Decision Visualizer (Top Right):**
   - Pick any of the 4 algorithms and click **`Load Best Demo Board for Algorithm`** (or craft any custom board) and click **`Run & Visualize`**.
   - **Greedy** renders immediate flip bars; **Minimax**, **Alpha-Beta**, and **ProbCut** render an interactive **SVG Search Tree** (every score from the root player's view, red dashed **`✂ AB PRUNED`** branches, purple dashed **`⚡ PROBCUT`** forward-pruned branches, plus click-to-inspect node bounds `[alpha, beta]`!).
   - Click **`Compare All 4 Moves`** to run Greedy, Minimax, Alpha-Beta, and ProbCut side-by-side on the current board.
3. **Rule Engine & Bitboard Equivalence Inspector:** Proves `Array == Bitboard MATCH` with microsecond timings and 64-bit hex masks.
4. **Automated Random-Play Invariant Fuzzer:** Plays up to `2,000` full random games checking all WOF rule invariants.
5. **4-Algorithm Benchmark Comparison & AI vs AI Tournament Simulator:** Measures exact node reduction percentages (`vs Minimax`, `vs Alpha-Beta`) and win-rate series across algorithms.

---

## 4. Quick 2-Minute Demo Script (For Presenting)

1. **Show Greedy Trap (`greedy-xsquare-trap`):** Select `1. Greedy` $\rightarrow$ click **Load Best Demo Board** $\rightarrow$ show Greedy picking `B2 (+3)` and giving away corner `A1`. Then click **`Compare All 4 Moves`** to show Minimax, Alpha-Beta, and ProbCut all avoiding `B2` and picking `E1`!
2. **Show Alpha-Beta Pruning (`alphabeta-pruning-tree`):** Select `3. Alpha-Beta Pruning` $\rightarrow$ click **Load Best Demo Board** $\rightarrow$ point out the red dashed **`✂ AB PRUNED`** nodes in the SVG tree and the **77.2% node reduction** (identical move `H3`, identical score `132` as Minimax!).
3. **Show ProbCut Deep Speedup (`probcut-deep-speedup`):** Select `4. ProbCut` $\rightarrow$ click **Load Best Demo Board** (Depth 5) $\rightarrow$ point out the purple dashed **`⚡ PROBCUT`** nodes, the ProbCut events table, and how ProbCut cuts **64,698 Alpha-Beta nodes down to 13,141 (79.7% faster!)** while still choosing `F8 (+1,173)`!
4. **Show Play Arena:** Click **Send to Play Arena** (or switch to Tab 1) and play against ProbCut or Alpha-Beta with live capture previews and Strategic Breakdown bars!
