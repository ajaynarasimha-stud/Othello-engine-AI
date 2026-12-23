const COLS = ["A", "B", "C", "D", "E", "F", "G", "H"];

let appState = null;
let catalog = null;
let autoPlayTimer = null;
let replayIndex = null;
let hoverCaptures = new Set();

let devCompact = "...........................WB......BW...........................";
let devBrush = "B";
let devHistory = [];
let devHighlightMove = null;

const BEST_SCENARIO_BY_ALGO = {
    greedy: {
        id: "greedy-xsquare-trap",
        depth: 3,
        tip: "Greedy picks whichever move flips the most discs right now — grabbing B2 (+3) and handing corner A1 to White!"
    },
    minimax: {
        id: "minimax-sacrifice-payoff",
        depth: 4,
        tip: "Minimax explores every branch down to depth 4, sacrificing immediate flips (D1 +3) to secure corner A1 (+1,031)!"
    },
    alpha_beta: {
        id: "alphabeta-pruning-tree",
        depth: 3,
        tip: "Alpha-Beta Pruning gives the EXACT same move (H3) and score (132) as Minimax while cutting off red dashed branches (77.2% fewer nodes)!"
    },
    probcut: {
        id: "probcut-deep-speedup",
        depth: 5,
        tip: "ProbCut runs fast shallow Alpha-Beta checks to forward-prune purple dashed subtrees — cutting 64,698 Alpha-Beta nodes down to 13,141 (79.7% saved)!"
    }
};

async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
}

async function apiPost(url, payload = {}) {
    const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
}

function initTabs() {
    document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".tab-btn").forEach(b => {
                b.classList.remove("active");
                b.setAttribute("aria-selected", "false");
            });
            document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
            btn.classList.add("active");
            btn.setAttribute("aria-selected", "true");
            document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
        });
    });
}

function populateSelects() {
    ["white-algo", "black-algo", "tourn-a-algo", "tourn-b-algo"].forEach(id => {
        const el = document.getElementById(id);
        el.innerHTML = "";
        catalog.algorithms.forEach(a => {
            const opt = document.createElement("option");
            opt.value = a.name;
            opt.textContent = a.title;
            el.appendChild(opt);
        });
    });

    ["white-eval", "black-eval"].forEach(id => {
        const el = document.getElementById(id);
        el.innerHTML = "";
        catalog.evaluationProfiles.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.name;
            opt.textContent = p.name;
            el.appendChild(opt);
        });
    });

    document.getElementById("white-algo").value = "PROBCUT";
    document.getElementById("black-algo").value = "ALPHA_BETA";
    document.getElementById("tourn-a-algo").value = "ALPHA_BETA";
    document.getElementById("tourn-b-algo").value = "GREEDY";

    const scSel = document.getElementById("dev-scenario-select");
    scSel.innerHTML = "";
    catalog.scenarios.forEach(s => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `[${s.category}] ${s.title}`;
        scSel.appendChild(opt);
    });
    scSel.addEventListener("change", () => applyScenarioPreset(scSel.value, true));
    applyScenarioPreset(catalog.scenarios[0].id, false);
}

function renderBoardGrid(containerEl, compactBoard, options = {}) {
    const {
        legalMap = new Map(),
        lastMove = null,
        chosenHighlight = null,
        flippedSet = new Set(),
        interactive = false,
        onCellClick = null,
        onCellHover = null
    } = options;

    containerEl.innerHTML = "";

    const cornerTL = document.createElement("div");
    cornerTL.className = "coord-cell";
    containerEl.appendChild(cornerTL);
    for (let c = 0; c < 8; c++) {
        const h = document.createElement("div");
        h.className = "coord-cell";
        h.textContent = COLS[c];
        containerEl.appendChild(h);
    }

    for (let r = 0; r < 8; r++) {
        const rowLbl = document.createElement("div");
        rowLbl.className = "coord-cell";
        rowLbl.textContent = String(r + 1);
        containerEl.appendChild(rowLbl);

        for (let c = 0; c < 8; c++) {
            const idx = r * 8 + c;
            const coord = `${COLS[c]}${r + 1}`;
            const ch = compactBoard[idx];

            const cell = document.createElement("div");
            cell.className = "board-cell";
            if ((r + c) % 2 === 1) cell.classList.add("alt");
            if (lastMove === coord) cell.classList.add("last-move");
            if (chosenHighlight === coord) cell.classList.add("demo-chosen");
            if (hoverCaptures.has(coord)) cell.classList.add("preview-capture");

            const legalInfo = legalMap.get(coord);
            if (interactive && legalInfo) {
                cell.classList.add("legal");
                const hint = document.createElement("div");
                hint.className = "legal-hint";
                cell.appendChild(hint);

                const tag = document.createElement("span");
                tag.className = "legal-count-tag";
                tag.textContent = `+${legalInfo.flipCount}`;
                cell.appendChild(tag);

                cell.addEventListener("mouseenter", () => onCellHover && onCellHover(legalInfo));
                cell.addEventListener("mouseleave", () => onCellHover && onCellHover(null));
                cell.addEventListener("click", () => onCellClick && onCellClick(coord));
            } else if (!interactive && onCellClick) {
                cell.classList.add("dev-clickable");
                cell.addEventListener("click", () => onCellClick(idx, coord));
            }

            if (ch === "B" || ch === "W") {
                const disc = document.createElement("div");
                disc.className = `disc ${ch === "B" ? "black" : "white"}`;
                if (flippedSet.has(coord)) disc.classList.add("flipped-ring");
                cell.appendChild(disc);
            }
            containerEl.appendChild(cell);
        }
    }
}

function renderPlayArena() {
    if (!appState) return;
    const isReplaying = replayIndex !== null && appState.history[replayIndex];
    const displayedRecord = isReplaying ? appState.history[replayIndex] : null;
    const compact = isReplaying ? displayedRecord.boardSnapshotCompact : appState.compactBoard;

    const lastMoveObj = isReplaying
        ? displayedRecord
        : (appState.history.length > 0 ? appState.history[appState.history.length - 1] : null);
    const lastMove = lastMoveObj && !lastMoveObj.isPass ? lastMoveObj.move : null;
    const flippedSet = new Set(lastMoveObj ? lastMoveObj.captured : []);

    const legalMap = new Map();
    const humanCanClick = !isReplaying && !appState.gameOver && !appState.isAiTurn && !appState.mustPass;
    if (humanCanClick) {
        appState.legalMoves.forEach(m => legalMap.set(m.move, m));
    }

    renderBoardGrid(document.getElementById("play-board"), compact, {
        legalMap,
        lastMove,
        flippedSet,
        interactive: humanCanClick,
        onCellClick: async coord => {
            hoverCaptures.clear();
            await submitHumanMove(coord);
        },
        onCellHover: legalInfo => {
            hoverCaptures = new Set(legalInfo ? legalInfo.captured : []);
            document.getElementById("hover-capture-info").textContent = legalInfo
                ? `${legalInfo.move}: flips ${legalInfo.flipCount} (${legalInfo.captured.join(", ")})`
                : "";
            document.querySelectorAll("#play-board .board-cell").forEach((el, idx) => {
                const r = Math.floor(idx / 8);
                const c = idx % 8;
                const coord = `${COLS[c]}${r + 1}`;
                el.classList.toggle("preview-capture", hoverCaptures.has(coord));
            });
        }
    });

    const res = appState.result;
    document.getElementById("score-black").textContent = res.effectiveBlackScore;
    document.getElementById("score-white").textContent = res.effectiveWhiteScore;
    document.getElementById("score-diff").textContent =
        (res.effectiveScoreDifference > 0 ? "+" : "") + res.effectiveScoreDifference;
    document.getElementById("score-empty").textContent = res.emptyCount;
    document.getElementById("wof-preview").textContent =
        `Raw: ${res.blackCount}-${res.whiteCount} | WOF: ${res.wofBlackScore}-${res.wofWhiteScore}`;

    document.getElementById("res-black").textContent = appState.discSupply.blackReserve;
    document.getElementById("res-white").textContent = appState.discSupply.whiteReserve;
    const bb = document.getElementById("borrow-black");
    const bw = document.getElementById("borrow-white");
    bb.classList.toggle("hidden", appState.discSupply.blackBorrowed === 0);
    bb.textContent = `+${appState.discSupply.blackBorrowed} borrowed`;
    bw.classList.toggle("hidden", appState.discSupply.whiteBorrowed === 0);
    bw.textContent = `+${appState.discSupply.whiteBorrowed} borrowed`;

    document.getElementById("card-black").classList.toggle("active-turn", !appState.gameOver && appState.currentPlayer === "BLACK");
    document.getElementById("card-white").classList.toggle("active-turn", !appState.gameOver && appState.currentPlayer === "WHITE");

    const banner = document.getElementById("status-banner");
    banner.classList.toggle("pass-alert", appState.mustPass && !appState.gameOver);
    banner.classList.toggle("game-over", appState.gameOver);
    document.getElementById("status-text").textContent = isReplaying
        ? `Replaying Ply #${displayedRecord.ply}: ${displayedRecord.player} played ${displayedRecord.move}`
        : appState.statusMessage;

    document.getElementById("btn-pass").classList.toggle("hidden", !(appState.mustPass && !appState.gameOver && !appState.isAiTurn));
    document.getElementById("btn-undo").disabled = !appState.canUndo || isReplaying;
    document.getElementById("btn-ai-step").disabled = appState.gameOver || isReplaying;
    document.getElementById("btn-exit-replay").classList.toggle("hidden", !isReplaying);
    document.getElementById("btn-auto-aivsai").classList.toggle("hidden", appState.gameMode !== "AI_VS_AI");

    const whiteBadge = document.getElementById("white-ai-badge");
    const blackBadge = document.getElementById("black-ai-badge");
    const whiteIsAi = appState.gameMode === "AI_VS_AI"
        || (appState.gameMode === "HUMAN_VS_AI" && appState.humanColor === "BLACK");
    const blackIsAi = appState.gameMode === "AI_VS_AI"
        || (appState.gameMode === "HUMAN_VS_AI" && appState.humanColor === "WHITE");
    whiteBadge.textContent = whiteIsAi ? "AI Active" : "Human";
    whiteBadge.className = whiteIsAi ? "badge small exact" : "badge small";
    blackBadge.textContent = blackIsAi ? "AI Active" : "Human";
    blackBadge.className = blackIsAi ? "badge small exact" : "badge small";

    renderHistory();
    renderTelemetry();
}

function renderHistory() {
    const container = document.getElementById("move-history");
    container.innerHTML = "";
    if (appState.history.length === 0) {
        container.innerHTML = `<span class="muted-note">No moves played yet.</span>`;
        return;
    }
    appState.history.forEach((h, idx) => {
        const chip = document.createElement("button");
        chip.className = "move-chip";
        if (replayIndex === idx) chip.classList.add("active-replay");
        const side = h.player === "BLACK" ? "B" : "W";
        chip.textContent = h.isPass
            ? `#${h.ply} ${side}: PASS`
            : `#${h.ply} ${side}: ${h.move} (+${h.flipCount})`;
        chip.title = h.aiSummary || "";
        chip.addEventListener("click", () => {
            replayIndex = replayIndex === idx ? null : idx;
            renderPlayArena();
        });
        container.appendChild(chip);
    });
}

function renderTelemetry() {
    const ai = appState.lastAiSearch;
    const badge = document.getElementById("strategy-class-badge");
    const honesty = document.getElementById("honesty-note");

    if (!ai) {
        badge.className = "badge info";
        badge.textContent = "Awaiting AI Move";
        ["m-move", "m-algo", "m-backend", "m-depth", "m-nodes", "m-cutoffs", "m-probcut", "m-legal", "m-time", "m-eval"].forEach(id => {
            document.getElementById(id).textContent = "-";
        });
        document.getElementById("m-pv").textContent = "Play a move or click Step AI Move to inspect search telemetry.";
        renderBreakdown(appState.liveEvaluation);
        document.querySelector("#candidates-table tbody").innerHTML = "";
        return;
    }

    if (ai.classification === "GREEDY_MYOPIC") {
        badge.className = "badge baseline";
        badge.textContent = "1-Ply Greedy";
        honesty.textContent = "Greedy checks only immediate flips (depth 1) without simulating opponent replies.";
    } else if (ai.classification === "EXACT_MINIMAX") {
        badge.className = "badge heuristic";
        badge.textContent = "Exact Minimax";
        honesty.textContent = "Minimax explores every branch down to Search Depth assuming optimal counterplay.";
    } else if (ai.classification === "EXACT_ALPHA_BETA") {
        badge.className = "badge exact";
        badge.textContent = "Exact Alpha-Beta";
        honesty.textContent = "Alpha-Beta Pruning guarantees the exact same move and score as Minimax while cutting off provably irrelevant branches.";
    } else {
        badge.className = "badge info";
        badge.textContent = "ProbCut Pruning";
        honesty.textContent = "ProbCut uses fast shallow searches to forward-prune unlikely deep branches, trading a tiny risk of misprediction for faster search.";
    }

    document.getElementById("m-move").textContent = ai.selectedMove;
    document.getElementById("m-algo").textContent = ai.algorithmTitle;
    document.getElementById("m-backend").textContent = ai.representationUsed;
    document.getElementById("m-depth").textContent = String(ai.depthReached);
    document.getElementById("m-nodes").textContent = ai.nodesExplored.toLocaleString();
    document.getElementById("m-cutoffs").textContent = ai.alphaBetaCutoffs.toLocaleString();
    document.getElementById("m-probcut").textContent = ai.probcutPrunes.toLocaleString();
    document.getElementById("m-legal").textContent = String(ai.legalMovesCount);
    document.getElementById("m-time").textContent =
        `${ai.searchTimeMs.toFixed(2)} ms (${ai.nodesPerSecond.toLocaleString()} nps)`;
    document.getElementById("m-eval").textContent = String(ai.evaluationScore);
    document.getElementById("m-pv").textContent =
        `PV: ${ai.principalVariation.join(" -> ")} | ${ai.outcomeDescription}`;

    renderBreakdown(ai.evaluationBreakdown || appState.liveEvaluation);

    const tbody = document.querySelector("#candidates-table tbody");
    tbody.innerHTML = "";
    ai.rootCandidates.forEach(c => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${c.move}</strong></td><td>${c.score}</td><td>+${c.immediateFlips}</td><td>${c.note}</td>`;
        tbody.appendChild(tr);
    });
}

function renderBreakdown(bd) {
    if (!bd) return;
    document.getElementById("eval-phase-badge").textContent = bd.phaseLabel;
    const container = document.getElementById("eval-breakdown");
    const items = [
        { label: `Corners (${bd.ownCorners} vs ${bd.oppCorners})`, val: bd.cornerScore },
        { label: "X/C Corner Safety", val: bd.cornerAdjacentScore },
        { label: `Mobility (${bd.ownMobility} vs ${bd.oppMobility})`, val: bd.mobilityScore },
        { label: `Stable Discs (${bd.ownStableDiscs} vs ${bd.oppStableDiscs})`, val: bd.stabilityScore },
        { label: `Frontier (${bd.ownFrontierDiscs} vs ${bd.oppFrontierDiscs})`, val: bd.frontierScore },
        { label: "Edge Stability", val: bd.edgeScore },
        { label: "Parity", val: bd.parityScore },
        { label: "Disc Count Diff", val: bd.discCountScore },
        { label: "Positional Weights", val: bd.positionalScore }
    ];
    const maxAbs = Math.max(100, ...items.map(i => Math.abs(i.val)));
    container.innerHTML = "";
    items.forEach(item => {
        const pct = Math.min(100, Math.round((Math.abs(item.val) / maxAbs) * 100));
        const row = document.createElement("div");
        row.className = "factor-row";
        row.innerHTML = `
            <span>${item.label}</span>
            <div class="factor-bar-bg">
                <div class="factor-bar-fill ${item.val >= 0 ? "pos" : "neg"}" style="width: ${pct}%"></div>
            </div>
            <strong style="text-align:right; color:${item.val >= 0 ? "#34d399" : "#f87171"}">${item.val >= 0 ? "+" : ""}${item.val}</strong>
        `;
        container.appendChild(row);
    });
}

async function submitHumanMove(coord) {
    try {
        appState = await apiPost("/api/game/move", { move: coord });
        replayIndex = null;
        renderPlayArena();

        if (!appState.gameOver && appState.isAiTurn) {
            await triggerAiMoveSequence();
        }
    } catch (e) {
        alert(e.message);
    }
}

async function triggerAiMoveSequence() {
    while (appState && !appState.gameOver && appState.isAiTurn) {
        await new Promise(r => setTimeout(r, 120));
        appState = await apiPost("/api/game/ai-step", {});
        renderPlayArena();
    }
}

function readConfigPayload(reset) {
    return {
        gameMode: document.getElementById("cfg-mode").value,
        humanColor: document.getElementById("cfg-human-color").value,
        representationType: document.getElementById("cfg-rep").value,
        scoringMode: document.getElementById("cfg-scoring").value,
        reset,
        whiteAi: {
            algorithm: document.getElementById("white-algo").value,
            maxDepth: Number(document.getElementById("white-depth").value),
            probcutMargin: Number(document.getElementById("white-margin").value),
            evaluationProfile: document.getElementById("white-eval").value
        },
        blackAi: {
            algorithm: document.getElementById("black-algo").value,
            maxDepth: Number(document.getElementById("black-depth").value),
            probcutMargin: Number(document.getElementById("black-margin").value),
            evaluationProfile: document.getElementById("black-eval").value
        }
    };
}

function pushDevHistory() {
    devHistory.push({
        compact: devCompact,
        side: document.getElementById("dev-side").value
    });
    if (devHistory.length > 80) devHistory.shift();
    updateDevUndoButton();
}

function updateDevUndoButton() {
    const btn = document.getElementById("btn-dev-undo");
    if (btn) btn.disabled = devHistory.length === 0;
}

function undoDevEdit() {
    if (devHistory.length === 0) return;
    const prev = devHistory.pop();
    devCompact = prev.compact;
    document.getElementById("dev-side").value = prev.side;
    devHighlightMove = null;
    updateDevUndoButton();
    renderDevBoard();
    runDevInspect();
}

function applyScenarioPreset(id, recordHistory = false) {
    const preset = catalog.scenarios.find(s => s.id === id);
    if (!preset) return;
    if (recordHistory && preset.compactBoard !== devCompact) {
        pushDevHistory();
    }
    devCompact = preset.compactBoard;
    devHighlightMove = null;
    document.getElementById("dev-scenario-select").value = id;
    document.getElementById("dev-compact").value = devCompact;
    document.getElementById("dev-side").value = preset.sideToMove;
    document.getElementById("dev-test-square").value = preset.suggestedSquare || "";
    document.getElementById("dev-scenario-box").innerHTML = `
        <strong>${preset.title}</strong><br>
        <span>${preset.description}</span><br>
        <em style="color:#38bdf8;">Expected Check: ${preset.expectedCheck}</em>
    `;
    renderDevBoard();
    runDevInspect();
}

function renderDevBoard() {
    document.getElementById("dev-compact").value = devCompact;
    updateDevUndoButton();
    renderBoardGrid(document.getElementById("dev-board"), devCompact, {
        interactive: false,
        chosenHighlight: devHighlightMove,
        onCellClick: (idx, coord) => {
            if (devBrush === "TEST") {
                document.getElementById("dev-test-square").value = coord;
                runDevInspect();
                return;
            }
            if (devCompact[idx] === devBrush) return;
            pushDevHistory();
            const arr = devCompact.split("");
            arr[idx] = devBrush;
            devCompact = arr.join("");
            devHighlightMove = null;
            renderDevBoard();
            runDevInspect();
        }
    });
}

async function runDevInspect() {
    try {
        devCompact = document.getElementById("dev-compact").value.trim() || devCompact;
        const data = await apiPost("/api/dev/inspect", {
            compactBoard: devCompact,
            sideToMove: document.getElementById("dev-side").value,
            testSquare: document.getElementById("dev-test-square").value.trim(),
            scoringMode: document.getElementById("cfg-scoring").value
        });

        const eqBadge = document.getElementById("dev-eq-badge");
        eqBadge.className = data.arrayVsBitboardMatch ? "badge exact" : "badge err";
        eqBadge.textContent = data.arrayVsBitboardMatch ? "Array == Bitboard MATCH" : "DIVERGENCE!";

        document.getElementById("dev-legal-count").textContent = `${data.legalMoves.length} move(s)`;
        document.getElementById("dev-flags").textContent = `Pass: ${data.mustPass} | Over: ${data.gameOver}`;
        document.getElementById("dev-timings").textContent =
            `${data.arrayMoveGenMicros.toFixed(1)} µs vs ${data.bitboardMoveGenMicros.toFixed(1)} µs`;
        const r = data.result;
        document.getElementById("dev-std-score").textContent =
            `B:${r.blackCount} W:${r.whiteCount} E:${r.emptyCount} (${r.scoreDifference >= 0 ? "+" : ""}${r.scoreDifference})`;
        document.getElementById("dev-wof-score").textContent =
            `B:${r.wofBlackScore} W:${r.wofWhiteScore} (${r.draw ? "Draw" : (r.winner || "-")})`;
        document.getElementById("dev-phase").textContent = data.gamePhase;
        document.getElementById("dev-bb-black").textContent = data.blackBitboardHex;
        document.getElementById("dev-bb-white").textContent = data.whiteBitboardHex;

        const diagEl = document.getElementById("dev-square-diag");
        if (data.squareDiagnostic) {
            diagEl.classList.remove("hidden");
            diagEl.className = `diag-box ${data.squareDiagnostic.legal ? "ok" : "err"}`;
            diagEl.textContent = data.squareDiagnostic.reason;
        } else {
            diagEl.classList.add("hidden");
        }

        const listEl = document.getElementById("dev-legal-list");
        listEl.innerHTML = "";
        if (data.legalMoves.length === 0) {
            listEl.innerHTML = `<span class="muted-note">No legal moves available for ${data.sideToMove}.</span>`;
        } else {
            data.legalMoves.forEach(m => {
                const chip = document.createElement("span");
                chip.className = "legal-chip";
                chip.textContent = `${m.move} (+${m.flipCount}: ${m.captured.join(",")})`;
                listEl.appendChild(chip);
            });
        }
    } catch (e) {
        alert(e.message);
    }
}

async function runFuzzer() {
    const out = document.getElementById("fuzz-output");
    out.textContent = "Running randomized full-game invariant verification...";
    try {
        const games = Number(document.getElementById("fuzz-games").value) || 200;
        const data = await apiPost("/api/dev/fuzz", { games });
        out.innerHTML = `
            <div class="diag-box ${data.passed ? "ok" : "err"}">
                <strong>${data.passed ? "ALL INVARIANTS PASSED" : "INVARIANT FAILURE"}</strong> &mdash;
                ${data.gamesSimulated} games (${data.totalPlies} plies) simulated in ${data.elapsedMs.toFixed(1)} ms.
                Forced passes: ${data.totalForcedPasses} | Early endings w/ empty squares: ${data.earlyEndingsWithEmptySquares} |
                Reserve borrow events: ${data.borrowEvents} | B:${data.blackWins} W:${data.whiteWins} D:${data.draws}
            </div>
            <ul class="guide-list">${data.verifiedInvariants.map(v => `<li>${v}</li>`).join("")}</ul>
        `;
    } catch (e) {
        out.textContent = "Error: " + e.message;
    }
}

async function runStageComparison() {
    const tbody = document.querySelector("#stage-bench-table tbody");
    tbody.innerHTML = `<tr><td colspan="12">Running 4-algorithm benchmark...</td></tr>`;
    try {
        const depth = Number(document.getElementById("bench-depth").value) || 4;
        const data = await apiPost("/api/dev/compare-stages", {
            compactBoard: devCompact,
            sideToMove: document.getElementById("dev-side").value,
            depth,
            probcutMargin: Number(document.getElementById("white-margin").value) || 160,
            scoringMode: document.getElementById("cfg-scoring").value
        });
        tbody.innerHTML = "";
        data.entries.forEach(e => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${e.stage}</strong></td>
                <td>${e.title}</td>
                <td><strong>${e.selectedMove}</strong></td>
                <td>${e.depthReached}</td>
                <td>${e.nodesExplored.toLocaleString()}</td>
                <td>${e.alphaBetaCutoffs.toLocaleString()}</td>
                <td>${e.probcutPrunes.toLocaleString()}</td>
                <td>${e.nodeReductionVsMinimaxPct > 0 ? e.nodeReductionVsMinimaxPct.toFixed(1) + "%" : "-"}</td>
                <td>${e.nodeReductionVsAbPct !== 0 ? e.nodeReductionVsAbPct.toFixed(1) + "%" : "-"}</td>
                <td>${e.timeMs.toFixed(2)}</td>
                <td>${e.nodesPerSec.toLocaleString()}</td>
                <td>${e.evaluationScore}</td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="12">${e.message}</td></tr>`;
    }
}

async function runTournamentSeries() {
    const out = document.getElementById("tourn-summary");
    out.textContent = "Playing AI vs AI series...";
    try {
        const data = await apiPost("/api/dev/match-series", {
            games: Number(document.getElementById("tourn-games").value) || 6,
            randomOpeningPlies: Number(document.getElementById("tourn-open").value) || 2,
            swapColorsHalfway: true,
            scoringMode: document.getElementById("cfg-scoring").value,
            playerA: {
                algorithm: document.getElementById("tourn-a-algo").value,
                maxDepth: Number(document.getElementById("tourn-a-depth").value) || 4,
                probcutMargin: 160
            },
            playerB: {
                algorithm: document.getElementById("tourn-b-algo").value,
                maxDepth: Number(document.getElementById("tourn-b-depth").value) || 1,
                probcutMargin: 160
            }
        });
        out.innerHTML = `
            <div class="diag-box ok">
                <strong>${data.playerATitle}</strong> vs <strong>${data.playerBTitle}</strong> (${data.totalGames} games):<br>
                A Wins: <strong>${data.playerAWins} (${data.playerAWinRatePct.toFixed(1)}%)</strong> |
                B Wins: <strong>${data.playerBWins} (${data.playerBWinRatePct.toFixed(1)}%)</strong> |
                Draws: <strong>${data.draws} (${data.drawRatePct.toFixed(1)}%)</strong><br>
                Avg Duration: ${data.avgGameDurationMs.toFixed(1)} ms | Avg Plies: ${data.avgPliesPerGame.toFixed(1)} |
                Avg Disc Margin: ${data.avgFinalAbsDiscMargin.toFixed(1)} |
                Avg Nodes/Move &mdash; A: ${Math.round(data.playerAAvgNodesPerMove).toLocaleString()}, B: ${Math.round(data.playerBAvgNodesPerMove).toLocaleString()}
            </div>
        `;
    } catch (e) {
        out.textContent = "Error: " + e.message;
    }
}

function wireEvents() {
    document.getElementById("btn-apply-new").addEventListener("click", async () => {
        stopAutoPlay();
        appState = await apiPost("/api/game/config", readConfigPayload(true));
        replayIndex = null;
        renderPlayArena();
        if (!appState.gameOver && appState.isAiTurn && appState.gameMode !== "AI_VS_AI") {
            await triggerAiMoveSequence();
        }
    });

    document.getElementById("btn-apply-live").addEventListener("click", async () => {
        appState = await apiPost("/api/game/config", readConfigPayload(false));
        renderPlayArena();
        if (!appState.gameOver && appState.isAiTurn && appState.gameMode !== "AI_VS_AI") {
            await triggerAiMoveSequence();
        }
    });

    document.getElementById("btn-reset").addEventListener("click", async () => {
        stopAutoPlay();
        appState = await apiPost("/api/game/new", {});
        replayIndex = null;
        renderPlayArena();
        if (!appState.gameOver && appState.isAiTurn && appState.gameMode !== "AI_VS_AI") {
            await triggerAiMoveSequence();
        }
    });

    document.getElementById("btn-undo").addEventListener("click", async () => {
        stopAutoPlay();
        appState = await apiPost("/api/game/undo", {});
        replayIndex = null;
        renderPlayArena();
    });

    document.getElementById("btn-pass").addEventListener("click", async () => {
        appState = await apiPost("/api/game/pass", {});
        renderPlayArena();
        if (!appState.gameOver && appState.isAiTurn) {
            await triggerAiMoveSequence();
        }
    });

    document.getElementById("btn-ai-step").addEventListener("click", async () => {
        if (appState.gameOver) return;
        appState = await apiPost("/api/game/ai-step", {});
        replayIndex = null;
        renderPlayArena();
    });

    document.getElementById("btn-auto-aivsai").addEventListener("click", () => {
        if (autoPlayTimer) {
            stopAutoPlay();
        } else {
            document.getElementById("btn-auto-aivsai").textContent = "Pause Auto-Play";
            autoPlayTimer = setInterval(async () => {
                if (!appState || appState.gameOver || appState.gameMode !== "AI_VS_AI") {
                    stopAutoPlay();
                    return;
                }
                appState = await apiPost("/api/game/ai-step", {});
                renderPlayArena();
            }, 260);
        }
    });

    document.getElementById("btn-exit-replay").addEventListener("click", () => {
        replayIndex = null;
        renderPlayArena();
    });

    document.querySelectorAll(".brush-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".brush-btn").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            devBrush = btn.dataset.brush;
        });
    });

    document.getElementById("btn-dev-inspect").addEventListener("click", () => {
        const typed = document.getElementById("dev-compact").value.trim();
        if (typed.length === 64 && typed !== devCompact) {
            pushDevHistory();
            devCompact = typed;
            renderDevBoard();
        }
        runDevInspect();
    });
    document.getElementById("dev-side").addEventListener("change", runDevInspect);
    document.getElementById("btn-dev-undo").addEventListener("click", undoDevEdit);
    document.getElementById("btn-dev-initial").addEventListener("click", () => {
        pushDevHistory();
        devCompact = "...........................WB......BW...........................";
        devHighlightMove = null;
        renderDevBoard();
        runDevInspect();
    });
    document.getElementById("btn-dev-clear").addEventListener("click", () => {
        pushDevHistory();
        devCompact = ".".repeat(64);
        devHighlightMove = null;
        renderDevBoard();
        runDevInspect();
    });
    document.getElementById("btn-dev-load-live").addEventListener("click", async () => {
        stopAutoPlay();
        const compact = document.getElementById("dev-compact").value.trim();
        const payload = {
            compactBoard: compact,
            sideToMove: document.getElementById("dev-side").value
        };
        if (document.getElementById("dev-scenario-select").value === "supply-exhaustion") {
            const empties = (compact.match(/\./g) || []).length;
            payload.blackReserve = 0;
            payload.whiteReserve = empties;
        }
        appState = await apiPost("/api/game/load-board", payload);
        replayIndex = null;
        renderPlayArena();
        document.querySelector('.tab-btn[data-tab="play"]').click();
    });

    document.getElementById("demo-algo-select").addEventListener("change", updateDemoHintBar);
    document.getElementById("btn-load-best-demo").addEventListener("click", () => {
        const algoKey = document.getElementById("demo-algo-select").value;
        const rec = BEST_SCENARIO_BY_ALGO[algoKey];
        if (rec) {
            applyScenarioPreset(rec.id, true);
            document.getElementById("demo-depth").value = String(rec.depth);
            runDemoAlgorithm();
        }
    });
    document.getElementById("btn-run-demo-algo").addEventListener("click", runDemoAlgorithm);
    document.getElementById("btn-compare-all-moves").addEventListener("click", compareAllMovesOnDevBoard);
    updateDemoHintBar();

    document.getElementById("btn-run-fuzz").addEventListener("click", runFuzzer);
    document.getElementById("btn-run-stages").addEventListener("click", runStageComparison);
    document.getElementById("btn-run-series").addEventListener("click", runTournamentSeries);
}

function updateDemoHintBar() {
    const key = document.getElementById("demo-algo-select").value;
    const rec = BEST_SCENARIO_BY_ALGO[key];
    document.getElementById("demo-hint-bar").textContent = rec ? rec.tip : "";
}

async function runDemoAlgorithm() {
    const banner = document.getElementById("demo-result-banner");
    const treeWrap = document.getElementById("demo-tree-wrap");
    banner.classList.remove("hidden");
    banner.className = "diag-box";
    banner.textContent = "Running algorithm and generating visualization...";
    try {
        const algoKey = document.getElementById("demo-algo-select").value;
        const depth = Number(document.getElementById("demo-depth").value) || 3;
        const data = await apiPost("/api/dev/demo-trace", {
            compactBoard: devCompact,
            sideToMove: document.getElementById("dev-side").value,
            algoKey,
            depth,
            scoringMode: document.getElementById("cfg-scoring").value,
            evaluationProfile: document.getElementById("white-eval").value
        });

        devHighlightMove = (data.selectedMove && data.selectedMove !== "PASS") ? data.selectedMove : null;
        renderDevBoard();

        banner.className = "diag-box ok";
        banner.innerHTML = `
            <strong>${data.title}</strong><br>
            Chosen Move: <strong style="color:#38bdf8;font-size:1rem;">${data.selectedMove}</strong> |
            Score: <strong>${data.score}</strong> |
            Nodes Explored: <strong>${data.nodesExplored.toLocaleString()}</strong> |
            AB Cutoffs: <strong>${data.cutoffs.toLocaleString()}</strong> |
            ProbCut Prunes: <strong>${(data.probcutPrunes || 0).toLocaleString()}</strong> |
            Time: <strong>${data.timeMs.toFixed(2)} ms</strong><br>
            <span>${data.explanation}</span>
        `;

        if (data.tree && data.tree.treeNodes && data.tree.treeNodes.length > 0) {
            treeWrap.classList.remove("hidden");
            renderSvgTree(data.tree);
        } else {
            treeWrap.classList.add("hidden");
        }

        renderDemoSpecificVisual(data);
    } catch (e) {
        banner.className = "diag-box err";
        banner.textContent = e.message;
    }
}

function renderSvgTree(treeData) {
    const nodes = treeData.treeNodes;
    const scrollEl = document.getElementById("demo-tree-svg-scroll");
    const infoEl = document.getElementById("demo-tree-node-info");
    scrollEl.innerHTML = "";

    const byId = new Map();
    const childrenOf = new Map();
    nodes.forEach(n => {
        byId.set(n.id, n);
        childrenOf.set(n.id, []);
    });
    nodes.forEach(n => {
        if (n.parentId !== null && childrenOf.has(n.parentId)) {
            childrenOf.get(n.parentId).push(n);
        }
    });

    const COL_W = 92;
    const ROW_H = 82;
    const PAD_X = 56;
    const PAD_Y = 38;
    let leafSlot = 0;
    let maxDepth = 0;

    function layout(node) {
        if (node.depth > maxDepth) maxDepth = node.depth;
        const kids = childrenOf.get(node.id) || [];
        node._y = node.depth * ROW_H + PAD_Y;
        if (kids.length === 0) {
            node._x = leafSlot * COL_W + PAD_X;
            leafSlot++;
        } else {
            kids.forEach(layout);
            node._x = (kids[0]._x + kids[kids.length - 1]._x) / 2;
        }
    }
    layout(nodes[0]);

    const svgW = Math.max(580, leafSlot * COL_W + PAD_X);
    const svgH = (maxDepth + 1) * ROW_H + 34;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", String(svgW));
    svg.setAttribute("height", String(svgH));

    const styleMap = {
        root: { fill: "#1e293b", stroke: "#facc15", dash: "" },
        pv: { fill: "#422006", stroke: "#facc15", dash: "" },
        evaluated: { fill: "#0c4a6e", stroke: "#38bdf8", dash: "" },
        pruned: { fill: "#450a0a", stroke: "#ef4444", dash: "4,3" },
        probcut: { fill: "#3b0764", stroke: "#c084fc", dash: "4,3" },
        terminal: { fill: "#064e3b", stroke: "#34d399", dash: "" },
        pass: { fill: "#451a03", stroke: "#fbbf24", dash: "" }
    };

    nodes.forEach(n => {
        if (n.parentId === null) return;
        const p = byId.get(n.parentId);
        if (!p) return;
        const line = document.createElementNS(ns, "line");
        line.setAttribute("x1", String(p._x));
        line.setAttribute("y1", String(p._y + 20));
        line.setAttribute("x2", String(n._x));
        line.setAttribute("y2", String(n._y - 20));
        const st = styleMap[n.status] || styleMap.evaluated;
        const lineStroke = n.status === "pv"
            ? "#facc15"
            : (n.status === "pruned" ? "#ef4444" : (n.status === "probcut" ? "#c084fc" : "#475569"));
        line.setAttribute("stroke", lineStroke);
        line.setAttribute("stroke-width", n.status === "pv" ? "2.6" : "1.4");
        if (st.dash) line.setAttribute("stroke-dasharray", st.dash);
        svg.appendChild(line);
    });

    nodes.forEach(n => {
        const st = styleMap[n.status] || styleMap.evaluated;
        const g = document.createElementNS(ns, "g");
        g.style.cursor = "pointer";

        const rect = document.createElementNS(ns, "rect");
        rect.setAttribute("x", String(n._x - 38));
        rect.setAttribute("y", String(n._y - 20));
        rect.setAttribute("width", "76");
        rect.setAttribute("height", "40");
        rect.setAttribute("rx", "7");
        rect.setAttribute("fill", st.fill);
        rect.setAttribute("stroke", st.stroke);
        rect.setAttribute("stroke-width", n.status === "pv" ? "2.4" : "1.5");
        if (st.dash) rect.setAttribute("stroke-dasharray", st.dash);
        g.appendChild(rect);

        const title = document.createElementNS(ns, "text");
        title.setAttribute("x", String(n._x));
        title.setAttribute("y", String(n._y - 3));
        title.setAttribute("text-anchor", "middle");
        title.setAttribute("fill", "#f8fafc");
        title.setAttribute("font-size", "11");
        title.setAttribute("font-weight", "700");
        const prefix = n.status === "pruned" ? "✂ " : (n.status === "probcut" ? "⚡ " : "");
        title.textContent = `${prefix}${n.move}`;
        g.appendChild(title);

        const sub = document.createElementNS(ns, "text");
        sub.setAttribute("x", String(n._x));
        sub.setAttribute("y", String(n._y + 12));
        sub.setAttribute("text-anchor", "middle");
        sub.setAttribute("fill", n.status === "pruned" ? "#fca5a5" : (n.status === "probcut" ? "#e9d5ff" : "#cbd5e1"));
        sub.setAttribute("font-size", "10");
        sub.textContent = n.status === "pruned"
            ? "AB PRUNED"
            : (n.status === "probcut" ? "PROBCUT" : (n.score !== null ? `sc: ${n.score}` : n.role));
        g.appendChild(sub);

        g.addEventListener("click", () => {
            const bounds = (n.alpha !== null && n.beta !== null) ? ` | Window [${n.alpha}, ${n.beta}]` : "";
            infoEl.innerHTML = `<strong>Node ${n.move}</strong> (Depth ${n.depth}, ${n.player} / ${n.role}) | Status: <strong>${n.status.toUpperCase()}</strong> | Score: <strong>${n.score ?? "-"}</strong>${bounds} | ${n.note || ""}`;
        });
        svg.appendChild(g);
    });

    scrollEl.appendChild(svg);
    infoEl.textContent = treeData.treeTruncated
        ? `Showing first ${nodes.length} visual nodes of ${treeData.nodesVisited.toLocaleString()} total searched nodes (click any node to inspect).`
        : `Showing complete search tree (${nodes.length} nodes). Click any node to inspect.`;
}

function renderDemoSpecificVisual(data) {
    const container = document.getElementById("demo-specific-visual");
    const vd = data.visualData || {};
    container.innerHTML = "";

    if (data.visualType === "greedy") {
        const maxF = Math.max(1, ...vd.candidates.map(c => c.flips));
        container.innerHTML = `<div class="breakdown-list">${vd.candidates.map(c => `
            <div class="factor-row">
                <span><strong>${c.move}</strong> (${c.note})</span>
                <div class="factor-bar-bg"><div class="factor-bar-fill pos" style="width:${Math.round((c.flips / maxF) * 100)}%"></div></div>
                <strong>+${c.flips} flips</strong>
            </div>`).join("")}</div>`;
    } else if (data.visualType === "minimax") {
        container.innerHTML = `<div class="diag-box">
            <strong>Exhaustive Tree Search (Depth ${vd.depth}):</strong> Minimax visited every reachable node (<strong>${data.nodesExplored.toLocaleString()}</strong> nodes, <strong>0</strong> cutoffs). Notice how MAX levels pick the highest child score and MIN levels (opponent) pick the lowest.
        </div>`;
    } else if (data.visualType === "alpha_beta") {
        const cmp = vd.sameDepth
            ? `Minimax visited <strong>${vd.minimaxNodes.toLocaleString()}</strong> nodes &rarr; Alpha-Beta visited <strong>${vd.alphaBetaNodes.toLocaleString()}</strong> nodes (<strong>${vd.reductionPct.toFixed(1)}%</strong> pruned with identical score!)`
            : `Alpha-Beta visited <strong>${vd.alphaBetaNodes.toLocaleString()}</strong> nodes at depth ${document.getElementById("demo-depth").value} (Minimax capped at depth ${vd.minimaxDepth}: ${vd.minimaxNodes.toLocaleString()} nodes).`;
        container.innerHTML = `<div class="diag-box"><strong>Alpha-Beta Efficiency:</strong> ${cmp}</div>`;
    } else if (data.visualType === "probcut") {
        const eventsHtml = (vd.events && vd.events.length > 0)
            ? `<div class="table-wrap" style="margin-top:8px;"><table>
                <thead><tr><th>Subtree Move</th><th>Ply</th><th>Shallow Depth</th><th>Shallow Score</th><th>Threshold</th><th>Cut Type</th><th>Returned</th></tr></thead>
                <tbody>${vd.events.map(ev => `<tr>
                    <td><strong>${ev.move}</strong></td><td>${ev.ply}</td><td>d=${ev.shallowDepth}</td>
                    <td>${ev.shallowScore}</td><td>${ev.threshold}</td><td>${ev.cutType}</td><td>${ev.returned}</td>
                </tr>`).join("")}</tbody>
               </table></div>`
            : `<p class="muted-note" style="margin-top:6px;">No ProbCut forward prunes triggered at this margin/depth (try depth 4 or 5 on a midgame board).</p>`;
        container.innerHTML = `
            <div class="diag-box">
                <strong>ProbCut vs Alpha-Beta (Margin = ${vd.margin}):</strong>
                Alpha-Beta = <strong>${vd.alphaBetaNodes.toLocaleString()}</strong> nodes (${vd.alphaBetaMove}, score ${vd.alphaBetaScore}) &rarr;
                ProbCut = <strong>${vd.probcutNodes.toLocaleString()}</strong> nodes (<strong>${vd.probcutPrunes}</strong> forward prunes, <strong>${vd.reductionVsAbPct.toFixed(1)}%</strong> fewer nodes than Alpha-Beta).
            </div>${eventsHtml}`;
    }
}

async function compareAllMovesOnDevBoard() {
    const wrap = document.getElementById("demo-compare-wrap");
    const tbody = document.querySelector("#demo-compare-table tbody");
    wrap.classList.remove("hidden");
    tbody.innerHTML = `<tr><td colspan="10">Running all 4 algorithms on current board...</td></tr>`;
    try {
        const depth = Number(document.getElementById("demo-depth").value) || 3;
        const data = await apiPost("/api/dev/demo-compare-all", {
            compactBoard: devCompact,
            sideToMove: document.getElementById("dev-side").value,
            depth,
            scoringMode: document.getElementById("cfg-scoring").value,
            evaluationProfile: document.getElementById("white-eval").value
        });
        tbody.innerHTML = "";
        data.rows.forEach(r => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${r.stage}</strong></td>
                <td>${r.title}</td>
                <td><strong style="color:#38bdf8;">${r.selectedMove}</strong></td>
                <td>+${r.immediateFlips}</td>
                <td>${r.moveRole}</td>
                <td>${r.nodesExplored.toLocaleString()}</td>
                <td>${r.cutoffs.toLocaleString()}</td>
                <td>${r.probcutPrunes.toLocaleString()}</td>
                <td>${r.score}</td>
                <td>${r.timeMs.toFixed(2)}</td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="10">${e.message}</td></tr>`;
    }
}

function stopAutoPlay() {
    if (autoPlayTimer) {
        clearInterval(autoPlayTimer);
        autoPlayTimer = null;
    }
    document.getElementById("btn-auto-aivsai").textContent = "Auto-Play AI vs AI";
}

async function bootstrap() {
    initTabs();
    catalog = await apiGet("/api/dev/scenarios");
    populateSelects();
    appState = await apiGet("/api/state");
    wireEvents();
    renderPlayArena();
}

bootstrap().catch(err => {
    console.error(err);
    document.getElementById("status-text").textContent = "Failed to connect to Othello engine: " + err.message;
});
