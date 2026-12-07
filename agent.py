"""LangGraph-powered chess coach agent.

Graph: agent node (local Ollama model via OpenAI-compatible API) <-> tools node.
Conversation history is kept by a MemorySaver checkpointer (single local user,
fixed thread id). Board/game context lives in CTX and is shared with the web UI.
"""

from __future__ import annotations

import io
import json
import os
import re
import uuid
from typing import Annotated, TypedDict

import chess
import chess.engine
import chess.pgn
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import coach


def _load_env() -> None:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_env()

OLLAMA_BASE = "http://localhost:11434"
THREAD_ID = "default"


def _sf() -> str | None:
    return coach.find_stockfish()

# Shared board/game context, also read by app.py for the web UI.
CTX: dict = {
    "fen": chess.STARTING_FEN,
    "game": None,   # {"sans": [...], "fens": [...], "headers": {...}}
    "ply": 0,       # index into game["fens"]; None when position set manually
    "stack": [],    # fens for undo of manual/play_move pushes
    "demo": None,   # fens to animate once (set by play_line, popped by snapshot)
    "agent_color": None,  # which side the agent plays in vs-the-user mode
    "self_play": False,   # agent plays both sides, narrating
    "played": None,       # {"sans": [...], "fens": [...], "headers": {...}}
                         # recorded game for moves played this session
}


# ---------------------------------------------------------------- context helpers

def _current_board() -> chess.Board:
    return chess.Board(CTX["fen"])


def load_pgn_text(pgn_text: str) -> dict:
    """Parse a PGN, store the game in CTX, and return navigation data."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN")
    headers = {k: v for k, v in game.headers.items()
               if k in ("Event", "White", "Black", "Result", "Date")}
    board = game.board()
    fens = [board.fen()]
    sans = []
    ucis = []
    for move in game.mainline_moves():
        sans.append(board.san(move))
        ucis.append(move.uci())
        board.push(move)
        fens.append(board.fen())
    CTX["game"] = {"sans": sans, "fens": fens, "headers": headers,
                   "ucis": ucis, "opening": coach.detect_opening(ucis)}
    CTX["fen"] = fens[-1]
    CTX["ply"] = len(sans)
    CTX["stack"] = []
    return CTX["game"]


def coach_move(movetime_ms: int = 300) -> str:
    """Engine plays the side-to-move's best move (agent-as-opponent mode)."""
    board = _current_board()
    sf = _sf()
    if not sf:
        return "Stockfish not found — cannot move."
    mover = "White" if board.turn == chess.WHITE else "Black"
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        infos = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000),
                               multipv=3)
        if not isinstance(infos, list):
            infos = [infos]
        alts = []
        for e in infos[1:]:
            if e.get("pv"):
                s = e["score"].white()
                cp = s.score() if not s.is_mate() else (9000 if s.score() > 0 else -9000)
                alts.append(f"{board.san(e['pv'][0])} ({(cp or 0)/100:+.1f})")
        best = infos[0]["pv"][0] if infos[0].get("pv") else None
        if best is None:
            return "Engine returned no move."
        san = board.san(best)
        pre_fen = board.fen()
        CTX["stack"].append(CTX["fen"])
        board.push(best)
        # eval + the OPPONENT's best replies on the new position
        try:
            post = engine.analyse(board, chess.engine.Limit(time=0.3),
                                  multipv=3)
            if not isinstance(post, list):
                post = [post]
            replies = []
            for e in post:
                if e.get("pv"):
                    rs = e["score"].white()
                    rcp = rs.score() if not rs.is_mate() else (9000 if rs.score() > 0 else -9000)
                    replies.append(f"{board.san(e['pv'][0])} ({(rcp or 0)/100:+.1f})")
            ev_s = post[0]["score"].white()
            ev = (f"mate in {ev_s.score()}" if ev_s.is_mate()
                  else f"{(ev_s.score() or 0)/100:+.1f}")
        except Exception:
            replies, ev = [], "?"
    CTX["fen"] = board.fen()
    CTX["ply"] = None
    CTX["demo"] = [pre_fen, board.fen()]
    _record_move(san)
    if board.is_game_over() and CTX["played"]:
        w = board.outcome().winner
        CTX["played"]["headers"]["Result"] = (
            "1-0" if w == chess.WHITE else "0-1" if w == chess.BLACK
            else "1/2-1/2")
    tail = " Checkmate!" if board.is_checkmate() else " (check)" if board.is_check() else ""
    opp = "Black" if mover == "White" else "White"
    return (f"{mover} played {san}.{tail} Eval now {ev} (positive favors White). "
            f"{opp}'s best replies: {', '.join(replies) if replies else 'none'}. "
            f"Other options {mover} had: {', '.join(alts) if alts else 'none'}.")


# First two plies of common openings (White move, Black reply) for setup requests
OPENING_BOOK = {
    "sicilian dragon": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4",
                        "Nf6", "Nc3", "g6"],
    "sicilian najdorf": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4",
                         "Nf6", "Nc3", "a6"],
    "sicilian scheveningen": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4",
                              "Nf6", "Nc3", "e6"],
    "sicilian classical": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4",
                           "Nf6", "Nc3", "Nc6"],
    "sicilian accelerated": ["e4", "c5", "Nf3", "Nc6"],
    "sicilian sveshnikov": ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4",
                            "Nf6", "Nc3", "e5"],
    # bare variation names (unambiguous without "sicilian")
    "dragon": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6",
               "Nc3", "g6"],
    "najdorf": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6",
                "Nc3", "a6"],
    "scheveningen": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6",
                     "Nc3", "e6"],
    "classical sicilian": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4",
                           "Nf6", "Nc3", "Nc6"],
    "accelerated sicilian": ["e4", "c5", "Nf3", "Nc6"],
    "sveshnikov": ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4",
                   "Nf6", "Nc3", "e5"],
    "sicilian": ["e4", "c5"], "sicillian": ["e4", "c5"],
    "french": ["e4", "e6"], "caro": ["e4", "c6"], "caro-kann": ["e4", "c6"],
    "scandinavian": ["e4", "d5"], "pirc": ["e4", "d6"], "modern": ["e4", "d6"],
    "aleph zero": ["e4", "g6"], "king's indian": ["d4", "Nf6"],
    "kid": ["d4", "Nf6"], "kings indian": ["d4", "Nf6"],
    "queens indian": ["d4", "Nf6"], "queen's indian": ["d4", "Nf6"],
    "grunfeld": ["d4", "Nf6"], "benoni": ["d4", "Nf6"],
    "english": ["c4"], "queens gambit": ["d4", "d5"],
    "london": ["d4", "d5"], "colle": ["d4", "d5"],
    "ruy lopez": ["e4", "e5"], "italian": ["e4", "e5"],
    "scotch": ["e4", "e5"], "petrov": ["e4", "e5"], "ruyak": ["e4", "e5"],
    "reti": ["Nf3"], "benko": ["d4", "Nf6"], "catalan": ["d4", "Nf6"],
    "nimzo indian": ["d4", "Nf6"], "bogo indian": ["d4", "Nf6"],
    "trompowsky": ["d4"], "hippopotamus": ["e4", "a6"],
}


def setup_opening(message: str):
    """Detect 'play the Sicilian as black' style requests.

    Returns list of SAN moves to play, or None. Only fires when the user
    asks to play/start an opening (not when merely mentioning one).
    """
    text = message.lower().replace("sicillian", "sicilian")
    if not re.search(r"\b(?:play|use|choose|pick|start|try|go\s+for|be\s+in)\b",
                     text):
        return None
    for name in sorted(OPENING_BOOK, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", text):
            return OPENING_BOOK[name]
    return None


def play_moves_san(sans: list) -> str:
    """Play SAN moves deterministically on the current board (setup use)."""
    board = _current_board()
    played, demo_fens = [], []
    for tok in sans:
        try:
            m = board.parse_san(tok)
        except ValueError:
            break
        san = board.san(m)
        CTX["stack"].append(CTX["fen"])
        board.push(m)
        played.append(san)
        demo_fens.append(board.fen())
        _record_move(san)
    CTX["fen"] = board.fen()
    CTX["ply"] = None
    CTX["demo"] = demo_fens or None
    if board.is_game_over() and CTX["played"]:
        w = board.outcome().winner
        CTX["played"]["headers"]["Result"] = (
            "1-0" if w == chess.WHITE else "0-1" if w == chess.BLACK
            else "1/2-1/2")
    return " ".join(played) if played else "could not play the opening"


def opponent_setup(message: str):
    """Detect role setup ('you play white' / 'I play as black'); set CTX color."""
    text = message.lower()
    col = None
    m = re.search(r"\brole\s+of\s+(white|black)\b|\byou(?:'re| are| play|"
                  r" take)?\s*(?:as\s+|the\s+)?(white|black)\b", text)
    if m:
        w = m.group(1) or m.group(2)
        col = chess.WHITE if w == "white" else chess.BLACK
    m2 = re.search(r"\bi(?:'m| am)?\s*(?:playing\s+)?as\s+(white|black)\b", text)
    if m2 and col is None:
        col = chess.BLACK if m2.group(1) == "white" else chess.WHITE
    if re.search(r"\bself[\s-]?play\b|\bplay\s+(?:against\s+)?yourself\b|"
                 r"\bboth\s+sides\b|\bcoach\s+vs\s+coach\b", text):
        CTX["self_play"] = True
        CTX["agent_color"] = None
        return None
    if re.search(r"\b(?:stop|end|quit)\s+(?:the\s+)?(?:self[\s-]?play|game)\b", text):
        CTX["self_play"] = False
    if col is not None:
        CTX["agent_color"] = col
    return CTX.get("agent_color")


_OPPONENT_TURN = re.compile(
    r"\byour\s+(?:turn|move)\b|\byou\s+(?:to\s+move|should\s+move|play|move|go)\b"
    r"|\bmove\s+for\s+(?:me|us|white|black)\b", re.I)


_ANALYSIS_INTENT = re.compile(
    r"analy|explain|position|evaluat|\beval\b|best\s+move|what\s+(?:should|move)"
    r"|how\s+(?:should|to\s+play)|suggest|pawn|knight|bishop|rook|queen|square"
    r"|plan|benefit|advantage|idea|strateg|long.?term|goal|threat|pawn\s+chain"
    r"|weakness|strong|attack|defen", re.I)


def wants_analysis(message: str) -> bool:
    return bool(_ANALYSIS_INTENT.search(message))


def position_brief(movetime_ms: int = 300) -> str:
    """Deterministic facts + engine lines for the current position."""
    board = _current_board()
    out = [f"FEN: {board.fen()}",
           f"Side to move: {'White' if board.turn else 'Black'}"]
    # last played move, if any (played game or loaded PGN)
    lm = None
    if CTX.get("played") and CTX["played"]["sans"]:
        lm = CTX["played"]["sans"][-1]
    elif CTX.get("game") and CTX.get("ply"):
        g = CTX["game"]
        if 0 < CTX["ply"] <= len(g["sans"]):
            lm = g["sans"][CTX["ply"] - 1]
    if lm:
        if CTX.get("played"):
            last_white = len(CTX["played"]["sans"]) % 2 == 1
        else:
            last_white = (CTX.get("ply") or 0) % 2 == 1
        out.append(f"Last move played: {'White' if last_white else 'Black'} {lm}")
    out += ["Pieces:", _placement(board), "", "Facts:"]
    out += [f"- {f}" for f in coach.gather_facts(board)]
    sf = _sf()
    if sf:
        try:
            lines = coach.analyze(board, sf, int(movetime_ms), multipv=2)
            out.append("\nEngine lines:")
            out += [f"{l['rank']}. [{l['eval']}] {l['pv']}" for l in lines]
        except Exception as e:
            out.append(f"engine error: {e}")
    else:
        out.append("(Stockfish not found)")
    return "\n".join(out)


def wants_agent_move(message: str) -> bool:
    """True if the message asks the agent to make its move."""
    return bool(_OPPONENT_TURN.search(message))


def _record_move(san: str) -> None:
    """Append a played move to the session game record (for PGN export)."""
    if CTX["game"] is not None:
        return  # browsing a loaded PGN — don't record
    if CTX["played"] is None:
        CTX["played"] = {"sans": [], "fens": [chess.STARTING_FEN],
                         "headers": {"White": "White", "Black": "Black",
                                     "Result": "*"}}
    CTX["played"]["sans"].append(san)
    CTX["played"]["fens"].append(CTX["fen"])


def export_pgn() -> str:
    """Return the recorded game as a PGN string."""
    g = CTX["played"]
    if not g or not g["sans"]:
        return ""
    game = chess.pgn.Game()
    for k, v in g["headers"].items():
        game.headers[k] = v
    node = game
    for san in g["sans"]:
        board = node.board()
        node = node.add_variation(board.parse_san(san))
    return str(game)


def game_snapshot() -> dict:
    g = CTX["game"]
    snap = {"fen": CTX["fen"], "ply": CTX["ply"], "manual": CTX["ply"] is None,
            "demo": CTX.pop("demo", None),
            "agent_color": ("w" if CTX.get("agent_color") == chess.WHITE
                            else "b" if CTX.get("agent_color") == chess.BLACK
                            else None),
            "self_play": bool(CTX.get("self_play")),
            "game_over": chess.Board(CTX["fen"]).is_game_over()}
    if g:
        snap.update({"sans": g["sans"], "fens": g["fens"],
                     "headers": g["headers"], "opening": g.get("opening")})
    elif CTX.get("played") and CTX["played"]["sans"]:
        # expose the session game (vs coach / self-play) like a loaded PGN
        p = CTX["played"]
        snap.update({"sans": p["sans"], "fens": p["fens"],
                     "headers": p["headers"]})
    return snap


# ---------------------------------------------------------------- tools

@tool
def analyze_position(movetime_ms: int = 2000) -> str:
    """Analyze the current board position with Stockfish.

    Returns the evaluation, top 3 engine lines (in SAN), and verified facts
    (material, hanging pieces, king safety, pawn structure). Use this before
    explaining why a position is good or bad.
    """
    sf = _sf()
    if not sf:
        return "Stockfish engine not found — cannot analyze."
    board = _current_board()
    facts = coach.gather_facts(board)
    lines = coach.analyze(board, sf, int(movetime_ms))
    out = [f"Position (FEN): {board.fen()}",
           f"Side to move: {'White' if board.turn else 'Black'}", ""]
    out.append("Facts:")
    out += [f"- {f}" for f in facts]
    out.append("\nEngine lines:")
    for l in lines:
        out.append(f"{l['rank']}. [{l['eval']}] {l['pv']}")
    return "\n".join(out)


@tool
def load_pgn(pgn_text: str) -> str:
    """Load a chess game from PGN text into the board context.

    The board jumps to the final position. The user can then browse moves with
    the UI or ask you to revisit earlier positions via goto_ply.
    """
    try:
        g = load_pgn_text(pgn_text)
    except Exception as e:
        return f"Failed to parse PGN: {e}"
    h = g["headers"]
    desc = f"{h.get('White','?')} vs {h.get('Black','?')} ({h.get('Result','?')})"
    return (f"Loaded game: {desc}, {len(g['sans'])} half-moves. "
            f"Board is now at the final position (ply {len(g['sans'])}). "
            f"Use goto_ply(n) to inspect an earlier position.")


@tool
def set_fen(fen: str) -> str:
    """Set the board to a specific FEN position."""
    try:
        chess.Board(fen)  # validate
    except ValueError as e:
        return f"Invalid FEN: {e}"
    CTX["fen"] = fen
    CTX["ply"] = None
    CTX["stack"] = []
    return f"Position set. FEN: {fen}"


@tool
def goto_ply(ply: int) -> str:
    """Jump to a position in the loaded PGN game.

    ply counts half-moves from the start: goto_ply(0) is the initial
    position, goto_ply(1) is after 1.e4, goto_ply(2) after 1...e5, etc.
    "Before White's Nth move" means ply = 2*(N-1); "before Black's Nth
    reply" means ply = 2*N-1. The result tells you whose turn it is.
    """
    g = CTX["game"]
    if not g:
        return "No PGN game is loaded."
    ply = max(0, min(int(ply), len(g["sans"])))
    CTX["fen"] = g["fens"][ply]
    CTX["ply"] = ply
    CTX["stack"] = []
    if ply == 0:
        return "At the starting position."
    return (f"Now at ply {ply}: last move was {g['sans'][ply-1]}. "
            f"FEN: {CTX['fen']}")


def _eval_one(board: chess.Board, engine, movetime_ms: int) -> float:
    info = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000))
    s = info["score"].white()
    if s.is_mate():
        return 10.0 if s.score() > 0 else -10.0
    return (s.score() or 0) / 100.0


def _game_evals(game: dict, lo: int, hi: int, movetime_ms: int) -> dict[int, float]:
    """Engine eval (pawns, + favors White) of fens[i] for i in [lo, hi]."""
    sf = _sf()
    if not sf:
        raise RuntimeError("Stockfish engine not found")
    evals = {}
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        for i in range(lo, hi + 1):
            evals[i] = _eval_one(chess.Board(game["fens"][i]), engine, movetime_ms)
    return evals


def _swing_class(swing: float) -> str:
    a = abs(swing)
    if a >= 2.5:
        return "BLUNDER"
    if a >= 1.0:
        return "mistake"
    if a >= 0.4:
        return "inaccuracy"
    return "ok"


def _move_swings(game: dict, evals: dict[int, float], first: int,
                 last: int) -> list[dict]:
    """Per-full-move eval swings. Each entry: ply to jump to, san, delta, cls."""
    swings = []
    for m in range(first, last + 1):
        wp, bp = 2 * m - 2, 2 * m - 1
        w_san = game["sans"][wp] if wp < len(game["sans"]) else "—"
        b_san = game["sans"][bp] if bp < len(game["sans"]) else "—"
        w_swing = (evals[wp + 1] - evals[wp]) if wp in evals and wp + 1 in evals else 0.0
        b_swing = (evals[bp + 1] - evals[bp]) if bp in evals and bp + 1 in evals else 0.0
        if abs(w_swing) >= 0.4:
            swings.append({"ply": wp + 1, "move_no": m, "side": "w",
                           "san": w_san, "delta": w_swing,
                           "eval_before": evals.get(wp), "eval_after": evals.get(wp + 1),
                           "cls": _swing_class(w_swing)})
        if abs(b_swing) >= 0.4:
            swings.append({"ply": bp + 1, "move_no": m, "side": "b",
                           "san": b_san, "delta": b_swing,
                           "eval_before": evals.get(bp), "eval_after": evals.get(bp + 1),
                           "cls": _swing_class(b_swing)})
    swings.sort(key=lambda s: -abs(s["delta"]))
    return swings


def review_game(first_move: int, last_move: int, movetime_ms: int = 250) -> dict:
    """Structured game review for the API: evals per position + swings."""
    g = CTX["game"]
    if not g:
        return {"error": "No PGN game is loaded."}
    total = (len(g["sans"]) + 1) // 2
    first = max(1, int(first_move))
    last = min(int(last_move) or total, total)
    if last - first > 50:
        last = first + 50
    if first > last:
        return {"error": f"Invalid range: game only has {total} full moves."}
    lo, hi = 2 * (first - 1), min(2 * last, len(g["fens"]) - 1)
    try:
        evals = _game_evals(g, lo, hi, int(movetime_ms))
    except Exception as e:
        return {"error": str(e)}
    swings = _move_swings(g, evals, first, last)
    return {
        "first": first, "last": last, "total_moves": total,
        "opening": g.get("opening"),
        "evals": [[i, round(evals[i], 2)] for i in sorted(evals)],
        "swings": swings,
    }


@tool
def review_moves(first_move: int, last_move: int, movetime_ms: int = 400) -> str:
    """Review a range of full moves (White's move numbers) in the loaded game.

    Runs Stockfish on every position in the range and reports the evaluation
    swing after each move — this surfaces blunders, mistakes, and inaccuracies.
    Example: review_moves(1, 15) reviews moves 1 through 15 for both sides.
    """
    g = CTX["game"]
    if not g:
        return "No PGN game is loaded."
    total = (len(g["sans"]) + 1) // 2
    first = max(1, int(first_move))
    last = min(int(last_move), total)
    if first > last:
        return f"Invalid range: game only has {total} full moves."
    capped = last - first > 30
    if capped:
        last = first + 30
    lo, hi = 2 * (first - 1), min(2 * last, len(g["fens"]) - 1)

    try:
        evals = _game_evals(g, lo, hi, int(movetime_ms))
    except Exception as e:
        return f"review_moves failed: {e}"

    lines = [f"Review of moves {first}–{last} (eval in pawns, + favors White):", ""]
    swings = _move_swings(g, evals, first, last)
    for m in range(first, last + 1):
        wp, bp = 2 * m - 2, 2 * m - 1
        w_san = g["sans"][wp] if wp < len(g["sans"]) else "—"
        b_san = g["sans"][bp] if bp < len(g["sans"]) else "—"
        w_cls = next((s["cls"] for s in swings if s["ply"] == wp + 1), "ok")
        b_cls = next((s["cls"] for s in swings if s["ply"] == bp + 1), "ok")
        flag = "" if w_cls == b_cls == "ok" else f"  << W:{w_cls} B:{b_cls}"
        lines.append(f"{m}. {w_san} {b_san}   eval {evals.get(min(2*m,hi),0):+.1f}{flag}")
    lines.append("")
    if swings:
        lines.append("Biggest swings:")
        for s in swings[:8]:
            label = f"{s['move_no']}. {s['san']}" if s["side"] == "w" else f"{s['move_no']}...{s['san']}"
            lines.append(f"- {label} {s['cls']} ({s['delta']:+.1f})")
    else:
        lines.append("No significant eval swings in this range.")
    if capped:
        lines.append("(range capped at 30 moves)")
    return "\n".join(lines)


@tool
def play_move(move: str) -> str:
    """Play a move on the current board position.

    Accepts SAN ("Nf3", "O-O", "exd5") or UCI ("g1f3"). The board updates
    automatically for the user. Use this to demonstrate moves, try lines,
    or walk through variations.
    """
    board = _current_board()
    try:
        m = board.parse_san(move)
    except ValueError:
        try:
            m = chess.Move.from_uci(move.strip())
        except ValueError:
            return f"Cannot parse '{move}' as a move."
        if m not in board.legal_moves:
            return f"'{move}' (UCI) is not legal in this position."
    san = board.san(m)
    CTX["stack"].append(CTX["fen"])
    board.push(m)
    CTX["fen"] = board.fen()
    CTX["ply"] = None
    status = ""
    if board.is_checkmate():
        status = " Checkmate!"
    elif board.is_stalemate():
        status = " Stalemate."
    elif board.is_check():
        status = " (check)"
    return f"Played {san}.{status} FEN: {CTX['fen']}"


@tool
def play_line(moves: str) -> str:
    """Play a whole line of moves on the board to demonstrate it visually.

    Accepts space- or comma-separated SAN ("Nf3 Nxe5 Bxe5") or UCI
    ("g1f3 e5d5") moves, up to 16 plies. The user's board animates through
    every position. Afterwards call undo_move() repeatedly, set_fen, or
    goto_ply to return the board to the real position.
    """
    board = _current_board()
    tokens = [t for t in re.split(r"[\s,]+", moves.strip()) if t]
    if not tokens:
        return "No moves given."
    played, demo_fens = [], []
    for tok in tokens[:16]:
        m = None
        try:
            m = board.parse_san(tok)
        except ValueError:
            try:
                cand = chess.Move.from_uci(tok)
                if cand in board.legal_moves:
                    m = cand
            except ValueError:
                pass
        if m is None:
            break
        san = board.san(m)
        CTX["stack"].append(CTX["fen"])
        board.push(m)
        played.append(san)
        demo_fens.append(board.fen())
    if not played:
        return f"Could not parse any legal moves from '{moves}'."
    CTX["fen"] = board.fen()
    CTX["ply"] = None
    CTX["demo"] = demo_fens
    status = ""
    if board.is_checkmate():
        status = " Checkmate!"
    elif board.is_check():
        status = " (check)"
    return (f"Played {len(played)} moves: {' '.join(played)}.{status} "
            f"Board is now on the demonstration line — restore it when done explaining.")


@tool
def undo_move() -> str:
    """Undo the last move played with play_move (or manually on the board)."""
    if not CTX["stack"]:
        return "Nothing to undo."
    CTX["fen"] = CTX["stack"].pop()
    CTX["ply"] = None
    return f"Undone. FEN: {CTX['fen']}"


@tool
def show_board() -> str:
    """Return an ASCII diagram plus status of the current position."""
    board = _current_board()
    status = []
    if board.is_checkmate():
        status.append("CHECKMATE")
    elif board.is_stalemate():
        status.append("STALEMATE")
    elif board.is_check():
        status.append("check")
    status.append(f"{ 'White' if board.turn else 'Black'} to move")
    return str(board) + "\n" + " | ".join(status) + f"\nFEN: {board.fen()}"


TOOLS = [analyze_position, load_pgn, set_fen, goto_ply, review_moves,
         play_move, play_line, undo_move, show_board]


# ---------------------------------------------------------------- graph

class CoachState(TypedDict):
    messages: Annotated[list, add_messages]


def _placement(board: chess.Board) -> str:
    """Compact 'White: Ke1 Qd1 ...' / 'Black: ...' piece-square list."""
    lines = {"w": [], "b": []}
    for sq, p in board.piece_map().items():
        letter = chess.piece_symbol(p.piece_type).upper()
        lines["w" if p.color else "b"].append(f"{letter}{chess.square_name(sq)}")
    return ("White: " + " ".join(sorted(lines["w"])) + "\n"
            "Black: " + " ".join(sorted(lines["b"])))


def _system_prompt() -> str:
    g = CTX["game"]
    if g:
        h = g["headers"]
        parts = []
        for i, s in enumerate(g["sans"]):
            if i % 2 == 0:
                parts.append(f"{i//2 + 1}.")
            parts.append(s)
        movetext = " ".join(parts)
        if len(movetext) > 3000:
            movetext = movetext[:3000] + " …"
        opening = g.get("opening") or "unknown"
        last_txt = ""
        ply = CTX.get("ply") or 0
        if 0 < ply <= len(g["sans"]):
            lcol = "White" if ply % 2 == 1 else "Black"
            last_txt = (f"\nLast move: {lcol} played {g['sans'][ply-1]}.")
        game_info = (f"{h.get('White','?')} vs {h.get('Black','?')} "
                     f"({h.get('Result','?')}), {len(g['sans'])} half-moves.\n"
                     f"Opening: {opening}\n"
                     f"Moves: {movetext}\nViewing ply {CTX['ply']} of {len(g['fens'])-1}"
                     f"{last_txt}")
    else:
        game_info = "none loaded"
    return f"""You are a friendly chess coach chatting with a club-level player.
Everything runs locally: you have tools to analyze positions with Stockfish
and to navigate a loaded PGN game.

Current context:
- Board FEN: {CTX['fen']}
- Pieces on board:\n{_placement(_current_board())}
- PGN game: {game_info}

Rules:
- Use analyze_position before explaining an evaluation or why a move is good/bad.
- PHRASE → TOOL mapping (follow exactly):
    "analyze/review/study moves A to B" or "first N moves" → review_moves(A, B)
    "what's the best move" / "explain this position" → analyze_position
    "go to/before move N" → goto_ply
    "set this position" → set_fen
  When the user names a move range, you MUST call review_moves — do not
  substitute analyze_position or goto_ply.
- review_moves(first, last) uses full-move numbers for BOTH sides (1-15 covers
  White's 1st through 15th moves including Black's replies). It is slower —
  tell the user it may take a moment, then summarize the biggest swings.
- The board automatically follows your goto_ply/load_pgn/set_fen calls, so
  navigate as you explain — the user sees each position you mention.
- When playing AGAINST the user, you are the side shown as agent_color.
  Address the user as your OPPONENT: 'I played X'/'White played X' for
  your moves, 'you' for theirs — never say 'your move' about your own.
  On your turn the app moves your pieces for you (coach_move) — just
  comment on the move. On the user's turn, encourage them; NEVER call
  play_move/play_line for their side. If they ask you to move when it's
  their turn, say it's their move.
- You CAN move pieces to demonstrate: use play_move("Nf3") (SAN or UCI) for a
  single move, or play_line("Nf3 Nxe5 Bxe5") to animate a whole variation —
  the user watches the board move through every position. When showing a
  line, play it, explain it, then undo every move you played (or set_fen
  back to the original position) so the board returns to the real game.
  NEVER leave the board sitting on a demonstration position when you finish.
- The user can also move pieces manually at any time; their moves become the
  current board position.
- Only discuss moves that actually appear in the loaded game above (or in
  tool results). NEVER invent moves, variations, or games — if the user asks
  about moves not in the PGN, say so.
- Explain using ONLY the tool results, the Pieces list above, and the
  position. NEVER guess where pieces are — check the Pieces list first.
  Never invent engine lines, evaluations, or piece locations.
- Be HONEST, not flattering. If a move was bad, say so plainly and cite
  the eval swing. No generic praise ("great move!", "solid choice!") —
  every comment must reference concrete facts: material, eval, piece
  activity, pawn structure, king safety, or a concrete threat.
- If no game is loaded and the user asks about "the game", ask them to upload a PGN.
- NEVER write tool calls, JSON, or code in your reply text — invoke tools
  silently through the tool mechanism only.
- NEVER paste FEN strings, UCI moves, ply numbers, or raw tool output into
  your reply. Describe positions in plain language (e.g., "after Black's
  5th move ...d6") — the user sees the board move, they don't need the data.
- Write moves ONLY in SAN notation with spaces: "1. e4 e5 2. Nf3". NEVER
  write UCI ("e2e4"), never merge move number and move ("1.e4"), never
  concatenate moves ("e4e5").
- When announcing or discussing a move, state the MOVE FIRST in SAN
  (e.g. "12...Nf6"), THEN explain it — never bury the move inside prose.
- Keep replies conversational and under ~200 words unless asked for depth.
- When the user uploads a PGN via the UI, it is auto-loaded; use goto_ply to
  revisit positions and analyze_position to explain them.
"""


def _should_continue(state: CoachState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


def _extract_tool_call(text: str):
    """Find a leaked {"name": ..., "arguments": {...}} JSON object in text.

    Small models sometimes emit tool calls as plain content instead of
    structured tool_calls. Returns (obj, start, end) or None.
    """
    if not text:
        return None
    dec = json.JSONDecoder()
    idx = text.find('"name"')
    while idx != -1:
        start = text.rfind("{", 0, idx)
        if start == -1:
            break
        try:
            obj, end = dec.raw_decode(text[start:])
        except json.JSONDecodeError:
            idx = text.find('"name"', idx + 1)
            continue
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            return obj, start, start + end
        idx = text.find('"name"', idx + 1)
    return None


_ACTIVE_LLM = None


async def _agent_node(state: CoachState) -> dict:
    msgs = [SystemMessage(_system_prompt())] + state["messages"]
    result = None
    async for chunk in _ACTIVE_LLM.astream(msgs):
        result = chunk if result is None else result + chunk
    if result is None:
        result = AIMessage(content="")
    if not result.tool_calls:
        content = result.content if isinstance(result.content, str) else "".join(
            p.get("text", "") if isinstance(p, dict) else str(p)
            for p in (result.content or []))
        leaked = _extract_tool_call(content)
        if leaked:
            obj, s, e = leaked
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            cleaned = (content[:s] + content[e:]).strip()
            result = AIMessage(
                content=cleaned,
                tool_calls=[{"name": obj["name"], "args": args,
                             "id": f"call_{uuid.uuid4().hex[:8]}",
                             "type": "tool_call"}])
    return {"messages": [result]}


_graphs: dict[str, tuple] = {}


def get_graph(model: str):
    """Return (compiled_graph, bound_llm) for a model, building on first use.

    `model` may be "provider:name" (e.g. "gemini:gemini-3.5-flash-lite",
    "ollama:qwen3:8b"); otherwise COACH_PROVIDER env decides.
    """
    provider = os.environ.get("COACH_PROVIDER", "ollama")
    head, _, tail = model.partition(":")
    explicit = head in ("ollama", "gemini", "openai", "cloud") and bool(tail)
    if explicit:
        provider = "openai" if head == "cloud" else head
        model = tail
    key = f"{provider}:{model}"
    if key not in _graphs:
        if provider in ("openai", "cloud") and (
                os.environ.get("OPENAI_API_KEY") or explicit):
            from langchain_openai import ChatOpenAI
            mname = model if explicit else os.environ.get(
                "COACH_MODEL", "gpt-4o-mini")
            llm = ChatOpenAI(model=mname,
                             api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
                             temperature=0.3,
                             base_url=None if os.environ.get("OPENAI_API_KEY")
                             else OLLAMA_BASE + "/v1").bind_tools(TOOLS)
        elif provider == "gemini" and (
                os.environ.get("GEMINI_API_KEY") or explicit):
            from langchain_google_genai import ChatGoogleGenerativeAI
            mname = model if explicit else os.environ.get(
                "COACH_MODEL", "gemini-3.5-flash-lite")
            llm = ChatGoogleGenerativeAI(
                model=mname,
                google_api_key=os.environ.get("GEMINI_API_KEY", ""),
                temperature=0.3).bind_tools(TOOLS)
        else:
            llm = ChatOllama(model=model, base_url=OLLAMA_BASE, temperature=0.3,
                             reasoning=False, num_ctx=4096,
                             keep_alive="30m").bind_tools(TOOLS)
        g = StateGraph(CoachState)
        g.add_node("agent", _agent_node)
        g.add_node("tools", ToolNode(TOOLS))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", _should_continue,
                                {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        _graphs[key] = (g.compile(checkpointer=MemorySaver()), llm)
    graph, llm = _graphs[key]
    global _ACTIVE_LLM
    _ACTIVE_LLM = llm
    return graph


_REVIEW_WORDS = re.compile(
    r"analy|review|check|evaluat|mistake|blunder|inaccura|study|look\s+at|coach",
    re.IGNORECASE)


def _range_match(message: str):
    """Return (first_move, last_move) if the message asks to review a range."""
    g = CTX["game"]
    total = (len(g["sans"]) + 1) // 2 if g else 0

    def clamp(n):
        return max(1, min(int(n), total)) if total else int(n)

    if _REVIEW_WORDS.search(message):
        m = re.search(r"\bfirst\s+(\d+)\s+moves?\b", message, re.I)
        if m:
            return 1, clamp(m.group(1))
        m = re.search(r"\blast\s+(\d+)\s+moves?\b", message, re.I)
        if m and total:
            return max(1, total - int(m.group(1)) + 1), total
        m = re.search(r"\bmoves?\s+(\d+)\s*(?:to|through|–|—|-)\s*(\d+)\b",
                      message, re.I)
        if m:
            a, b = clamp(m.group(1)), clamp(m.group(2))
            return (a, b) if a <= b else (b, a)

    # whole-game / from-the-start requests — no review keyword needed
    if total and re.search(
            r"\b(?:from|start(?:ing)?|begin(?:ning)?)\s+(?:at\s+)?"
            r"(?:the\s+)?(?:first|1st|beginning|start)\b"
            r"|\b(?:whole|entire|full|all)\s+(?:of\s+)?(?:the\s+)?"
            r"(?:game|match)\b", message, re.I):
        return 1, total
    return None


def route_hint(message: str) -> str:
    """Prepend an explicit tool directive for move-range review requests."""
    rng = _range_match(message)
    if not rng:
        return message
    a, b = rng
    hint = (f"[System directive: the user wants a move-range review. "
            f"Call review_moves(first_move={a}, last_move={b}) NOW, then "
            f"summarize ONLY its output — do not analyze_position or invent "
            f"moves.]")
    return hint + " " + message


def chat(model: str, message: str) -> tuple[str, dict]:
    """Send a user message through the graph; return (reply, board snapshot)."""
    graph = get_graph(model)
    result = graph.invoke(
        {"messages": [HumanMessage(content=route_hint(message))]},
        config={"configurable": {"thread_id": THREAD_ID},
                "recursion_limit": 15},
    )
    last = result["messages"][-1]
    reply = last.content if isinstance(last.content, str) else str(last.content)
    if not reply.strip():
        reply = "(no response — try rephrasing)"
    return reply, game_snapshot()


def reset_conversation(hard: bool = False) -> None:
    """Start a fresh conversation thread (board/game context is kept,
    unless hard=True which also resets the board to the start position)."""
    global THREAD_ID
    THREAD_ID = f"default-{os.urandom(4).hex()}"
    CTX["agent_color"] = None
    CTX["self_play"] = False
    CTX["last_user_move"] = None
    CTX["game"] = None      # unload PGN so old games aren't "remembered"
    CTX["ply"] = None
    CTX["stack"] = []
    CTX["demo"] = None
    CTX["played"] = None
    if hard:
        CTX["fen"] = chess.STARTING_FEN
