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
    "level": "master",    # coach playing strength (see LEVELS)
    "view": None,         # ply being browsed in the played game (None = live)
    "quiz": None,         # active "find the best move" exercise
    "last_quiz": None,    # result of the last exercise (for explanations)
    "last_user_move": None,
}

# Coach playing strength → Stockfish UCI options ({} = full strength)
LEVELS = {
    "beginner": {"Skill Level": 0},
    "club": {"UCI_LimitStrength": True, "UCI_Elo": 1500},
    "advanced": {"UCI_LimitStrength": True, "UCI_Elo": 2000},
    "master": {},
}
LEVEL_LABELS = {"beginner": "~800 Elo", "club": "~1500 Elo",
                "advanced": "~2000 Elo", "master": "full strength"}


def set_level(level: str) -> str:
    """Set the coach's playing strength; returns a confirmation."""
    level = (level or "").strip().lower()
    aliases = {"easy": "beginner", "normal": "club", "medium": "club",
               "hard": "advanced", "strong": "advanced",
               "best": "master", "stockfish": "master", "max": "master"}
    level = aliases.get(level, level)
    if level not in LEVELS:
        return (f"Unknown level '{level}'. Choices: "
                f"{', '.join(LEVELS)}.")
    CTX["level"] = level
    return f"Coach strength set to {level} ({LEVEL_LABELS[level]})."


# ---------------------------------------------------------------- context helpers

def _current_board() -> chess.Board:
    return chess.Board(CTX["fen"])


def _active_game():
    """The game being worked on: an uploaded PGN, else the session game."""
    g = CTX.get("game") or CTX.get("played")
    return g if g and g.get("sans") else None


def _view_ply():
    """Half-move index the user is looking at (len(sans) = latest)."""
    g = _active_game()
    if not g:
        return None
    if CTX.get("game"):
        return CTX["ply"] if CTX["ply"] is not None else None
    v = CTX.get("view")
    return v if v is not None and 0 <= v < len(g["sans"]) else len(g["sans"])


def _view_board() -> chess.Board:
    """Board the user is LOOKING at — analysis questions refer to this."""
    p = CTX.get("played")
    v = CTX.get("view")
    if not CTX.get("game") and p and v is not None and 0 <= v < len(p["fens"]) - 1:
        return chess.Board(p["fens"][v])
    return _current_board()


def set_view(view_ply) -> None:
    """Sync the server with the ply the UI is showing."""
    g = CTX.get("game")
    if g:
        if view_ply is not None and 0 <= int(view_ply) <= len(g["sans"]) \
                and view_ply != CTX["ply"] and CTX["ply"] is not None:
            goto_ply.func(int(view_ply))
        return
    p = CTX.get("played")
    if p and view_ply is not None and 0 <= int(view_ply) < len(p["sans"]):
        CTX["view"] = int(view_ply)
    else:
        CTX["view"] = None


def _result_header(board: chess.Board) -> None:
    if board.is_game_over() and CTX.get("played"):
        w = board.outcome().winner
        CTX["played"]["headers"]["Result"] = (
            "1-0" if w == chess.WHITE else "0-1" if w == chess.BLACK
            else "1/2-1/2")


def _fmt_score(score) -> str:
    s = score.white()
    return (f"mate in {s.mate()}" if s.is_mate()
            else f"{(s.score() or 0) / 100:+.1f}")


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
    if board.is_game_over():
        return "The game is over — no move to make."
    mover = "White" if board.turn == chess.WHITE else "Black"
    level = CTX.get("level") or "master"
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        infos = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000),
                               multipv=3)
        if not isinstance(infos, list):
            infos = [infos]
        top = infos[0]["pv"][0] if infos[0].get("pv") else None
        if top is None:
            return "Engine returned no move."
        best = top
        if LEVELS.get(level):
            # weaker coach: let Stockfish's own strength limiter pick the move
            engine.configure(LEVELS[level])
            best = engine.play(board, chess.engine.Limit(
                time=movetime_ms / 1000)).move or top
            engine.configure({"UCI_LimitStrength": False, "Skill Level": 20})
        alts = [f"{board.san(e['pv'][0])} ({_fmt_score(e['score'])})"
                for e in infos if e.get("pv") and e["pv"][0] != best]
        san = board.san(best)
        top_note = ("" if best == top else
                    f" (playing at {level} strength — the engine's top choice "
                    f"was {board.san(top)})")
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
    CTX["view"] = None
    CTX["demo"] = [pre_fen, board.fen()]
    _record_move(san)
    _result_header(board)
    tail = (" Checkmate!" if board.is_checkmate() else
            " Stalemate." if board.is_stalemate() else
            " Draw." if board.is_game_over() else
            " (check)" if board.is_check() else "")
    opp = "Black" if mover == "White" else "White"
    num = chess.Board(pre_fen).fullmove_number
    label = f"{num}. " if mover == "White" else f"{num}..."
    return (f"{mover} played {label}{san}.{tail}{top_note} Eval now {ev} "
            f"(positive favors White). "
            f"{opp}'s best replies: {', '.join(replies) if replies else 'none'}. "
            f"Other options {mover} had: {', '.join(alts) if alts else 'none'}.")


# Main-line move orders: (display name, extra aliases, SAN moves).
_OPEN_SIC = "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3"
OPENING_LINES = [
    ("Sicilian Najdorf", ["najdorf"], f"{_OPEN_SIC} a6"),
    ("Sicilian Dragon", ["dragon"], f"{_OPEN_SIC} g6"),
    ("Sicilian Scheveningen", ["scheveningen"], f"{_OPEN_SIC} e6"),
    ("Sicilian Classical", ["classical sicilian"], f"{_OPEN_SIC} Nc6"),
    ("Sicilian Sveshnikov", ["sveshnikov"],
     "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5"),
    ("Accelerated Dragon", ["accelerated sicilian", "sicilian accelerated"],
     "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6"),
    ("Alapin Sicilian", ["alapin", "c3 sicilian"], "e4 c5 c3 Nf6 e5 Nd5"),
    ("Sicilian Defense", ["sicilian"], "e4 c5 Nf3"),
    ("Ruy Lopez", ["spanish", "ruy"], "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7"),
    ("Berlin Defense", ["berlin"], "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4"),
    ("Italian Game", ["italian", "giuoco piano"], "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3"),
    ("Two Knights Defense", ["two knights"], "e4 e5 Nf3 Nc6 Bc4 Nf6"),
    ("Scotch Game", ["scotch"], "e4 e5 Nf3 Nc6 d4 exd4 Nxd4"),
    ("Petrov Defense", ["petrov", "petroff", "russian defense"], "e4 e5 Nf3 Nf6"),
    ("King's Gambit", ["kings gambit"], "e4 e5 f4 exf4"),
    ("Vienna Game", ["vienna"], "e4 e5 Nc3 Nf6"),
    ("French Winawer", ["winawer"], "e4 e6 d4 d5 Nc3 Bb4"),
    ("French Advance", ["advance french"], "e4 e6 d4 d5 e5 c5"),
    ("French Defense", ["french"], "e4 e6 d4 d5"),
    ("Caro-Kann Advance", ["advance caro"], "e4 c6 d4 d5 e5 Bf5"),
    ("Caro-Kann Defense", ["caro kann", "caro"], "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
    ("Scandinavian Defense", ["scandinavian", "center counter"],
     "e4 d5 exd5 Qxd5 Nc3 Qa5"),
    ("Pirc Defense", ["pirc"], "e4 d6 d4 Nf6 Nc3 g6"),
    ("Modern Defense", ["modern"], "e4 g6 d4 Bg7"),
    ("Alekhine Defense", ["alekhine"], "e4 Nf6 e5 Nd5"),
    ("Queen's Gambit Declined", ["qgd", "queens gambit declined"],
     "d4 d5 c4 e6 Nc3 Nf6"),
    ("Queen's Gambit Accepted", ["qga", "queens gambit accepted"], "d4 d5 c4 dxc4"),
    ("Slav Defense", ["slav"], "d4 d5 c4 c6"),
    ("Queen's Gambit", ["queens gambit"], "d4 d5 c4"),
    ("London System", ["london"], "d4 d5 Bf4 Nf6 e3 e6 Nf3"),
    ("King's Indian Defense", ["kings indian", "kid"],
     "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O"),
    ("Grunfeld Defense", ["grunfeld", "gruenfeld"], "d4 Nf6 c4 g6 Nc3 d5"),
    ("Nimzo-Indian Defense", ["nimzo indian", "nimzo"], "d4 Nf6 c4 e6 Nc3 Bb4"),
    ("Queen's Indian Defense", ["queens indian"], "d4 Nf6 c4 e6 Nf3 b6"),
    ("Modern Benoni", ["benoni"], "d4 Nf6 c4 c5 d5 e6"),
    ("Benko Gambit", ["benko"], "d4 Nf6 c4 c5 d5 b5"),
    ("Catalan Opening", ["catalan"], "d4 Nf6 c4 e6 g3 d5 Bg2"),
    ("Dutch Defense", ["dutch"], "d4 f5"),
    ("Trompowsky Attack", ["trompowsky", "trompo"], "d4 Nf6 Bg5"),
    ("English Opening", ["english"], "c4 e5 Nc3 Nf6"),
    ("Reti Opening", ["reti"], "Nf3 d5 c4"),
    ("King's Indian Attack", ["kings indian attack", "kia"], "Nf3 d5 g3 Nf6 Bg2"),
    ("Bird Opening", ["bird"], "f4 d5"),
]


def _norm(text: str) -> str:
    t = text.lower().replace("ü", "u").replace("'", "").replace("’", "")
    t = t.replace("-", " ").replace("sicillian", "sicilian")
    return re.sub(r"\s+", " ", t)


def _opening_aliases():
    out = []
    for name, aliases, moves in OPENING_LINES:
        for a in [_norm(name)] + [_norm(x) for x in aliases]:
            out.append((a, name, moves.split()))
    return sorted(out, key=lambda x: -len(x[0]))


_ALIASES = _opening_aliases()


def find_opening(text: str):
    """(display name, SAN list) for the most specific opening named in text."""
    t = _norm(text)
    for alias, name, moves in _ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", t):
            return name, moves
    return None


def opening_by_name(name: str):
    for n, _a, moves in OPENING_LINES:
        if n == name:
            return n, moves.split()
    return find_opening(name or "")


def list_openings() -> list[str]:
    return [n for n, _a, _m in OPENING_LINES]


def new_game(mode: str = "free", user_color: str = "w", opening=None,
             level=None) -> str:
    """Start a fresh game from the initial position.

    mode: "vs" (user vs coach), "self" (coach vs itself), "free" (explore).
    Plays the opening's main line (if any), records it, and returns a summary.
    """
    CTX.update({"game": None, "played": None, "fen": chess.STARTING_FEN,
                "ply": None, "stack": [], "view": None, "quiz": None,
                "last_user_move": None, "demo": None, "paused": False})
    if level in LEVELS:
        CTX["level"] = level
    CTX["self_play"] = mode == "self"
    CTX["agent_color"] = ((chess.BLACK if user_color == "w" else chess.WHITE)
                          if mode == "vs" else None)
    played = ""
    op = opening_by_name(opening) if opening else None
    if op:
        played = play_moves_san(op[1])
    CTX["played"] = CTX["played"] or {"sans": [], "fens": [chess.STARTING_FEN],
                                      "headers": {}}
    lvl = CTX["level"].title()
    h = CTX["played"]["headers"]
    h.update({"Event": "Chess Coach session", "Result": "*"})
    if mode == "vs":
        you, coachname = "You", f"Coach ({lvl})"
        h["White"], h["Black"] = ((you, coachname) if user_color == "w"
                                  else (coachname, you))
    elif mode == "self":
        h["White"] = h["Black"] = f"Coach ({lvl})"
    else:
        h["White"], h["Black"] = "White", "Black"
    if op:
        h["Opening"] = op[0]
    desc = {"vs": f"you vs the coach ({lvl}), you play "
                  f"{'White' if user_color == 'w' else 'Black'}",
            "self": f"the coach plays itself ({lvl})",
            "free": "free analysis"}.get(mode, mode)
    return (f"New game: {desc}." +
            (f" Opening: {op[0]} — {played}." if op else ""))


_SELF_PLAY = re.compile(
    r"\bself ?play\b|\bplay (?:against |with )?yourself\b|\bboth sides\b|"
    r"\bcoach vs coach\b|\byou play (?:each other|both)\b")
_STOP_PLAY = re.compile(
    r"\b(?:stop|end|halt|pause|quit)\b.{0,20}\b(?:self ?play|game|playing)\b"
    r"|\bstop playing\b")
_MOVE_NOW = re.compile(
    r"\byour (?:turn|move)\b|\byou (?:to )?(?:move|play|go)\b"
    r"|\bmove for (?:me|us|white|black)\b|\bmake (?:a|your|the) move\b"
    r"|\bcoach move\b|\bengine move\b")
_NEW_GAME = re.compile(
    r"\bnew game\b|\brestart\b|\bstart (?:a |an |the )?(?:new )?game\b"
    r"|\breset (?:the )?(?:board|game)\b")


def parse_game_request(message: str) -> dict | None:
    """Parse a free-text request into game-setup intents.

    Returns a dict with any of: mode ("self"/"vs"/"stop"), user_color
    ("w"/"b"), opening (display name), level, fresh (explicit new game),
    move_now (engine should move). None if the message asks for none of these.
    """
    t = _norm(message)
    req = {}
    if _STOP_PLAY.search(t):
        req["mode"] = "stop"
    elif _SELF_PLAY.search(t):
        req["mode"] = "self"
    # colors — "as black"/"you play white" sets the USER's side
    if re.search(r"\b(?:i|me)\b.{0,12}\b(?:am |will be |play(?:ing)? )?(?:as )?black\b"
                 r"|\bas black\b|\buser (?:is |as )?black\b", t):
        req["user_color"] = "b"
    elif re.search(r"\b(?:i|me)\b.{0,12}\b(?:am |will be |play(?:ing)? )?(?:as )?white\b"
                   r"|\bas white\b|\buser (?:is |as )?white\b", t):
        req["user_color"] = "w"
    if re.search(r"\byou(?:r| play| are| take| be)? ?(?:the )?white\b", t) and \
            "user_color" not in req:
        req["user_color"] = "b"   # "you play white" → user is black
    elif re.search(r"\byou(?:r| play| are| take| be)? ?(?:the )?black\b", t) and \
            "user_color" not in req:
        req["user_color"] = "w"
    if req.get("mode") != "self" and ("user_color" in req or re.search(
            r"\bplay (?:against|with|vs\.?) (?:the )?(?:coach|you|engine)\b", t)):
        req["mode"] = "vs"
    m = re.search(r"\b(beginner|easy|club|normal|medium|intermediate|advanced"
                  r"|hard|master|strong|best|full strength)\b", t)
    if m:
        alias = {"easy": "beginner", "normal": "club", "medium": "club",
                 "intermediate": "club", "hard": "advanced",
                 "strong": "advanced", "best": "master",
                 "full strength": "master"}
        req["level"] = alias.get(m.group(1), m.group(1))
    op = find_opening(t)
    if op:
        req["opening"] = op[0]
    if _MOVE_NOW.search(t):
        req["move_now"] = True
    if _NEW_GAME.search(t):
        req["fresh"] = True
    # a named opening with a play verb is a setup request even w/o "new game"
    if req.get("opening") and re.search(
            r"\bplay|set ?up|use|try|practice|learn|show\b", t):
        req["fresh"] = True
    return req or None


def apply_game_request(req: dict) -> list[str]:
    """Apply a parsed request to CTX; returns notes about what changed."""
    notes = []
    if req.get("mode") == "stop":
        CTX["self_play"] = False
        notes.append("self-play stopped")
    if req.get("level"):
        notes.append(set_level(req["level"]))
    if req.get("fresh"):
        mode = req.get("mode") or ("vs" if req.get("user_color") else "free")
        notes.append(new_game(mode=mode,
                              user_color=req.get("user_color", "w"),
                              opening=req.get("opening")))
        if mode == "self":
            notes.append("self-play on")
        return notes
    if req.get("mode") == "self":
        CTX["self_play"] = True
        CTX["agent_color"] = None
        notes.append("self-play on")
    elif req.get("user_color"):
        CTX["self_play"] = False
        CTX["agent_color"] = (chess.BLACK if req["user_color"] == "w"
                              else chess.WHITE)
        notes.append(f"coach plays "
                     f"{'Black' if req['user_color'] == 'w' else 'White'}")
    elif req.get("mode") == "vs" and CTX.get("agent_color") is None:
        CTX["agent_color"] = chess.BLACK
        notes.append("coach plays Black")
    return notes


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
        CTX["fen"] = board.fen()
        _record_move(san)
    CTX["fen"] = board.fen()
    CTX["ply"] = None
    CTX["view"] = None
    CTX["demo"] = demo_fens or None
    _result_header(board)
    return " ".join(played) if played else "could not play the opening"


def _last_move_label():
    """('White'|'Black', '12...Nf6') for the move leading to the viewed board."""
    g, v = _active_game(), _view_ply()
    if not g or not v or (CTX.get("game") and CTX["ply"] is None):
        return None
    san = g["sans"][v - 1]
    num = (v + 1) // 2
    return ("White", f"{num}. {san}") if v % 2 == 1 else ("Black", f"{num}...{san}")


def position_brief(movetime_ms: int = 300, multipv: int = 3) -> str:
    """Deterministic facts + engine lines for the position being viewed."""
    board = _view_board()
    out = ["BOARD (uppercase=White, lowercase=Black, .=empty):",
           coach.board_vision(board),
           f"Side to move: {'White' if board.turn else 'Black'} "
           f"(move {board.fullmove_number})"]
    lm = _last_move_label()
    if lm:
        out.append(f"Last move played: {lm[0]} {lm[1]}")
    out += ["Pieces:", _placement(board), "", "Facts:"]
    out += [f"- {f}" for f in coach.gather_facts(board)]
    sf = _sf()
    if sf and not board.is_game_over():
        try:
            lines = coach.analyze(board, sf, int(movetime_ms), multipv=multipv)
            out.append("\nEngine lines (eval + favors White):")
            out += [f"{l['rank']}. [{l['eval']}] {l['pv']}" for l in lines]
        except Exception as e:
            out.append(f"engine error: {e}")
    elif not sf:
        out.append("(Stockfish not found)")
    return "\n".join(out)


def threats(movetime_ms: int = 300) -> str:
    """What the side NOT to move threatens if given a free move (null move)."""
    board = _view_board()
    mover = "White" if board.turn else "Black"
    opp = "Black" if board.turn else "White"
    out = ["BOARD:", coach.board_vision(board), "",
           f"{mover} to move. Threat check for {opp}'s ideas:"]
    facts = coach.hanging_pieces(board) + coach.king_safety(board)
    out += [f"- {f}" for f in facts] or ["- no hanging pieces / checks"]
    sf = _sf()
    if not sf:
        return "\n".join(out + ["(Stockfish not found)"])
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        base = _eval_one(board, engine, movetime_ms)
        if board.is_check():
            out.append(f"- {mover} is in check and must respond to it.")
        else:
            nb = board.copy(stack=False)
            nb.push(chess.Move.null())
            info = engine.analyse(nb, chess.engine.Limit(time=movetime_ms / 1000))
            if info.get("pv"):
                after = _eval_one(nb, engine, movetime_ms)
                gain = (after - base) if opp == "White" else (base - after)
                line = nb.variation_san(info["pv"][:4])
                verdict = ("a SERIOUS threat" if gain >= 1.5 else
                           "a real threat" if gain >= 0.6 else
                           "no major threat")
                out.append(f"- If {mover} passed, {opp} would play {line} "
                           f"(gains {gain:+.1f} pawns) → {verdict}.")
        checks = [board.san(m) for m in board.legal_moves if board.gives_check(m)]
        caps = [board.san(m) for m in board.legal_moves if board.is_capture(m)]
        out.append(f"- {mover}'s forcing options: checks {', '.join(checks[:6]) or 'none'}; "
                   f"captures {', '.join(caps[:8]) or 'none'}")
    return "\n".join(out)


def demo_line(sans=None, plies: int = 8, movetime_ms: int = 400) -> str:
    """Animate a line from the viewed board WITHOUT changing the real game.

    sans=None → the engine's best line. Returns analysis of where it leads.
    """
    board = _view_board()
    start = board.copy()
    sf = _sf()
    moves = []
    if sans:
        for tok in sans[:16]:
            tok = tok.strip().rstrip("+#!?")
            try:
                m = board.parse_san(tok)
            except ValueError:
                try:
                    m = chess.Move.from_uci(tok)
                    if m not in board.legal_moves:
                        break
                except ValueError:
                    break
            moves.append(m)
            board.push(m)
    elif sf:
        with chess.engine.SimpleEngine.popen_uci(sf) as engine:
            info = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000))
        for m in (info.get("pv") or [])[:plies]:
            moves.append(m)
            board.push(m)
    if not moves:
        return "Could not play that line from this position (illegal or unparsable)."
    frames, b = [], start.copy()
    for m in moves:
        b.push(m)
        frames.append(b.fen())
    CTX["demo"] = frames   # the UI animates, then returns to the real position
    out = [f"Line shown on the board: {start.variation_san(moves)}",
           "Position at the END of the line:",
           coach.board_vision(board), _placement(board), "Facts:"]
    out += [f"- {f}" for f in coach.gather_facts(board)]
    if sf and not board.is_game_over():
        with chess.engine.SimpleEngine.popen_uci(sf) as engine:
            e0 = _eval_one(start, engine, movetime_ms)
            e1 = _eval_one(board, engine, movetime_ms)
            info = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000))
        out.append(f"Eval before the line {e0:+.1f}, after it {e1:+.1f} "
                   f"(+ favors White).")
        if info.get("pv"):
            out.append(f"Best continuation from there: "
                       f"{board.variation_san(info['pv'][:4])}")
    out.append("(The real game position is unchanged.)")
    return "\n".join(out)


_SAN_TOKEN = re.compile(
    r"\b(?:O-O-O|O-O|[NBRQK][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[NBRQ])?"
    r"|[a-h][1-8](?:=[NBRQ])?)[+#]?(?=$|[\s,.!?;)])")


def san_tokens(text: str) -> list[str]:
    return _SAN_TOKEN.findall(text)


def quiz_start(movetime_ms: int = 800) -> str:
    """Set up a 'find the best move' exercise on the viewed position."""
    board = _view_board()
    sf = _sf()
    if not sf or board.is_game_over():
        return ""
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        infos = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000),
                               multipv=3)
    infos = infos if isinstance(infos, list) else [infos]
    pov = board.turn
    scores = [(e["pv"][0], e["score"].pov(pov).score(mate_score=10000))
              for e in infos if e.get("pv")]
    best_cp = scores[0][1]
    ok = [m.uci() for m, cp in scores if best_cp - cp <= 30]
    CTX["quiz"] = {"fen": board.fen(), "ok": ok, "best_cp": best_cp,
                   "best_san": board.san(scores[0][0]),
                   "best_line": board.variation_san(infos[0]["pv"][:5])}
    return "White" if board.turn else "Black"


def quiz_check(fen: str, move: chess.Move):
    """Grade a move against the active exercise (None if no exercise here)."""
    q = CTX.get("quiz")
    if not q or q["fen"] != fen:
        return None
    CTX["quiz"] = None
    board = chess.Board(fen)
    san = board.san(move)
    pov = board.turn
    loss = 0
    if move.uci() not in q["ok"] and _sf():
        b2 = board.copy()
        b2.push(move)
        with chess.engine.SimpleEngine.popen_uci(_sf()) as engine:
            info = engine.analyse(b2, chess.engine.Limit(time=0.5))
        loss = max(0, q["best_cp"] - info["score"].pov(pov).score(mate_score=10000))
    correct = move.uci() in q["ok"] or loss <= 30
    res = {"correct": correct, "played": san, "best": q["best_san"],
           "best_line": q["best_line"], "loss": round(loss / 100, 1),
           "fen": fen}
    CTX["last_quiz"] = res
    return res


_MOVE_REF = re.compile(
    r"\bmove\s*(?:no\.?|number|#)?\s*(\d+)\b"
    r"|\b(\d+)(?:st|nd|rd|th)\s+move\b"
    r"|\b(\d+)\s*(\.\.\.|\.)\s*(?:[NBRQK]?[a-h]?[1-8]?x?[a-h][1-8]|O-O)", re.I)


def move_ref(message: str):
    """Parse 'explain move 18' / '18...Rd6' / 'black's 18th move'.

    Returns (move_no, side) with side in {"w", "b", None}, or None.
    """
    m = _MOVE_REF.search(message)
    if not m:
        return None
    n = int(m.group(1) or m.group(2) or m.group(3))
    side = None
    if m.group(4):
        side = "b" if m.group(4) == "..." else "w"
    elif re.search(r"\bblack\b", message, re.I):
        side = "b"
    elif re.search(r"\bwhite\b", message, re.I):
        side = "w"
    return n, side


def _move_source():
    return _active_game()


def explain_plies(plies: list, movetime_ms: int = 300) -> str:
    """Deterministic analysis of specific past half-moves (0-based indices).

    For each: position before, what was played, eval before/after with a
    verdict, the engine's preferred moves, the best continuation and facts.
    """
    g = _active_game()
    if not g:
        return "No game to explain — upload a PGN or play some moves first."
    plies = [p for p in plies if 0 <= p < len(g["sans"])]
    if not plies:
        return "That move isn't in the game."
    sf = _sf()
    out = ["Move explanation (eval in pawns, + favors White):"]
    engine = chess.engine.SimpleEngine.popen_uci(sf) if sf else None
    try:
        for p in plies:
            before = chess.Board(g["fens"][p])
            after = chess.Board(g["fens"][p + 1])
            mover = "White" if before.turn == chess.WHITE else "Black"
            num = before.fullmove_number
            label = f"{num}. " if mover == "White" else f"{num}..."
            out += ["", f"== {mover} played {label}{g['sans'][p]} ==",
                    "Position BEFORE the move:", coach.board_vision(before),
                    _placement(before)]
            if engine:
                info = engine.analyse(before, chess.engine.Limit(
                    time=movetime_ms / 1000), multipv=3)
                info = info if isinstance(info, list) else [info]
                ev_b = _eval_one(before, engine, movetime_ms)
                ev_a = _eval_one(after, engine, movetime_ms)
                loss = (ev_b - ev_a) if mover == "White" else (ev_a - ev_b)
                cls = ("BLUNDER" if loss >= 2 else "mistake" if loss >= 1
                       else "inaccuracy" if loss >= 0.5 else "good/acceptable")
                out.append(f"Eval before: {ev_b:+.1f}  after: {ev_a:+.1f}  "
                           f"-> {cls} (cost {max(loss, 0):.1f} pawns for {mover})")
                played_uci = before.parse_san(g["sans"][p])
                prefs = [f"{before.variation_san(e['pv'][:5])} [{_fmt_score(e['score'])}]"
                         + (" <- the move played" if e["pv"][0] == played_uci else "")
                         for e in info if e.get("pv")]
                out.append("Engine's top moves in that position:")
                out += [f"  {i}. {l}" for i, l in enumerate(prefs, 1)]
                rep = engine.analyse(after, chess.engine.Limit(
                    time=movetime_ms / 1000))
                if rep.get("pv"):
                    out.append(f"Best continuation after it: "
                               f"{after.variation_san(rep['pv'][:5])}")
            if before.is_capture(before.parse_san(g["sans"][p])):
                out.append("The move was a capture.")
            if after.is_check():
                out.append("The move gives check.")
            out += ["Position AFTER the move:", coach.board_vision(after)]
            out.append("Facts AFTER the move:")
            out += [f"- {f}" for f in coach.gather_facts(after)]
    finally:
        if engine:
            engine.quit()
    # show the explained position on the board
    if CTX.get("game") is g:
        goto_ply.func(plies[-1] + 1)
    else:
        last = plies[-1] + 1
        CTX["view"] = None if last >= len(g["sans"]) else last
    return "\n".join(out)


def explain_move(move_no: int, side=None, movetime_ms: int = 300) -> str:
    """Explain full move N (both sides, or one side if given)."""
    g = _active_game()
    if not g:
        return "No game to explain — upload a PGN or play some moves first."
    total = (len(g["sans"]) + 1) // 2
    if not 1 <= move_no <= total:
        return f"The game only has {total} moves; move {move_no} doesn't exist."
    plies = [p for p, s in ((2 * move_no - 2, "w"), (2 * move_no - 1, "b"))
             if p < len(g["sans"]) and side in (None, s)]
    if not plies:
        return f"Black never played a move {move_no}."
    return explain_plies(plies, movetime_ms)


def _record_move(san: str) -> None:
    """Append a played move to the session game record (for PGN export).

    Call AFTER pushing the move and updating CTX["fen"]; the position before
    the move must be on top of CTX["stack"].
    """
    if CTX["game"] is not None:
        return  # exploring a loaded PGN — don't record
    pre = CTX["stack"][-1] if CTX["stack"] else chess.STARTING_FEN
    p = CTX["played"]
    if p is None or not p["sans"] and p["fens"][-1] != pre:
        hdr = (p or {}).get("headers") or {"White": "White", "Black": "Black",
                                           "Result": "*"}
        p = CTX["played"] = {"sans": [], "fens": [pre], "headers": hdr}
    elif p["fens"][-1] != pre:
        # moved from an earlier position of the game → branch from there
        if pre in p["fens"]:
            k = len(p["fens"]) - 1 - p["fens"][::-1].index(pre)
            del p["sans"][k:]
            del p["fens"][k + 1:]
        else:
            p["sans"], p["fens"] = [], [pre]
        p["headers"]["Result"] = "*"
    p["sans"].append(san)
    p["fens"].append(CTX["fen"])
    CTX["view"] = None


def undo_plies(n: int = 1) -> int:
    """Take back n half-moves, keeping the recorded game in sync."""
    done = 0
    for _ in range(n):
        if not CTX["stack"]:
            break
        p = CTX.get("played")
        if p and p["sans"] and p["fens"][-1] == CTX["fen"] and not CTX.get("game"):
            p["sans"].pop()
            p["fens"].pop()
            p["headers"]["Result"] = "*"
        CTX["fen"] = CTX["stack"].pop()
        done += 1
    if done:
        CTX["ply"] = None
        CTX["view"] = None
        CTX["quiz"] = None
    return done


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
            "level": CTX["level"],
            "agent_color": ("w" if CTX.get("agent_color") == chess.WHITE
                            else "b" if CTX.get("agent_color") == chess.BLACK
                            else None),
            "self_play": bool(CTX.get("self_play")),
            "paused": bool(CTX.get("paused")),
            "quiz": bool(CTX.get("quiz")),
            "game_over": chess.Board(CTX["fen"]).is_game_over()}
    if g:
        snap.update({"sans": g["sans"], "fens": g["fens"],
                     "headers": g["headers"], "opening": g.get("opening")})
    elif CTX.get("played") and CTX["played"]["sans"]:
        # expose the session game (vs coach / self-play) like a loaded PGN
        p = CTX["played"]
        snap.update({"sans": p["sans"], "fens": p["fens"],
                     "headers": p["headers"]})
        view = CTX.get("view")
        if view is not None:
            snap.update({"fen": p["fens"][view], "ply": view,
                         "manual": False, "game_over": False})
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
    g = _move_source()
    if not g:
        return {"error": "No game is loaded or played yet."}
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
    g = _move_source()
    if not g:
        return "No game is loaded or played yet."
    total = (len(g["sans"]) + 1) // 2
    first = max(1, int(first_move))
    last = min(int(last_move), total)
    if first > last:
        return f"Invalid range: game only has {total} full moves."
    capped = last - first > 50
    if capped:
        last = first + 50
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
        lines.append("(range capped at 50 moves)")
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
    """Take back the last half-move (works for any move: played or demoed)."""
    if not undo_plies(1):
        return "Nothing to undo."
    return f"Undone. FEN: {CTX['fen']}"


@tool
def show_line(moves: str = "") -> str:
    """Demonstrate a line on the board WITHOUT changing the real game.

    moves: optional space/comma-separated SAN or UCI ("Qh5+ Kf8 Qf7#").
    With no argument, shows the engine's best line from the current position.
    The board animates through the line, then returns to the real position —
    NEVER use undo after this tool.
    """
    sans = [t for t in re.split(r"[\s,]+", moves.strip()) if t] or None
    return demo_line(sans)


@tool
def check_threats() -> str:
    """Analyze what the opponent threatens: their best ideas if given a move.

    Reports checks/captures available and the opponent's most dangerous plan.
    Use when the user asks about threats, dangers, or "what if I do nothing".
    """
    return threats()


@tool
def start_game(opening: str = "", color: str = "") -> str:
    """Start a new game, optionally from a named opening.

    opening: e.g. "sicilian dragon", "french", "ruy lopez" (from the opening
    book). color: "white"/"black"/"selfplay" for agent self-play. This resets
    the recorded game — always confirm the user wants a fresh game first.
    """
    c = color.strip().lower()
    mode = "self" if c in ("selfplay", "self", "both") else ("vs" if c else "free")
    return new_game(mode=mode,
                    user_color="b" if c == "black" else "w",
                    opening=opening.strip() or None)


@tool
def find_best_move() -> str:
    """Turn the current position into a 'find the best move' exercise.

    The next move the user plays on the board is graded against the engine's
    best — use when they want to guess, be tested, or "what would you play".
    """
    side = quiz_start()
    if not side:
        return "Stockfish isn't available for the exercise."
    return (f"Exercise set for {side}. Ask the user to play their move on the "
            f"board; it will be graded automatically. DO NOT reveal the answer.")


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
    return (coach.board_vision(board) + "\n" + " | ".join(status) + f"\nFEN: {board.fen()}")


TOOLS = [analyze_position, load_pgn, set_fen, goto_ply, review_moves,
         play_move, play_line, undo_move, show_line, check_threats,
         start_game, find_best_move, show_board]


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
    g = _move_source()
    if g:
        h = g.get("headers", {})
        parts = []
        for i, m in enumerate(g["sans"]):
            if i % 2 == 0:
                parts.append(f"{i // 2 + 1}.")
            parts.append(m)
        movetext = " ".join(parts)
        if len(movetext) > 3000:
            movetext = movetext[:3000] + " …"
        viewing = _view_ply()
        last_txt = ""
        if viewing is not None and 0 < viewing <= len(g["sans"]):
            lcol = "White" if viewing % 2 == 1 else "Black"
            last_txt = (f" Last move shown: {lcol} played {g['sans'][viewing - 1]}.")
        game_info = (
            f"{h.get('White', 'White')} vs {h.get('Black', 'Black')} "
            f"({h.get('Result', '?')}), {len(g['sans'])} half-moves."
            + (f"\nOpening: {g['opening']}" if g.get("opening") else "")
            + f"\nMoves: {movetext}"
            + f"\nUser is viewing ply {viewing} of {len(g['fens']) - 1}.{last_txt}")
    else:
        game_info = "none"
    mode = ("self-play (engine plays both sides)"
            if CTX.get("self_play") else
            f"playing vs user — you are "
            f"{'White' if CTX.get('agent_color') else 'Black'}"
            if CTX.get("agent_color") is not None else "analysis/chat mode")
    level = {"label": LEVEL_LABELS.get(CTX["level"], CTX["level"])}
    quiz = ("\n- QUIZ ACTIVE: the user is about to play their guess on the "
            "board. Do NOT reveal the best move." if CTX.get("quiz") else "")
    return f"""You are a friendly chess coach chatting with a club-level player.
Everything runs locally: Stockfish does the math, you do the explaining.

Current context:
- Mode: {mode} | Opponent strength: {CTX['level']} ({level['label']})
- Board the user sees (uppercase=White, lowercase=Black):
{coach.board_vision(_view_board())}
- Pieces on the board the user sees:
{_placement(_view_board())}
- Game: {game_info}{quiz}
- Session: {_shared_memory() or '—'}

Rules:
- Ground every chess claim in tool data or the Pieces list — never guess
  piece locations, evals, or engine lines.
- "analyze/review moves A to B", "first N moves" -> review_moves(A, B)
- "explain this position", "best move", "what should I play" -> analyze_position
- "go to/before move N" -> goto_ply ; "load this position/FEN" -> set_fen
- "show me", "what happens if", "how does this line go" -> show_line
- "what is my opponent threatening", "dangers", "what if I pass" -> check_threats
- "start a new game", "play the French", "you be white" -> start_game
- "test me", "guess the move", "what would you play" -> find_best_move
- Be HONEST, not flattering. Bad moves get called bad, with the eval swing.
  No generic praise — cite concrete facts: material, eval, piece activity,
  pawn structure, king safety, a concrete threat.
- Only discuss moves in the game above or tool results. Never invent games.
- When playing AGAINST the user: your moves are made for you (coach_move);
  just comment. It's the user's move -> encourage them, never play it.
- Use show_line (not play_line) to demo variations: it animates the line and
  restores the board automatically — never undo after it.
- NEVER write tool calls, JSON, or code in your reply text.
- NEVER paste FEN/UCI/ply numbers/raw tool output. Plain language only.
- Moves in SAN with spaces: "1. e4 e5 2. Nf3". Never UCI, never "1.e4".
- Move FIRST in SAN, THEN the explanation.
- Keep replies under ~150 words unless asked for depth.
"""


def _shared_memory() -> str:
    """Compact rolling context injected with each user turn so short
    conversation windows don't lose the thread."""
    mem = []
    g = _move_source()
    if g and g["sans"]:
        tail = g["sans"][-6:]
        start_num = (len(g["sans"]) - len(tail)) // 2 + 1
        moves = " ".join(
            (f"{start_num + i // 2}. " if (len(g['sans']) - len(tail) + i) % 2 == 0
             else "") + m for i, m in enumerate(tail))
        mem.append(f"recent moves: …{moves}")
    if CTX.get("self_play"):
        mem.append("self-play in progress")
    elif CTX.get("agent_color") is not None:
        mem.append(f"coach is {'White' if CTX['agent_color'] else 'Black'} "
                   f"at {CTX['level']} level")
    if CTX.get("last_quiz"):
        q = CTX["last_quiz"]
        mem.append(f"last quiz: user played {q['played']} — "
                   f"{'correct' if q['correct'] else f'best was {q['best']}'}")
    return " | ".join(mem)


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


def _trim_messages(msgs: list, limit: int = 40) -> list:
    """Keep only the tail of the history so long self-play/PGN sessions
    don't blow the context window. Never splits a tool-call group."""
    if len(msgs) <= limit:
        return msgs
    keep = list(msgs[-limit:])
    while keep and (isinstance(keep[0], ToolMessage)
                    or (isinstance(keep[0], AIMessage)
                        and getattr(keep[0], "tool_calls", None))):
        keep.pop(0)
    return keep


async def _agent_node(state: CoachState) -> dict:
    msgs = [SystemMessage(_system_prompt())] + _trim_messages(state["messages"])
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
    g = _move_source()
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
    CTX["view"] = None
    CTX["quiz"] = None
    CTX["last_quiz"] = None
    CTX["paused"] = False
    CTX["stack"] = []
    CTX["demo"] = None
    CTX["played"] = None
    if hard:
        CTX["fen"] = chess.STARTING_FEN
