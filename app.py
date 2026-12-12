"""Web UI for the chess coach (LangGraph agent + Stockfish + local LLM).

Run: uvicorn app:app --port 8001
"""

from __future__ import annotations

import asyncio
import json
import os
import re

import chess
import chess.engine
import chess.pgn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import agent
import coach

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OLLAMA_TAGS = "http://localhost:11434/api/tags"

app = FastAPI(title="Chess Coach")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/api/models")
def models():
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(OLLAMA_TAGS, timeout=5) as resp:
            data = json.loads(resp.read())
        out = [f"ollama:{m['name']}" for m in data.get("models", [])]
        if os.environ.get("GEMINI_API_KEY"):
            out.insert(0, "gemini:gemini-3.5-flash-lite")
        if os.environ.get("OPENAI_API_KEY"):
            out.insert(0, "openai:gpt-4o-mini")
        return {"models": out}
    except Exception:
        return {"models": [], "error": "Ollama not reachable"}


class ChatIn(BaseModel):
    message: str = ""
    model: str = coach.DEFAULT_MODEL
    action: str | None = None      # button-triggered action (bypasses text)
    view: int | None = None        # ply the user is looking at (0-based)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


_ANALYSIS_INTENT = re.compile(
    r"analy|explain|position|evaluat|\beval\b|best\s+move|what\s+(?:should|move)"
    r"|how\s+(?:should|to\s+play)|suggest|pawn|knight|bishop|rook|queen|square"
    r"|plan|benefit|advantage|idea|strateg|long.?term|goal|threat|pawn\s+chain"
    r"|weakness|strong|attack|defen|hang|fork|pin|skewer|mate|tactic", re.I)

_MOVE_REQ = re.compile(
    r"\byour (?:turn|move)\b|\byou (?:to )?(?:move|play|go)\b"
    r"|\bmove for (?:me|us|white|black)\b|\bmake (?:a|your|the) move\b"
    r"|\bcoach move\b|\bengine move\b")
_SELF_CONT = re.compile(
    r"\b(?:self|continue|next|go on|proceed|keep playing|play on|"
    r"play another|another move)\b", re.I)
_THREAT_REQ = re.compile(
    r"\bthreat|danger|what if i (?:pass|do nothing)|"
    r"opponent'?s (?:plan|idea)|hanging|weakness", re.I)
_LINE_REQ = re.compile(
    r"\bshow (?:me )?(?:the )?line|what happens if|"
    r"how does .{0,20}(?:work|go)|walk me through|"
    r"demonstrate|play (?:out )?the (?:line|variation)", re.I)


def _dispatch(body: ChatIn):
    """Route a user message/button through deterministic actions.

    Returns (directive, events, call_llm). events are SSE payloads emitted
    before the LLM streams; directive replaces (or wraps) the user message;
    call_llm=False means the action fully answered (no LLM needed).
    """
    text = (body.message or "").strip()
    t = text.lower()
    act = (body.action or "").strip().lower()
    events = []

    # ---------- button actions (bypass text parsing) ----------
    if act == "takeback":
        n = 2 if agent.CTX.get("self_play") else 1
        agent.undo_plies(n)
        events.append({"type": "state", **agent.game_snapshot()})
        return (f"[System directive: the user took back {n} half-move(s). "
                f"Position restored — acknowledge briefly and invite them "
                f"to continue. Do NOT call tools.]"), events, True
    if act == "coach_move":
        if agent.CTX.get("self_play"):
            return _self_play_directive(events), events, True
        events.append({"type": "tool", "name": "coach_move"})
        out = agent.coach_move(300)
        events.append({"type": "state", **agent.game_snapshot()})
        return _move_directive(out, body), events, True
    if act == "self_next":
        if not agent.CTX.get("self_play"):
            return ("[System directive: self-play is not running — tell the "
                    "user how to start it (say 'self play').]"), events, True
        return _self_play_directive(events), events, True
    if act == "pause":
        agent.CTX["self_play"] = False
        agent.CTX["paused"] = True
        return ("[System directive: self-play PAUSED by the user. Confirm "
                "briefly; the board is frozen.]"), events, True
    if act == "resume":
        agent.CTX["self_play"] = True
        agent.CTX["paused"] = False
        return ("[System directive: self-play RESUMED. The engine will "
                "continue; comment on the position briefly. Do NOT call "
                "tools.]"), events, True
    if act == "new":
        out = agent.new_game(mode="free")
        events.append({"type": "state", **agent.game_snapshot()})
        return (f"[System directive: new game started — {out}. Confirm "
                f"in one sentence.]"), events, True
    if act == "hint":
        return ("[System directive: the user wants a hint. Call "
                "analyze_position NOW, then give ONE strong suggestion "
                "with a brief reason — not the full engine line. Do NOT "
                "play the move for them.]"), events, True
    if act == "analyze":
        return _analysis_directive(text or "analyze this position"), events, True
    if act == "explain_last":
        g = agent._move_source()
        if not g or not g["sans"]:
            return ("[System directive: no game to explain — tell the user "
                    "to play or upload a PGN first.]"), events, True
        p = len(g["sans"]) - 1
        try:
            out = agent.explain_plies([p], 300)
        except Exception as e:
            out = f"explain failed: {e}"
        events.append({"type": "state", **agent.game_snapshot()})
        return _explain_directive(text or "explain the last move", out), events, True
    if act == "quiz":
        side = agent.quiz_start()
        if not side:
            return ("[System directive: the exercise could not be set up — "
                    "Stockfish unavailable or game over. Say so briefly.]"), events, True
        return (f"[System directive: a 'find the best move' exercise is now "
                f"active for {side}. Tell the user to play their guess on "
                f"the board — it will be graded. Do NOT reveal the move. "
                f"Keep it to 1-2 sentences.]"), events, True

    if not text:
        return "", events, False

    # ---------- text → intent ----------
    req = agent.parse_game_request(text)
    if req and req.get("mode") == "stop":
        agent.CTX["self_play"] = False
        agent.CTX["paused"] = False
        return ("[System directive: self-play stopped by the user. "
                "Confirm briefly.]"), events, True

    if req and (req.get("fresh") or req.get("mode") == "self"
                or req.get("user_color") or req.get("level")):
        notes = agent.apply_game_request(req)
        events.append({"type": "state", **agent.game_snapshot()})
        txt = " ".join(str(n) for n in notes)
        directive = (f'[User asked: "{text}"\n'
                     f"[System directive: game setup applied — {txt}. "
                     f"Confirm what was set up in ONE sentence.]")
        # if the engine is now on move (self-play or coach's turn), play it
        board = agent._current_board()
        ac = agent.CTX.get("agent_color")
        agent_turn = (agent.CTX.get("self_play")
                      or (ac is not None and not board.is_game_over()
                          and board.turn == (chess.WHITE if ac == chess.WHITE
                                             else chess.BLACK)))
        if agent_turn and not board.is_game_over():
            events.append({"type": "tool", "name": "coach_move"})
            try:
                out = agent.coach_move(300)
            except Exception as e:
                out = f"coach_move failed: {e}"
            events.append({"type": "state", **agent.game_snapshot()})
            return directive + "\n" + _move_directive(out, body), events, True
        return directive, events, True

    # explain last/previous move (no number given)
    g_last = agent._move_source()
    if g_last and g_last["sans"] and re.search(
            r"\bexplain\b.{0,20}\b(?:last|previous|preceding)\b"
            r"|\b(?:last|previous)\s+move\b", t):
        p = len(g_last["sans"]) - 1
        events.append({"type": "tool", "name": "explain_move"})
        try:
            out = agent.explain_plies([p], 300)
        except Exception as e:
            out = f"explain failed: {e}"
        events.append({"type": "state", **agent.game_snapshot()})
        return _explain_directive(text, out), events, True

    # explain move N
    mref = agent.move_ref(text)
    if mref and agent._move_source():
        events.append({"type": "tool", "name": "explain_move"})
        try:
            out = agent.explain_move(mref[0], mref[1], 300)
        except Exception as e:
            out = f"explain_move failed: {e}"
        events.append({"type": "state", **agent.game_snapshot()})
        return _explain_directive(text, out), events, True

    # "play Nf3 Nf6" / "play these moves on the board" — execute for real
    if re.search(r"^\s*(?:please\s+)?play\b|\bplay (?:them|it|these|those|the moves)\b", t) \
            and "opening" not in (req or {}):
        toks = agent.san_tokens(text)
        # filter out plain 'play'/'the' words that tokenize as pawn moves
        toks = [x for x in toks if x.lower() not in ("play", "these", "the")]
        if toks and len(toks) <= 12:
            events.append({"type": "tool", "name": "play_moves"})
            try:
                out = agent.play_moves_san(toks)
            except Exception as e:
                out = f"play failed: {e}"
            events.append({"type": "state", **agent.game_snapshot()})
            return (f'[User asked: "{text}"\n'
                    f"[System directive: the moves were ALREADY PLAYED on "
                    f"the board — result: {out}\n"
                    f"Board now:\n{coach.board_vision(agent._current_board())}\n"
                    f"Confirm the moves played in SAN (or say which failed), "
                    f"one or two sentences. Do NOT call tools.]"), events, True

    # move-range review
    rng = agent._range_match(text)
    if rng:
        events.append({"type": "tool", "name": "review_moves"})
        try:
            out = agent.review_moves.func(rng[0], rng[1], 250)
        except Exception as e:
            out = f"review_moves failed: {e}"
        return (f'[User asked: "{text}"\n'
                f"[System directive: review_moves(first={rng[0]}, "
                f"last={rng[1]}) ALREADY RAN. Output:\n{out}\n\nSummarize "
                f"CHRONOLOGICALLY: opening assessment, critical moments IN "
                f"MOVE ORDER, biggest blunder, one lesson. Do NOT call "
                f"tools or invent moves.]"), events, True

    # threats / dangers
    if _THREAT_REQ.search(t):
        events.append({"type": "tool", "name": "check_threats"})
        try:
            out = agent.threats(300)
        except Exception as e:
            out = f"threats failed: {e}"
        return (f'[User asked: "{text}"\n'
                f"[System directive: check_threats ALREADY RAN:\n{out}\n\n"
                f"Explain the real dangers using ONLY this. Name moves in "
                f"SAN. Do NOT call tools.]"), events, True

    # show a line / what-if demo
    if _LINE_REQ.search(t):
        sans = agent.san_tokens(text)
        events.append({"type": "tool", "name": "show_line"})
        try:
            out = agent.demo_line(sans or None, 8, 400)
        except Exception as e:
            out = f"show_line failed: {e}"
        events.append({"type": "state", **agent.game_snapshot()})
        return (f'[User asked: "{text}"\n'
                f"[System directive: show_line ALREADY RAN:\n{out}\n\n"
                f"Explain the line move-by-move using ONLY this data. "
                f"Do NOT call tools.]"), events, True

    # engine should move: explicit request, self-play tick, or coach's turn
    board = agent._current_board()
    ac = agent.CTX.get("agent_color")
    agent_turn = (ac is not None and not board.is_game_over()
                  and board.turn == (chess.WHITE if ac == chess.WHITE
                                     else chess.BLACK))
    if agent.CTX.get("self_play") and (_SELF_CONT.search(t) or req
                                       and req.get("move_now")):
        return _self_play_directive(events), events, True
    # free mode: "next/continue/proceed" — keep the game going with real
    # engine moves instead of letting the LLM improvise them
    if (_SELF_CONT.search(t) or re.fullmatch(
            r"(?:next|continue|proceed|go on|keep going|another one)", t))             and not agent.CTX.get("self_play")             and agent.CTX.get("agent_color") is None             and not agent._current_board().is_game_over():
        return _self_play_directive(events), events, True
    if (_MOVE_REQ.search(t) or (req and req.get("move_now"))) and \
            (agent.CTX.get("self_play") or agent_turn):
        if agent.CTX.get("self_play"):
            return _self_play_directive(events), events, True
        events.append({"type": "tool", "name": "coach_move"})
        out = agent.coach_move(300)
        events.append({"type": "state", **agent.game_snapshot()})
        return _move_directive(out, body), events, True

    # plain analysis question → ground in position_brief
    if _ANALYSIS_INTENT.search(text):
        return _analysis_directive(text), events, True

    # plain chat — keep the user's words verbatim, send to the LLM
    return f'[User said: "{text}"]', events, True


def _self_play_directive(events):
    """Play a full move pair (or single ply at game edge) + commentary."""
    outs = []
    frames = []
    events.append({"type": "tool", "name": "coach_move"})
    try:
        outs.append(agent.coach_move(300))
        frames += agent.CTX.pop("demo", None) or []
        if not agent._current_board().is_game_over():
            outs.append(agent.coach_move(300))
            # second ply's demo starts where the first ended — drop the dupe
            for f in agent.CTX.pop("demo", None) or []:
                if not frames or f != frames[-1]:
                    frames.append(f)
    except Exception as e:
        outs.append(f"coach_move failed: {e}")
    agent.CTX["demo"] = frames or None
    events.append({"type": "state", **agent.game_snapshot()})
    out = " | ".join(outs)
    sans_n = len((agent.CTX.get("played") or {}).get("sans") or [])
    mvnum = max(1, (sans_n + 1) // 2)
    g = agent.CTX.get("played") or {}
    last = g.get("sans", [])[-2:]
    return (f'[User asked: "continue self-play"\n'
            f"[System directive: SELF-PLAY — engine plays BOTH sides. "
            f"This was move {mvnum}. Moves just played: {out}\n"
            f"Last SAN: {' '.join(last)}\nBoard now:\n{coach.board_vision(agent._current_board())}\n"
            f"Write ~80 words of DISTINCT coaching commentary STARTING "
            f"with the moves in SAN (e.g. '12. Bc4 Bg7 — ...'). Cover "
            f"what they did, eval meaning, key idea. NEVER reuse a "
            f"template — describe ONLY what is on the board. Be honest "
            f"about blunders. If the game is over, announce the result. "
            f"Do NOT call tools.]")


def _move_directive(out: str, body: ChatIn):
    """Commentary directive after coach_move in vs-mode."""
    sans_n = len((agent.CTX.get("played") or {}).get("sans") or [])
    mvnum = max(1, (sans_n + 1) // 2)
    agent_col = agent.CTX.get("agent_color")
    um = agent.CTX.get("last_user_move") or {}
    u_txt = (f" The user just played {um.get('san', '?')} (eval "
             f"{um.get('eval', '?')}, replies "
             f"{', '.join(um.get('replies', [])) or 'none'})."
             if um else "")
    you_col = "White" if agent_col == chess.WHITE else "Black"
    opp_col = "Black" if agent_col == chess.WHITE else "White"
    return (f'[User asked: "{(body.message or "").strip() or "coach move"}"\n'
            f"[System directive: YOU are the coach playing {you_col} "
            f"AGAINST the user ({opp_col}). Move {mvnum}. coach_move ALREADY "
            f"RAN: {out}\n{u_txt}\nBoard:\n{coach.board_vision(agent._current_board())}\n"
            f"Write ~120 words STARTING with the move pair in SAN: (1) the "
            f"USER's move — what it did; (2) YOUR move and why ('I played'/"
            f"'{you_col} played', never 'your move' for yours); (3) what "
            f"the eval means for THEM; (4) what to watch next. Be honest, "
            f"no flattery. Do NOT call tools.]")


def _explain_directive(question: str, out: str):
    return (f'[User asked: "{question}"\n'
            f"[System directive: explain ALREADY RAN for the move asked "
            f"about. Verified data:\n{out}\n\nExplain THIS move (not the "
            f"final position): SAN first, then what it did, tactical "
            f"point, long-term effect, verdict per eval change, engine "
            f"alternatives and why. Use ONLY this data. Do NOT call "
            f"tools.]")


def _analysis_directive(text: str):
    events_brief = None
    try:
        brief = agent.position_brief(250)
    except Exception as e:
        brief = f"position_brief failed: {e}"
    return (f'[User asked: "{text}"\n'
            f"[System directive: verified data for the position the user "
            f"is viewing:\n{brief}\n\nAnswer using ONLY this data. "
            f"Pieces/pawns ONLY as listed. Do NOT call tools.]")


def _fallback_reply() -> str:
    """Deterministic reply when the LLM is unreachable (rate limit etc.)."""
    try:
        brief = agent.position_brief(150)
        return ("(The language model is unavailable right now — here's the "
                "engine-verified position instead.)\n\n" + brief)
    except Exception:
        return ("The language model is unavailable right now. Try again "
                "shortly, or switch to the local model in the dropdown.")


@app.post("/api/chat")
async def chat_endpoint(body: ChatIn):
    """Stream the coach's reply as Server-Sent Events.

    Event types: {"type":"token","text":...} LLM tokens,
    {"type":"tool","name":...} tool calls, {"type":"state",...state},
    {"type":"done",...state}, {"type":"error","message":...}
    """
    if not body.message.strip() and not body.action:
        raise HTTPException(400, "Empty message")
    if body.view is not None:
        try:
            agent.set_view(int(body.view))
        except Exception:
            pass
    graph = agent.get_graph(body.model)
    config = {"configurable": {"thread_id": agent.THREAD_ID},
              "recursion_limit": 15}

    async def stream():
        directive, events, call_llm = _dispatch(body)
        for ev in events:
            yield _sse(ev)
        if not call_llm:
            yield _sse({"type": "done", **agent.game_snapshot()})
            return
        content = directive or body.message.strip()
        emitted = False
        last_err = None
        for attempt in range(2):
            try:
                async for ev in graph.astream_events(
                        {"messages": [HumanMessage(content=content)]},
                        config=config, version="v2"):
                    kind = ev["event"]
                    if kind == "on_chat_model_stream":
                        chunk = ev["data"]["chunk"]
                        text = getattr(chunk, "content", "")
                        if isinstance(text, list):
                            text = "".join(
                                p.get("text", "") if isinstance(p, dict)
                                else str(p) for p in text)
                        if isinstance(text, str) and text:
                            emitted = True
                            yield _sse({"type": "token", "text": text})
                    elif kind == "on_tool_start":
                        yield _sse({"type": "tool", "name": ev["name"]})
                    elif kind == "on_tool_end":
                        yield _sse({"type": "state",
                                    **agent.game_snapshot()})
                yield _sse({"type": "done", **agent.game_snapshot()})
                return
            except Exception as e:
                last_err = e
                if emitted:
                    break          # partial reply already streamed — don't dup
                await asyncio.sleep(1.0)
        yield _sse({"type": "error",
                    "message": f"{type(last_err).__name__}: {last_err}"})
        yield _sse({"type": "token", "text": _fallback_reply()})
        yield _sse({"type": "done", **agent.game_snapshot()})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/openings")
def openings():
    """Opening book names + coach strength levels for the setup bar."""
    return {"openings": agent.list_openings(),
            "levels": [{"id": k, "label": agent.LEVEL_LABELS.get(k, k)}
                       for k in agent.LEVELS],
            "state": {"level": agent.CTX["level"],
                      "self_play": bool(agent.CTX.get("self_play")),
                      "agent_color": ("w" if agent.CTX.get("agent_color") == chess.WHITE
                                      else "b" if agent.CTX.get("agent_color") == chess.BLACK
                                      else None)}}


@app.get("/api/action")
def action_state(action: str = "state"):
    """Simple non-chat actions: state snapshot, openings list, new game."""
    if action == "state":
        return agent.game_snapshot()
    if action == "openings":
        return openings()
    if action == "new":
        agent.new_game(mode="free")
        return agent.game_snapshot()
    raise HTTPException(400, f"Unknown action '{action}'")


@app.post("/api/view")
def view(body: dict):
    """Tell the server which ply of the game the user is looking at."""
    ply = body.get("ply")
    agent.set_view(None if ply is None else int(ply))
    return agent.game_snapshot()


@app.post("/api/pgn")
def upload_pgn(pgn_file: UploadFile | None = File(None),
               pgn_text: str = Form("")):
    """Upload a PGN file or paste PGN text; loads it into the board context."""
    text = ""
    if pgn_file is not None and pgn_file.filename:
        text = pgn_file.file.read().decode("utf-8", errors="replace")
    else:
        text = pgn_text
    if not text.strip():
        raise HTTPException(400, "No PGN provided")
    try:
        game = agent.load_pgn_text(text)
    except Exception as e:
        raise HTTPException(400, f"Could not parse PGN: {e}")
    h = game["headers"]
    return {
        "headers": h,
        "opening": game.get("opening"),
        "sans": game["sans"],
        "fens": game["fens"],
        "ply": len(game["sans"]),
        "fen": game["fens"][-1],
        "summary": f"{h.get('White','?')} vs {h.get('Black','?')} — {len(game['sans'])} half-moves",
    }


@app.get("/api/state")
def state():
    return agent.game_snapshot()


@app.get("/api/review")
def review(first: int = 1, last: int = 0, movetime: int = 250):
    """Structured game review: evals per position + classified eval swings."""
    out = agent.review_game(first, last, movetime)
    if "error" in out:
        raise HTTPException(400, out["error"])
    return out


@app.get("/api/hint")
def hint(fen: str, movetime: int = 400):
    """Engine's best move for a position: {uci, san, cp, mate}."""
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    sf = coach.find_stockfish()
    if not sf:
        raise HTTPException(400, "Stockfish not found")
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        info = engine.analyse(board, chess.engine.Limit(time=movetime / 1000))
    best = info["pv"][0] if info.get("pv") else None
    if best is None:
        raise HTTPException(400, "Engine returned no move")
    s = info["score"].white()
    mate = s.mate()
    return {"uci": best.uci(), "san": board.san(best),
            "cp": None if mate is not None else (s.score() or 0),
            "mate": mate}


@app.post("/api/reset")
def reset(hard: bool = False):
    agent.reset_conversation(hard=hard)
    return {"ok": True}


@app.post("/api/fen")
def set_fen(fen: str = Form(...)):
    try:
        chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    agent.CTX["fen"] = fen
    agent.CTX["ply"] = None
    agent.CTX["view"] = None
    agent.CTX["quiz"] = None
    agent.CTX["stack"] = []
    return agent.game_snapshot()


@app.get("/api/legal")
def legal_moves(fen: str):
    """Return legal moves for a FEN: {from: [to,...], check, turn}."""
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    moves: dict[str, list[str]] = {}
    for m in board.legal_moves:
        moves.setdefault(chess.square_name(m.from_square),
                         []).append(m.uci())
    return {"moves": moves, "check": board.is_check(),
            "turn": "w" if board.turn else "b"}


@app.post("/api/move")
def play_move(fen: str = Form(...), uci: str = Form(...)):
    """Play a user move (UCI, e.g. e2e4 or e7e8q) on the given position."""
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    try:
        m = chess.Move.from_uci(uci)
    except ValueError:
        raise HTTPException(400, f"Bad UCI '{uci}'")
    if m not in board.legal_moves:
        raise HTTPException(400, f"'{uci}' is not legal here")
    san = board.san(m)
    viewed = board.fen()
    if viewed != agent.CTX["fen"]:
        # branching from an earlier position — keep history up to it
        p = agent.CTX.get("played")
        if p and viewed in p["fens"]:
            j = p["fens"].index(viewed)
            agent.CTX["stack"] = list(p["fens"][:j])
        else:
            agent.CTX["stack"] = []
        agent.CTX["fen"] = viewed
        agent.CTX["ply"] = None
        agent.CTX["view"] = None
    agent.CTX["stack"].append(agent.CTX["fen"])
    board.push(m)
    agent.CTX["fen"] = board.fen()
    agent.CTX["ply"] = None
    agent._record_move(san)
    quiz_res = agent.quiz_check(viewed, m)
    if board.is_game_over() and agent.CTX["played"]:
        w = board.outcome().winner
        agent.CTX["played"]["headers"]["Result"] = (
            "1-0" if w == chess.WHITE else "0-1" if w == chess.BLACK
            else "1/2-1/2")
    status = ("checkmate" if board.is_checkmate() else
              "stalemate" if board.is_stalemate() else
              "check" if board.is_check() else "ok")
    # quick eval so opponent-mode commentary can cover the USER's move too
    try:
        sf = coach.find_stockfish()
        if sf:
            with chess.engine.SimpleEngine.popen_uci(sf) as eng:
                info = eng.analyse(board, chess.engine.Limit(time=0.2),
                                   multipv=2)
                infos = info if isinstance(info, list) else [info]
                s = infos[0]["score"].white()
                ev = (f"mate in {s.score()}" if s.is_mate()
                      else f"{(s.score() or 0)/100:+.1f}")
                replies = [board.san(e["pv"][0]) for e in infos if e.get("pv")]
            agent.CTX["last_user_move"] = {"san": san, "eval": ev,
                                           "replies": replies}
    except Exception:
        pass
    out = {"fen": board.fen(), "san": san, "status": status,
           "snapshot": agent.game_snapshot()}
    if quiz_res:
        out["quiz"] = quiz_res
    return out


@app.get("/api/export_pgn")
def export_pgn():
    """Download the game played this session as PGN."""
    pgn = agent.export_pgn()
    if not pgn:
        raise HTTPException(400, "No game recorded yet")
    return {"pgn": pgn}


@app.get("/api/eval")
def eval_position(fen: str, movetime: int = 250):
    """Quick engine eval for the eval bar. Returns centipawns (white POV) or mate."""
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    sf = coach.find_stockfish()
    if not sf:
        raise HTTPException(400, "Stockfish not found")
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        info = engine.analyse(board, chess.engine.Limit(time=movetime / 1000))
    s = info["score"].white()
    mate = s.mate()
    if mate is not None:
        return {"cp": None, "mate": mate}
    return {"cp": s.score() or 0, "mate": None}


@app.post("/api/undo")
def undo(plies: int = 1):
    if not agent.undo_plies(max(1, min(int(plies), 10))):
        raise HTTPException(400, "Nothing to undo")
    return agent.game_snapshot()
