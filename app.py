"""Web UI for the chess coach (LangGraph agent + Stockfish + local LLM).

Run: uvicorn app:app --port 8001
"""

from __future__ import annotations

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
    message: str
    model: str = coach.DEFAULT_MODEL


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/chat")
async def chat_endpoint(body: ChatIn):
    """Stream the coach's reply as Server-Sent Events.

    Event types: {"type":"token","text":...} LLM tokens,
    {"type":"tool","name":...} tool calls, {"type":"done",...state},
    {"type":"error","message":...}
    """
    if not body.message.strip():
        raise HTTPException(400, "Empty message")
    graph = agent.get_graph(body.model)
    config = {"configurable": {"thread_id": agent.THREAD_ID},
              "recursion_limit": 15}
    user_text = body.message.strip()

    async def stream():
        content = agent.route_hint(user_text)
        rng = agent._range_match(user_text)
        if rng:
            # Run the engine review deterministically — small local models
            # can't be trusted to pick the right tool. The LLM only summarizes.
            yield _sse({"type": "tool", "name": "review_moves"})
            try:
                out = agent.review_moves.func(rng[0], rng[1], 250)
            except Exception as e:
                out = f"review_moves failed: {e}"
            content = (f"[System directive: review_moves(first_move={rng[0]}, "
                       f"last_move={rng[1]}) was ALREADY RUN for you. Output:\n"
                       f"{out}\n\nNow summarize this for the user: the biggest "
                       f"eval swings, which moves were mistakes/blunders, and "
                       f"one lesson. Do NOT call tools or invent moves.]")
        agent_col = agent.opponent_setup(user_text)
        self_play = bool(agent.CTX.get("self_play"))
        # opening setup: "play the Sicilian as black", "use the French"
        if agent.setup_opening(user_text):
            yield _sse({"type": "tool", "name": "setup_opening"})
            played = agent.play_moves_san(agent.setup_opening(user_text))
            yield _sse({"type": "state", **agent.game_snapshot()})
        move_req = (agent.wants_agent_move(user_text) or
                    (self_play and re.search(r"\b(?:self|start|begin|play)\b",
                                             user_text, re.I)))
        if move_req and (agent_col is not None or self_play):
            board = agent._current_board()
            if self_play or board.turn == agent_col:
                # It's genuinely the agent's turn — move deterministically so
                # pieces actually move; the LLM only comments.
                yield _sse({"type": "tool", "name": "coach_move"})
                outs = []
                try:
                    outs.append(agent.coach_move(300))
                except Exception as e:
                    outs.append(f"coach_move failed: {e}")
                # push the new position to the board BEFORE the LLM comments
                yield _sse({"type": "state", **agent.game_snapshot()})
                if self_play and not agent._current_board().is_game_over():
                    # self-play: play the reply too — one commentary per full move
                    try:
                        outs.append(agent.coach_move(300))
                    except Exception as e:
                        outs.append(f"coach_move failed: {e}")
                    yield _sse({"type": "state", **agent.game_snapshot()})
                out = " | ".join(outs)
                sans_n = len((agent.CTX.get("played") or {}).get("sans") or [])
                mvnum = max(1, (sans_n + 1) // 2)
                um = agent.CTX.get("last_user_move") or {}
                u_txt = (f" The user just played {um.get('san','?')} "
                         f"(eval {um.get('eval','?')}, their best replies "
                         f"were {', '.join(um.get('replies',[])) or 'none'}).")
                if self_play:
                    content = (f"[System directive: SELF-PLAY mode — you are "
                               f"commentating a game where the engine plays "
                               f"BOTH sides. This is move {mvnum}. Moves just "
                               f"played: {out}\n"
                               f"Board now:\n{agent._current_board()}\n"
                               f"Write ~80 words of DISTINCT coaching "
                               f"commentary, STARTING with the moves in SAN: "
                               f"what they did, eval meaning, and the key "
                               f"idea. NEVER reuse a template or phrases like "
                               f"'poised to begin' — describe ONLY what is "
                               f"actually on the board now. Be honest about "
                               f"blunders. Do NOT call tools.]")
                else:
                    content = (f"[System directive: YOU are the coach playing "
                               f"{'White' if agent_col else 'Black'} AGAINST the "
                               f"user, who plays {'Black' if agent_col else 'White'}. "
                               f"This is move {mvnum}. coach_move was ALREADY RUN — result: {out}\n"
                               f"{u_txt}\nBoard now:\n{agent._current_board()}\n"
                               f"Write ~120 words STARTING with the moves "
                               f"in SAN order: (1) the USER's move and what "
                               f"it did, (2) the move YOU (your "
                               f"color) just played and why — say 'I played'/"
                               f"'White played', NEVER 'your move' for your own "
                               f"move; (3) what the eval means for THEM; (4) what "
                               f"they should watch/do next. Use the board diagram "
                               f"to reference pieces accurately. Do NOT call "
                               f"tools.]")
            else:
                content = (f"[System directive: it is NOT your turn — it's "
                           f"{'Black' if agent_col else 'White'}'s move. The "
                           f"user plays that side by clicking pieces on the "
                           f"board. Encourage them briefly; do NOT call "
                           f"play_move/play_line — only you move YOUR side.]")
        if content == user_text and agent.wants_analysis(user_text):
            # Ground position questions in verified facts + engine lines so
            # the small model can't hallucinate piece/pawn locations.
            yield _sse({"type": "tool", "name": "position_brief"})
            try:
                brief = agent.position_brief(250)
            except Exception as e:
                brief = f"position_brief failed: {e}"
            content = (f"[System directive: verified data for the CURRENT "
                       f"position:\n{brief}\n\nAnswer the user's question "
                       f"using ONLY this data. Describe pieces/pawns ONLY as "
                       f"listed — never invent positions. Do NOT call tools.]")
        try:
            async for ev in graph.astream_events(
                    {"messages": [HumanMessage(content=content)]},
                    config=config, version="v2"):
                kind = ev["event"]
                if kind == "on_chat_model_stream":
                    chunk = ev["data"]["chunk"]
                    text = getattr(chunk, "content", "")
                    if isinstance(text, list):  # Gemini returns content blocks
                        text = "".join(p.get("text", "") if isinstance(p, dict)
                                       else str(p) for p in text)
                    if isinstance(text, str) and text:
                        yield _sse({"type": "token", "text": text})
                elif kind == "on_tool_start":
                    yield _sse({"type": "tool", "name": ev["name"]})
                elif kind == "on_tool_end":
                    yield _sse({"type": "state", **agent.game_snapshot()})
            yield _sse({"type": "done", **agent.game_snapshot()})
        except Exception as e:
            yield _sse({"type": "error",
                        "message": f"{type(e).__name__}: {e}"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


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
    agent.CTX["stack"].append(agent.CTX["fen"])
    board.push(m)
    agent.CTX["fen"] = board.fen()
    agent.CTX["ply"] = None
    agent._record_move(san)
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
    return {"fen": board.fen(), "san": san, "status": status,
            "snapshot": agent.game_snapshot()}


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
def undo():
    if not agent.CTX["stack"]:
        raise HTTPException(400, "Nothing to undo")
    agent.CTX["fen"] = agent.CTX["stack"].pop()
    agent.CTX["ply"] = None
    return agent.game_snapshot()
