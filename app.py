"""Web UI for the chess coach (LangGraph agent + Stockfish + local LLM).

Run: uvicorn app:app --port 8001
"""

from __future__ import annotations

import json
import os

import chess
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
        return {"models": [m["name"] for m in data.get("models", [])]}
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
        if agent.wants_agent_move(user_text) and agent_col is not None:
            board = agent._current_board()
            if board.turn == agent_col:
                # It's genuinely the agent's turn — move deterministically so
                # pieces actually move; the LLM only comments.
                yield _sse({"type": "tool", "name": "coach_move"})
                try:
                    out = agent.coach_move(300)
                except Exception as e:
                    out = f"coach_move failed: {e}"
                content = (f"[System directive: it was YOUR turn as "
                           f"{'White' if agent_col else 'Black'}. coach_move "
                           f"was ALREADY RUN — result: {out}\n"
                           f"Reply in one or two sentences: the move you "
                           f"played and a brief pointer for your opponent. "
                           f"Do NOT call tools or describe other moves.]")
            else:
                content = (f"[System directive: it is NOT your turn — it's "
                           f"{'Black' if agent_col else 'White'}'s move. The "
                           f"user plays that side by clicking pieces on the "
                           f"board. Encourage them briefly; do NOT call "
                           f"play_move/play_line — only you move YOUR side.]")
        try:
            async for ev in graph.astream_events(
                    {"messages": [HumanMessage(content=content)]},
                    config=config, version="v2"):
                kind = ev["event"]
                if kind == "on_chat_model_stream":
                    text = getattr(ev["data"]["chunk"], "content", "")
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
    import chess.engine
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
def reset():
    agent.reset_conversation()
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
    status = ("checkmate" if board.is_checkmate() else
              "stalemate" if board.is_stalemate() else
              "check" if board.is_check() else "ok")
    return {"fen": board.fen(), "san": san, "status": status}


@app.get("/api/eval")
def eval_position(fen: str, movetime: int = 250):
    """Quick engine eval for the eval bar. Returns centipawns (white POV) or mate."""
    import chess.engine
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
