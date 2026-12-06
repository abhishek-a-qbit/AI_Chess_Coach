"""LangGraph-powered chess coach agent.

Graph: agent node (local Ollama model via OpenAI-compatible API) <-> tools node.
Conversation history is kept by a MemorySaver checkpointer (single local user,
fixed thread id). Board/game context lives in CTX and is shared with the web UI.
"""

from __future__ import annotations

import io
import os
from typing import Annotated, TypedDict

import chess
import chess.pgn
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import coach

OLLAMA_BASE = "http://localhost:11434/v1"
THREAD_ID = "default"
STOCKFISH = os.environ.get("STOCKFISH_PATH")

# Shared board/game context, also read by app.py for the web UI.
CTX: dict = {
    "fen": chess.STARTING_FEN,
    "game": None,   # {"sans": [...], "fens": [...], "headers": {...}}
    "ply": 0,       # index into game["fens"]; None when position set manually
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
    for move in game.mainline_moves():
        sans.append(board.san(move))
        board.push(move)
        fens.append(board.fen())
    CTX["game"] = {"sans": sans, "fens": fens, "headers": headers}
    CTX["fen"] = fens[-1]
    CTX["ply"] = len(sans)
    return CTX["game"]


def game_snapshot() -> dict:
    g = CTX["game"]
    if not g:
        return {"fen": CTX["fen"], "ply": None, "sans": [], "fens": []}
    return {"fen": CTX["fen"], "ply": CTX["ply"], "sans": g["sans"],
            "fens": g["fens"], "headers": g["headers"]}


# ---------------------------------------------------------------- tools

@tool
def analyze_position(movetime_ms: int = 2000) -> str:
    """Analyze the current board position with Stockfish.

    Returns the evaluation, top 3 engine lines (in SAN), and verified facts
    (material, hanging pieces, king safety, pawn structure). Use this before
    explaining why a position is good or bad.
    """
    board = _current_board()
    facts = coach.gather_facts(board)
    lines = coach.analyze(board, STOCKFISH, int(movetime_ms))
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
    if ply == 0:
        return "At the starting position."
    return (f"Now at ply {ply}: last move was {g['sans'][ply-1]}. "
            f"FEN: {CTX['fen']}")


@tool
def show_board() -> str:
    """Return an ASCII diagram of the current position."""
    return str(_current_board())


TOOLS = [analyze_position, load_pgn, set_fen, goto_ply, show_board]


# ---------------------------------------------------------------- graph

class CoachState(TypedDict):
    messages: Annotated[list, add_messages]


def _system_prompt() -> str:
    g = CTX["game"]
    game_info = "none loaded"
    if g:
        h = g["headers"]
        game_info = (f"{h.get('White','?')} vs {h.get('Black','?')}, "
                     f"{len(g['sans'])} half-moves, viewing ply {CTX['ply']}")
    return f"""You are a friendly chess coach chatting with a club-level player.
Everything runs locally: you have tools to analyze positions with Stockfish
and to navigate a loaded PGN game.

Current context:
- Board FEN: {CTX['fen']}
- PGN game: {game_info}

Rules:
- Use analyze_position before explaining an evaluation or why a move is good/bad.
- Explain using ONLY the tool results and the position. Never invent engine
  lines or evaluations.
- If no game is loaded and the user asks about "the game", ask them to upload a PGN.
- Keep replies conversational and under ~200 words unless asked for depth.
- When the user uploads a PGN via the UI, it is auto-loaded; use goto_ply to
  revisit positions and analyze_position to explain them.
"""


def _should_continue(state: CoachState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


_ACTIVE_LLM = None


async def _agent_node(state: CoachState) -> dict:
    msgs = [SystemMessage(_system_prompt())] + state["messages"]
    result = None
    async for chunk in _ACTIVE_LLM.astream(msgs):
        result = chunk if result is None else result + chunk
    if result is None:
        result = AIMessage(content="")
    return {"messages": [result]}


_graphs: dict[str, tuple] = {}


def get_graph(model: str):
    """Return (compiled_graph, bound_llm) for a model, building on first use."""
    if model not in _graphs:
        llm = ChatOpenAI(model=model, base_url=OLLAMA_BASE, api_key="ollama",
                         temperature=0.3).bind_tools(TOOLS)
        g = StateGraph(CoachState)
        g.add_node("agent", _agent_node)
        g.add_node("tools", ToolNode(TOOLS))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", _should_continue,
                                {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        _graphs[model] = (g.compile(checkpointer=MemorySaver()), llm)
    graph, llm = _graphs[model]
    global _ACTIVE_LLM
    _ACTIVE_LLM = llm
    return graph


def chat(model: str, message: str) -> tuple[str, dict]:
    """Send a user message through the graph; return (reply, board snapshot)."""
    graph = get_graph(model)
    result = graph.invoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": THREAD_ID}},
    )
    last = result["messages"][-1]
    reply = last.content if isinstance(last.content, str) else str(last.content)
    if not reply.strip():
        reply = "(no response — try rephrasing)"
    return reply, game_snapshot()


def reset_conversation() -> None:
    """Start a fresh conversation thread (board/game context is kept)."""
    global THREAD_ID
    THREAD_ID = f"default-{os.urandom(4).hex()}"
