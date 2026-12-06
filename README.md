# Chess Coach

Fully local, open-source chess analyzer + coach.

- **Engine:** [Stockfish](https://github.com/official-stockfish/Stockfish) (GPL) — evaluation, best line, top 3 alternatives
- **Board logic:** [python-chess](https://github.com/niklasf/python-chess) — FEN/PGN parsing, board rendering, material/hanging-piece/king-safety facts
- **Explainer:** a local LLM via [Ollama](https://ollama.com) — turns engine output + verified facts into plain-language coaching

## Setup

### 1. Python deps

```powershell
pip install -r requirements.txt
```

### 2. Stockfish

Easiest on Windows — winget:

```powershell
winget install -e --id Stockfish.Stockfish
```

Or download a build from <https://stockfishchess.org/download/> and note the path to `stockfish.exe`.

Then either pass it per-run:

```powershell
python coach.py --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --stockfish "C:\path\to\stockfish.exe"
```

or set it once:

```powershell
$env:STOCKFISH_PATH = "C:\path\to\stockfish.exe"
```

### 3. Ollama + model

```powershell
winget install -e --id Ollama.Ollama
# launch the Ollama app (or run: & "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve)
ollama pull qwen3:8b
```

Use a different model with `--model` or the `COACH_MODEL` env var. qwen3:8b needs ~5 GB and runs mostly on a 6 GB GPU; `qwen3:14b` (~9 GB) gives stronger explanations but is CPU-bound on smaller GPUs. Skip the LLM entirely with `--no-llm`.

## Web UI

```powershell
uvicorn app:app --port 8001
# then open http://localhost:8001
```

Chat-style interface backed by a **LangGraph** agent (`agent.py`): the local
LLM can call tools to analyze the position with Stockfish (`analyze_position`),
load PGNs (`load_pgn`), jump to moves (`goto_ply`), or set a FEN (`set_fen`).
Conversation history persists via a checkpointer.

- **📎 PGN upload** loads a game and shows every move in the panel — use
  `|◀ ◀ ▶ ▶|` or click any SAN move to browse the game on the board.
- Paste a FEN or PGN directly into the chat, or use the suggestion chips.
- Model dropdown is populated from your installed Ollama models.

## Usage

```powershell
# Analyze a position
python coach.py --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" --movetime 3000

# Analyze a PGN file's final position
python coach.py --pgn my_game.pgn

# Analyze the position before White's 20th move
python coach.py --pgn my_game.pgn --move 20

# Interactive mode: paste FEN or PGN, get coaching, repeat
python coach.py --interactive
```

## How it works

1. `python-chess` builds the board and extracts **facts**: material balance, hanging pieces (attacked but not defended), king exposure, doubled pawns.
2. Stockfish returns eval + top 3 lines via UCI.
3. The LLM receives only the FEN, engine lines, and verified facts, with a strict prompt to explain without inventing moves.

## Next steps (optional)

- **Better model:** `ollama pull qwen3:14b` or `qwen3:32b` (needs ~20 GB RAM) for stronger explanations if your GPU/RAM can handle it.
- **Deeper facts:** add pin/skewer detection, piece activity, passed pawns in `gather_facts()`.
- **Web UI:** wrap `analyze()` in a small Flask/FastAPI server and render the board with chessboard.js.
- **Post-game mode:** iterate all moves of a PGN and flag the biggest evaluation swings as "blunders to review".
