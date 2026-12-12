"""Chess coach: Stockfish analysis + local LLM explanation.

Usage:
    python coach.py --pgn game.pgn            # analyze last position of a PGN
    python coach.py --fen "<fen>"             # analyze a FEN
    python coach.py --pgn game.pgn --move 20  # analyze the position before move 20
    python coach.py --interactive             # paste FEN/PGN at the prompt

Requires:
    pip install python-chess
    Stockfish binary (path via --stockfish or STOCKFISH_PATH env var)
    Ollama running with a model pulled (default: qwen2.5:3b)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request

import chess
import chess.engine
import chess.pgn

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = os.environ.get("COACH_MODEL", "qwen3:8b")
PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
               chess.ROOK: "rook", chess.QUEEN: "queen"}
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def parse_pgn_position(pgn_path: str, move_no: int | None):
    """Return the chess.Board at the given move number (or the final position)."""
    with open(pgn_path, encoding="utf-8") as f:
        game = chess.pgn.read_game(f)
    board = game.board()
    if move_no is None:
        for move in game.mainline_moves():
            board.push(move)
        return board, "final position"
    for move in game.mainline_moves():
        if board.fullmove_number == move_no and board.turn == chess.WHITE:
            return board, f"position before {board.san(move)} (move {move_no})"
        board.push(move)
    raise SystemExit(f"Game ends before move {move_no}.")


def material_balance(board: chess.Board) -> str:
    score = 0
    for sq, piece in board.piece_map().items():
        v = VALUES.get(piece.piece_type, 0)
        score += v if piece.color == board.turn else -v
    # positive = side to move is up material
    if score == 0:
        return "Material is equal."
    up_is_white = (score > 0) == (board.turn == chess.WHITE)
    who = "White" if up_is_white else "Black"
    return f"Material: {who} is up {abs(score)} point(s)."


def hanging_pieces(board: chess.Board) -> list[str]:
    """Pieces that are attacked more times than they are defended."""
    findings = []
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not piece.color, sq)
        defenders = board.attackers(piece.color, sq)
        if attackers and not defenders:
            name = PIECE_NAMES.get(piece.piece_type, "piece")
            findings.append(f"{'White' if piece.color else 'Black'} {name} on {chess.square_name(sq)} is hanging")
    return findings


def king_safety(board: chess.Board) -> list[str]:
    notes = []
    for color in (chess.WHITE, chess.BLACK):
        king_sq = board.king(color)
        if king_sq is None:
            continue
        attackers = board.attackers(not color, king_sq)
        if attackers:
            notes.append(f"{'White' if color else 'Black'} king is in check")
        else:
            # count enemy attackers near the king
            ring = chess.SquareSet(chess.BB_KING_ATTACKS[king_sq])
            nearby = sum(1 for s in ring if board.is_attacked_by(not color, s))
            if nearby >= 3:
                notes.append(f"{'White' if color else 'Black'} king looks exposed ({nearby} attackers nearby)")
    return notes


def pawn_structure(board: chess.Board) -> list[str]:
    notes = []
    for color in (chess.WHITE, chess.BLACK):
        files = {}
        for sq, piece in board.piece_map().items():
            if piece.piece_type == chess.PAWN and piece.color == color:
                files.setdefault(chess.square_file(sq), []).append(sq)
        doubled = [f for f, sqs in files.items() if len(sqs) > 1]
        if doubled:
            names = "".join("abcdefgh"[f] for f in doubled)
            notes.append(f"{'White' if color else 'Black'} has doubled pawns on the {names} file(s)")
    return notes


def find_stockfish() -> str | None:
    """Locate a Stockfish binary: STOCKFISH_PATH env, PATH, or winget install."""
    env = os.environ.get("STOCKFISH_PATH")
    if env and os.path.exists(env):
        return env
    w = shutil.which("stockfish.exe" if os.name == "nt" else "stockfish")
    if w:
        return w
    base = os.path.join(os.environ.get("LOCALAPPDATA", ""),
                        "Microsoft", "WinGet", "Packages")
    if os.path.isdir(base):
        for d in os.listdir(base):
            if not d.lower().startswith("stockfish"):
                continue
            for root, _dirs, files in os.walk(os.path.join(base, d)):
                for f in files:
                    if f.lower().startswith("stockfish") and f.lower().endswith(".exe"):
                        return os.path.join(root, f)
    return None


# (uci move prefix, opening name) — first match wins, so keep specific lines first.
OPENINGS: list[tuple[tuple[str, ...], str]] = [
    (("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"), "Ruy Lopez"),
    (("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"), "Italian Game"),
    (("e2e4", "e7e5", "g1f3", "b8c6", "d2d4"), "Scotch Game"),
    (("e2e4", "e7e5", "g1f3", "g8f6"), "Petrov's Defense"),
    (("e2e4", "e7e5", "g1f3", "b8c6"), "Open Game"),
    (("e2e4", "c7c5"), "Sicilian Defense"),
    (("e2e4", "e7e6"), "French Defense"),
    (("e2e4", "c7c6"), "Caro-Kann Defense"),
    (("e2e4", "d7d6", "g1f3", "g7g6"), "Pirc Defense"),
    (("e2e4", "d7d6", "g1f3", "g8f6"), "Modern Defense"),
    (("e2e4", "d7d5"), "Scandinavian Defense"),
    (("e2e4", "g8f6"), "Alekhine's Defense"),
    (("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"), "King's Indian Defense"),
    (("d2d4", "g8f6", "c2c4", "c7c5", "d4d5"), "Benoni Defense"),
    (("d2d4", "d7d5", "c1f4"), "London System"),
    (("d2d4", "d7d5", "c2c4"), "Queen's Gambit"),
    (("d2d4", "d7d5", "c2c4", "c7c6"), "Slav Defense"),
    (("d2d4", "g8f6", "c2c4", "e7e6", "g2g3"), "Catalan Opening"),
    (("d2d4", "f7f5"), "Dutch Defense"),
    (("b2b4", "g7g6", "c1b2", "g8f6"), "English Opening — fianchetto/KIA setup"),
    (("b2b4",), "English Opening"),
]


def detect_opening(ucis: list[str]) -> str | None:
    """Name the opening from the game's UCI move prefix (None if unrecognized)."""
    for prefix, name in OPENINGS:
        if len(ucis) >= len(prefix) and tuple(ucis[:len(prefix)]) == prefix:
            return name
    return None


def _side(color: bool) -> str:
    return "White" if color else "Black"


def strategic_facts(board: chess.Board) -> list[str]:
    """Deterministic positional features: pawns, files, development, space."""
    notes = []
    pawns = {c: board.pieces(chess.PAWN, c) for c in (chess.WHITE, chess.BLACK)}
    for c in (chess.WHITE, chess.BLACK):
        own, opp = pawns[c], pawns[not c]
        files = {chess.square_file(s) for s in own}
        isolated = sorted({chess.square_name(s) for s in own
                           if not ({chess.square_file(s) - 1,
                                    chess.square_file(s) + 1} & files)})
        passed = []
        for s in own:
            f, r = chess.square_file(s), chess.square_rank(s)
            ahead = [x for x in opp if abs(chess.square_file(x) - f) <= 1 and
                     (chess.square_rank(x) > r if c else chess.square_rank(x) < r)]
            if not ahead:
                passed.append(chess.square_name(s))
        if passed:
            notes.append(f"{_side(c)} has passed pawn(s) on {', '.join(sorted(passed))}")
        if isolated:
            notes.append(f"{_side(c)} has isolated pawn(s) on {', '.join(isolated)}")
        # space: own pawns on the opponent's half of the board
        adv = sum(1 for s in own
                  if (chess.square_rank(s) >= 4 if c else chess.square_rank(s) <= 3))
        if adv >= 2:
            notes.append(f"{_side(c)} has {adv} pawns past the centre line (space)")
        if len(board.pieces(chess.BISHOP, c)) == 2 and \
                len(board.pieces(chess.BISHOP, not c)) < 2:
            notes.append(f"{_side(c)} has the bishop pair")
        home = chess.BB_RANK_1 if c else chess.BB_RANK_8
        undeveloped = [chess.square_name(s) for s in
                       (board.pieces(chess.KNIGHT, c) | board.pieces(chess.BISHOP, c))
                       if chess.BB_SQUARES[s] & home]
        if undeveloped and board.fullmove_number <= 20:
            notes.append(f"{_side(c)} minor pieces still undeveloped on "
                         f"{', '.join(sorted(undeveloped))}")
        ksq = board.king(c)
        if ksq is not None:
            kf = chess.square_file(ksq)
            if kf >= 6:
                notes.append(f"{_side(c)} king is castled/placed kingside "
                             f"({chess.square_name(ksq)})")
            elif kf <= 2:
                notes.append(f"{_side(c)} king is on the queenside "
                             f"({chess.square_name(ksq)})")
            elif board.fullmove_number > 10:
                notes.append(f"{_side(c)} king is still in the centre "
                             f"({chess.square_name(ksq)})")
        for rsq in board.pieces(chess.ROOK, c):
            f = chess.square_file(rsq)
            fmask = chess.BB_FILES[f]
            if not (fmask & int(own)):
                kind = "open" if not (fmask & int(opp)) else "half-open"
                notes.append(f"{_side(c)} rook on {chess.square_name(rsq)} is on "
                             f"a {kind} file")
    # mobility as a rough activity measure
    mob = {board.turn: board.legal_moves.count()}
    other = board.copy(stack=False)
    other.turn = not board.turn
    mob[other.turn] = other.pseudo_legal_moves.count()
    notes.append(f"Mobility (legal moves): White {mob[chess.WHITE]}, "
                 f"Black {mob[chess.BLACK]}")
    return notes


def gather_facts(board: chess.Board) -> list[str]:
    facts = [material_balance(board)]
    facts += hanging_pieces(board)
    facts += king_safety(board)
    facts += pawn_structure(board)
    facts += strategic_facts(board)
    if board.is_checkmate():
        facts.append("Checkmate on the board.")
    elif board.is_stalemate():
        facts.append("Stalemate.")
    return facts


def analyze(board: chess.Board, engine_path: str, movetime_ms: int, multipv: int = 3):
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        info = engine.analyse(board, chess.engine.Limit(time=movetime_ms / 1000),
                              multipv=multipv)
    if not isinstance(info, list):
        info = [info]
    lines = []
    for i, entry in enumerate(info, 1):
        pv = entry.get("pv", [])
        san_line = []
        plies = []
        b = board.copy()
        for m in pv:
            san_line.append(b.san(m))
            b.push(m)
            plies.append({"san": san_line[-1], "uci": m.uci(), "fen": b.fen()})
        score = entry["score"].white()
        ev = score.score(mate_score=10000)
        ev_str = f"mate in {ev}" if abs(ev) and entry["score"].is_mate() else f"{ev / 100:+.2f}"
        lines.append({"rank": i, "eval": ev_str, "pv": " ".join(san_line[:12]),
                      "plies": plies[:12]})
    return lines


def build_prompt(board: chess.Board, lines: list[dict], facts: list[str]) -> str:
    top = lines[0]
    alts = "\n".join(f"  {l['rank']}. eval {l['eval']}: {l['pv']}" for l in lines[1:])
    fact_text = "\n".join(f"- {f}" for f in facts)
    turn = "White" if board.turn == chess.WHITE else "Black"
    return f"""You are a chess coach explaining a position to a club-level player.

Position (FEN): {board.fen()}
Side to move: {turn}
Best line (eval {top['eval']}): {top['pv']}
Other top lines:
{alts or '  (none)'}

Verified facts about the position:
{fact_text}

Rules:
- Explain ONLY using the facts and engine lines above. Do not invent moves or evaluations.
- If a fact or line seems inconsistent, say so briefly rather than guessing.
- Structure: (1) what the position is about in 1-2 sentences, (2) why the best move works,
  (3) what the alternatives try and why they fall short, (4) one concrete thing to watch.
- Keep it under 250 words. Plain language, no jargon without a quick explanation.
"""


def ask_ollama(prompt: str, model: str) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False,
                          "options": {"temperature": 0.3}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())["response"].strip()
    except Exception as e:
        return f"[LLM unavailable: {e}]\n\nRaw analysis:\n{prompt}"


def get_board(args) -> tuple[chess.Board, str]:
    if args.pgn:
        return parse_pgn_position(args.pgn, args.move)
    if args.fen:
        return chess.Board(args.fen), "FEN"
    if args.interactive:
        print("Paste a FEN or PGN (end with a blank line), or 'quit':")
        lines = []
        while True:
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "quit":
                return None, ""
            if not line.strip():
                text = "\n".join(lines).strip()
                lines = []
                if text.startswith("[Event") or "[FEN " in text:
                    game = chess.pgn.read_game(iter([text]))
                    board = game.board() if game else chess.Board()
                    for m in (game.mainline_moves() if game else []):
                        board.push(m)
                    return board, "PGN"
                return chess.Board(text), "FEN"
            lines.append(line.rstrip())
    raise SystemExit("Provide --fen, --pgn, or --interactive.")


def main():
    ap = argparse.ArgumentParser(description="Local chess coach")
    ap.add_argument("--pgn", help="Path to a PGN file")
    ap.add_argument("--fen", help="FEN string")
    ap.add_argument("--move", type=int, help="Analyze before White's Nth move")
    ap.add_argument("--interactive", action="store_true", help="Interactive FEN/PGN input")
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"),
                    help="Path to stockfish binary (or set STOCKFISH_PATH)")
    ap.add_argument("--movetime", type=int, default=2000, help="Engine think time in ms")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    ap.add_argument("--no-llm", action="store_true", help="Skip LLM, print facts only")
    args = ap.parse_args()

    if not args.stockfish:
        raise SystemExit("Stockfish not found. Pass --stockfish <path> or set STOCKFISH_PATH.")

    while True:
        board, src = get_board(args)
        if board is None:
            break
        if args.interactive:
            print(f"\n=== {src} ===\n{board}\n")
        facts = gather_facts(board)
        print("Facts:")
        for f in facts:
            print(f"  - {f}")
        lines = analyze(board, args.stockfish, args.movetime)
        print("\nTop lines:")
        for l in lines:
            print(f"  {l['rank']}. [{l['eval']}] {l['pv']}")
        if not args.no_llm:
            print("\nCoach says:\n")
            print(ask_ollama(build_prompt(board, lines, facts), args.model))
        print("\n" + "=" * 50)
        if not args.interactive:
            break


if __name__ == "__main__":
    main()


def board_vision(board: chess.Board) -> str:
    """Compact spatial snapshot of the board for the LLM.

    8x8 grid with file/rank coordinates; uppercase = White, lowercase =
    Black, '.' = empty. Followed by a status line (turn, castling,
    en passant, check). This is the 'eye' — pair it with gather_facts.
    """
    out = ["   a b c d e f g h      (a1/h8 are DARK squares, h1/a8 light)"]
    for r in range(8, 0, -1):
        row = []
        for f in range(8):
            p = board.piece_at(chess.square(f, r - 1))
            row.append(p.symbol() if p else ".")
        out.append(f"{r}  " + " ".join(row))
    out.append("   a b c d e f g h")
    cr = board.castling_rights
    castling = "".join(c for c, bit in
                       (("K", chess.BB_H1), ("Q", chess.BB_A1),
                        ("k", chess.BB_H8), ("q", chess.BB_A8))
                       if cr & bit) or "-"
    ep = chess.square_name(board.ep_square) if board.ep_square else "-"
    status = (f"Turn: {'White' if board.turn else 'Black'} | "
              f"Castling: {castling} | En passant: {ep} | "
              f"Check: {'YES' if board.is_check() else 'no'} | "
              f"Move {board.fullmove_number}")
    if board.is_checkmate():
        status += " | CHECKMATE"
    elif board.is_stalemate():
        status += " | STALEMATE"
    elif board.is_game_over():
        status += " | GAME OVER"
    out += ["", status]
    return "\n".join(out)
