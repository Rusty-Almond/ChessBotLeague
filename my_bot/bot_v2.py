"""
Chessbot League: Python port of engine_v3.cpp.

negamax + alpha-beta with PeSTO piece-square tables, a transposition table,
quiescence search, a check extension and iterative deepening under a time
deadline (the C++ engine searched a fixed depth 8; the arena instead gives us
`time_limit` seconds per move and kills us if we exceed it).

Interface (required by the arena):
  get_move(board, time_limit) -> chess.Move from board.legal_moves
"""

import time

import chess

INF = 10 ** 9
CHECKMATE = 10 ** 6
MAX_DEPTH = 127
TIME_SAFETY = 0.65          # stop thinking at 65% of the time limit (abort + IPC overhead)
NODE_CHECK = 256            # check the clock every this many nodes
TT_MAX = 200_000            # cap TT size (256 MB memory limit)

# Transposition-table flags
EXACT, LOWERBOUND, UPPERBOUND = 0, 1, 2

PIECE_VALUE = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000,
}
PHASE = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1,
         chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}

# PeSTO tables (https://chessprogramming.org/PeSTO%27s_Evaluation_Function),
# written from rank 8 to rank 1; base piece values are folded in at import.
PST_MG_PAWN = [
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
]
PST_EG_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
]
PST_MG_KNIGHT = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
]
PST_EG_KNIGHT = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
]
PST_MG_BISHOP = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
]
PST_EG_BISHOP = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
]
PST_MG_ROOK = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
]
PST_EG_ROOK = [
     13, 10, 18, 15, 12,  12,   8,   5,
     11, 13, 13, 11, -3,   3,   8,   3,
      7,  7,  7,  5,  4,  -3,  -5,  -3,
      4,  3, 13,  1,  2,   1,  -1,   2,
      3,  5,  8,  4, -5,  -6,  -8, -11,
     -4,  0, -5, -1, -7, -12,  -8, -16,
     -6, -6,  0,  2, -9,  -9, -11,  -3,
     -9,  2,  3, -1, -5, -13,   4, -20,
]
PST_MG_QUEEN = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
]
PST_EG_QUEEN = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
]
PST_MG_KING = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
]
PST_EG_KING = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
]

# Fold the base piece value into each table so evaluate() needs one lookup.
_MG_RAW = {chess.PAWN: PST_MG_PAWN, chess.KNIGHT: PST_MG_KNIGHT,
           chess.BISHOP: PST_MG_BISHOP, chess.ROOK: PST_MG_ROOK,
           chess.QUEEN: PST_MG_QUEEN, chess.KING: PST_MG_KING}
_EG_RAW = {chess.PAWN: PST_EG_PAWN, chess.KNIGHT: PST_EG_KNIGHT,
           chess.BISHOP: PST_EG_BISHOP, chess.ROOK: PST_EG_ROOK,
           chess.QUEEN: PST_EG_QUEEN, chess.KING: PST_EG_KING}
PST_MG = {pt: tuple(PIECE_VALUE[pt] + v for v in tbl) for pt, tbl in _MG_RAW.items()}
PST_EG = {pt: tuple(PIECE_VALUE[pt] + v for v in tbl) for pt, tbl in _EG_RAW.items()}

TT = {}            # transposition table: key -> (depth, score, flag, move)
DEADLINE = 0.0
nodes = 0


class TimeUp(Exception):
    """Raised to unwind the search when the move deadline is reached."""


def evaluate(board):
    """PeSTO evaluation, tapered between middlegame and endgame. Side-to-move relative."""
    score_mg = 0
    score_eg = 0
    phase = 0
    mg = PST_MG
    eg = PST_EG
    for sq, piece in board.piece_map().items():
        pt = piece.piece_type
        if piece.color:                      # white: tables are from rank 8, flip vertically
            score_mg += mg[pt][sq ^ 56]
            score_eg += eg[pt][sq ^ 56]
        else:
            score_mg -= mg[pt][sq]
            score_eg -= eg[pt][sq]
        phase += PHASE[pt]
    if phase > 24:
        phase = 24
    score = (score_mg * phase + score_eg * (24 - phase)) / 24
    return score if board.turn else -score


def order_moves(moves, board, tt_move):
    """MVV-LVA, TT move first, then checks and promotions (better alpha-beta pruning)."""
    scored = []
    for move in moves:
        score = 0
        if tt_move is not None and move == tt_move:
            score = 32000
        elif board.is_capture(move):
            victim = board.piece_type_at(move.to_square)
            if victim is None:               # en passant: the victim square is empty
                victim = chess.PAWN
            score = 10 * PIECE_VALUE[victim] - PIECE_VALUE[board.piece_type_at(move.from_square)]
        if board.gives_check(move):
            score += 10000
        if move.promotion:
            score += 1000
        scored.append((-score, move))
    scored.sort(key=lambda t: t[0])
    return [move for _, move in scored]


def score_to_tt(score, ply):
    """Adjust mate scores before storing, so mate distance stays right via different paths."""
    if score > CHECKMATE - 10000:
        return score + ply
    if score < -CHECKMATE + 10000:
        return score - ply
    return score


def score_from_tt(score, ply):
    if score > CHECKMATE - 10000:
        return score - ply
    if score < -CHECKMATE + 10000:
        return score + ply
    return score


def _is_draw(board):
    # Repetitions and 50-move draws need reversible moves only, so skip the
    # (expensive) history scan unless the halfmove clock allows a draw at all.
    # NB: python-chess's is_repetition(n) counts the CURRENT position, so a
    # twofold repetition ("occurred once before", like chess.hpp's isRepetition(1))
    # is is_repetition(2) here, not is_repetition(1).
    if board.halfmove_clock >= 4:
        if board.is_repetition(2) or board.is_fifty_moves():
            return True
    return board.is_insufficient_material()


def quiescence(board, ply, alpha, beta):
    """Search only captures/promotions until a quiet position, so depth-0 cutoffs
    don't happen in the middle of an exchange."""
    global nodes
    nodes += 1
    if not nodes & (NODE_CHECK - 1) and time.perf_counter() > DEADLINE:
        raise TimeUp

    if ply > 0 and _is_draw(board):
        return 0

    moves = list(board.legal_moves)
    if not moves:
        return -(CHECKMATE - ply) if board.is_check() else 0

    in_check = board.is_check()
    best = -INF
    if not in_check:
        stand_pat = evaluate(board)
        best = stand_pat
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

    for move in moves:
        if not in_check and not board.is_capture(move) and not move.promotion:
            continue                          # ignore quiet moves when not in check
        board.push(move)
        score = -quiescence(board, ply + 1, -beta, -alpha)
        board.pop()
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


def negamax(board, depth, ply, alpha, beta, extensions):
    """Negamax with alpha-beta pruning; returns (score, best_move)."""
    global nodes
    nodes += 1
    if not nodes & (NODE_CHECK - 1) and time.perf_counter() > DEADLINE:
        raise TimeUp

    if ply > 0 and _is_draw(board):
        return 0, None

    if depth == 0:
        return quiescence(board, ply, alpha, beta), None

    moves = list(board.legal_moves)
    if not moves:                             # end of the game
        return (-(CHECKMATE - ply) if board.is_check() else 0), None
    if board.is_check() and extensions < 3:
        depth += 1                              # prevent too much check extensions
        extensions += 1                            # check extension

    key = board._transposition_key()
    entry = TT.get(key)
    tt_move = None
    if entry is not None:
        tt_depth, tt_score, tt_flag, tt_move = entry
        if tt_depth >= depth:
            tt_score = score_from_tt(tt_score, ply)
            if tt_flag == EXACT:
                return tt_score, tt_move
            if tt_flag == LOWERBOUND and tt_score >= beta:
                return tt_score, tt_move
            if tt_flag == UPPERBOUND and tt_score <= alpha:
                return tt_score, tt_move

    original_alpha, original_beta = alpha, beta
    best = -INF
    best_move = None
    for move in order_moves(moves, board, tt_move):
        board.push(move)
        score, _ = negamax(board, depth - 1, ply + 1, -beta, -alpha)
        board.pop()
        score = -score
        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break

    if best <= original_alpha:
        flag = UPPERBOUND
    elif best >= original_beta:
        flag = LOWERBOUND
    else:
        flag = EXACT

    if len(TT) >= TT_MAX:
        TT.clear()
    TT[key] = (depth, score_to_tt(best, ply), flag, best_move)
    return best, best_move


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Iterative deepening with a hard deadline; keeps the best move so far."""
    global DEADLINE, nodes
    start = time.perf_counter()
    DEADLINE = start + time_limit * TIME_SAFETY
    nodes = 0

    moves = list(board.legal_moves)
    if len(moves) == 1:
        return moves[0]

    base_stack = len(board.move_stack)
    try:
        best_move = moves[0]
        for depth in range(1, MAX_DEPTH + 1):
            # Don't start an iteration we have no hope of finishing.
            if depth > 1 and time.perf_counter() - start > (DEADLINE - start) * 0.5:
                break
            try:
                score, move = negamax(board, depth, 0, -INF, INF)
            except TimeUp:
                break
            if move is not None:
                best_move = move
            if abs(score) > CHECKMATE - 10000:    # forced mate found
                break
        return best_move
    finally:
        # A TimeUp unwind skips the pops; leave the caller's board untouched.
        while len(board.move_stack) > base_stack:
            board.pop()
