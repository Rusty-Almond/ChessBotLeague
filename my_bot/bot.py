# changes 
"""
Chessbot League: Python port of engine_v3.cpp.

negamax + alpha-beta with PeSTO piece-square tables, a transposition table,
quiescence search, a check extension and iterative deepening under a time
deadline (the C++ engine searched a fixed depth 8; the arena instead gives us
`time_limit` seconds per move and kills us if we exceed it).

Interface (required by the arena):
  get_move(board, time_limit) -> chess.Move from board.legal_moves
"""

# Final score: my_bot 50.5 - 49.5 stockfish-skill0 remove pawn structure
import time
from array import array

import chess
import chess.polyglot as pg

INF = 10 ** 9
CHECKMATE = 10 ** 6
MAX_DEPTH = 127
MAX_Q_DEPTH = 4
TIME_SAFETY = 0.85          # stop thinking at 65% of the time limit (abort + IPC overhead)
NODE_CHECK = 256            # check the clock every this many nodes

TT_BITS = 22                       # 2^22 = 4.19M entries * 16 B = 64 MB (try 23 for 128 MB)
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1
TT_KEYS = array('Q', [0]) * TT_SIZE     # full 64-bit Zobrist key (verification)
TT_DATA = array('Q', [0]) * TT_SIZE     # packed: move | depth | flag | score

SCORE_OFFSET = 1 << 24             # makes stored scores non-negative

# TT_DATA bit layout:
#   bits  0-15 : move  (from | to<<6 | promotion<<12), 0 = no move
#   bits 16-23 : depth
#   bits 24-25 : flag
#   bits 26-63 : score + SCORE_OFFSET           # cap TT size (256 MB memory limit)

QTT_BITS = 21                           # 2^21 = 2.1M entries * 16 B = 32 MB
QTT_SIZE = 1 << QTT_BITS
QTT_MASK = QTT_SIZE - 1
QTT_KEYS = array('Q', [0]) * QTT_SIZE   # full Zobrist key (verification)
QTT_DATA = array('Q', [0]) * QTT_SIZE   # bits 0-1: flag, bits 2+: score + SCORE_OFFSET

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

# ---- Incremental Zobrist hashing -------------------------------------------
_ARR = pg.POLYGLOT_RANDOM_ARRAY

# PK[color][piece_type][square]; color is a bool (WHITE=True=1, BLACK=False=0).
# Layout matches chess.polyglot: index = 64 * ((pt - 1) * 2 + color) + square
PK = [[[0] * 64 for _ in range(7)] for _ in range(2)]
for _c in (0, 1):
    for _pt in range(1, 7):
        for _sq in range(64):
            PK[_c][_pt][_sq] = _ARR[64 * ((_pt - 1) * 2 + _c) + _sq]

TURN_KEY = _ARR[780]        # included in the hash when it is White's turn

# Any move touching one of these squares can change castling rights
# (king/rook moves, rook captured on its corner) and castling itself
# is a king move from e1/e8, so this mask covers it too.
CASTLE_MASK = (chess.BB_A1 | chess.BB_E1 | chess.BB_H1 |
               chess.BB_A8 | chess.BB_E8 | chess.BB_H8)

FILES = chess.BB_FILES
FULL = chess.BB_ALL
NOT_A = ~chess.BB_FILE_A & FULL
NOT_H = ~chess.BB_FILE_H & FULL
ADJ = [(FILES[f-1] if f > 0 else 0) | (FILES[f+1] if f < 7 else 0) for f in range(8)]

# PASSED[color][sq]: own file + adjacent files, all ranks in front of the pawn
PASSED = [[0]*64 for _ in range(2)]
# SHIELD[color][sq]: the 3 files around the king, the 2 ranks in front of it
SHIELD = [[0]*64 for _ in range(2)]
for sq in range(64):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    span = FILES[f] | ADJ[f]
    wf = bf = 0
    for rr in range(r + 1, 8): wf |= chess.BB_RANKS[rr]
    for rr in range(0, r):     bf |= chess.BB_RANKS[rr]
    PASSED[1][sq] = span & wf
    PASSED[0][sq] = span & bf
    for color, step in ((True, 1), (False, -1)):
        m = 0
        for dr in (1, 2):
            rr = r + step * dr
            if 0 <= rr < 8:
                for ff in range(max(0, f-1), min(7, f+1) + 1):
                    m |= chess.BB_SQUARES[chess.square(ff, rr)]
        SHIELD[color][sq] = m

def pawn_attacks_bb(p, color):
    if color:
        return (((p & NOT_A) << 7) | ((p & NOT_H) << 9)) & FULL
    return ((p & NOT_A) >> 9) | ((p & NOT_H) >> 7)

PASSED_MG = [0, 0, 5, 10, 20, 35, 60, 0]     # indexed by relative rank
PASSED_EG = [0, 5, 10, 25, 45, 75, 120, 0]
CONNECTED = [0, 0, 3, 5, 9, 16, 28, 0]
KING_ATTACK = [0, 0, 10, 25, 45, 70, 100, 130, 160, 190]   # by attack units
PAWN_CACHE = {}

def pawn_structure(wp, bp):
    key = (wp, bp)
    hit = PAWN_CACHE.get(key)
    if hit is not None:
        return hit
    tm = te = 0
    for color, own, opp in ((True, wp, bp), (False, bp, wp)):
        m = e = 0
        for f in range(8):
            c = chess.popcount(own & FILES[f])
            if c > 1:                                   # doubled
                m -= 10 * (c - 1); e -= 20 * (c - 1)
        for sq in chess.scan_forward(own):
            f, rk = chess.square_file(sq), chess.square_rank(sq)
            rel = rk if color else 7 - rk
            if not (own & ADJ[f]):                      # isolated
                m -= 10; e -= 15
            if not (opp & PASSED[color][sq]):           # passed
                m += PASSED_MG[rel]; e += PASSED_EG[rel]
            if (own & chess.BB_PAWN_ATTACKS[not color][sq]) or (own & ADJ[f] & chess.BB_RANKS[rk]):
                m += CONNECTED[rel]; e += CONNECTED[rel]   # supported or side by side
        if color: tm += m; te += e
        else:     tm -= m; te -= e
    if len(PAWN_CACHE) > 200_000:
        PAWN_CACHE.clear()
    PAWN_CACHE[key] = (tm, te)
    return tm, te

def piece_terms(board):
    occ_co, pawns = board.occupied_co, board.pawns
    mg = eg = 0
    for color in (True, False):
        opp = not color
        own_p = pawns & occ_co[color]
        opp_p = pawns & occ_co[opp]
        ksq, oksq = board.king(color), board.king(opp)
        zone = chess.BB_KING_ATTACKS[oksq] | chess.BB_SQUARES[oksq]
        safe = ~(own_p | pawn_attacks_bb(opp_p, opp))     # mobility area
        m = e = 0
        units = attackers = 0

        if chess.popcount(board.bishops & occ_co[color]) >= 2:    # bishop pair
            m += 30; e += 50

        for pt, wm, we, base, uw in ((chess.KNIGHT, 4, 4, 4, 2), (chess.BISHOP, 4, 4, 6, 2),
                                     (chess.ROOK, 2, 4, 7, 3), (chess.QUEEN, 1, 2, 13, 5)):
            for sq in chess.scan_forward(board.pieces_mask(pt, color)):
                att = board.attacks_mask(sq)
                n = chess.popcount(att & safe)
                m += wm * (n - base); e += we * (n - base)   # mobility
                if att & zone:
                    units += uw; attackers += 1
                f = chess.square_file(sq)
                if pt == chess.ROOK:                         # open / semi-open file
                    if not (FILES[f] & own_p):
                        if not (FILES[f] & opp_p): m += 25; e += 10
                        else:                       m += 12; e += 5
                elif pt == chess.KNIGHT:                     # outpost
                    rel = chess.square_rank(sq) if color else 7 - chess.square_rank(sq)
                    if (3 <= rel <= 5
                            and chess.BB_PAWN_ATTACKS[opp][sq] & own_p
                            and not (opp_p & ADJ[f] & PASSED[color][sq])):
                        m += 20; e += 10

        if attackers >= 2:                                   # attack on enemy king
            m += KING_ATTACK[min(units, 9)]

        # own king safety: pawn shield + open files next to king
        m -= 8 * (3 - min(chess.popcount(own_p & SHIELD[color][ksq]), 3))
        kf = chess.square_file(ksq)
        for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
            if not (own_p & FILES[f]):
                m -= 20 if not (opp_p & FILES[f]) else 10

        if color: mg += m; eg += e
        else:     mg -= m; eg -= e
    return mg, eg

def push_hash(board, move, h):
    """Push `move` on `board` and return the Zobrist hash of the new position.

    `h` is the hash BEFORE the move. Ordinary moves, captures and promotions
    are updated incrementally; anything that can touch castling rights or the
    en passant term is recomputed from scratch with pg.zobrist_hash().
    """
    frm, to = move.from_square, move.to_square
    pt = board.piece_type_at(frm)

    if (board.ep_square is not None                      # old ep term may need removing; covers en passant captures
            or (board.castling_rights and 
            (pt == chess.KING or board.castling_rights & (chess.BB_SQUARES[frm] | chess.BB_SQUARES[to])))   # castling / rights changes
            or (pt == chess.PAWN and abs(to - frm) == 16)):                    # double push creates ep square
        board.push(move)
        return pg.zobrist_hash(board)

    us = board.turn
    captured = board.piece_type_at(to)

    h ^= PK[us][pt][frm]                                 # piece leaves origin
    if captured:
        h ^= PK[not us][captured][to]                    # captured piece removed
    h ^= PK[us][move.promotion or pt][to]                # piece (or promoted piece) lands
    h ^= TURN_KEY                                        # side to move flips

    board.push(move)
    return h


DEADLINE = 0.0
nodes = 0
qnodes = 0

class TimeUp(Exception):
    """Raised to unwind the search when the move deadline is reached."""


def evaluate(board):
    mg = eg = phase = 0
    for pt in range(1, 7):
        tmg, teg, ph = PST_MG[pt], PST_EG[pt], PHASE[pt]
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.WHITE)):
            mg += tmg[sq ^ 56]; eg += teg[sq ^ 56]; phase += ph
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.BLACK)):
            mg -= tmg[sq]; eg -= teg[sq]; phase += ph
    if phase > 24:
        phase = 24
    wp = board.pawns & board.occupied_co[True]
    bp = board.pawns & board.occupied_co[False]
    pm,pe = pawn_structure(wp,bp)
    xm,xe = piece_terms(board)
    mg+=pm+xm
    eg+=pe+xe
    score = (mg * phase + eg * (24 - phase)) / 24
    return score if board.turn else -score


KILLERS = [[None, None] for _ in range(160)]      # per ply
HISTORY = [[0] * 64 for _ in range(64)]           # [from][to]

# removed check since its most time consuming in python-chess, added killer moves, add tt_move first 
def order_moves(moves, board, tt_move, ply):
    k1, k2 = KILLERS[ply]
    scored = []
    for move in moves:
        if move == tt_move:
            s = 1_000_000
        elif board.is_capture(move):
            victim = board.piece_type_at(move.to_square) or chess.PAWN   # ep: empty square
            s = 100_000 + 10 * PIECE_VALUE[victim] - PIECE_VALUE[board.piece_type_at(move.from_square)]
        elif move == k1:
            s = 90_000
        elif move == k2:
            s = 80_000
        else:
            s = min(HISTORY[move.from_square][move.to_square], 50_000)
        if move.promotion:
            s += 50_000
        scored.append((s, move))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in scored]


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
        if board.is_repetition(2) or board.can_claim_fifty_moves():
            return True
    return board.is_insufficient_material()

# Static Exchange Evaluation
def see(board, move):
    """
    Bitboard Static Exchange Evaluation.
    Returns estimated material gain in centipawns.
    Does not modify board or its move stack.
    Handles:
        - Normal captures
        - En passant
        - Promotions
        - X-ray attackers
    Uses pseudo-legal attackers. Pins and king legality are
    not fully considered.
    """

    if not board.is_capture(move):
        return 0

    from_sq = move.from_square
    to_sq = move.to_square

    us = board.turn
    them = not us

    moving_piece = board.piece_type_at(from_sq)

    # Determine captured piece and square.
    if board.is_en_passant(move):
        captured_sq = to_sq + (-8 if us == chess.WHITE else 8)
        captured_piece = chess.PAWN
    else:
        captured_sq = to_sq
        captured_piece = board.piece_type_at(to_sq)

    if captured_piece is None:
        return 0

    # Copy piece bitboards locally.
    pieces = {
        color: {
            piece_type: board.pieces_mask(piece_type, color)
            for piece_type in range(1, 7)
        }
        for color in (chess.WHITE, chess.BLACK)
    }

    occupied = board.occupied

    # Remove the moving piece from its original square.
    pieces[us][moving_piece] &= ~chess.BB_SQUARES[from_sq]
    occupied &= ~chess.BB_SQUARES[from_sq]

    # Remove the captured piece.
    pieces[them][captured_piece] &= ~chess.BB_SQUARES[captured_sq]
    occupied &= ~chess.BB_SQUARES[captured_sq]

    # Determine the piece occupying the target square.
    occupant = move.promotion or moving_piece

    # Place our capturing piece on the target.
    pieces[us][occupant] |= chess.BB_SQUARES[to_sq]
    occupied |= chess.BB_SQUARES[to_sq]

    # Initial material gain.
    gain = [PIECE_VALUE[captured_piece]]

    # Initial promotion bonus.
    if move.promotion:
        gain[0] += (
            PIECE_VALUE[move.promotion] -
            PIECE_VALUE[chess.PAWN]
        )

    side = them

    def bishop_attacks(square, occupied):
        return (
            chess.BB_DIAG_ATTACKS[square][
                chess.BB_DIAG_MASKS[square] & occupied
            ]
        )

    def rook_attacks(square, occupied):
        return (
            chess.BB_RANK_ATTACKS[square][
                chess.BB_RANK_MASKS[square] & occupied
            ]
            |
            chess.BB_FILE_ATTACKS[square][
                chess.BB_FILE_MASKS[square] & occupied
            ]
        )

    def attackers_to(square, color, occ):
        """Return all attackers of square belonging to color."""

        p = pieces[color]

        attackers = (
            chess.BB_PAWN_ATTACKS[not color][square] & p[chess.PAWN]
        )

        attackers |= chess.BB_KNIGHT_ATTACKS[square] & p[chess.KNIGHT]

        attackers |= chess.BB_KING_ATTACKS[square] & p[chess.KING]

        attackers |= (
            bishop_attacks(square, occ)
            & (p[chess.BISHOP] | p[chess.QUEEN])
        )

        attackers |= (
            rook_attacks(square, occ)
            & (p[chess.ROOK] | p[chess.QUEEN])
        )

        return attackers

    # Alternate captures on the target square.
    while True:

        attackers = attackers_to(to_sq, side, occupied)

        if not attackers:
            break

        # Find least valuable attacker.
        attacker_sq = None
        attacker_piece = None

        for pt in range(chess.PAWN, chess.KING + 1):
            candidates = attackers & pieces[side][pt]

            if candidates:
                attacker_sq = chess.lsb(candidates)
                attacker_piece = pt
                break

        # Do not model king recaptures in this pseudo-legal SEE.
        if attacker_piece == chess.KING:
            break

        # Material gained by capturing the current occupant.
        promotion_bonus = 0

        moved_piece = attacker_piece
        # A pawn recapturing on the last rank promotes.
        if (
            attacker_piece == chess.PAWN
            and chess.square_rank(to_sq) in (0, 7)
        ):
            promotion_bonus = (
                PIECE_VALUE[chess.QUEEN] -
                PIECE_VALUE[chess.PAWN]
            )
            new_occupant = chess.QUEEN
        else :
            new_occupant = attacker_piece
        pieces[side][moved_piece] &= ~chess.BB_SQUARES[attacker_sq]
        pieces[side][new_occupant] |= chess.BB_SQUARES[to_sq]
        occupant = new_occupant
        gain.append(
            PIECE_VALUE[occupant]
            + promotion_bonus
            - gain[-1]
        )

        # Remove the previous occupant from its piece set.
        pieces[not side][occupant] &= ~chess.BB_SQUARES[to_sq]

        # Move the attacker to the target.
        pieces[side][attacker_piece] &= ~chess.BB_SQUARES[attacker_sq]
        pieces[side][attacker_piece] |= chess.BB_SQUARES[to_sq]

        # Update occupancy.
        occupied &= ~chess.BB_SQUARES[attacker_sq]

        # Target remains occupied.
        occupant = attacker_piece

        side = not side

    # Back-propagate optimal exchange decisions.
    for i in range(len(gain) - 2, -1, -1):
        gain[i] = -max(-gain[i], gain[i + 1])

    return gain[0]

# removed mvv_lva done inline

def quiescence(board, ply, alpha, beta, depth, h):
    """Search only captures/promotions until a quiet position. h = Zobrist hash of board."""
    global qnodes
    qnodes += 1
    if depth > MAX_Q_DEPTH:
        return evaluate(board)
    if not qnodes & (NODE_CHECK - 1) and time.perf_counter() > DEADLINE:
        raise TimeUp

    # --- QTT probe ---
    idx = h & QTT_MASK
    if QTT_KEYS[idx] == h:
        d = QTT_DATA[idx]
        flag = d & 3
        score = score_from_tt((d >> 2) - SCORE_OFFSET, ply)
        if flag == EXACT:
            return score
        if flag == LOWERBOUND and score >= beta:
            return score
        if flag == UPPERBOUND and score <= alpha:
            return score

    original_alpha = alpha
    in_check = board.is_check()


    if in_check and depth <= 1:
        moves = list(board.legal_moves)
        if not moves:
            return -(CHECKMATE - ply)
        best = -INF
        moves = order_moves(moves, board, None, ply)
        for move in moves:
            child_h = push_hash(board, move, h)
            score = -quiescence(board, ply + 1, -beta, -alpha, depth + 1, child_h)
            board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
    else:
        stand_pat = best = evaluate(board)
        if best >= beta:
            # stand-pat cutoff: store too, it saves a costly evaluate() next time
            QTT_KEYS[idx] = h
            QTT_DATA[idx] = LOWERBOUND | ((int(score_to_tt(best, ply) + SCORE_OFFSET )) << 2)
            return best
        alpha = max(alpha, best)

        opp = not board.turn
        scored = []
        for move in board.generate_pseudo_legal_captures():
            promo = move.promotion
            if promo and promo!=chess.QUEEN : # underpromotion is not concern of quiescence
                continue
            victim = board.piece_type_at(move.to_square) or chess.PAWN
            vv = PIECE_VALUE[victim]
            if not promo and stand_pat + vv + 200 <=alpha: #delta pruning 
                continue
            attacker = board.piece_type_at(move.from_square)
            av = PIECE_VALUE[attacker]

            if(vv < av and attacker != chess.KING and board.is_attacked_by(opp, move.to_square) # cheap test first seeing if there exists an attacker
                and see(board, move) < 0 ) : # only check possibly losing captures with see (aggressive <0 version)
                continue
            scored.append((10*vv-av + (800 if promo else 0), move)) # promotion bonus
        
        scored.sort(key = lambda t:t[0], reverse=True)

        for _,move in scored :
            child_h = push_hash(board, move, h)
            if board.was_into_check():
                board.pop()     # lazy legality
                continue
            score = -quiescence(board, ply + 1, -beta, -alpha, depth + 1, child_h)
            board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

    # --- QTT store ---
    if best <= original_alpha:
        flag = UPPERBOUND
    elif best >= beta:
        flag = LOWERBOUND
    else:
        flag = EXACT
    QTT_KEYS[idx] = h
    QTT_DATA[idx] = flag | ((int)(score_to_tt(best, ply) + SCORE_OFFSET) << 2)
    return best

def gen_moves(board, tt_move, tt_ok, ply):
    # Yield TT move first then rest in order
    if tt_ok:
        yield tt_move
    rest = [ m for m in board.legal_moves if m!=tt_move] #if tt_move did not cut off
    yield from order_moves(rest, board, None, ply)

def negamax(board, depth, ply, alpha, beta, extensions, h):
    """Negamax with alpha-beta pruning; returns (score, best_move). h = Zobrist hash of board."""
    global nodes
    nodes += 1
    if not nodes & (NODE_CHECK - 1) and time.perf_counter() > DEADLINE:
        raise TimeUp

    if ply > 0 and _is_draw(board):
        return 0, None

    if depth == 0:
        return quiescence(board, ply, alpha, beta, 0, h), None

    in_check = board.is_check()
    if in_check and extensions < 3: # when in check can extend depth but not more than 3
        depth += 1
        extensions += 1

    # TT probe before any generation save time
    idx = h & TT_MASK
    tt_move = None
    if TT_KEYS[idx] == h:
        d = TT_DATA[idx]
        mv = d & 0xFFFF
        if mv:
            tt_move = chess.Move(mv & 63, (mv >> 6) & 63, (mv >> 12) & 7 or None)
        if ply > 0 and ((d >> 16) & 0xFF) >= depth:
            tt_flag = (d >> 24) & 3
            tt_score = score_from_tt((d >> 26) - SCORE_OFFSET, ply)
            if tt_flag == EXACT:
                return tt_score, tt_move
            if tt_flag == LOWERBOUND and tt_score >= beta:
                return tt_score, tt_move
            if tt_flag == UPPERBOUND and tt_score <= alpha:
                return tt_score, tt_move
    
    # Null Move pruning (non PV nodes) If i pass and opponent still cannot hurt me, this node >=beta
    if(beta - alpha == 1 and not in_check and depth >=3 and board.move_stack and board.move_stack[-1] # last move was not null
        and board.occupied_co[board.turn] & ~(board.pawns | board.kings)): # only after sufficient depths, and only if not in zugzwang
    
        R = 2 if depth < 6 else 3
        had_ep = board.ep_square is not None # there is an en passant square
        board.push(chess.Move.null()) #no move
        null_h = pg.zobrist_hash(board) if had_ep else h^TURN_KEY # if there was en passant, just calculate the hash else use my implementation since 
                                                            # en passant can cause many changes here
        score = -negamax(board, depth-1-R, ply+1, -beta, -beta+1, extensions, null_h)[0]
        board.pop()
        if score >= beta :
            return (beta if abs(score)>CHECKMATE-10000 else score), None # return score if not checkmated
    
    tt_ok = tt_move is not None and board.is_legal(tt_move)
    original_alpha, original_beta = alpha, beta
    best = -INF
    best_move = None

    for i,move in enumerate(gen_moves(board, tt_move, tt_ok, ply)):
        is_cap = board.is_capture(move) # if a capture
        child_h = push_hash(board, move, h)

        if i==0: # PVS full window for first search
            score = -negamax(board, depth-1, ply+1, -beta, -alpha, extensions, child_h)[0]
        else :
            r = 0   # LMR late quiet moves get shallower search
            if depth >= 3 and i>=3 and not in_check and not is_cap and not move.promotion:
                r = 1 if i<6 else 2 
            score = -negamax(board, depth - 1 -r, ply + 1, -alpha-1, -alpha, extensions, child_h)[0]
            if r and score > alpha: # reduced search is suprising, search for full
                score = -negamax(board, depth-1,ply+1,-alpha-1,-alpha, extensions, child_h)[0]
            if alpha < score < beta : # if this move turns out to be better than the PV move
                score = -negamax(board, depth-1, ply+1, -beta,-alpha,extensions, child_h)[0] #only now do we do the full search
        board.pop()

        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if not is_cap and not move.promotion: # this move is not capture or promotion but a quiet powerful move, remember
                k=KILLERS[ply]
                if k[0] != move: # put this move first
                    k[1]=k[0]
                    k[0]=move
                HISTORY[move.from_square][move.to_square] += depth*depth
            break

    if best == -INF:  # no legal moves were generated: checkmate or stalemate
        return (-(CHECKMATE-ply) if in_check else 0), None
    
    if best <= original_alpha:
        flag = UPPERBOUND
    elif best >= original_beta:
        flag = LOWERBOUND
    else:
        flag = EXACT

    # not made a function calling consumes time
    # Replacement: always overwrite a different position (so stale entries from
    # earlier moves don't clog the table); for the same position keep the deeper one.
    if TT_KEYS[idx] != h or depth >= ((TT_DATA[idx] >> 16) & 0xFF):
        mv = 0
        if best_move is not None:
            mv = best_move.from_square | (best_move.to_square << 6) | ((best_move.promotion or 0) << 12)
        TT_KEYS[idx] = h
        TT_DATA[idx] = (mv | (depth << 16) | (flag << 24) | ((int)(score_to_tt(best, ply) + SCORE_OFFSET) << 26))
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
    root_hash = pg.zobrist_hash(board)
    try:
        best_move = moves[0]
        completed_depth = 0
        for k in KILLERS:
            k[0] = k[1] = None #reset per move
        for row in HISTORY :
            row[:] = [v >> 2 for v in row]  # decay history instead of deleting
        for depth in range(1, MAX_DEPTH + 1):
            # Don't start an iteration we have no hope of finishing.
            if depth > 1 and time.perf_counter() >= DEADLINE:
                break
            try:
                score, move = negamax(board, depth, 0, -INF, INF, 0, root_hash)
            except TimeUp:
                break
            if move is not None:
                best_move = move
            completed_depth+=1
            if abs(score) > CHECKMATE - 10000:    # forced mate found
                break
        # print(completed_depth)
        # print(nodes)
        # print(qnodes)
        return best_move
    finally:
        # A TimeUp unwind skips the pops; leave the caller's board untouched.
        while len(board.move_stack) > base_stack:
            board.pop()
