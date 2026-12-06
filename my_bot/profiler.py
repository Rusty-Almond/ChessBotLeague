import cProfile
import pstats
import chess

import bot  # your engine module

POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",             # tactical
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",             # Kiwipete (complex middlegame)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",                                         # endgame
]

def run():
    for fen in POSITIONS:
        board = chess.Board(fen)
        bot.get_move(board, 5.0)       # 5 seconds each

if __name__ == "__main__":
    cProfile.run("run()", "profile.out")
    stats = pstats.Stats("profile.out")
    stats.strip_dirs().sort_stats("tottime").print_stats(20)