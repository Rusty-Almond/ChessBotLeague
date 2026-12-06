import time, chess
board = chess.Board("r5k1/pbb3pp/5r2/5p2/2P1Pn1q/4NQN1/PP3PPP/RB3RK1 w - - 3 20", chess960=True)
import bot as e
e.DEADLINE = time.perf_counter() + 1000
for d in range(1, 10):
    score, move = e.negamax(board, d, 0, -e.INF, e.INF, 0, e.pg.zobrist_hash(board))
    print(d, move, score)