import random, chess
import chess.polyglot as pg
from bot import push_hash   # adjust to your module name

for game in range(5000):
    board = chess.Board()
    h = pg.zobrist_hash(board)
    while not board.is_game_over() and len(board.move_stack) < 200:
        move = random.choice(list(board.legal_moves))
        h = push_hash(board, move, h)
        assert h == pg.zobrist_hash(board), (board.fen(), move)
print("ok")