# Team name: <your team name>

**Members:** <name (roll number)>, <name (roll number)>

## Our approach

Python port of our C++ engine (engine_v3.cpp). The evaluation is PeSTO
(https://chessprogramming.org/PeSTO%27s_Evaluation_Function): separate
middlegame/endgame piece-square tables, tapered by a game-phase count, on top
of standard material values. The search is negamax with alpha-beta pruning,
move ordering (transposition-table move first, then MVV-LVA captures, checks,
promotions), a transposition table with exact/lower/upper-bound flags and
mate-distance adjustment, a quiescence search (captures and promotions only,
plus all moves when in check) and a check extension. The C++ version searched
a fixed depth 8; here it runs iterative deepening with a hard deadline at 75%
of the per-move time limit, always keeping the best move from the last
completed depth, so it never times out. Everything is rule-agnostic: the bot
only uses board.legal_moves / push / pop / is_check / is_game_over-style
python-chess APIs, so it plays Chess960 and any rule variant without changes.
