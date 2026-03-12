"""
HybridHex Agent — MCTS-RAVE (1er joueur) + Minimax Alpha-Beta (2e joueur)
=========================================================================

Stratégie de fusion :
  - Joueur ROUGE (1er) : MCTS-RAVE avec deep domain knowledge
    → Excellent pour explorer l'espace large au début, opening book fort,
      bridge patterns, mustplay pruning, LGR rollouts.

  - Joueur BLEU (2e) : Minimax Alpha-Beta avec iterative deepening
    → Excellent pour répondre de façon tactique, bloquer les menaces,
      TT Zobrist, path-aware ordering, évaluation Dijkstra précise.

Les deux modes partagent :
  - FastBoard avec Union-Find (O(α(n)) win detection)
  - Dijkstra distance/path (heuristique commune)
  - Détection win/block immédiat (couche tactique prioritaire)
  - Opening book (centre pour rouge, quasi-centre pour bleu)
  - Mustplay pruning (forcer le blocage si adversaire à <=2 coups)
"""

import math
import time
import random
import heapq
from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

# ═══════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════
EMPTY = 0
RED = 1
BLUE = 2

DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))

BRIDGES = (
    ((-1, 2),  (-1, 1), (0, 1)),
    ((1, 1),   (0, 1),  (1, 0)),
    ((2, -1),  (1, -1), (1, 0)),
    ((1, -2),  (0, -1), (1, -1)),
    ((-1, -1), (-1, 0), (0, -1)),
    ((-2, 1),  (-1, 0), (-1, 1)),
)

UCT_C = 0.5
RAVE_K = 300
PROG_BIAS_W = 12.0
FPU = 1.1

ROLLOUT_BRIDGE_PROB = 0.35
ROLLOUT_NEIGHBOR_PROB = 0.20
ROLLOUT_PATH_PROB = 0.40

# ═══════════════════════════════════════════════════════════════
# Neighbor cache
# ═══════════════════════════════════════════════════════════════
_neighbor_cache = {}

def _get_neighbors_table(dim):
    if dim in _neighbor_cache:
        return _neighbor_cache[dim]
    table = [None] * (dim * dim)
    for i in range(dim):
        for j in range(dim):
            nbrs = []
            for di, dj in DIRS:
                ni, nj = i + di, j + dj
                if 0 <= ni < dim and 0 <= nj < dim:
                    nbrs.append(ni * dim + nj)
            table[i * dim + j] = tuple(nbrs)
    _neighbor_cache[dim] = table
    return table


# ═══════════════════════════════════════════════════════════════
# FastBoard with Union-Find
# ═══════════════════════════════════════════════════════════════
class FastBoard:
    __slots__ = ('dim', 'cells', 'parent', 'rank', 'n', 'nbrs',
                 'RT', 'RB', 'BL', 'BR')

    def __init__(self, dim):
        self.dim = dim
        self.n = dim * dim
        self.cells = bytearray(self.n)
        total = self.n + 4
        self.parent = list(range(total))
        self.rank = bytearray(total)
        self.RT = self.n
        self.RB = self.n + 1
        self.BL = self.n + 2
        self.BR = self.n + 3
        self.nbrs = _get_neighbors_table(dim)

    def copy(self):
        b = FastBoard.__new__(FastBoard)
        b.dim = self.dim
        b.n = self.n
        b.cells = bytearray(self.cells)
        b.parent = self.parent[:]
        b.rank = bytearray(self.rank)
        b.RT = self.RT; b.RB = self.RB
        b.BL = self.BL; b.BR = self.BR
        b.nbrs = self.nbrs
        return b

    def _find(self, x):
        r = x
        p = self.parent
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def _union(self, a, b):
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def place_idx(self, idx, color):
        dim = self.dim
        self.cells[idx] = color
        for nidx in self.nbrs[idx]:
            if self.cells[nidx] == color:
                self._union(idx, nidx)
        i, j = idx // dim, idx % dim
        if color == RED:
            if i == 0:        self._union(idx, self.RT)
            if i == dim - 1:  self._union(idx, self.RB)
        else:
            if j == 0:        self._union(idx, self.BL)
            if j == dim - 1:  self._union(idx, self.BR)

    def place(self, i, j, color):
        self.place_idx(i * self.dim + j, color)

    def check_win(self, color):
        if color == RED:
            return self._find(self.RT) == self._find(self.RB)
        return self._find(self.BL) == self._find(self.BR)

    def get_empty_indices(self):
        cells = self.cells
        return [i for i in range(self.n) if cells[i] == EMPTY]


# ═══════════════════════════════════════════════════════════════
# Dijkstra — distance scalar
# ═══════════════════════════════════════════════════════════════
def dijkstra_distance(board, color):
    dim = board.dim
    cells = board.cells
    opp = 3 - color
    INF = 999999
    n = board.n
    dist = [INF] * n
    pq = []
    nbrs = board.nbrs

    if color == RED:
        for j in range(dim):
            idx = j
            c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < dist[idx]:
                dist[idx] = d
                heapq.heappush(pq, (d, idx))
    else:
        for i in range(dim):
            idx = i * dim
            c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < dist[idx]:
                dist[idx] = d
                heapq.heappush(pq, (d, idx))

    while pq:
        d, cidx = heapq.heappop(pq)
        if d > dist[cidx]:
            continue
        ci, cj = cidx // dim, cidx % dim
        if color == RED and ci == dim - 1:
            return d
        if color == BLUE and cj == dim - 1:
            return d
        for nidx in nbrs[cidx]:
            nc = cells[nidx]
            if nc == opp: continue
            nd = d + (0 if nc == color else 1)
            if nd < dist[nidx]:
                dist[nidx] = nd
                heapq.heappush(pq, (nd, nidx))
    return INF


# ═══════════════════════════════════════════════════════════════
# Dijkstra — path cells (bidirectionnel, pour MCTS)
# ═══════════════════════════════════════════════════════════════
def dijkstra_path_cells(board, color):
    dim = board.dim
    cells = board.cells
    opp = 3 - color
    INF = 999999
    n = board.n
    nbrs = board.nbrs

    def _run(sources):
        d = [INF] * n
        pq = []
        for idx, cost in sources:
            if d[idx] > cost:
                d[idx] = cost
                heapq.heappush(pq, (cost, idx))
        while pq:
            dist, ci = heapq.heappop(pq)
            if dist > d[ci]: continue
            for ni in nbrs[ci]:
                nc = cells[ni]
                if nc == opp: continue
                nd = dist + (0 if nc == color else 1)
                if nd < d[ni]:
                    d[ni] = nd
                    heapq.heappush(pq, (nd, ni))
        return d

    if color == RED:
        src_f = [(j, 0 if cells[j] == color else (1 if cells[j] == EMPTY else INF))
                 for j in range(dim) if cells[j] != opp]
        src_b = [((dim-1)*dim+j, 0 if cells[(dim-1)*dim+j] == color
                  else (1 if cells[(dim-1)*dim+j] == EMPTY else INF))
                 for j in range(dim) if cells[(dim-1)*dim+j] != opp]
    else:
        src_f = [(i*dim, 0 if cells[i*dim] == color else (1 if cells[i*dim] == EMPTY else INF))
                 for i in range(dim) if cells[i*dim] != opp]
        src_b = [(i*dim+(dim-1),
                  0 if cells[i*dim+(dim-1)] == color else (1 if cells[i*dim+(dim-1)] == EMPTY else INF))
                 for i in range(dim) if cells[i*dim+(dim-1)] != opp]

    df = _run(src_f)
    db = _run(src_b)

    if color == RED:
        total = min(df[(dim-1)*dim+j] for j in range(dim))
    else:
        total = min(df[i*dim+(dim-1)] for i in range(dim))

    if total >= INF:
        return set()

    return {idx for idx in range(n) if cells[idx] == EMPTY and df[idx] + db[idx] - 1 <= total}


# ═══════════════════════════════════════════════════════════════
# State → FastBoard conversion
# ═══════════════════════════════════════════════════════════════
def _state_to_board(state):
    dim = state.get_rep().get_dimensions()[0]
    fb = FastBoard(dim)
    for (i, j), piece in state.get_rep().get_env().items():
        fb.place(i, j, RED if piece.get_type() == "R" else BLUE)
    return fb


# ═══════════════════════════════════════════════════════════════
# Bridge detection (pour rollouts MCTS)
# ═══════════════════════════════════════════════════════════════
def _find_bridge_defense_move(cells, color, dim, last_opp_move):
    if last_opp_move < 0:
        return -1
    oi, oj = last_opp_move // dim, last_opp_move % dim
    for ally_off, e1_off, e2_off in BRIDGES:
        ai, aj = oi - e1_off[0], oj - e1_off[1]
        if 0 <= ai < dim and 0 <= aj < dim and cells[ai * dim + aj] == color:
            bi, bj = ai + ally_off[0], aj + ally_off[1]
            if 0 <= bi < dim and 0 <= bj < dim and cells[bi * dim + bj] == color:
                e2i, e2j = ai + e2_off[0], aj + e2_off[1]
                if 0 <= e2i < dim and 0 <= e2j < dim:
                    e2 = e2i * dim + e2j
                    if cells[e2] == EMPTY:
                        return e2
        ai, aj = oi - e2_off[0], oj - e2_off[1]
        if 0 <= ai < dim and 0 <= aj < dim and cells[ai * dim + aj] == color:
            bi, bj = ai + ally_off[0], aj + ally_off[1]
            if 0 <= bi < dim and 0 <= bj < dim and cells[bi * dim + bj] == color:
                e1i, e1j = ai + e1_off[0], aj + e1_off[1]
                if 0 <= e1i < dim and 0 <= e1j < dim:
                    e1 = e1i * dim + e1j
                    if cells[e1] == EMPTY:
                        return e1
    return -1


# ═══════════════════════════════════════════════════════════════
# MCTS Rollout
# ═══════════════════════════════════════════════════════════════
_lgr = {}
_red_path_list = []
_blue_path_list = []


def _rollout(board, next_color):
    dim = board.dim
    n = board.n
    cells = board.cells
    nbrs = board.nbrs

    empty = [i for i in range(n) if cells[i] == EMPTY]
    random.shuffle(empty)

    color = next_color
    last_move = -1
    last_opp = -1
    ei = 0

    while True:
        while ei < len(empty) and cells[empty[ei]] != EMPTY:
            ei += 1
        if ei >= len(empty):
            break

        move = -1

        if last_opp >= 0 and random.random() < ROLLOUT_BRIDGE_PROB:
            move = _find_bridge_defense_move(cells, color, dim, last_opp)
            if move >= 0 and cells[move] != EMPTY:
                move = -1

        if move < 0 and last_move >= 0:
            key = (color, last_move)
            lgr_move = _lgr.get(key, -1)
            if 0 <= lgr_move < n and cells[lgr_move] == EMPTY:
                move = lgr_move

        if move < 0 and random.random() < ROLLOUT_PATH_PROB:
            plist = _red_path_list if color == RED else _blue_path_list
            plen = len(plist)
            if plen > 0:
                for _ in range(4):
                    idx = plist[random.randint(0, plen - 1)]
                    if cells[idx] == EMPTY:
                        move = idx
                        break

        if move < 0 and random.random() < ROLLOUT_NEIGHBOR_PROB:
            for _ in range(6):
                ci = random.randint(0, n - 1)
                if cells[ci] == color:
                    for nidx in nbrs[ci]:
                        if cells[nidx] == EMPTY:
                            move = nidx
                            break
                if move >= 0:
                    break

        if move < 0:
            move = empty[ei]
            ei += 1

        board.place_idx(move, color)
        if board.check_win(color):
            winner = color
            # Update LGR
            if last_move >= 0:
                _lgr[(color, last_move)] = move
            return winner
        last_opp = last_move
        last_move = move
        color = 3 - color

    # Board full (shouldn't happen in Hex)
    return RED if board.check_win(RED) else BLUE


# ═══════════════════════════════════════════════════════════════
# MCTS Node
# ═══════════════════════════════════════════════════════════════
class _Node:
    __slots__ = ('move', 'cp', 'parent', 'children', 'untried',
                 'vis', 'wins', 'rv', 'rw', 'prior', 'proven')

    def __init__(self, move, color, parent=None, prior=0.5):
        self.move = move
        self.cp = color        # color that just played to reach this node
        self.parent = parent
        self.children = []
        self.untried = None
        self.vis = 0
        self.wins = 0.0
        self.rv = 0
        self.rw = 0.0
        self.prior = prior
        self.proven = 0        # 0 = unknown, RED=1, BLUE=2

    def uct_value(self, my_color, log_parent_vis):
        if self.vis == 0:
            return FPU + self.prior * PROG_BIAS_W
        w = self.wins / self.vis
        # RAVE blending
        if self.rv > 0:
            beta = RAVE_K / (RAVE_K + self.vis)
            rave_w = self.rw / self.rv
            w = (1 - beta) * w + beta * rave_w
        exploit = w
        explore = UCT_C * math.sqrt(log_parent_vis / self.vis)
        bias = PROG_BIAS_W * self.prior / (1 + self.vis)
        return exploit + explore + bias

    def select_child(self, my_color):
        if not self.children:
            return None
        log_pv = math.log(max(self.vis, 1))
        best = None
        best_v = -1e18
        for c in self.children:
            if c.proven == my_color:
                return c
            if c.proven and c.proven != my_color:
                continue
            v = c.uct_value(my_color, log_pv)
            if v > best_v:
                best_v = v
                best = c
        return best if best else (self.children[0] if self.children else None)

    def best_move_child(self):
        for c in self.children:
            if c.proven and c.proven != self.cp:
                return c
        best = None
        best_v = -1
        for c in self.children:
            if c.vis > best_v:
                best_v = c.vis
                best = c
        return best


# ═══════════════════════════════════════════════════════════════
# Solver propagation (pour MCTS)
# ═══════════════════════════════════════════════════════════════
def _propagate_solver(node):
    if not node.children or node.proven:
        return
    mover = 3 - node.cp
    has_unproven = bool(node.untried)
    for c in node.children:
        if c.proven == mover:
            node.proven = mover
            return
        if c.proven == 0:
            has_unproven = True
    if not has_unproven:
        node.proven = 3 - mover


# ═══════════════════════════════════════════════════════════════
# Move priors & ordering (pour MCTS)
# ═══════════════════════════════════════════════════════════════
def _compute_priors(board, my_color):
    dim = board.dim
    cells = board.cells
    opp = 3 - my_color
    center = (dim - 1) / 2.0
    nbrs = board.nbrs
    empties = board.get_empty_indices()

    scores = {}
    for idx in empties:
        i, j = idx // dim, idx % dim
        s = 0.0
        cdist = abs(i - center) + abs(j - center)
        s += max(0, dim - cdist) * 0.12
        own_adj = 0
        opp_adj = 0
        for nidx in nbrs[idx]:
            if cells[nidx] == my_color:
                own_adj += 1
            elif cells[nidx] == opp:
                opp_adj += 1
        s += own_adj * 1.0
        s += opp_adj * 0.4
        if my_color == RED:
            edge = 1.0 - min(i, dim - 1 - i) / center
        else:
            edge = 1.0 - min(j, dim - 1 - j) / center
        s += edge * 0.3
        for ally_off, e1_off, e2_off in BRIDGES:
            ai, aj = i + ally_off[0], j + ally_off[1]
            if not (0 <= ai < dim and 0 <= aj < dim):
                continue
            a_idx = ai * dim + aj
            if cells[a_idx] != my_color:
                continue
            e1i, e1j = i + e1_off[0], j + e1_off[1]
            e2i, e2j = i + e2_off[0], j + e2_off[1]
            if (0 <= e1i < dim and 0 <= e1j < dim and
                0 <= e2i < dim and 0 <= e2j < dim):
                if cells[e1i*dim+e1j] == EMPTY and cells[e2i*dim+e2j] == EMPTY:
                    s += 0.8
        scores[idx] = s

    if scores:
        vals = list(scores.values())
        mn, mx = min(vals), max(vals)
        rng = mx - mn
        if rng > 1e-8:
            for k in scores:
                scores[k] = (scores[k] - mn) / rng
        else:
            for k in scores:
                scores[k] = 0.5
    return scores


def _order_moves(board, my_color):
    dim = board.dim
    priors = _compute_priors(board, my_color)
    opp = 3 - my_color
    empties = board.get_empty_indices()

    top_n = min(len(empties), 20)
    top_by_prior = sorted(empties, key=lambda idx: priors.get(idx, 0.5), reverse=True)[:top_n]

    best_killer_idx = -1
    best_killer_score = -999999
    for idx in top_by_prior:
        i, j = idx // dim, idx % dim
        tb = board.copy()
        tb.place(i, j, my_color)
        my_d = dijkstra_distance(tb, my_color)
        opp_d = dijkstra_distance(tb, opp)
        diff = opp_d - my_d
        if diff > best_killer_score:
            best_killer_score = diff
            best_killer_idx = idx

    scored = sorted(priors.items(), key=lambda x: x[1], reverse=True)
    moves = []
    if best_killer_idx >= 0:
        ki, kj = best_killer_idx // dim, best_killer_idx % dim
        moves.append((ki, kj))
        priors[best_killer_idx] = 1.0

    for idx, _ in scored:
        mv = (idx // dim, idx % dim)
        if mv not in moves[:1]:
            moves.append(mv)

    return moves, priors


# ═══════════════════════════════════════════════════════════════
# MCTS Engine
# ═══════════════════════════════════════════════════════════════
def _mcts(board, my_color, budget, move_order=None, priors=None):
    global _red_path_list, _blue_path_list
    opp = 3 - my_color
    dim = board.dim
    prior_map = priors or {}

    rp = dijkstra_path_cells(board, RED)
    bp = dijkstra_path_cells(board, BLUE)
    _red_path_list = list(rp) if rp else []
    _blue_path_list = list(bp) if bp else []

    root = _Node(None, opp)
    root.untried = list(move_order) if move_order else [
        (i // dim, i % dim) for i in board.get_empty_indices()
    ]
    if not move_order:
        random.shuffle(root.untried)

    t0 = time.time()
    iters = 0
    check_freq = 128

    while True:
        if iters & (check_freq - 1) == 0:
            elapsed = time.time() - t0
            if elapsed >= budget:
                break
            if iters > 0:
                rate = iters / max(elapsed, 1e-9)
                check_freq = 512 if rate > 4000 else (256 if rate > 1000 else 128)
            if iters > 600 and len(root.children) >= 2:
                kids = sorted(root.children, key=lambda c: c.vis, reverse=True)
                if kids[0].vis > 4 * kids[1].vis:
                    break

        sim = board.copy()

        node = root
        color = my_color
        path = []

        while node.untried is not None and not node.untried and node.children:
            if node.proven:
                break
            child = node.select_child(my_color)
            if child is None:
                break
            node = child
            sim.place(node.move[0], node.move[1], color)
            path.append((node, color))
            if sim.check_win(color):
                node.proven = color
                break
            color = 3 - color

        if not node.proven and node.untried:
            mv = node.untried.pop()
            sim.place(mv[0], mv[1], color)
            mv_idx = mv[0] * dim + mv[1]
            pr = prior_map.get(mv_idx, 0.5)
            child = _Node(mv, color, node, pr)
            path.append((child, color))

            if sim.check_win(color):
                child.proven = color
            else:
                eidx = sim.get_empty_indices()
                child.untried = [(i // dim, i % dim) for i in eidx]
                random.shuffle(child.untried)

            node.children.append(child)
            node = child
            color = 3 - color

        if node.proven:
            winner = node.proven
        else:
            winner = _rollout(sim.copy(), color)

        wval = 1.0 if winner == my_color else 0.0

        rmoves = set()
        bmoves = set()
        for nd, cp in path:
            if nd.move:
                (rmoves if cp == RED else bmoves).add(nd.move)

        root.vis += 1
        for nd, cp in reversed(path):
            nd.vis += 1
            nd.wins += wval if cp == my_color else (1.0 - wval)
            if nd.parent:
                sib_set = rmoves if cp == RED else bmoves
                for sib in nd.parent.children:
                    if sib is not nd and sib.move in sib_set:
                        sib.rv += 1
                        sib.rw += wval if sib.cp == my_color else (1.0 - wval)

        for nd, _ in reversed(path):
            if nd.parent:
                _propagate_solver(nd.parent)

        iters += 1

    bc = root.best_move_child()
    if bc:
        return bc.move, iters
    if root.untried:
        return root.untried[0], iters
    return None, iters


# ═══════════════════════════════════════════════════════════════
# Mustplay pruning (MCTS)
# ═══════════════════════════════════════════════════════════════
def _compute_mustplay(board, my_color):
    opp = 3 - my_color
    opp_dist = dijkstra_distance(board, opp)
    if opp_dist <= 2:
        return dijkstra_path_cells(board, opp)
    return None


# ═══════════════════════════════════════════════════════════════
# Opening book
# ═══════════════════════════════════════════════════════════════
def _opening_move(board, my_color, step, dim):
    c = dim // 2
    cells = board.cells

    if step == 0:
        return (c, c)

    if step == 1:
        if my_color == RED:
            cands = [(c, c), (c-1, c), (c+1, c), (c-1, c+1), (c+1, c-1),
                     (c, c-1), (c, c+1), (c-2, c+1), (c+2, c-1)]
        else:
            cands = [(c, c), (c, c-1), (c, c+1), (c-1, c+1), (c+1, c-1),
                     (c-1, c), (c+1, c), (c-1, c+2), (c+1, c-2)]
        for pos in cands:
            if (0 <= pos[0] < dim and 0 <= pos[1] < dim and
                    cells[pos[0] * dim + pos[1]] == EMPTY):
                return pos

    return None


# ═══════════════════════════════════════════════════════════════
# Minimax helpers (pour joueur BLEU)
# ═══════════════════════════════════════════════════════════════
def _fb_evaluate(board, my_color):
    """Évaluation rapide basée sur Dijkstra (utilisée dans minimax)."""
    my_d = dijkstra_distance(board, my_color)
    opp_d = dijkstra_distance(board, 3 - my_color)
    if my_d == 0:
        return 10_000.0
    if opp_d == 0:
        return -10_000.0
    return (opp_d - my_d) * 12.0


def _fb_order_moves(board, my_color, n_top=28):
    """
    Ordonne les coups vides par score heuristique (combinaison prior + Dijkstra diff).
    Retourne liste de flat-indices.
    """
    dim = board.dim
    cells = board.cells
    opp = 3 - my_color
    nbrs = board.nbrs
    empties = board.get_empty_indices()

    # Utilise les path cells pour prioriser
    my_path = dijkstra_path_cells(board, my_color)
    opp_path = dijkstra_path_cells(board, opp)
    center = (dim - 1) / 2.0

    scored = []
    for idx in empties:
        i, j = idx // dim, idx % dim
        s = 0.0
        # Bonus path
        if idx in my_path:
            s += 3.0
        if idx in opp_path:
            s += 4.0   # bloquer est encore plus important
        # Centre
        s -= (abs(i - center) + abs(j - center)) * 0.1
        # Adjacence
        for nidx in nbrs[idx]:
            if cells[nidx] == my_color:
                s += 0.5
            elif cells[nidx] == opp:
                s += 0.3
        scored.append((s, idx))

    scored.sort(key=lambda x: -x[0])
    return [idx for _, idx in scored[:n_top]]


class _MinimaxEngine:
    """
    Minimax alpha-beta avec iterative deepening, TT Zobrist et
    move ordering path-aware — optimisé pour le 2e joueur (BLEU).
    """
    def __init__(self):
        self._tt = {}
        self._tt_max = 80_000
        self._rng = random.Random(42)
        self._zobrist = None

    def _init_zobrist(self, n):
        rng = self._rng
        self._zobrist_table = [
            [rng.getrandbits(64), rng.getrandbits(64)]  # [RED, BLUE]
            for _ in range(n)
        ]
        self._zobrist_stm = rng.getrandbits(64)

    def _hash_board(self, board, stm_color):
        if self._zobrist is None or len(self._zobrist_table) != board.n:
            self._init_zobrist(board.n)
            self._zobrist = True
        h = 0
        cells = board.cells
        zt = self._zobrist_table
        for idx in range(board.n):
            c = cells[idx]
            if c == RED:
                h ^= zt[idx][0]
            elif c == BLUE:
                h ^= zt[idx][1]
        if stm_color == RED:
            h ^= self._zobrist_stm
        return h

    def _tt_get(self, h, depth):
        item = self._tt.get(h)
        if item is None:
            return None
        d, v = item
        return v if d >= depth else None

    def _tt_put(self, h, depth, value):
        if len(self._tt) > self._tt_max:
            self._tt.clear()
        old = self._tt.get(h)
        if old is None or old[0] <= depth:
            self._tt[h] = (depth, value)

    def _max_val(self, board, stm, my_color, depth, alpha, beta, deadline, n_top):
        if time.time() >= deadline or board.check_win(3 - stm):
            return _fb_evaluate(board, my_color)
        if depth == 0:
            return _fb_evaluate(board, my_color)

        h = self._hash_board(board, stm)
        cached = self._tt_get(h, depth)
        if cached is not None:
            return cached

        moves = _fb_order_moves(board, stm, n_top)
        if not moves:
            return _fb_evaluate(board, my_color)

        v = -math.inf
        for idx in moves:
            if time.time() >= deadline:
                break
            i, j = idx // board.dim, idx % board.dim
            nb = board.copy()
            nb.place(i, j, stm)
            child_v = self._min_val(nb, 3 - stm, my_color, depth - 1, alpha, beta, deadline, n_top)
            if child_v > v:
                v = child_v
            if v >= beta:
                return v
            alpha = max(alpha, v)

        self._tt_put(h, depth, v)
        return v

    def _min_val(self, board, stm, my_color, depth, alpha, beta, deadline, n_top):
        if time.time() >= deadline or board.check_win(3 - stm):
            return _fb_evaluate(board, my_color)
        if depth == 0:
            return _fb_evaluate(board, my_color)

        h = self._hash_board(board, stm)
        cached = self._tt_get(h, depth)
        if cached is not None:
            return cached

        moves = _fb_order_moves(board, stm, n_top)
        if not moves:
            return _fb_evaluate(board, my_color)

        v = math.inf
        for idx in moves:
            if time.time() >= deadline:
                break
            i, j = idx // board.dim, idx % board.dim
            nb = board.copy()
            nb.place(i, j, stm)
            child_v = self._max_val(nb, 3 - stm, my_color, depth - 1, alpha, beta, deadline, n_top)
            if child_v < v:
                v = child_v
            if v <= alpha:
                return v
            beta = min(beta, v)

        self._tt_put(h, depth, v)
        return v

    def search(self, board, my_color, budget, n_top=28):
        """
        Iterative deepening minimax. Retourne (best_move_idx, depth_reached).
        """
        empties = board.get_empty_indices()
        if not empties:
            return None, 0

        deadline = time.time() + budget
        moves = _fb_order_moves(board, my_color, n_top)
        if not moves:
            moves = empties

        best_idx = moves[0]
        best_depth = 0
        opp = 3 - my_color

        depth = 1
        while time.time() < deadline:
            local_best = moves[0]
            local_v = -math.inf
            alpha = -math.inf
            beta = math.inf

            for idx in moves:
                if time.time() >= deadline:
                    break
                i, j = idx // board.dim, idx % board.dim
                nb = board.copy()
                nb.place(i, j, my_color)
                v = self._min_val(nb, opp, my_color, depth - 1, alpha, beta, deadline, n_top)
                if v > local_v:
                    local_v = v
                    local_best = idx
                alpha = max(alpha, local_v)

            if time.time() < deadline:
                best_idx = local_best
                best_depth = depth
                # Re-ordre les coups pour la prochaine profondeur (killer heuristic simple)
                if local_best in moves:
                    moves.remove(local_best)
                    moves.insert(0, local_best)
                depth += 1
            else:
                break

        return best_idx, best_depth


# ═══════════════════════════════════════════════════════════════
# Player Class — HybridHex
# ═══════════════════════════════════════════════════════════════
class MyPlayer(PlayerHex):
    """
    HybridHex : MCTS-RAVE quand on joue en 1er (Rouge),
                Minimax Alpha-Beta quand on joue en 2e (Bleu).

    Les deux modes partagent :
      - FastBoard + Union-Find (win detection O(α(n)))
      - Dijkstra (heuristique commune)
      - Opening book
      - Win/block immédiat (couche tactique prioritaire)
      - Mustplay pruning
    """

    def __init__(self, piece_type: str, name: str = "HybridHex"):
        super().__init__(piece_type, name)
        self._minimax = _MinimaxEngine()

    def compute_action(self, current_state: GameStateHex,
                       remaining_time: float = 15 * 60, **kwargs) -> Action:
        t0 = time.time()
        dim = current_state.get_rep().get_dimensions()[0]
        step = current_state.get_step()
        my_color = RED if self.piece_type == "R" else BLUE
        opp = 3 - my_color

        board = _state_to_board(current_state)
        empties = board.get_empty_indices()
        n_empty = len(empties)

        # ── Trivial ──
        if n_empty == 0:
            return StatelessAction({"piece": self.piece_type, "position": (0, 0)})
        if n_empty == 1:
            idx = empties[0]
            return StatelessAction({"piece": self.piece_type,
                                    "position": (idx // dim, idx % dim)})

        # ── Opening book (commun aux deux modes) ──
        opening = _opening_move(board, my_color, step, dim)
        if opening is not None:
            return StatelessAction({"piece": self.piece_type, "position": opening})

        # ── Win immédiat ──
        for idx in empties:
            i, j = idx // dim, idx % dim
            tb = board.copy()
            tb.place(i, j, my_color)
            if tb.check_win(my_color):
                return StatelessAction({"piece": self.piece_type, "position": (i, j)})

        # ── Bloquer win immédiat adversaire ──
        threats = []
        for idx in empties:
            i, j = idx // dim, idx % dim
            tb = board.copy()
            tb.place(i, j, opp)
            if tb.check_win(opp):
                threats.append((i, j))
        if threats:
            if len(threats) == 1:
                return StatelessAction({"piece": self.piece_type,
                                        "position": threats[0]})
            best_t = None
            best_s = -999999
            for t in threats:
                tb = board.copy()
                tb.place(t[0], t[1], my_color)
                s = dijkstra_distance(tb, opp) - dijkstra_distance(tb, my_color)
                if s > best_s:
                    best_s = s
                    best_t = t
            return StatelessAction({"piece": self.piece_type, "position": best_t})

        # ── Mustplay pruning ──
        mustplay = _compute_mustplay(board, my_color)

        # ── Budget temps ──
        elapsed = time.time() - t0
        moves_played = dim * dim - n_empty

        if my_color == RED:
            # === MODE MCTS (joueur rouge / 1er) ===
            budget = self._mcts_budget(remaining_time, moves_played, dim, elapsed)

            ordered, priors = _order_moves(board, my_color)
            if mustplay:
                mp_coords = {(idx // dim, idx % dim) for idx in mustplay}
                filtered = [m for m in ordered if m in mp_coords]
                if filtered:
                    ordered = filtered

            best_move, _ = _mcts(board, my_color, budget, ordered, priors)
            if best_move is None:
                idx = empties[0]
                best_move = (idx // dim, idx % dim)

            return StatelessAction({"piece": self.piece_type, "position": best_move})

        else:
            # === MODE MINIMAX (joueur bleu / 2e) ===
            budget = self._minimax_budget(remaining_time, n_empty, elapsed)

            # Filtre mustplay pour minimax
            if mustplay:
                mp_indices = set(mustplay)
                all_idx = empties
                mp_filtered = [i for i in all_idx if i in mp_indices]
                # On restreint _fb_order_moves via n_top conservateur
                n_top = max(6, min(28, len(mp_filtered) + 4)) if mp_filtered else 28
            else:
                n_top = self._n_top_for_phase(n_empty)

            best_idx, _ = self._minimax.search(board, my_color, budget, n_top)

            if best_idx is None:
                # Fallback: meilleur coup selon Dijkstra diff
                best_idx = self._fallback_dijkstra(board, my_color, empties)

            i, j = best_idx // dim, best_idx % dim
            return StatelessAction({"piece": self.piece_type, "position": (i, j)})

    # ── Budgets temps ──────────────────────────────────────────

    def _mcts_budget(self, remaining_time, moves_played, dim, elapsed):
        if remaining_time < 10:
            budget = max(0.1, remaining_time * 0.15 - elapsed)
        elif remaining_time < 30:
            budget = max(0.2, min(1.0, remaining_time * 0.12) - elapsed)
        elif remaining_time < 90:
            budget = max(0.5, min(3.0, remaining_time * 0.08) - elapsed)
        elif remaining_time < 300:
            if moves_played < dim:
                budget = min(remaining_time * 0.055, 8.0)
            elif moves_played < dim * 2:
                budget = min(remaining_time * 0.075, 12.0)
            else:
                budget = min(remaining_time * 0.05, 6.0)
            budget = max(0.5, min(budget, remaining_time - 5.0) - elapsed)
        else:
            if moves_played < dim:
                budget = min(remaining_time * 0.05, 10.0)
            elif moves_played < dim * 2:
                budget = min(remaining_time * 0.065, 14.0)
            else:
                budget = min(remaining_time * 0.04, 8.0)
            budget = max(1.0, min(budget, remaining_time - 10.0) - elapsed)
        return budget

    def _minimax_budget(self, remaining_time, n_empty, elapsed):
        moves_left = max(1, n_empty // 2)
        base = remaining_time / moves_left

        if n_empty > 150:
            t = min(0.5, base * 0.9)
        elif n_empty > 80:
            t = min(1.2, base * 1.1)
        else:
            t = min(3.0, base * 1.4)

        return max(0.08, min(t, remaining_time) - elapsed)

    def _n_top_for_phase(self, n_empty):
        if n_empty > 150:
            return 18
        if n_empty > 80:
            return 24
        return 28

    # ── Fallback Dijkstra ──────────────────────────────────────

    def _fallback_dijkstra(self, board, my_color, empties):
        opp = 3 - my_color
        best_idx = empties[0]
        best_s = -999999
        for idx in empties:
            i, j = idx // board.dim, idx % board.dim
            tb = board.copy()
            tb.place(i, j, my_color)
            s = dijkstra_distance(tb, opp) - dijkstra_distance(tb, my_color)
            if s > best_s:
                best_s = s
                best_idx = idx
        return best_idx