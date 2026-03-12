"""
Expert Hex Agent — MCTS-RAVE with Deep Hex Domain Knowledge
=============================================================
Theoretical grounding (adversarial search, local search, reinforcement learning):

  1. MCTS with UCB1-RAVE (All-Moves-As-First / AMAF) — Combines:
     - UCB1 exploration-exploitation tradeoff (adversarial search theory)
     - RAVE rapid value bootstrapping (treats all moves in a rollout as if
       they were the first move, dramatically accelerating convergence)
     - Progressive bias from domain heuristic (decays with visit count)

  2. Union-Find (Disjoint Set Union) with path compression + union-by-rank
     → O(α(n)) win detection (nearly constant time)

  3. Two-Distance / Dijkstra shortest path:
     - Measures connection resistance for each player
     - Used for progressive bias, move ordering, and rollout guidance
     - Based on the graph-theoretic model of Hex as a connection game

  4. Virtual Connection & Bridge Patterns:
     - 6 bridge templates on hex grid (semi-connections that cannot both be cut)
     - Bridge defense/attack in rollouts for tactical accuracy
     - Based on local search / pattern recognition theory

  5. Smart Rollout Policy (not purely random — critical for MCTS quality):
     - Bridge defense: repair threatened virtual connections
     - Neighbor bias: prefer moves adjacent to own stones (locality)
     - Last-good-reply (LGR): remember successful refutations across iterations
     - Random fill with early termination on win

  6. Solver Propagation (minimax in the tree):
     - Proven wins/losses propagate bottom-up through the search tree
     - If any child is a win for the mover → parent is a proven win
     - If all children are proven losses → parent is a proven loss
     - Equivalent to alpha-beta pruning within the MCTS framework

  7. Mustplay Pruning:
     - When opponent is 1-2 moves from winning, restrict search to blocking cells
     - Based on threat-based search reduction (constraint propagation concept)

  8. Opening Book:
     - Center play is provably strong in Hex (strategy-stealing argument)
     - Near-center on own axis for second move

Board conventions:
  - Player R (Red, player 0): connects TOP (row 0) to BOTTOM (row dim-1)
  - Player B (Blue, player 1): connects LEFT (col 0) to RIGHT (col dim-1)
  - Internal: EMPTY=0, RED=1, BLUE=2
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

# Hex 6-neighbor offsets (axial coordinates)
DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))

# Bridge templates: (ally_offset, intrusion1_offset, intrusion2_offset)
# A bridge between (r,c) and (r+a0,c+a1) is a virtual connection
# when both (r+e10,c+e11) and (r+e20,c+e21) are empty.
BRIDGES = (
    ((-1, 2),  (-1, 1), (0, 1)),
    ((1, 1),   (0, 1),  (1, 0)),
    ((2, -1),  (1, -1), (1, 0)),
    ((1, -2),  (0, -1), (1, -1)),
    ((-1, -1), (-1, 0), (0, -1)),
    ((-2, 1),  (-1, 0), (-1, 1)),
)

# MCTS hyperparameters — tuned for 14x14 Hex
UCT_C = 0.5            # Exploration constant
RAVE_K = 300           # RAVE equivalence parameter
PROG_BIAS_W = 12.0     # Progressive bias weight
FPU = 1.1              # First-play urgency

# Rollout policy probabilities
ROLLOUT_BRIDGE_PROB = 0.35
ROLLOUT_NEIGHBOR_PROB = 0.20
ROLLOUT_PATH_PROB = 0.40

# ═══════════════════════════════════════════════════════════════
# Precomputed neighbor table (built once, shared across boards)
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
# Fast Board with Union-Find (flat arrays for speed)
# ═══════════════════════════════════════════════════════════════
class FastBoard:
    """
    Flat-array Hex board with Union-Find for O(α(n)) connectivity queries.
    Four virtual nodes represent the four borders:
      RT (Red Top), RB (Red Bottom), BL (Blue Left), BR (Blue Right)
    """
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
# Dijkstra Shortest Path (connection distance / resistance)
# ═══════════════════════════════════════════════════════════════
def dijkstra_distance(board, color):
    """
    Minimum empty cells to complete a connection for `color`.
    Own stones = free (cost 0), empty = cost 1, opponent = impassable.
    """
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


def dijkstra_path_cells(board, color):
    """
    Returns set of empty cell flat-indices on ANY shortest path for color.
    Uses bidirectional Dijkstra for complete coverage.
    A cell is on a shortest path iff dist_fwd + dist_bwd - cell_cost == total.
    For empty cells (cost 1): dist_fwd + dist_bwd - 1 <= total.
    """
    dim = board.dim
    cells = board.cells
    opp = 3 - color
    INF = 999999
    n = board.n
    nbrs = board.nbrs

    # Forward Dijkstra from source edge
    df = [INF] * n
    pq = []
    if color == RED:
        for j in range(dim):
            c = cells[j]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < df[j]:
                df[j] = d
                heapq.heappush(pq, (d, j))
    else:
        for i in range(dim):
            idx = i * dim
            c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < df[idx]:
                df[idx] = d
                heapq.heappush(pq, (d, idx))
    while pq:
        d, ci = heapq.heappop(pq)
        if d > df[ci]: continue
        for ni in nbrs[ci]:
            nc = cells[ni]
            if nc == opp: continue
            nd = d + (0 if nc == color else 1)
            if nd < df[ni]:
                df[ni] = nd
                heapq.heappush(pq, (nd, ni))

    # Backward Dijkstra from target edge
    db = [INF] * n
    pq = []
    if color == RED:
        for j in range(dim):
            idx = (dim - 1) * dim + j
            c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < db[idx]:
                db[idx] = d
                heapq.heappush(pq, (d, idx))
    else:
        for i in range(dim):
            idx = i * dim + (dim - 1)
            c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < db[idx]:
                db[idx] = d
                heapq.heappush(pq, (d, idx))
    while pq:
        d, ci = heapq.heappop(pq)
        if d > db[ci]: continue
        for ni in nbrs[ci]:
            nc = cells[ni]
            if nc == opp: continue
            nd = d + (0 if nc == color else 1)
            if nd < db[ni]:
                db[ni] = nd
                heapq.heappush(pq, (nd, ni))

    # Total shortest path cost
    if color == RED:
        total = INF
        for j in range(dim):
            t = (dim - 1) * dim + j
            if df[t] < total: total = df[t]
    else:
        total = INF
        for i in range(dim):
            t = i * dim + (dim - 1)
            if df[t] < total: total = df[t]

    if total >= INF:
        return set()

    # All empty cells on ANY shortest path
    # Key formula: for empty cell (cost 1), it's on a shortest path iff
    # dist_fwd + dist_bwd - 1 <= total  (subtract 1 because cost counted twice)
    result = set()
    for idx in range(n):
        if cells[idx] != EMPTY: continue
        if df[idx] + db[idx] - 1 <= total:
            result.add(idx)
    return result


# ═══════════════════════════════════════════════════════════════
# Bridge Detection & Defense
# ═══════════════════════════════════════════════════════════════
def _find_bridge_defense_move(cells, color, dim, last_opp_move):
    """
    Lightweight bridge defense: only check bridges around the opponent's
    last move (the most likely threat). Returns flat index or -1.
    """
    if last_opp_move < 0:
        return -1
    opp = 3 - color
    oi, oj = last_opp_move // dim, last_opp_move % dim

    # Check if the opponent's last move intrudes on any of our bridges
    for ally_off, e1_off, e2_off in BRIDGES:
        # Check if last_opp_move is e1 of a bridge anchored at some cell
        # anchor = (oi - e1_off[0], oj - e1_off[1])
        ai, aj = oi - e1_off[0], oj - e1_off[1]
        if 0 <= ai < dim and 0 <= aj < dim and cells[ai * dim + aj] == color:
            # ally at anchor + ally_off
            bi, bj = ai + ally_off[0], aj + ally_off[1]
            if 0 <= bi < dim and 0 <= bj < dim and cells[bi * dim + bj] == color:
                # e2 is the save move
                e2i, e2j = ai + e2_off[0], aj + e2_off[1]
                if 0 <= e2i < dim and 0 <= e2j < dim:
                    e2 = e2i * dim + e2j
                    if cells[e2] == EMPTY:
                        return e2

        # Check if last_opp_move is e2 of a bridge anchored at some cell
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
# Smart Rollout Policy
# ═══════════════════════════════════════════════════════════════
# Last-Good-Reply table: (color, opponent_last_move) -> our_reply_idx
_lgr = {}

# Pre-computed path cells for rollout guidance (set once per _mcts call)
_red_path_list = []
_blue_path_list = []


def _rollout(board, next_color):
    """
    Smart rollout combining multiple heuristic biases:
      1. Bridge defense (repair threatened virtual connections near opponent's last move)
      2. Last-good-reply (reinforcement learning inspired: remember refutations)
      3. Path cell bias (play on own shortest path — strategic direction)
      4. Neighbor preference (play adjacent to own stones — locality heuristic)
      5. Random fill for remainder
    Returns winner color (RED or BLUE).
    """
    dim = board.dim
    n = board.n
    cells = board.cells
    nbrs = board.nbrs

    # Collect & shuffle empties
    empty = []
    for i in range(n):
        if cells[i] == EMPTY:
            empty.append(i)
    random.shuffle(empty)

    color = next_color
    last_move = -1   # last move by EITHER player
    last_opp = -1    # last move by opponent of current player
    ei = 0

    while True:
        # Advance past filled cells
        while ei < len(empty) and cells[empty[ei]] != EMPTY:
            ei += 1
        if ei >= len(empty):
            break

        move = -1

        # Strategy 1: Bridge defense — only triggered by opponent's last move
        if last_opp >= 0 and random.random() < ROLLOUT_BRIDGE_PROB:
            move = _find_bridge_defense_move(cells, color, dim, last_opp)
            if move >= 0 and cells[move] != EMPTY:
                move = -1

        # Strategy 2: Last-good-reply
        if move < 0 and last_move >= 0:
            key = (color, last_move)
            lgr_move = _lgr.get(key, -1)
            if 0 <= lgr_move < n and cells[lgr_move] == EMPTY:
                move = lgr_move

        # Strategy 3: Path cell bias — play on own shortest path
        if move < 0 and random.random() < ROLLOUT_PATH_PROB:
            plist = _red_path_list if color == RED else _blue_path_list
            plen = len(plist)
            if plen > 0:
                # Sample up to 4 random path cells, pick first still-empty
                for _ in range(4):
                    idx = plist[random.randint(0, plen - 1)]
                    if cells[idx] == EMPTY:
                        move = idx
                        break

        # Strategy 4: Neighbor bias — play adjacent to own stone
        if move < 0 and random.random() < ROLLOUT_NEIGHBOR_PROB:
            start = random.randint(0, n - 1)
            cands = []
            for off in range(min(n, 40)):
                idx = (start + off) % n
                if cells[idx] == color:
                    for nidx in nbrs[idx]:
                        if cells[nidx] == EMPTY:
                            cands.append(nidx)
                    if cands:
                        break
            if cands:
                move = random.choice(cands)

        # Fallback: random empty cell
        if move < 0 or move >= n or cells[move] != EMPTY:
            move = empty[ei]
            ei += 1

        board.place_idx(move, color)

        # Update LGR
        if last_move >= 0:
            _lgr[(color, last_move)] = move

        if board.check_win(color):
            return color

        last_opp = move  # this move becomes opponent's "last move" for the other color
        last_move = move
        color = 3 - color

    # Board fully filled (Hex guarantees a winner before this)
    return RED if board.check_win(RED) else BLUE


# ═══════════════════════════════════════════════════════════════
# MCTS Node
# ═══════════════════════════════════════════════════════════════
class _Node:
    __slots__ = ('move', 'cp', 'parent', 'children',
                 'vis', 'wins', 'rv', 'rw', 'untried',
                 'proven', 'prior')

    def __init__(self, move, color_played, parent=None, prior=0.5):
        self.move = move            # (i,j) or None
        self.cp = color_played      # color that was placed to reach this node
        self.parent = parent
        self.children = []
        self.vis = 0
        self.wins = 0.0
        self.rv = 0                 # RAVE visits
        self.rw = 0.0               # RAVE wins
        self.untried = None         # list of (i,j) not yet expanded
        self.proven = 0             # 0=unknown, RED or BLUE = proven winner
        self.prior = prior          # heuristic prior ∈ [0,1]

    def uct_rave_score(self, log_parent, my_color):
        """UCB1 + RAVE + Progressive Bias"""
        if self.vis == 0:
            return FPU + self.prior * 0.5

        exploit = self.wins / self.vis
        explore = UCT_C * math.sqrt(log_parent / self.vis)
        prog_bias = PROG_BIAS_W * self.prior / (self.vis + PROG_BIAS_W)
        base = exploit + explore + prog_bias

        if self.rv > 0:
            beta = self.rv / (self.rv + self.vis +
                              1e-4 * self.rv * self.vis / RAVE_K)
            rave_val = self.rw / self.rv
            return (1.0 - beta) * base + beta * rave_val
        return base

    def select_child(self, my_color):
        log_p = math.log(self.vis + 1)
        best = None
        best_v = -1e9
        for c in self.children:
            if c.proven:
                if c.proven == my_color:
                    return c  # proven win — take it immediately
                continue      # proven loss — skip
            v = c.uct_rave_score(log_p, my_color)
            if v > best_v:
                best_v = v
                best = c
        return best if best else (self.children[0] if self.children else None)

    def best_move_child(self):
        """Robust child selection: most visited."""
        # First check for any proven winning child
        for c in self.children:
            if c.proven and c.proven != self.cp:
                return c
        # Otherwise most visited
        best = None
        best_v = -1
        for c in self.children:
            if c.vis > best_v:
                best_v = c.vis
                best = c
        return best


# ═══════════════════════════════════════════════════════════════
# Solver Propagation
# ═══════════════════════════════════════════════════════════════
def _propagate_solver(node):
    """
    Minimax-style proven result propagation through the tree:
    - If ANY child of a node is a win for the player-to-move → node is proven win
    - If ALL children are proven losses AND no untried moves → node is proven loss
    """
    if not node.children or node.proven:
        return
    mover = 3 - node.cp  # who moves at this node

    has_unproven = bool(node.untried)
    for c in node.children:
        if c.proven == mover:
            node.proven = mover
            return
        if c.proven == 0:
            has_unproven = True

    if not has_unproven:
        # All children proven as loss for mover
        node.proven = 3 - mover


# ═══════════════════════════════════════════════════════════════
# Move Ordering & Priors
# ═══════════════════════════════════════════════════════════════
def _compute_priors(board, my_color):
    """
    Heuristic score for each empty cell. Used for:
    - Progressive bias in UCT
    - Move ordering for expansion
    Returns dict: flat_index -> prior ∈ [0,1]
    """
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

        # Center proximity
        cdist = abs(i - center) + abs(j - center)
        s += max(0, dim - cdist) * 0.12

        # Adjacency to own stones (connectivity is king in Hex)
        own_adj = 0
        opp_adj = 0
        for nidx in nbrs[idx]:
            if cells[nidx] == my_color:
                own_adj += 1
            elif cells[nidx] == opp:
                opp_adj += 1
        s += own_adj * 1.0
        s += opp_adj * 0.4

        # Edge proximity on own axis
        if my_color == RED:
            edge = 1.0 - min(i, dim - 1 - i) / center
        else:
            edge = 1.0 - min(j, dim - 1 - j) / center
        s += edge * 0.3

        # Bridge participation bonus
        si, sj = i, j
        for ally_off, e1_off, e2_off in BRIDGES:
            ai, aj = si + ally_off[0], sj + ally_off[1]
            if not (0 <= ai < dim and 0 <= aj < dim):
                continue
            a_idx = ai * dim + aj
            if cells[a_idx] != my_color:
                continue
            e1i, e1j = si + e1_off[0], sj + e1_off[1]
            e2i, e2j = si + e2_off[0], sj + e2_off[1]
            if (0 <= e1i < dim and 0 <= e1j < dim and
                0 <= e2i < dim and 0 <= e2j < dim):
                e1c = cells[e1i * dim + e1j]
                e2c = cells[e2i * dim + e2j]
                if e1c == EMPTY and e2c == EMPTY:
                    s += 0.8

        scores[idx] = s

    # Normalize to [0, 1]
    if scores:
        vals = scores.values()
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
    """Returns (ordered_move_list_of_tuples, prior_dict).
    Killer move (Dijkstra-differential best) is placed first.
    """
    dim = board.dim
    priors = _compute_priors(board, my_color)
    opp = 3 - my_color
    empties = board.get_empty_indices()

    # Find the Dijkstra-differential killer move: the cell that most
    # reduces our distance while increasing opponent's.
    # Only evaluate top candidates from prior to save time.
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

    # Build ordered list: killer move first, then rest by prior
    scored = sorted(priors.items(), key=lambda x: x[1], reverse=True)
    moves = []
    if best_killer_idx >= 0:
        ki, kj = best_killer_idx // dim, best_killer_idx % dim
        moves.append((ki, kj))
        # Boost killer move's prior
        priors[best_killer_idx] = 1.0

    for idx, _ in scored:
        mv = (idx // dim, idx % dim)
        if mv not in moves[:1]:  # avoid duplicate of killer
            moves.append(mv)

    return moves, priors


# ═══════════════════════════════════════════════════════════════
# MCTS Engine
# ═══════════════════════════════════════════════════════════════
def _mcts(board, my_color, budget, move_order=None, priors=None):
    """
    MCTS with UCB1-RAVE, progressive bias, and solver propagation.
    Returns (best_move, iterations).
    """
    global _red_path_list, _blue_path_list
    opp = 3 - my_color
    dim = board.dim
    prior_map = priors or {}

    # Pre-compute path cells ONCE for rollout guidance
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
        # Time check
        if iters & (check_freq - 1) == 0:
            elapsed = time.time() - t0
            if elapsed >= budget:
                break
            # Adapt check frequency to iteration speed
            if iters > 0:
                rate = iters / max(elapsed, 1e-9)
                check_freq = 512 if rate > 4000 else (256 if rate > 1000 else 128)
            # Early exit when one move dominates
            if iters > 600 and len(root.children) >= 2:
                kids = sorted(root.children, key=lambda c: c.vis, reverse=True)
                if kids[0].vis > 4 * kids[1].vis:
                    break

        sim = board.copy()

        # ── SELECTION ──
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

        # ── EXPANSION ──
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

        # ── SIMULATION ──
        if node.proven:
            winner = node.proven
        else:
            winner = _rollout(sim.copy(), color)

        # ── BACKPROPAGATION + RAVE ──
        wval = 1.0 if winner == my_color else 0.0

        # Collect moves per color for RAVE
        rmoves = set()
        bmoves = set()
        for nd, cp in path:
            if nd.move:
                (rmoves if cp == RED else bmoves).add(nd.move)

        root.vis += 1
        for nd, cp in reversed(path):
            nd.vis += 1
            nd.wins += wval if cp == my_color else (1.0 - wval)

            # RAVE: update siblings that share the same move as a later move
            if nd.parent:
                sib_set = rmoves if cp == RED else bmoves
                for sib in nd.parent.children:
                    if sib is not nd and sib.move in sib_set:
                        sib.rv += 1
                        sib.rw += wval if sib.cp == my_color else (1.0 - wval)

        # ── SOLVER PROPAGATION ──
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
# State Conversion
# ═══════════════════════════════════════════════════════════════
def _state_to_board(state):
    dim = state.get_rep().get_dimensions()[0]
    fb = FastBoard(dim)
    for (i, j), piece in state.get_rep().get_env().items():
        fb.place(i, j, RED if piece.get_type() == "R" else BLUE)
    return fb


# ═══════════════════════════════════════════════════════════════
# Mustplay Analysis
# ═══════════════════════════════════════════════════════════════
def _compute_mustplay(board, my_color):
    """
    If opponent is <= 2 moves from winning, return the set of
    empty cells on their shortest path (we MUST block one of these).
    """
    opp = 3 - my_color
    opp_dist = dijkstra_distance(board, opp)
    if opp_dist <= 2:
        return dijkstra_path_cells(board, opp)
    return None


# ═══════════════════════════════════════════════════════════════
# Opening Book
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
# Player Class
# ═══════════════════════════════════════════════════════════════
class MyPlayer(PlayerHex):
    """
    Expert Hex Agent: MCTS-RAVE with deep domain knowledge.

    Combines adversarial search (MCTS/UCB1), reinforcement learning
    concepts (RAVE/AMAF, last-good-reply), constraint propagation
    (mustplay pruning), local search heuristics (bridge patterns,
    Dijkstra shortest path), and game-theoretic opening play.
    """

    def __init__(self, piece_type: str, name: str = "HexMaster"):
        super().__init__(piece_type, name)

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

        # ── Opening ──
        opening = _opening_move(board, my_color, step, dim)
        if opening is not None:
            return StatelessAction({"piece": self.piece_type, "position": opening})

        # ── Immediate win ──
        for idx in empties:
            i, j = idx // dim, idx % dim
            tb = board.copy()
            tb.place(i, j, my_color)
            if tb.check_win(my_color):
                return StatelessAction({"piece": self.piece_type, "position": (i, j)})

        # ── Block immediate opponent win ──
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

        # ── Time budget ──
        elapsed = time.time() - t0
        moves_played = dim * dim - n_empty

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

        # ── Move ordering ──
        ordered, priors = _order_moves(board, my_color)

        # Apply mustplay filter
        if mustplay:
            mp_coords = {(idx // dim, idx % dim) for idx in mustplay}
            filtered = [m for m in ordered if m in mp_coords]
            if filtered:
                ordered = filtered

        # ── MCTS ──
        best_move, iters = _mcts(board, my_color, budget, ordered, priors)

        if best_move is None:
            idx = empties[0]
            best_move = (idx // dim, idx % dim)

        return StatelessAction({"piece": self.piece_type, "position": best_move})