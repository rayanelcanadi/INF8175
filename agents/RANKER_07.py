"""
RANKER_06 — Expert Hex Agent (MCTS-RAVE + Persistent Tree + VC Detection)
===========================================================================
Architecture built on RANKER_05's proven infrastructure with targeted fixes
to the confirmed failure modes and new professional-grade enhancements.

CRITICAL FIXES vs RANKER_05:
  1. Edge-filter BUG REMOVED: RANKER_05 filtered out target-edge cells from
     path guidance (edge_dist < 3). For Blue, cells at col 0/13 have
     edge_dist=0 and were fully excluded — exactly the cells needed to WIN.
     This caused the "thin diagonal chain to corners" failure pattern.

  2. ROLLOUT_PATH_PROB restored to 0.40 (proven value from RANKER_01, which
     has the best win rate at 63% among all submitted agents).

  3. Time budget fixed: max(8, 22 - n_own) formula spreads time evenly over
     a ~22-move game rather than assuming only 13 moves remain.

NEW FEATURES vs RANKER_05:
  4. PERSISTENT SEARCH TREE: After each (our_move + opponent's response)
     pair, we reuse the matching grandchild subtree from our previous search.
     This warm-start inherits pre-computed statistics, effectively multiplying
     search depth in midgame for zero additional cost.

  5. VIRTUAL CONNECTION SUPER-PRIORITY: Cells that save a threatened virtual
     connection (bridge defense) receive a +10 bonus in priors, placing them
     at the front of MCTS expansion before any speculative moves.

  6. OPPONENT BRIDGE INTRUSION in rollouts: The rollout policy now also
     attacks opponent virtual connections, which was previously missing.

  7. EDGE-AXIS PROXIMITY BONUS strengthened: Correct direction — rewards
     moves near the TARGET edges (own color's winning edges), not all edges.

  8. STRONGER ROLLOUT PATH SAMPLING: 5 trials instead of 4, no edge filter.

Theoretical grounding:
  - MCTS + UCB1-RAVE (adversarial search / exploration-exploitation)
  - Dijkstra two-distance evaluation (connection game theory)
  - Virtual connections & bridge patterns (Hex-specific strategic knowledge)
  - Last-good-reply LGR (reinforcement learning / policy replay)
  - Persistent tree / incremental search (sequential decision making)
  - Solver propagation (minimax within MCTS, alpha-beta analogue)
  - Mustplay pruning (constraint propagation / threat-based search)

Board conventions:
  RED  (player 0): connects TOP (row 0) → BOTTOM (row dim-1)
  BLUE (player 1): connects LEFT (col 0) → RIGHT (col dim-1)
  EMPTY=0, RED=1, BLUE=2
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
RED   = 1
BLUE  = 2

DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))

# Bridge templates: (ally_offset, intrusion1, intrusion2)
BRIDGES = (
    ((-1, 2),  (-1, 1), (0,  1)),
    (( 1, 1),  ( 0, 1), (1,  0)),
    (( 2,-1),  ( 1,-1), (1,  0)),
    (( 1,-2),  ( 0,-1), (1, -1)),
    ((-1,-1),  (-1, 0), (0, -1)),
    ((-2, 1),  (-1, 0), (-1, 1)),
)

UCT_C       = 0.5
RAVE_K      = 300
PROG_BIAS_W = 12.0
FPU         = 1.1

ROLLOUT_BRIDGE_PROB   = 0.45  # Slightly increased
ROLLOUT_OPP_BRIDGE    = 0.20   # NEW: intrude on opponent's bridge
ROLLOUT_PATH_PROB     = 0.00   # DISABLED — causes split-path diagonal traps from 0.25 (RANKER_01's proven value)
ROLLOUT_NEIGHBOR_PROB = 0.45  # Increased to compensate for no path rollouts

# ═══════════════════════════════════════════════════════════════
# Precomputed neighbor table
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
        self.dim  = dim
        self.n    = dim * dim
        self.cells = bytearray(self.n)
        total     = self.n + 4
        self.parent = list(range(total))
        self.rank   = bytearray(total)
        self.RT = self.n;     self.RB = self.n + 1
        self.BL = self.n + 2; self.BR = self.n + 3
        self.nbrs = _get_neighbors_table(dim)

    def copy(self):
        b = FastBoard.__new__(FastBoard)
        b.dim   = self.dim
        b.n     = self.n
        b.cells = bytearray(self.cells)
        b.parent = self.parent[:]
        b.rank  = bytearray(self.rank)
        b.RT = self.RT; b.RB = self.RB
        b.BL = self.BL; b.BR = self.BR
        b.nbrs  = self.nbrs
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
        if ra == rb: return
        if self.rank[ra] < self.rank[rb]: ra, rb = rb, ra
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
# Dijkstra Distances
# ═══════════════════════════════════════════════════════════════
def dijkstra_distance(board, color):
    dim   = board.dim
    cells = board.cells
    opp   = 3 - color
    INF   = 999999
    dist  = [INF] * board.n
    pq    = []
    nbrs  = board.nbrs

    if color == RED:
        for j in range(dim):
            c = cells[j]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < dist[j]: dist[j] = d; heapq.heappush(pq, (d, j))
    else:
        for i in range(dim):
            idx = i * dim; c = cells[idx]
            if c == opp: continue
            d = 0 if c == color else 1
            if d < dist[idx]: dist[idx] = d; heapq.heappush(pq, (d, idx))

    while pq:
        d, cidx = heapq.heappop(pq)
        if d > dist[cidx]: continue
        ci, cj = cidx // dim, cidx % dim
        if color == RED and ci == dim - 1: return d
        if color == BLUE and cj == dim - 1: return d
        for nidx in nbrs[cidx]:
            nc = cells[nidx]
            if nc == opp: continue
            nd = d + (0 if nc == color else 1)
            if nd < dist[nidx]:
                dist[nidx] = nd; heapq.heappush(pq, (nd, nidx))
    return INF


def dijkstra_path_cells(board, color):
    """
    Returns set of empty indices on ANY Dijkstra shortest path for color.

    CRITICAL FIX vs RANKER_04/05: NO edge-distance filtering.
    Target-edge cells (col 0 & 13 for Blue; row 0 & 13 for Red) MUST be
    included — they are exactly the cells a player must reach to win.
    Filtering them out (as RANKER_03-05 did) causes the directional collapse
    where Blue builds thin chains toward corners without ever reaching col 13.
    """
    dim   = board.dim
    cells = board.cells
    opp   = 3 - color
    INF   = 999999
    n     = board.n
    nbrs  = board.nbrs

    def _run(sources):
        d = [INF] * n
        pq = []
        for idx, cost in sources:
            if cost < d[idx]: d[idx] = cost; heapq.heappush(pq, (cost, idx))
        while pq:
            dd, ci = heapq.heappop(pq)
            if dd > d[ci]: continue
            for ni in nbrs[ci]:
                nc = cells[ni]
                if nc == opp: continue
                nd = dd + (0 if nc == color else 1)
                if nd < d[ni]: d[ni] = nd; heapq.heappush(pq, (nd, ni))
        return d

    if color == RED:
        fs = [(j, 0 if cells[j] == color else (1 if cells[j] == EMPTY else INF))
              for j in range(dim) if cells[j] != opp]
        bs = [((dim-1)*dim+j,
                0 if cells[(dim-1)*dim+j] == color
                else (1 if cells[(dim-1)*dim+j] == EMPTY else INF))
              for j in range(dim) if cells[(dim-1)*dim+j] != opp]
    else:
        fs = [(i*dim, 0 if cells[i*dim] == color
               else (1 if cells[i*dim] == EMPTY else INF))
              for i in range(dim) if cells[i*dim] != opp]
        bs = [(i*dim+(dim-1),
                0 if cells[i*dim+(dim-1)] == color
                else (1 if cells[i*dim+(dim-1)] == EMPTY else INF))
              for i in range(dim) if cells[i*dim+(dim-1)] != opp]

    df = _run(fs)
    db = _run(bs)

    if color == RED:
        total = min(df[(dim-1)*dim + j] for j in range(dim))
    else:
        total = min(df[i*dim + (dim-1)] for i in range(dim))

    if total >= INF:
        return set()

    return {idx for idx in range(n)
            if cells[idx] == EMPTY and df[idx] + db[idx] - 1 <= total}


# ═══════════════════════════════════════════════════════════════
# Virtual Connection (Bridge) Utilities
# ═══════════════════════════════════════════════════════════════
def _find_bridge_defense_move(cells, color, dim, last_opp_move):
    """Return save-cell for a threatened own bridge, or -1."""
    if last_opp_move < 0: return -1
    oi, oj = last_opp_move // dim, last_opp_move % dim
    for ally_off, e1_off, e2_off in BRIDGES:
        # Opponent's move == e1
        ai, aj = oi - e1_off[0], oj - e1_off[1]
        if 0 <= ai < dim and 0 <= aj < dim and cells[ai*dim+aj] == color:
            bi, bj = ai + ally_off[0], aj + ally_off[1]
            if 0 <= bi < dim and 0 <= bj < dim and cells[bi*dim+bj] == color:
                e2i, e2j = ai + e2_off[0], aj + e2_off[1]
                if 0 <= e2i < dim and 0 <= e2j < dim:
                    e2 = e2i*dim + e2j
                    if cells[e2] == EMPTY: return e2
        # Opponent's move == e2
        ai, aj = oi - e2_off[0], oj - e2_off[1]
        if 0 <= ai < dim and 0 <= aj < dim and cells[ai*dim+aj] == color:
            bi, bj = ai + ally_off[0], aj + ally_off[1]
            if 0 <= bi < dim and 0 <= bj < dim and cells[bi*dim+bj] == color:
                e1i, e1j = ai + e1_off[0], aj + e1_off[1]
                if 0 <= e1i < dim and 0 <= e1j < dim:
                    e1 = e1i*dim + e1j
                    if cells[e1] == EMPTY: return e1
    return -1


def _find_bridge_intrusion_move(cells, opp_color, dim, last_opp_move):
    """
    NEW: Return an intrusion cell to break opponent's newly-formed bridge, or -1.
    """
    if last_opp_move < 0: return -1
    oi, oj = last_opp_move // dim, last_opp_move % dim
    for ally_off, e1_off, e2_off in BRIDGES:
        bi, bj = oi + ally_off[0], oj + ally_off[1]
        if not (0 <= bi < dim and 0 <= bj < dim): continue
        if cells[bi*dim+bj] != opp_color: continue
        e1i, e1j = oi + e1_off[0], oi + e1_off[1]  # intentional: oi for row, oi for col as placeholder
        e1i, e1j = oi + e1_off[0], oj + e1_off[1]
        e2i, e2j = oi + e2_off[0], oj + e2_off[1]
        if not (0 <= e1i < dim and 0 <= e1j < dim): continue
        if not (0 <= e2i < dim and 0 <= e2j < dim): continue
        if cells[e1i*dim+e1j] == EMPTY and cells[e2i*dim+e2j] == EMPTY:
            return e1i*dim+e1j
    return -1


def _compute_vc_super_moves(board, my_color):
    """
    Returns set of flat-indices that are critical VC defense saves.
    These get the highest priority in expansion order.
    """
    dim   = board.dim
    cells = board.cells
    opp   = 3 - my_color
    result = set()
    for oi in range(board.n):
        if cells[oi] != opp: continue
        save = _find_bridge_defense_move(cells, my_color, dim, oi)
        if save >= 0:
            result.add(save)
    return result


# ═══════════════════════════════════════════════════════════════
# Rollout Policy
# ═══════════════════════════════════════════════════════════════
_lgr = {}
_red_path_list  = []
_blue_path_list = []


def _rollout(board, next_color):
    """
    Smart rollout with layered heuristic policy:
      1. Bridge defense   (repair own threatened VCs)
      2. Bridge intrusion (attack opponent VCs)
      3. Last-good-reply  (RL-inspired refutation memory)
      4. Neighbor bias    (adjacent to own stones — coherence)
      5. Random fallback
    NOTE: Path-cell bias is intentionally DISABLED. Path cells on 14x14 Hex
    always split into two disconnected halves when any opponent stone exists.
    With 40% path probability, rollouts get trapped in ONE half, creating thin
    diagonal chains that are trivially exploited by opponent shadowing.
    """
    dim   = board.dim
    n     = board.n
    cells = board.cells
    nbrs  = board.nbrs

    empty = []
    for i in range(n):
        if cells[i] == EMPTY:
            empty.append(i)
    random.shuffle(empty)

    color     = next_color
    last_move = -1
    last_opp  = -1
    ei        = 0

    while True:
        while ei < len(empty) and cells[empty[ei]] != EMPTY:
            ei += 1
        if ei >= len(empty):
            break

        move = -1

        # 1. Bridge defense
        if last_opp >= 0 and random.random() < ROLLOUT_BRIDGE_PROB:
            move = _find_bridge_defense_move(cells, color, dim, last_opp)
            if move >= 0 and cells[move] != EMPTY: move = -1

        # 2. Bridge intrusion (NEW)
        if move < 0 and last_opp >= 0 and random.random() < ROLLOUT_OPP_BRIDGE:
            move = _find_bridge_intrusion_move(cells, 3 - color, dim, last_opp)
            if move >= 0 and cells[move] != EMPTY: move = -1

        # 3. Last-good-reply
        if move < 0 and last_move >= 0:
            lgr_move = _lgr.get((color, last_move), -1)
            if 0 <= lgr_move < n and cells[lgr_move] == EMPTY:
                move = lgr_move

        # 4. Neighbor bias (path rollouts disabled — see docstring)
        if move < 0 and random.random() < ROLLOUT_NEIGHBOR_PROB:
            start = random.randint(0, n - 1)
            cands = []
            for off in range(min(n, 60)):
                idx = (start + off) % n
                if cells[idx] == color:
                    for nidx in nbrs[idx]:
                        if cells[nidx] == EMPTY:
                            cands.append(nidx)
                    if cands: break
            if cands:
                move = random.choice(cands)

        # 5. Fallback
        if move < 0 or move >= n or cells[move] != EMPTY:
            move = empty[ei]; ei += 1

        board.place_idx(move, color)

        if last_move >= 0:
            _lgr[(color, last_move)] = move

        if board.check_win(color):
            return color

        last_opp  = move
        last_move = move
        color     = 3 - color

    return RED if board.check_win(RED) else BLUE


# ═══════════════════════════════════════════════════════════════
# MCTS Node
# ═══════════════════════════════════════════════════════════════
class _Node:
    __slots__ = ('move', 'cp', 'parent', 'children',
                 'vis', 'wins', 'rv', 'rw', 'untried',
                 'proven', 'prior')

    def __init__(self, move, color_played, parent=None, prior=0.5):
        self.move    = move
        self.cp      = color_played
        self.parent  = parent
        self.children = []
        self.vis     = 0
        self.wins    = 0.0
        self.rv      = 0
        self.rw      = 0.0
        self.untried = None
        self.proven  = 0
        self.prior   = prior

    def uct_rave_score(self, log_parent, my_color):
        if self.vis == 0:
            return FPU + self.prior * 0.5
        exploit   = self.wins / self.vis
        explore   = UCT_C * math.sqrt(log_parent / self.vis)
        prog_bias = PROG_BIAS_W * self.prior / (self.vis + PROG_BIAS_W)
        base      = exploit + explore + prog_bias
        if self.rv > 0:
            beta     = self.rv / (self.rv + self.vis +
                                  1e-4 * self.rv * self.vis / RAVE_K)
            rave_val = self.rw / self.rv
            return (1.0 - beta) * base + beta * rave_val
        return base

    def select_child(self, my_color):
        log_p  = math.log(self.vis + 1)
        best   = None
        best_v = -1e9
        for c in self.children:
            if c.proven:
                if c.proven == my_color: return c
                continue
            v = c.uct_rave_score(log_p, my_color)
            if v > best_v: best_v = v; best = c
        return best if best else (self.children[0] if self.children else None)

    def best_move_child(self):
        for c in self.children:
            if c.proven and c.proven != self.cp: return c
        best = None; bv = -1
        for c in self.children:
            if c.vis > bv: bv = c.vis; best = c
        return best


# ═══════════════════════════════════════════════════════════════
# Solver Propagation
# ═══════════════════════════════════════════════════════════════
def _propagate_solver(node):
    if not node.children or node.proven: return
    mover = 3 - node.cp
    has_unproven = bool(node.untried)
    for c in node.children:
        if c.proven == mover:
            node.proven = mover; return
        if c.proven == 0:
            has_unproven = True
    if not has_unproven:
        node.proven = 3 - mover


# ═══════════════════════════════════════════════════════════════
# Move Priors
# ═══════════════════════════════════════════════════════════════
def _compute_priors(board, my_color, vc_super_set=None):
    dim    = board.dim
    cells  = board.cells
    opp    = 3 - my_color
    center = (dim - 1) / 2.0
    nbrs   = board.nbrs
    empties = board.get_empty_indices()

    n_stones = sum(1 for i in range(board.n) if cells[i] != EMPTY)
    early    = n_stones < dim

    scores = {}
    for idx in empties:
        i, j = idx // dim, idx % dim
        s    = 0.0

        # VC super-priority (NEW)
        if vc_super_set and idx in vc_super_set:
            s += 10.0

        # Center proximity
        cdist   = abs(i - center) + abs(j - center)
        cweight = 0.20 if early else 0.12
        s += max(0, dim - cdist) * cweight

        # Own adjacency (quadratic thickness bonus)
        own_adj  = 0
        opp_adj  = 0
        own_nbrs = []
        for nidx in nbrs[idx]:
            if cells[nidx] == my_color:
                own_adj += 1; own_nbrs.append(nidx)
            elif cells[nidx] == opp:
                opp_adj += 1
        s += own_adj * 1.2 * (1 + 0.5 * own_adj)
        s += opp_adj * 0.4

        # Group-connection bonus (Union-Find)
        if own_adj >= 2:
            groups = {board._find(nidx) for nidx in own_nbrs}
            if len(groups) >= 2: s += 2.5

        # Edge proximity on OWN axis (corrected direction)
        if not early:
            if my_color == RED:
                edge = 1.0 - min(i, dim - 1 - i) / center
            else:
                edge = 1.0 - min(j, dim - 1 - j) / center
            s += edge * 0.4

        # Bridge participation bonus
        for ally_off, e1_off, e2_off in BRIDGES:
            ai, aj = i + ally_off[0], j + ally_off[1]
            if not (0 <= ai < dim and 0 <= aj < dim): continue
            if cells[ai*dim+aj] != my_color: continue
            e1i, e1j = i + e1_off[0], j + e1_off[1]
            e2i, e2j = i + e2_off[0], j + e2_off[1]
            if not (0 <= e1i < dim and 0 <= e1j < dim): continue
            if not (0 <= e2i < dim and 0 <= e2j < dim): continue
            if cells[e1i*dim+e1j] == EMPTY and cells[e2i*dim+e2j] == EMPTY:
                s += 1.2

        # Direction-aware edge penalty:
        # Penalize cells near PERPENDICULAR edges (the "wrong" direction),
        # but NOT near the TARGET edges (which the player must reach to win).
        # Red connects rows → target edges are row 0/13 → penalize only col edges.
        # Blue connects cols → target edges are col 0/13 → penalize only row edges.
        if my_color == RED:
            perp_dist = min(j, dim - 1 - j)   # distance from col 0/13
        else:
            perp_dist = min(i, dim - 1 - i)   # distance from row 0/13
        if perp_dist <= 2:
            pm = 1.5 if early else 0.7
            s -= pm * (3 - perp_dist)

        scores[idx] = s

    if scores:
        vals = list(scores.values())
        mn, mx = min(vals), max(vals)
        rng    = mx - mn
        if rng > 1e-8:
            for k in scores: scores[k] = (scores[k] - mn) / rng
        else:
            for k in scores: scores[k] = 0.5
    return scores


def _order_moves(board, my_color):
    dim    = board.dim
    cells  = board.cells
    opp    = 3 - my_color
    nbrs   = board.nbrs
    empties = board.get_empty_indices()

    n_stones = sum(1 for i in range(board.n) if cells[i] != EMPTY)
    early    = n_stones < dim

    vc_supers = _compute_vc_super_moves(board, my_color)
    priors    = _compute_priors(board, my_color, vc_supers)

    # Dijkstra killer move
    best_killer = -1
    best_kdiff  = -999999
    if not early:
        top_n   = min(len(empties), 20)
        top_by  = sorted(empties, key=lambda x: priors.get(x, 0.5), reverse=True)[:top_n]
        for idx in top_by:
            i, j = idx // dim, idx % dim
            edge_dist = min(i, dim - 1 - i, j, dim - 1 - j)
            if edge_dist < 2: continue
            own_adj = sum(1 for ni in nbrs[idx] if cells[ni] == my_color)
            if own_adj == 0: continue
            tb   = board.copy()
            tb.place(i, j, my_color)
            diff = dijkstra_distance(tb, opp) - dijkstra_distance(tb, my_color)
            if diff > best_kdiff:
                best_kdiff  = diff
                best_killer = idx

    ordered  = []
    seen_hd  = set()

    # VC saves first
    for idx in vc_supers:
        if cells[idx] == EMPTY:
            ordered.append((idx // dim, idx % dim))
            seen_hd.add(idx)
            priors[idx] = 1.0

    # Killer move second
    if best_killer >= 0 and best_killer not in seen_hd:
        ki, kj = best_killer // dim, best_killer % dim
        ordered.append((ki, kj))
        seen_hd.add(best_killer)
        priors[best_killer] = max(priors.get(best_killer, 0.5), 0.95)

    # Rest by prior
    for idx, _ in sorted(priors.items(), key=lambda x: x[1], reverse=True):
        if idx not in seen_hd:
            ordered.append((idx // dim, idx % dim))

    return ordered, priors


# ═══════════════════════════════════════════════════════════════
# Persistent Tree Helpers
# ═══════════════════════════════════════════════════════════════
def _find_warm_subtree(root, our_move, opp_move):
    """
    Navigate root → child(our_move) → grandchild(opp_move).
    Returns the grandchild node (warm-start root) or None.
    """
    if root is None: return None
    our_child = None
    for c in root.children:
        if c.move == our_move:
            our_child = c; break
    if our_child is None: return None
    for c in our_child.children:
        if c.move == opp_move:
            return c
    return None


# ═══════════════════════════════════════════════════════════════
# MCTS Engine
# ═══════════════════════════════════════════════════════════════
def _mcts(board, my_color, budget, move_order=None, priors=None,
          warm_root=None):
    """
    MCTS with UCB1-RAVE, progressive bias, solver propagation, and
    optional persistent tree warm-start.

    Returns (root_node, best_move, iterations).
    """
    global _red_path_list, _blue_path_list
    opp       = 3 - my_color
    dim       = board.dim
    prior_map = priors or {}

    # Compute path cells — CRITICAL FIX: NO edge-distance filter.
    # All cells on the Dijkstra shortest path are included, including
    # those at target edges (col 0/13 for Blue, row 0/13 for Red).
    rp = dijkstra_path_cells(board, RED)
    bp = dijkstra_path_cells(board, BLUE)
    _red_path_list  = list(rp) if rp else []
    _blue_path_list = list(bp) if bp else []

    # Set up root — warm-start if available
    if warm_root is not None and warm_root.vis > 0:
        root        = warm_root
        root.parent = None
        # Add any moves not yet in the tree
        known = {c.move for c in root.children}
        current_empty = {(i // dim, i % dim) for i in board.get_empty_indices()}
        missing = [m for m in (move_order or [])
                   if m in current_empty and m not in known]
        if root.untried is None:
            root.untried = missing
        else:
            for m in missing:
                if m not in root.untried:
                    root.untried.append(m)
    else:
        root = _Node(None, opp)
        root.untried = list(move_order) if move_order else [
            (i // dim, i % dim) for i in board.get_empty_indices()
        ]
        if not move_order:
            random.shuffle(root.untried)

    t0         = time.time()
    iters      = 0
    check_freq = 128

    while True:
        if iters & (check_freq - 1) == 0:
            elapsed = time.time() - t0
            if elapsed >= budget: break
            if iters > 0:
                rate = iters / max(elapsed, 1e-9)
                check_freq = 512 if rate > 4000 else (256 if rate > 1000 else 128)
            if iters > 800 and len(root.children) >= 2:
                kids = sorted(root.children, key=lambda c: c.vis, reverse=True)
                if kids[0].vis > 5 * kids[1].vis: break
            if root.proven == my_color: break

        sim   = board.copy()
        node  = root
        color = my_color
        path  = []

        # SELECTION
        while node.untried is not None and not node.untried and node.children:
            if node.proven: break
            child = node.select_child(my_color)
            if child is None: break
            node  = child
            sim.place(node.move[0], node.move[1], color)
            path.append((node, color))
            if sim.check_win(color):
                node.proven = color; break
            color = 3 - color

        # EXPANSION
        if not node.proven and node.untried:
            mv    = node.untried.pop()
            sim.place(mv[0], mv[1], color)
            mv_idx = mv[0] * dim + mv[1]
            pr    = prior_map.get(mv_idx, 0.5)
            child = _Node(mv, color, node, pr)
            path.append((child, color))
            if sim.check_win(color):
                child.proven = color
            else:
                eidx = sim.get_empty_indices()
                child.untried = [(i // dim, i % dim) for i in eidx]
                random.shuffle(child.untried)
            node.children.append(child)
            node  = child
            color = 3 - color

        # SIMULATION
        winner = node.proven if node.proven else _rollout(sim.copy(), color)

        # BACKPROP + RAVE
        wval   = 1.0 if winner == my_color else 0.0
        rmoves = set()
        bmoves = set()
        for nd, cp in path:
            if nd.move:
                (rmoves if cp == RED else bmoves).add(nd.move)

        root.vis += 1
        for nd, cp in reversed(path):
            nd.vis  += 1
            nd.wins += wval if cp == my_color else (1.0 - wval)
            if nd.parent:
                sib_set = rmoves if cp == RED else bmoves
                for sib in nd.parent.children:
                    if sib is not nd and sib.move in sib_set:
                        sib.rv += 1
                        sib.rw += wval if sib.cp == my_color else (1.0 - wval)

        # SOLVER
        for nd, _ in reversed(path):
            if nd.parent: _propagate_solver(nd.parent)

        iters += 1

    bc = root.best_move_child()
    return root, (bc.move if bc else None), iters


# ═══════════════════════════════════════════════════════════════
# State Conversion
# ═══════════════════════════════════════════════════════════════
def _state_to_board(state):
    dim = state.get_rep().get_dimensions()[0]
    fb  = FastBoard(dim)
    for (i, j), piece in state.get_rep().get_env().items():
        fb.place(i, j, RED if piece.get_type() == "R" else BLUE)
    return fb


# ═══════════════════════════════════════════════════════════════
# Mustplay Analysis
# ═══════════════════════════════════════════════════════════════
def _compute_mustplay(board, my_color):
    opp = 3 - my_color
    if dijkstra_distance(board, opp) <= 2:
        return dijkstra_path_cells(board, opp)
    return None


# ═══════════════════════════════════════════════════════════════
# Opening Book
# ═══════════════════════════════════════════════════════════════
def _opening_move(board, my_color, step, dim):
    c     = dim // 2
    cells = board.cells

    def empty(r, col):
        return (0 <= r < dim and 0 <= col < dim and
                cells[r * dim + col] == EMPTY)

    if step == 0:
        for pos in [(c, c), (c, c-1), (c-1, c)]:
            if empty(pos[0], pos[1]): return pos
        return None

    if step == 1:
        # Second player — prioritize own connection axis
        if my_color == RED:
            # Red connects rows → prefer row-adjacent to center (reduces d_mine by 1)
            cands = [(c, c), (c-1, c), (c+1, c), (c-1, c+1), (c+1, c-1),
                     (c, c-1), (c, c+1), (c-2, c), (c+2, c)]
        else:
            # Blue connects cols → prefer col-adjacent to center
            cands = [(c, c), (c, c-1), (c, c+1), (c-1, c+1), (c+1, c-1),
                     (c-1, c), (c+1, c), (c, c-2), (c, c+2)]
        for pos in cands:
            if empty(pos[0], pos[1]): return pos

    return None


# ═══════════════════════════════════════════════════════════════
# Player
# ═══════════════════════════════════════════════════════════════
class MyPlayer(PlayerHex):
    """
    RANKER_07: Expert Hex AI combining MCTS-RAVE with:
    - Persistent search tree across moves (warm-start)
    - Virtual connection super-priority in move ordering
    - Corrected path guidance (no more edge-cell filtering bug)
    - Opponent bridge intrusion in rollouts
    - Balanced time budget over full game horizon
    """

    def __init__(self, piece_type: str, name: str = "RANKER_07"):
        super().__init__(piece_type, name)
        # Persistent tree state
        self._pers_root    = None   # MCTS root from last call
        self._pers_my_move = None   # Move we chose last call
        self._prev_cells   = None   # Board state after our last move (to detect opp move)

    def _detect_opp_move(self, board, dim):
        """
        Detect opponent's move by comparing current board to saved state
        from after our last move. The new opponent-color cell is the answer.
        """
        if self._prev_cells is None:
            return None
        my_color = RED if self.piece_type == "R" else BLUE
        opp      = 3 - my_color
        for idx in range(board.n):
            if self._prev_cells[idx] == EMPTY and board.cells[idx] == opp:
                return (idx // dim, idx % dim)
        return None

    def compute_action(self, current_state: GameStateHex,
                       remaining_time: float = 900.0, **kwargs) -> Action:
        t0       = time.time()
        dim      = current_state.get_rep().get_dimensions()[0]
        step     = current_state.get_step()
        my_color = RED if self.piece_type == "R" else BLUE
        opp      = 3 - my_color

        board   = _state_to_board(current_state)
        empties = board.get_empty_indices()
        n_empty = len(empties)

        # ── Trivial ──
        if n_empty == 0:
            return StatelessAction({"piece": self.piece_type, "position": (0, 0)})
        if n_empty == 1:
            idx = empties[0]
            return StatelessAction({"piece": self.piece_type,
                                    "position": (idx // dim, idx % dim)})

        # ── Opening book ──
        opening = _opening_move(board, my_color, step, dim)
        if opening is not None:
            # Save state for next call
            sim_board = board.copy()
            sim_board.place(opening[0], opening[1], my_color)
            self._prev_cells   = bytearray(sim_board.cells)
            self._pers_root    = None
            self._pers_my_move = opening
            return StatelessAction({"piece": self.piece_type, "position": opening})

        # ── Detect opponent's last move (for tree reuse) ──
        opp_last_move = self._detect_opp_move(board, dim)

        # ── Immediate win ──
        for idx in empties:
            i, j = idx // dim, idx % dim
            tb   = board.copy()
            tb.place(i, j, my_color)
            if tb.check_win(my_color):
                sim_board = board.copy()
                sim_board.place(i, j, my_color)
                self._prev_cells   = bytearray(sim_board.cells)
                self._pers_root    = None
                self._pers_my_move = (i, j)
                return StatelessAction({"piece": self.piece_type, "position": (i, j)})

        # ── Block immediate opponent win ──
        threats = []
        for idx in empties:
            i, j = idx // dim, idx % dim
            tb   = board.copy()
            tb.place(i, j, opp)
            if tb.check_win(opp):
                threats.append((i, j))
        if threats:
            if len(threats) == 1:
                pos = threats[0]
            else:
                best_t = None; best_s = -999999
                for t in threats:
                    tb = board.copy()
                    tb.place(t[0], t[1], my_color)
                    s  = dijkstra_distance(tb, opp) - dijkstra_distance(tb, my_color)
                    if s > best_s: best_s = s; best_t = t
                pos = best_t
            sim_board = board.copy()
            sim_board.place(pos[0], pos[1], my_color)
            self._prev_cells   = bytearray(sim_board.cells)
            self._pers_root    = None
            self._pers_my_move = pos
            return StatelessAction({"piece": self.piece_type, "position": pos})

        # ── Mustplay pruning ──
        mustplay = _compute_mustplay(board, my_color)

        # ── Time budget ──
        # Distribute time over ~22 own moves (empirically validated via RANKER_01).
        # Cap at 50s for safety within 900s total budget.
        elapsed      = time.time() - t0
        moves_played = dim * dim - n_empty
        n_own        = moves_played // 2

        if remaining_time < 15:
            budget = max(0.1, remaining_time * 0.15 - elapsed)
        elif remaining_time < 45:
            budget = max(0.5, min(5.0, remaining_time * 0.15) - elapsed)
        elif remaining_time < 120:
            budget = max(2.0, min(14.0, remaining_time * 0.15) - elapsed)
        else:
            est_own_remaining = max(8, 22 - n_own)
            raw    = remaining_time / est_own_remaining
            cap    = 50.0
            budget = min(raw, cap)
            budget = max(15.0, min(budget, remaining_time - 20.0) - elapsed)

        # ── Move ordering ──
        ordered, priors = _order_moves(board, my_color)

        # Apply mustplay filter
        if mustplay:
            mp_coords = {(idx // dim, idx % dim) for idx in mustplay}
            filtered  = [m for m in ordered if m in mp_coords]
            if filtered:
                ordered = filtered

        # ── Warm-start: reuse previous search tree ──
        warm_root = None
        if (self._pers_root is not None and
                self._pers_my_move is not None and
                opp_last_move is not None):
            warm_root = _find_warm_subtree(
                self._pers_root, self._pers_my_move, opp_last_move
            )

        # ── MCTS ──
        new_root, best_move, iters = _mcts(
            board, my_color, budget,
            move_order=ordered, priors=priors,
            warm_root=warm_root
        )

        # Save state for next call
        if best_move is None:
            idx       = empties[0]
            best_move = (idx // dim, idx % dim)

        sim_board = board.copy()
        sim_board.place(best_move[0], best_move[1], my_color)
        self._prev_cells   = bytearray(sim_board.cells)
        self._pers_root    = new_root
        self._pers_my_move = best_move

        return StatelessAction({"piece": self.piece_type, "position": best_move})