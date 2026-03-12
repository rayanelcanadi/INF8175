import math
import time
import random
import heapq

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction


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

EARLY_THRESHOLD = 70
ENDGAME_THRESHOLD = 26
MCTS_SHORTLIST = 8

_neighbor_cache = {}
_lgr = {}
_red_path_list = []
_blue_path_list = []


def _get_neighbors_table(dim):
    table = _neighbor_cache.get(dim)
    if table is not None:
        return table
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


class FastBoard:
    __slots__ = ("dim", "cells", "parent", "rank", "n", "nbrs", "RT", "RB", "BL", "BR")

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
        b.RT = self.RT
        b.RB = self.RB
        b.BL = self.BL
        b.BR = self.BR
        b.nbrs = self.nbrs
        return b

    def _find(self, x):
        r = x
        parent = self.parent
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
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
        self.cells[idx] = color
        for nidx in self.nbrs[idx]:
            if self.cells[nidx] == color:
                self._union(idx, nidx)
        i, j = divmod(idx, self.dim)
        if color == RED:
            if i == 0:
                self._union(idx, self.RT)
            if i == self.dim - 1:
                self._union(idx, self.RB)
        else:
            if j == 0:
                self._union(idx, self.BL)
            if j == self.dim - 1:
                self._union(idx, self.BR)

    def place(self, i, j, color):
        self.place_idx(i * self.dim + j, color)

    def check_win(self, color):
        if color == RED:
            return self._find(self.RT) == self._find(self.RB)
        return self._find(self.BL) == self._find(self.BR)

    def get_empty_indices(self):
        return [i for i in range(self.n) if self.cells[i] == EMPTY]


def dijkstra_distance(board, color):
    dim = board.dim
    cells = board.cells
    opp = 3 - color
    inf = 999999
    dist = [inf] * board.n
    pq = []

    if color == RED:
        for j in range(dim):
            idx = j
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            dist[idx] = d
            heapq.heappush(pq, (d, idx))
    else:
        for i in range(dim):
            idx = i * dim
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            dist[idx] = d
            heapq.heappush(pq, (d, idx))

    while pq:
        d, idx = heapq.heappop(pq)
        if d > dist[idx]:
            continue
        i, j = divmod(idx, dim)
        if color == RED and i == dim - 1:
            return d
        if color == BLUE and j == dim - 1:
            return d
        for nidx in board.nbrs[idx]:
            nc = cells[nidx]
            if nc == opp:
                continue
            nd = d + (0 if nc == color else 1)
            if nd < dist[nidx]:
                dist[nidx] = nd
                heapq.heappush(pq, (nd, nidx))
    return inf


def dijkstra_path_cells(board, color):
    dim = board.dim
    cells = board.cells
    opp = 3 - color
    inf = 999999
    n = board.n

    df = [inf] * n
    pq = []
    if color == RED:
        for j in range(dim):
            idx = j
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            df[idx] = d
            heapq.heappush(pq, (d, idx))
    else:
        for i in range(dim):
            idx = i * dim
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            df[idx] = d
            heapq.heappush(pq, (d, idx))
    while pq:
        d, idx = heapq.heappop(pq)
        if d > df[idx]:
            continue
        for nidx in board.nbrs[idx]:
            nc = cells[nidx]
            if nc == opp:
                continue
            nd = d + (0 if nc == color else 1)
            if nd < df[nidx]:
                df[nidx] = nd
                heapq.heappush(pq, (nd, nidx))

    db = [inf] * n
    pq = []
    if color == RED:
        for j in range(dim):
            idx = (dim - 1) * dim + j
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            db[idx] = d
            heapq.heappush(pq, (d, idx))
    else:
        for i in range(dim):
            idx = i * dim + (dim - 1)
            c = cells[idx]
            if c == opp:
                continue
            d = 0 if c == color else 1
            db[idx] = d
            heapq.heappush(pq, (d, idx))
    while pq:
        d, idx = heapq.heappop(pq)
        if d > db[idx]:
            continue
        for nidx in board.nbrs[idx]:
            nc = cells[nidx]
            if nc == opp:
                continue
            nd = d + (0 if nc == color else 1)
            if nd < db[nidx]:
                db[nidx] = nd
                heapq.heappush(pq, (nd, nidx))

    total = inf
    if color == RED:
        for j in range(dim):
            total = min(total, df[(dim - 1) * dim + j])
    else:
        for i in range(dim):
            total = min(total, df[i * dim + (dim - 1)])

    if total >= inf:
        return set()

    result = set()
    for idx in range(n):
        if cells[idx] == EMPTY and df[idx] + db[idx] - 1 <= total:
            result.add(idx)
    return result


def _find_bridge_defense_move(cells, color, dim, last_opp_move):
    if last_opp_move < 0:
        return -1
    oi, oj = divmod(last_opp_move, dim)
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


def _rollout(board, next_color):
    global _red_path_list, _blue_path_list
    dim = board.dim
    n = board.n
    cells = board.cells
    nbrs = board.nbrs
    empty = [idx for idx in range(n) if cells[idx] == EMPTY]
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
            if plen:
                for _ in range(4):
                    idx = plist[random.randint(0, plen - 1)]
                    if cells[idx] == EMPTY:
                        move = idx
                        break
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
        if move < 0 or move >= n or cells[move] != EMPTY:
            move = empty[ei]
            ei += 1
        board.place_idx(move, color)
        if last_move >= 0:
            _lgr[(color, last_move)] = move
        if board.check_win(color):
            return color
        last_opp = move
        last_move = move
        color = 3 - color

    return RED if board.check_win(RED) else BLUE


class _Node:
    __slots__ = ("move", "cp", "parent", "children", "vis", "wins", "rv", "rw", "untried", "proven", "prior")

    def __init__(self, move, color_played, parent=None, prior=0.5):
        self.move = move
        self.cp = color_played
        self.parent = parent
        self.children = []
        self.vis = 0
        self.wins = 0.0
        self.rv = 0
        self.rw = 0.0
        self.untried = None
        self.proven = 0
        self.prior = prior

    def uct_rave_score(self, log_parent, my_color):
        if self.vis == 0:
            return FPU + self.prior * 0.5
        exploit = self.wins / self.vis
        explore = UCT_C * math.sqrt(log_parent / self.vis)
        prog_bias = PROG_BIAS_W * self.prior / (self.vis + PROG_BIAS_W)
        base = exploit + explore + prog_bias
        if self.rv > 0:
            beta = self.rv / (self.rv + self.vis + 1e-4 * self.rv * self.vis / RAVE_K)
            rave_val = self.rw / self.rv
            return (1.0 - beta) * base + beta * rave_val
        return base

    def select_child(self, my_color):
        log_p = math.log(self.vis + 1)
        best = None
        best_v = -1e18
        for c in self.children:
            if c.proven:
                if c.proven == my_color:
                    return c
                continue
            v = c.uct_rave_score(log_p, my_color)
            if v > best_v:
                best_v = v
                best = c
        return best if best is not None else (self.children[0] if self.children else None)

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


def _compute_priors(board, my_color):
    dim = board.dim
    center = (dim - 1) / 2.0
    cells = board.cells
    opp = 3 - my_color
    scores = {}
    for idx in board.get_empty_indices():
        i, j = divmod(idx, dim)
        s = 0.0
        cdist = abs(i - center) + abs(j - center)
        s += max(0, dim - cdist) * 0.12
        own_adj = 0
        opp_adj = 0
        for nidx in board.nbrs[idx]:
            if cells[nidx] == my_color:
                own_adj += 1
            elif cells[nidx] == opp:
                opp_adj += 1
        s += own_adj * 1.0 + opp_adj * 0.4
        if my_color == RED:
            edge = 1.0 - min(i, dim - 1 - i) / center
        else:
            edge = 1.0 - min(j, dim - 1 - j) / center
        s += edge * 0.3
        for ally_off, e1_off, e2_off in BRIDGES:
            ai, aj = i + ally_off[0], j + ally_off[1]
            if not (0 <= ai < dim and 0 <= aj < dim):
                continue
            aidx = ai * dim + aj
            if cells[aidx] != my_color:
                continue
            e1i, e1j = i + e1_off[0], j + e1_off[1]
            e2i, e2j = i + e2_off[0], j + e2_off[1]
            if 0 <= e1i < dim and 0 <= e1j < dim and 0 <= e2i < dim and 0 <= e2j < dim:
                if cells[e1i * dim + e1j] == EMPTY and cells[e2i * dim + e2j] == EMPTY:
                    s += 0.8
        scores[idx] = s
    if scores:
        vals = list(scores.values())
        mn, mx = min(vals), max(vals)
        rng = mx - mn
        if rng > 1e-8:
            for k in list(scores.keys()):
                scores[k] = (scores[k] - mn) / rng
        else:
            for k in list(scores.keys()):
                scores[k] = 0.5
    return scores


def _order_moves(board, my_color):
    priors = _compute_priors(board, my_color)
    empties = board.get_empty_indices()
    opp = 3 - my_color
    top_n = min(len(empties), 20)
    top_by_prior = sorted(empties, key=lambda idx: priors.get(idx, 0.5), reverse=True)[:top_n]
    best_killer_idx = -1
    best_killer_score = -1e18
    for idx in top_by_prior:
        i, j = divmod(idx, board.dim)
        tb = board.copy()
        tb.place(i, j, my_color)
        diff = dijkstra_distance(tb, opp) - dijkstra_distance(tb, my_color)
        if diff > best_killer_score:
            best_killer_score = diff
            best_killer_idx = idx
    moves = []
    if best_killer_idx >= 0:
        moves.append(divmod(best_killer_idx, board.dim))
        priors[best_killer_idx] = 1.0
    for idx, _ in sorted(priors.items(), key=lambda x: x[1], reverse=True):
        mv = divmod(idx, board.dim)
        if mv not in moves[:1]:
            moves.append(mv)
    return moves, priors


def _mcts(board, my_color, budget, move_order=None, priors=None):
    global _red_path_list, _blue_path_list
    opp = 3 - my_color
    dim = board.dim
    prior_map = priors or {}
    _red_path_list = list(dijkstra_path_cells(board, RED))
    _blue_path_list = list(dijkstra_path_cells(board, BLUE))

    root = _Node(None, opp)
    root.untried = list(move_order) if move_order else [divmod(idx, dim) for idx in board.get_empty_indices()]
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
            pr = prior_map.get(mv[0] * dim + mv[1], 0.5)
            child = _Node(mv, color, node, pr)
            path.append((child, color))
            if sim.check_win(color):
                child.proven = color
            else:
                child.untried = [divmod(idx, dim) for idx in sim.get_empty_indices()]
                random.shuffle(child.untried)
            node.children.append(child)
            node = child
            color = 3 - color

        winner = node.proven if node.proven else _rollout(sim.copy(), color)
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


def _state_to_board(state):
    dim = state.get_rep().get_dimensions()[0]
    fb = FastBoard(dim)
    for (i, j), piece in state.get_rep().get_env().items():
        try:
            pt = piece.get_type()
        except Exception:
            pt = piece.piece_type
        fb.place(i, j, RED if pt == "R" else BLUE)
    return fb


def _compute_mustplay(board, my_color):
    opp = 3 - my_color
    opp_dist = dijkstra_distance(board, opp)
    if opp_dist <= 2:
        return dijkstra_path_cells(board, opp)
    return None


def _opening_move(board, my_color, step, dim):
    c = dim // 2
    cells = board.cells
    if step == 0:
        return (c, c)
    if step == 1:
        if my_color == RED:
            cands = [(c, c), (c - 1, c), (c + 1, c), (c - 1, c + 1), (c + 1, c - 1), (c, c - 1), (c, c + 1)]
        else:
            cands = [(c, c), (c, c - 1), (c, c + 1), (c - 1, c + 1), (c + 1, c - 1), (c - 1, c), (c + 1, c)]
        for i, j in cands:
            if 0 <= i < dim and 0 <= j < dim and cells[i * dim + j] == EMPTY:
                return (i, j)
    return None


class MyPlayer(PlayerHex):
    def __init__(self, piece_type: str, name: str = "HybridHex", *args) -> None:
        super().__init__(piece_type, name, *args)
        self._rng = random.Random(0)
        self._tt = {}
        self._tt_max = 80_000
        self._zobrist = None
        self._max_k = 24

    def compute_action(self, current_state: GameStateHex, remaining_time: float = 15 * 60, **kwargs) -> Action:
        start = time.perf_counter()
        board = _state_to_board(current_state)
        dim = board.dim
        my_color = RED if self.piece_type == "R" else BLUE
        empties = board.get_empty_indices()
        n_empty = len(empties)
        step = current_state.get_step() if hasattr(current_state, "get_step") else dim * dim - n_empty

        if n_empty == 0:
            return StatelessAction({"piece": self.piece_type, "position": (0, 0)})
        if n_empty == 1:
            return StatelessAction({"piece": self.piece_type, "position": divmod(empties[0], dim)})

        opening = _opening_move(board, my_color, step, dim)
        if opening is not None:
            return StatelessAction({"piece": self.piece_type, "position": opening})

        win_now = self._immediate_win_action(current_state)
        if win_now is not None:
            return win_now

        block_now = self._immediate_block_action(current_state)
        if block_now is not None:
            return block_now

        mustplay = _compute_mustplay(board, my_color)
        elapsed = time.perf_counter() - start

        if n_empty <= ENDGAME_THRESHOLD or (mustplay and len(mustplay) <= 10):
            think_time = self._alloc_hybrid_time(current_state, remaining_time, late=True)
            deadline = start + max(0.04, think_time - 0.01)
            action = self._alphabeta_root(current_state, deadline, mustplay)
            if action is not None:
                return action

        budget = max(0.05, self._alloc_hybrid_time(current_state, remaining_time, late=False) - elapsed)
        ordered, priors = _order_moves(board, my_color)
        if mustplay:
            mp_coords = {divmod(idx, dim) for idx in mustplay}
            filtered = [mv for mv in ordered if mv in mp_coords]
            if filtered:
                ordered = filtered

        if n_empty <= EARLY_THRESHOLD and remaining_time > 2.0:
            shortlist = ordered[:MCTS_SHORTLIST]
            think_time = self._alloc_hybrid_time(current_state, remaining_time, late=True)
            deadline = time.perf_counter() + max(0.04, think_time - 0.01)
            action = self._alphabeta_root(current_state, deadline, mustplay, preferred_positions=set(shortlist))
            if action is not None:
                return action

        best_move, _ = _mcts(board, my_color, budget, ordered, priors)
        if best_move is None:
            best_move = divmod(empties[0], dim)
        return StatelessAction({"piece": self.piece_type, "position": best_move})

    def _alloc_hybrid_time(self, state: GameStateHex, remaining_time: float, late: bool) -> float:
        empties = sum(1 for _ in state.rep.get_empty())
        moves_left = max(1, empties // 2)
        base = remaining_time / moves_left
        if late:
            if empties > 80:
                t = min(0.90, base * 1.0)
            elif empties > 30:
                t = min(1.60, base * 1.25)
            else:
                t = min(2.70, base * 1.45)
        else:
            if empties > 120:
                t = min(0.55, base * 0.85)
            elif empties > 70:
                t = min(0.90, base * 1.0)
            else:
                t = min(1.15, base * 1.05)
        return max(0.06, min(t, remaining_time))

    def _alphabeta_root(self, state: GameStateHex, deadline: float, mustplay=None, preferred_positions=None):
        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return None
        actions = self._order_actions_hybrid(state, actions, mustplay, preferred_positions)
        if not actions:
            return None

        best_action = actions[0]
        best_value = -math.inf
        depth = 1
        while time.perf_counter() < deadline:
            local_best_a = best_action
            local_best_v = -math.inf
            alpha = -math.inf
            beta = math.inf
            k = self._k_for_state(state)
            completed = True
            for a in actions[:k]:
                if time.perf_counter() >= deadline:
                    completed = False
                    break
                nxt = self._next_state(a)
                if nxt is None:
                    continue
                v = self._min_value(nxt, depth - 1, alpha, beta, deadline)
                if v > local_best_v:
                    local_best_v = v
                    local_best_a = a
                alpha = max(alpha, local_best_v)
            if completed and time.perf_counter() < deadline:
                best_action = local_best_a
                best_value = local_best_v
                depth += 1
            else:
                break
        return best_action

    def _max_value(self, state: GameStateHex, depth: int, alpha: float, beta: float, deadline: float) -> float:
        if time.perf_counter() >= deadline or depth == 0 or state.is_done():
            return self._evaluate(state)
        cached = self._tt_get(state, depth)
        if cached is not None:
            return cached
        actions = self._order_actions_hybrid(state, list(state.get_possible_stateful_actions()))
        v = -math.inf
        for a in actions[: self._k_for_state(state)]:
            if time.perf_counter() >= deadline:
                break
            nxt = self._next_state(a)
            if nxt is None:
                continue
            v = max(v, self._min_value(nxt, depth - 1, alpha, beta, deadline))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        self._tt_put(state, depth, v)
        return v

    def _min_value(self, state: GameStateHex, depth: int, alpha: float, beta: float, deadline: float) -> float:
        if time.perf_counter() >= deadline or depth == 0 or state.is_done():
            return self._evaluate(state)
        cached = self._tt_get(state, depth)
        if cached is not None:
            return cached
        actions = self._order_actions_hybrid(state, list(state.get_possible_stateful_actions()))
        v = math.inf
        for a in actions[: self._k_for_state(state)]:
            if time.perf_counter() >= deadline:
                break
            nxt = self._next_state(a)
            if nxt is None:
                continue
            v = min(v, self._max_value(nxt, depth - 1, alpha, beta, deadline))
            if v <= alpha:
                return v
            beta = min(beta, v)
        self._tt_put(state, depth, v)
        return v

    def _evaluate(self, state: GameStateHex) -> float:
        my = self.piece_type
        opp = "B" if my == "R" else "R"
        my_d = self._dijkstra_distance_state(state, my)
        opp_d = self._dijkstra_distance_state(state, opp)
        if my_d == 0:
            return 10000.0
        if opp_d == 0:
            return -10000.0
        score = (opp_d - my_d) * 12.0
        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        score += self._center_bias(state, cx, cy, my, opp)
        return score

    def _center_bias(self, state: GameStateHex, cx: float, cy: float, my: str, opp: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        ci, cj = int(round(cx)), int(round(cy))
        b = 0.0
        for i in range(max(0, ci - 1), min(dim0, ci + 2)):
            for j in range(max(0, cj - 1), min(dim1, cj + 2)):
                p = env.get((i, j))
                if p is None:
                    continue
                if p.piece_type == my:
                    b += 0.2
                elif p.piece_type == opp:
                    b -= 0.2
        return b

    def _order_actions_hybrid(self, state: GameStateHex, actions, mustplay=None, preferred_positions=None):
        if not actions:
            return []
        my = self.piece_type
        opp = "B" if my == "R" else "R"
        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        env = state.rep.env
        my_path = self._shortest_path_cells(state, my)
        opp_path = self._shortest_path_cells(state, opp)
        board = _state_to_board(state)
        my_color = RED if my == "R" else BLUE
        priors = _compute_priors(board, my_color)
        mustplay_pos = {divmod(idx, board.dim) for idx in mustplay} if mustplay else None

        candidates = set()
        for c in my_path:
            if env.get(c) is None:
                candidates.add(c)
        for c in opp_path:
            if env.get(c) is None:
                candidates.add(c)
        for i, j in list(candidates) + my_path + opp_path:
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    candidates.add((ni, nj))
        if len(candidates) < 12:
            for (i, j), piece in env.items():
                if piece is not None and piece.piece_type == my:
                    for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                        if n_type == "EMPTY":
                            candidates.add((ni, nj))
        filtered = [pos_to_action[p] for p in candidates if p in pos_to_action]
        if not filtered:
            filtered = actions[:]
        if mustplay_pos:
            subset = [a for a in filtered if self._action_position(a) in mustplay_pos]
            if subset:
                filtered = subset
        if preferred_positions:
            pref = [a for a in filtered if self._action_position(a) in preferred_positions]
            if pref:
                filtered = pref

        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        opp_path_set = set(opp_path)
        my_path_set = set(my_path)

        def pri(a: Action) -> float:
            pos = self._action_position(a)
            if pos is None:
                return 1e18
            i, j = pos
            idx = i * dim0 + j
            center = abs(i - cx) + abs(j - cy)
            bonus = 0.0
            if pos in opp_path_set:
                bonus -= 3.0
            if pos in my_path_set:
                bonus -= 2.0
            if mustplay_pos and pos in mustplay_pos:
                bonus -= 4.0
            if preferred_positions and pos in preferred_positions:
                bonus -= 1.5
            neigh_my = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == my:
                    neigh_my += 1
            prior_bonus = -2.0 * priors.get(idx, 0.5)
            return center - 0.8 * neigh_my + bonus + prior_bonus

        return sorted(filtered, key=pri)

    def _k_for_state(self, state: GameStateHex) -> int:
        empties = sum(1 for _ in state.rep.get_empty())
        if empties > 150:
            return min(self._max_k, 18)
        if empties > 80:
            return min(self._max_k, 22)
        return min(self._max_k, 26)

    def _dijkstra_distance_state(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        inf = 10 ** 9
        dist = [[inf for _ in range(dim1)] for _ in range(dim0)]
        pq = []
        objectives = set()
        if piece == "R":
            for j in range(dim1):
                objectives.add((dim0 - 1, j))
                p = env.get((0, j))
                if p is None:
                    dist[0][j] = 1
                elif p.piece_type == "R":
                    dist[0][j] = 0
                else:
                    continue
                heapq.heappush(pq, (dist[0][j], (0, j)))
        else:
            for i in range(dim0):
                objectives.add((i, dim1 - 1))
                p = env.get((i, 0))
                if p is None:
                    dist[i][0] = 1
                elif p.piece_type == "B":
                    dist[i][0] = 0
                else:
                    continue
                heapq.heappush(pq, (dist[i][0], (i, 0)))
        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d != dist[i][j]:
                continue
            if (i, j) in objectives:
                return float(d)
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    nd = d + 1
                elif n_type == piece:
                    nd = d
                else:
                    continue
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    heapq.heappush(pq, (nd, (ni, nj)))
        return 999.0

    def _shortest_path_cells(self, state: GameStateHex, piece: str):
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        inf = 10 ** 9
        dist = [[inf for _ in range(dim1)] for _ in range(dim0)]
        pred = [[None for _ in range(dim1)] for _ in range(dim0)]
        pq = []
        objectives = set()
        if piece == "R":
            for j in range(dim1):
                objectives.add((dim0 - 1, j))
                p = env.get((0, j))
                if p is None:
                    dist[0][j] = 1
                elif p.piece_type == "R":
                    dist[0][j] = 0
                else:
                    continue
                heapq.heappush(pq, (dist[0][j], (0, j)))
        else:
            for i in range(dim0):
                objectives.add((i, dim1 - 1))
                p = env.get((i, 0))
                if p is None:
                    dist[i][0] = 1
                elif p.piece_type == "B":
                    dist[i][0] = 0
                else:
                    continue
                heapq.heappush(pq, (dist[i][0], (i, 0)))
        end = None
        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d != dist[i][j]:
                continue
            if (i, j) in objectives:
                end = (i, j)
                break
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    nd = d + 1
                elif n_type == piece:
                    nd = d
                else:
                    continue
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    pred[ni][nj] = (i, j)
                    heapq.heappush(pq, (nd, (ni, nj)))
        if end is None:
            return []
        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            ci, cj = cur
            cur = pred[ci][cj]
        return path

    def _init_zobrist(self, dim0: int, dim1: int):
        def rand64():
            return self._rng.getrandbits(64)
        self._zobrist = {
            "R": [[rand64() for _ in range(dim1)] for _ in range(dim0)],
            "B": [[rand64() for _ in range(dim1)] for _ in range(dim0)],
            "stm": rand64(),
        }

    def _hash_state(self, state: GameStateHex) -> int:
        dim0, dim1 = state.rep.dimensions
        if self._zobrist is None:
            self._init_zobrist(dim0, dim1)
        h = 0
        for (i, j), piece in state.rep.env.items():
            if piece is None:
                continue
            h ^= self._zobrist[piece.piece_type][i][j]
        try:
            stm = state.next_player.piece_type
            if stm == "R":
                h ^= self._zobrist["stm"]
        except Exception:
            pass
        return h

    def _tt_get(self, state: GameStateHex, depth: int):
        item = self._tt.get(self._hash_state(state))
        if item is None:
            return None
        d, v = item
        return v if d >= depth else None

    def _tt_put(self, state: GameStateHex, depth: int, value: float):
        if len(self._tt) > self._tt_max:
            self._tt.clear()
        k = self._hash_state(state)
        old = self._tt.get(k)
        if old is None or old[0] <= depth:
            self._tt[k] = (depth, value)

    def _immediate_win_action(self, state: GameStateHex):
        for a in state.get_possible_stateful_actions():
            nxt = self._next_state(a)
            if nxt is not None and nxt.is_done():
                return a
        return None

    def _immediate_block_action(self, state: GameStateHex):
        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return None
        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a
        opp = "B" if self.piece_type == "R" else "R"
        opp_path = self._shortest_path_cells(state, opp)
        env = state.rep.env
        for i, j in opp_path:
            if env.get((i, j)) is None and (i, j) in pos_to_action:
                return pos_to_action[(i, j)]
        return None

    def _next_state(self, action: Action):
        if hasattr(action, "get_next_game_state"):
            return action.get_next_game_state()
        if hasattr(action, "next_game_state"):
            return action.next_game_state
        if hasattr(action, "next_state"):
            return action.next_state
        return None

    def _action_position(self, action: Action):
        d = None
        if hasattr(action, "data"):
            d = action.data
        elif hasattr(action, "get_action_data"):
            d = action.get_action_data()
        if isinstance(d, dict) and "position" in d:
            return d["position"]
        try:
            cur_state = action.current_game_state if hasattr(action, "current_game_state") else None
            nxt_state = self._next_state(action)
            if cur_state is None or nxt_state is None:
                return None
            env_cur = cur_state.rep.env
            env_nxt = nxt_state.rep.env
            diff = set(env_nxt.keys()) - set(env_cur.keys())
            if len(diff) == 1:
                return next(iter(diff))
            for k in env_nxt.keys():
                if k not in env_cur:
                    return k
            return None
        except Exception:
            return None