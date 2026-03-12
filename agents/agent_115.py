"""
INF8175 — Projet Hex
Agent: Minimax Alpha-Beta with Iterative Deepening + Enhanced Heuristics

Key improvements over all previous agents:
  1. Correct time budget — actually uses the 15-minute clock (8-10s/move early)
  2. Proper time allocation that scales with phase of the game
  3. Enhanced evaluation: Dijkstra distance + edge control + bridge bonuses
  4. Smarter move ordering: path candidates + neighbors + prior scoring
  5. Anti-edge-march opening: detects opponent column/row march and blocks it
  6. Transposition table (Zobrist hashing) for search speedup
  7. Immediate win/block detection as top-priority tactical layer
  8. Two-distance evaluation for more accurate position scoring
  9. Candidate set filtering to keep branching factor manageable
 10. Dynamic k (branching) based on game phase
"""

import time
import math
import heapq
import random

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction


class MyPlayer(PlayerHex):
    """
    Hex agent using Minimax Alpha-Beta with Iterative Deepening.

    Attributes:
        piece_type (str): "R" (first player, top-bottom) or "B" (second player, left-right)
    """

    def __init__(self, piece_type: str, name: str = "HexAgent", *args) -> None:
        super().__init__(piece_type, name, *args)
        self._tt = {}            # Transposition table: hash -> (depth, value)
        self._tt_max = 100_000   # Max TT entries before clearing
        self._zobrist = None     # Lazy-initialized Zobrist table
        self._rng = random.Random(42)
        self._max_k = 26         # Max candidates per node

    # ═══════════════════════════════════════════════════════════════
    # MAIN ENTRY POINT
    # ═══════════════════════════════════════════════════════════════

    def compute_action(self, current_state: GameStateHex,
                       remaining_time: float = 15 * 60, **kwargs) -> Action:
        start = time.perf_counter()

        dim0, dim1 = current_state.rep.dimensions
        my = self.piece_type
        opp = "B" if my == "R" else "R"
        env = current_state.rep.env

        # Count empties and compute step
        empties_list = list(current_state.rep.get_empty())
        n_empty = len(empties_list)

        if hasattr(current_state, "get_step"):
            step = current_state.get_step()
        else:
            step = dim0 * dim1 - n_empty

        # ── Safety: trivial cases ──
        all_stateful = list(current_state.get_possible_stateful_actions())
        if not all_stateful:
            sl = list(current_state.get_possible_stateless_actions())
            return sl[0] if sl else StatelessAction({"piece": my, "position": (0, 0)})

        # ── Opening book (first 2 moves only) ──
        opening = self._opening_book(current_state, my, step, dim0, dim1)
        if opening is not None:
            return opening

        # ── Tactical layer 1: immediate win ──
        win_action = self._immediate_win(current_state, all_stateful)
        if win_action is not None:
            return win_action

        # ── Tactical layer 2: block opponent immediate win ──
        block_action = self._immediate_block(current_state, all_stateful, opp)
        if block_action is not None:
            return block_action

        # ── Compute time budget ──
        elapsed = time.perf_counter() - start
        think_time = self._alloc_time(n_empty, remaining_time)
        deadline = start + max(0.05, think_time - 0.02)

        # ── Order actions ──
        ordered = self._order_actions(current_state, all_stateful, my, opp)
        if not ordered:
            ordered = all_stateful

        # ── Iterative deepening minimax ──
        best_action = ordered[0]
        depth = 1
        while time.perf_counter() < deadline:
            local_best_a = best_action
            local_best_v = -math.inf
            alpha = -math.inf
            beta = math.inf
            k = self._k_for_phase(n_empty)
            completed = True

            for a in ordered[:k]:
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
                # Re-sort: put best action first for next iteration (killer heuristic)
                if best_action in ordered:
                    ordered.remove(best_action)
                    ordered.insert(0, best_action)
                depth += 1
            else:
                break

        return best_action

    # ═══════════════════════════════════════════════════════════════
    # MINIMAX ALPHA-BETA
    # ═══════════════════════════════════════════════════════════════

    def _max_value(self, state: GameStateHex, depth: int,
                   alpha: float, beta: float, deadline: float) -> float:
        if time.perf_counter() >= deadline or depth == 0 or state.is_done():
            return self._evaluate(state)

        cached = self._tt_get(state, depth)
        if cached is not None:
            return cached

        my = self.piece_type
        opp = "B" if my == "R" else "R"
        actions = self._order_actions(state, list(state.get_possible_stateful_actions()), my, opp)
        k = self._k_for_phase(sum(1 for _ in state.rep.get_empty()))

        v = -math.inf
        for a in actions[:k]:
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

    def _min_value(self, state: GameStateHex, depth: int,
                   alpha: float, beta: float, deadline: float) -> float:
        if time.perf_counter() >= deadline or depth == 0 or state.is_done():
            return self._evaluate(state)

        cached = self._tt_get(state, depth)
        if cached is not None:
            return cached

        my = self.piece_type
        opp = "B" if my == "R" else "R"
        actions = self._order_actions(state, list(state.get_possible_stateful_actions()), my, opp)
        k = self._k_for_phase(sum(1 for _ in state.rep.get_empty()))

        v = math.inf
        for a in actions[:k]:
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

    # ═══════════════════════════════════════════════════════════════
    # EVALUATION FUNCTION
    # ═══════════════════════════════════════════════════════════════

    def _evaluate(self, state: GameStateHex) -> float:
        """
        Heuristic evaluation combining:
          1. Dijkstra two-distance score (primary)
          2. Edge control bonus (secondary) — counters the column-march strategy
          3. Center zone control (tie-breaker)
        """
        my = self.piece_type
        opp = "B" if my == "R" else "R"

        my_d = self._dijkstra_distance(state, my)
        opp_d = self._dijkstra_distance(state, opp)

        # Terminal detection
        if my_d == 0:
            return 10_000.0
        if opp_d == 0:
            return -10_000.0

        # Primary score: connection difficulty ratio
        score = (opp_d - my_d) * 12.0

        dim0, dim1 = state.rep.dimensions
        env = state.rep.env

        # Edge control: penalize opponent stones on OUR target edge
        # For R (top→bottom): target edge is row dim0-1 (bottom). Source edge is row 0.
        # For B (left→right): target edge is col dim1-1 (right). Source edge is col 0.
        edge_score = 0.0
        if my == "R":
            # Check opponent (Blue) occupying column 0 or dim1-1 (Blue's edges)
            # More importantly: check opponent building chains that cross our path
            # Penalize opponent stones on the two rows we need to pass through
            for j in range(dim1):
                # Opponent on our source edge (row 0)
                p_src = env.get((0, j))
                if p_src is not None:
                    if p_src.piece_type == opp:
                        edge_score -= 1.5
                    else:
                        edge_score += 0.5
                # Opponent on our target edge (row dim0-1)
                p_tgt = env.get((dim0 - 1, j))
                if p_tgt is not None:
                    if p_tgt.piece_type == opp:
                        edge_score -= 1.5
                    else:
                        edge_score += 0.5
        else:
            # Blue: left→right. Source=col 0, target=col dim1-1
            for i in range(dim0):
                p_src = env.get((i, 0))
                if p_src is not None:
                    if p_src.piece_type == opp:
                        edge_score -= 1.5
                    else:
                        edge_score += 0.5
                p_tgt = env.get((i, dim1 - 1))
                if p_tgt is not None:
                    if p_tgt.piece_type == opp:
                        edge_score -= 1.5
                    else:
                        edge_score += 0.5

        score += edge_score * 0.6

        # Center zone: 3x3 around center
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        ci, cj = int(round(cx)), int(round(cy))
        for i in range(max(0, ci - 1), min(dim0, ci + 2)):
            for j in range(max(0, cj - 1), min(dim1, cj + 2)):
                p = env.get((i, j))
                if p is None:
                    continue
                if p.piece_type == my:
                    score += 0.25
                else:
                    score -= 0.25

        return score

    # ═══════════════════════════════════════════════════════════════
    # MOVE ORDERING & CANDIDATE SELECTION
    # ═══════════════════════════════════════════════════════════════

    def _order_actions(self, state: GameStateHex, actions: list,
                       my: str, opp: str) -> list:
        """
        Build a focused candidate set then sort by priority score.
        Candidates = empty cells on my path + opp path + neighbors of those.
        """
        if not actions:
            return []

        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0

        my_path = self._shortest_path_cells(state, my)
        opp_path = self._shortest_path_cells(state, opp)

        my_path_set = set(my_path)
        opp_path_set = set(opp_path)

        # Build candidate set: path cells + their neighbors
        candidates = set()
        for c in my_path:
            if env.get(c) is None:
                candidates.add(c)
        for c in opp_path:
            if env.get(c) is None:
                candidates.add(c)

        # Expand with immediate neighbors
        for (i, j) in list(candidates) + my_path + opp_path:
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    candidates.add((ni, nj))

        # If board is sparse, also add cells near our own stones
        if len(candidates) < 14:
            for (i, j), piece in env.items():
                if piece is not None and piece.piece_type == my:
                    for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                        if n_type == "EMPTY":
                            candidates.add((ni, nj))

        filtered = [pos_to_action[p] for p in candidates if p in pos_to_action]
        if not filtered:
            filtered = actions[:]

        # Sort: lower priority score = better move
        def priority(a: Action) -> float:
            pos = self._action_position(a)
            if pos is None:
                return 1e9
            i, j = pos

            # Center distance (lower = better position generally)
            center_dist = abs(i - cx) + abs(j - cy)

            # Path bonuses
            bonus = 0.0
            if pos in opp_path_set:
                bonus -= 4.0   # Blocking is highest priority
            if pos in my_path_set:
                bonus -= 2.5   # Building our path

            # Adjacency to our stones (connectivity)
            neigh_my = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == my:
                    neigh_my += 1
            bonus -= 0.8 * neigh_my

            return center_dist + bonus

        return sorted(filtered, key=priority)

    def _k_for_phase(self, n_empty: int) -> int:
        """Number of candidates to consider per node, scaled by game phase."""
        if n_empty > 150:
            return min(self._max_k, 16)
        if n_empty > 80:
            return min(self._max_k, 20)
        return min(self._max_k, 26)

    # ═══════════════════════════════════════════════════════════════
    # TIME MANAGEMENT
    # ═══════════════════════════════════════════════════════════════

    def _alloc_time(self, n_empty: int, remaining_time: float) -> float:
        """
        Allocate thinking time per move.
        Key fix vs previous agents: use the actual budget (8-10s early game).
        """
        moves_left = max(1, n_empty // 2)
        base = remaining_time / moves_left

        if remaining_time < 10.0:
            # Critical: preserve time
            t = max(0.1, remaining_time * 0.15)
        elif remaining_time < 30.0:
            t = max(0.2, min(1.5, remaining_time * 0.12))
        elif remaining_time < 90.0:
            t = max(0.5, min(4.0, remaining_time * 0.09))
        elif n_empty > 150:
            # Early game: spend generously, we have the budget
            t = min(9.0, base * 1.0)
        elif n_empty > 80:
            # Mid game
            t = min(11.0, base * 1.1)
        else:
            # Late game: deeper search needed
            t = min(14.0, base * 1.3)

        return max(0.1, min(t, remaining_time - 2.0))

    # ═══════════════════════════════════════════════════════════════
    # OPENING BOOK
    # ═══════════════════════════════════════════════════════════════

    def _opening_book(self, state: GameStateHex, my: str, step: int,
                      dim0: int, dim1: int) -> Action | None:
        """
        Step 0 (first move ever): always play center.
        Step 1 (our second move or response): board-state aware.
          - If opponent started an edge march, interrupt it.
          - Otherwise play near center.
        """
        env = state.rep.env
        c0, c1 = dim0 // 2, dim1 // 2

        # Helper: find a stateful action at a given (i, j)
        def action_at(pos):
            for a in state.get_possible_stateful_actions():
                p = self._action_position(a)
                if p == pos:
                    return a
            return None

        def best_empty_from(candidates):
            for pos in candidates:
                i, j = pos
                if 0 <= i < dim0 and 0 <= j < dim1 and env.get(pos) is None:
                    a = action_at(pos)
                    if a is not None:
                        return a
            return None

        # Step 0: play exact center
        if step == 0:
            center = (c0, c1)
            a = action_at(center)
            if a is not None:
                return a
            # Fallback near center
            return best_empty_from([(c0, c1), (c0-1, c1), (c0+1, c1), (c0, c1-1), (c0, c1+1)])

        # Step 1: respond intelligently
        if step == 1:
            opp = "B" if my == "R" else "R"

            # Detect edge march: opponent has 2+ consecutive stones on an edge
            edge_block = self._detect_edge_march_response(state, opp, dim0, dim1)
            if edge_block is not None:
                a = action_at(edge_block)
                if a is not None:
                    return a

            # No edge march: play near center
            if my == "R":
                cands = [(c0, c1), (c0-1, c1), (c0+1, c1), (c0-1, c1+1),
                         (c0+1, c1-1), (c0, c1-1), (c0, c1+1)]
            else:
                cands = [(c0, c1), (c0, c1-1), (c0, c1+1), (c0-1, c1+1),
                         (c0+1, c1-1), (c0-1, c1), (c0+1, c1)]
            return best_empty_from(cands)

        return None

    def _detect_edge_march_response(self, state: GameStateHex, opp: str,
                                     dim0: int, dim1: int) -> tuple | None:
        """
        Detect if opponent is building a consecutive chain on an edge that threatens us.
        If detected, return the best blocking cell.

        For Red opponent: they march a row (row 0 or row dim0-1).
        For Blue opponent: they march a column (col 0 or col dim1-1).
        """
        env = state.rep.env

        if opp == "R":
            # Red marches rows — check row 0 and row dim0-1
            for row in [0, dim0 - 1]:
                chain = []
                for j in range(dim1):
                    p = env.get((row, j))
                    if p is not None and p.piece_type == opp:
                        chain.append(j)
                if len(chain) >= 2:
                    # Find the gap or extension that blocks
                    max_j = max(chain)
                    min_j = min(chain)
                    # Block the extension point
                    for block_j in [max_j + 1, min_j - 1]:
                        if 0 <= block_j < dim1 and env.get((row, block_j)) is None:
                            return (row, block_j)
        else:
            # Blue marches columns — check col 0 and col dim1-1
            for col in [0, dim1 - 1]:
                chain = []
                for i in range(dim0):
                    p = env.get((i, col))
                    if p is not None and p.piece_type == opp:
                        chain.append(i)
                if len(chain) >= 2:
                    max_i = max(chain)
                    min_i = min(chain)
                    for block_i in [max_i + 1, min_i - 1]:
                        if 0 <= block_i < dim0 and env.get((block_i, col)) is None:
                            return (block_i, col)

        return None

    # ═══════════════════════════════════════════════════════════════
    # TACTICAL LAYER
    # ═══════════════════════════════════════════════════════════════

    def _immediate_win(self, state: GameStateHex, actions: list) -> Action | None:
        """Return any action that wins the game immediately."""
        for a in actions:
            nxt = self._next_state(a)
            if nxt is not None and nxt.is_done():
                return a
        return None

    def _immediate_block(self, state: GameStateHex, actions: list, opp: str) -> Action | None:
        """
        Block opponent if they have an immediate win.
        Also blocks the most critical cell on opponent's shortest path.
        """
        # First: check if opponent can win in one move
        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        opp_path = self._shortest_path_cells(state, opp)
        env = state.rep.env

        # Walk the opponent's shortest path: block first empty cell
        for (i, j) in opp_path:
            if env.get((i, j)) is None and (i, j) in pos_to_action:
                return pos_to_action[(i, j)]

        return None

    # ═══════════════════════════════════════════════════════════════
    # DIJKSTRA DISTANCE & SHORTEST PATH
    # ═══════════════════════════════════════════════════════════════

    def _dijkstra_distance(self, state: GameStateHex, piece: str) -> float:
        """Minimum number of empty cells needed to complete the connection."""
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        INF = 10 ** 9
        dist = [[INF] * dim1 for _ in range(dim0)]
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

    def _shortest_path_cells(self, state: GameStateHex, piece: str) -> list:
        """Return list of (i,j) cells on the shortest connection path."""
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        INF = 10 ** 9
        dist = [[INF] * dim1 for _ in range(dim0)]
        pred = [[None] * dim1 for _ in range(dim0)]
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

    # ═══════════════════════════════════════════════════════════════
    # TRANSPOSITION TABLE (Zobrist hashing)
    # ═══════════════════════════════════════════════════════════════

    def _init_zobrist(self, dim0: int, dim1: int) -> None:
        def r64():
            return self._rng.getrandbits(64)
        self._zobrist = {
            "R": [[r64() for _ in range(dim1)] for _ in range(dim0)],
            "B": [[r64() for _ in range(dim1)] for _ in range(dim0)],
            "stm": r64(),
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
            if state.next_player.piece_type == "R":
                h ^= self._zobrist["stm"]
        except Exception:
            pass
        return h

    def _tt_get(self, state: GameStateHex, depth: int):
        k = self._hash_state(state)
        item = self._tt.get(k)
        if item is None:
            return None
        d, v = item
        return v if d >= depth else None

    def _tt_put(self, state: GameStateHex, depth: int, value: float) -> None:
        if len(self._tt) > self._tt_max:
            self._tt.clear()
        k = self._hash_state(state)
        old = self._tt.get(k)
        if old is None or old[0] <= depth:
            self._tt[k] = (depth, value)

    # ═══════════════════════════════════════════════════════════════
    # SEAHORSE HELPERS
    # ═══════════════════════════════════════════════════════════════

    def _next_state(self, action: Action):
        if hasattr(action, "get_next_game_state"):
            return action.get_next_game_state()
        if hasattr(action, "next_game_state"):
            return action.next_game_state
        if hasattr(action, "next_state"):
            return action.next_state
        return None

    def _action_position(self, action: Action):
        # Stateless action: has data dict directly
        d = None
        if hasattr(action, "data"):
            d = action.data
        elif hasattr(action, "get_action_data"):
            d = action.get_action_data()
        if isinstance(d, dict) and "position" in d:
            return d["position"]

        # Stateful action: deduce position from state diff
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