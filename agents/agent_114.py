"""
INF8175 - Projet Hex
Remplacez les lignes ci-dessous par vos noms et matricules avant soumission.
Auteurs: TODO
Matricules: TODO

Agent final recommande:
- Minimax alpha-beta avec iterative deepening pour les deux couleurs
- Move ordering base sur chemins Dijkstra
- Couche tactique: victoire/blocage immediat
- Reponse d'ouverture sensible aux edge marches
- Evaluation Dijkstra + edge control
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
    def __init__(self, piece_type: str, name: str = "MyPlayer", *args) -> None:
        super().__init__(piece_type, name, *args)
        self._max_k = 24
        self._tt = {}
        self._tt_max = 80_000
        self._zobrist = None
        self._rng = random.Random(0)

    def compute_action(self, current_state: GameStateHex, remaining_time: float = 15 * 60, **kwargs) -> Action:
        start = time.perf_counter()
        think_time = self._alloc_think_time(current_state, remaining_time)
        deadline = start + max(0.02, think_time - 0.02)

        possible_stateless = list(current_state.get_possible_stateless_actions())
        if not possible_stateless:
            actions0 = list(current_state.get_possible_stateful_actions())
            return actions0[0] if actions0 else StatelessAction({"piece": self.piece_type, "position": (0, 0)})

        env = current_state.rep.env
        dim0, dim1 = current_state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        my = self.piece_type
        opp = "B" if my == "R" else "R"
        step = self._safe_step(current_state)

        pos_to_action = {a.data["position"]: a for a in possible_stateless}

        # 1) Tactique prioritaire
        win_now = self._immediate_win_action(current_state)
        if win_now is not None:
            return win_now

        block_now = self._immediate_block_action(current_state)
        if block_now is not None:
            return block_now

        # 2) Opening/anti-trap: repondre aux edge marches avant le centre
        edge_resp = self._edge_march_response(current_state, step)
        if edge_resp is not None:
            edge_action = pos_to_action.get(edge_resp)
            if edge_action is not None:
                return edge_action

        # 3) Fallback rapide et robuste base sur chemins
        my_path = self._shortest_path_cells(current_state, my)
        opp_path = self._shortest_path_cells(current_state, opp)

        def best_from_path(path, bonus):
            hq = []
            for (i, j) in path:
                if env.get((i, j)) is None and (i, j) in pos_to_action:
                    center = abs(i - cx) + abs(j - cy)
                    heapq.heappush(hq, (center + bonus, (i, j)))
            return heapq.heappop(hq)[1] if hq else None

        if step == 0:
            pos = min(pos_to_action.keys(), key=lambda p: abs(p[0] - cx) + abs(p[1] - cy))
        elif my == "R" and step <= 2:
            pos = best_from_path(my_path, bonus=-10.0) or best_from_path(opp_path, bonus=0.0)
        else:
            pos = best_from_path(opp_path, bonus=-10.0) or best_from_path(my_path, bonus=0.0)

        if pos is None:
            fallback_action = min(
                possible_stateless,
                key=lambda a: abs(a.data["position"][0] - cx) + abs(a.data["position"][1] - cy),
            )
        else:
            fallback_action = pos_to_action[pos]

        actions = list(current_state.get_possible_stateful_actions())
        if not actions:
            return fallback_action

        fallback_stateful = None
        try:
            fb_pos = fallback_action.data["position"]
            pos_to_stateful = {self._action_position(a): a for a in actions}
            fallback_stateful = pos_to_stateful.get(fb_pos)
        except Exception:
            pass

        actions = self._order_actions_path_aware(current_state, actions)
        if not actions:
            return fallback_stateful or fallback_action

        best_action = actions[0]
        depth = 1

        while time.perf_counter() < deadline:
            local_best_a = best_action
            local_best_v = -math.inf
            alpha = -math.inf
            beta = math.inf
            completed_depth = True

            k = self._k_for_state(current_state)
            for a in actions[:k]:
                if time.perf_counter() >= deadline:
                    completed_depth = False
                    break
                nxt = self._next_state(a)
                if nxt is None:
                    continue
                v = self._min_value(nxt, depth - 1, alpha, beta, deadline)
                if time.perf_counter() >= deadline:
                    completed_depth = False
                    break
                if v > local_best_v:
                    local_best_v = v
                    local_best_a = a
                alpha = max(alpha, local_best_v)

            if completed_depth:
                best_action = local_best_a
                depth += 1
            else:
                break

        return best_action if best_action is not None else (fallback_stateful or actions[0])

    # ---------------- Minimax ----------------

    def _max_value(self, state: GameStateHex, depth: int, alpha: float, beta: float, deadline: float) -> float:
        if time.perf_counter() >= deadline or depth == 0 or state.is_done():
            return self._evaluate(state)

        cached = self._tt_get(state, depth)
        if cached is not None:
            return cached

        actions = list(state.get_possible_stateful_actions())
        actions = self._order_actions_path_aware(state, actions)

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

        actions = list(state.get_possible_stateful_actions())
        actions = self._order_actions_path_aware(state, actions)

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

    # ---------------- Evaluation ----------------

    def _evaluate(self, state: GameStateHex) -> float:
        my = self.piece_type
        opp = "B" if my == "R" else "R"

        my_d = self._dijkstra_distance(state, my)
        opp_d = self._dijkstra_distance(state, opp)

        if my_d == 0:
            return 10_000.0
        if opp_d == 0:
            return -10_000.0

        score = (opp_d - my_d) * 12.0

        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        score += self._center_bias(state, cx, cy, my, opp)
        score += self._edge_control_score(state, my, opp)
        score += 0.8 * self._adjacency_score(state, my, opp)

        return score

    def _center_bias(self, state: GameStateHex, cx: float, cy: float, my: str, opp: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        ci = int(round(cx))
        cj = int(round(cy))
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

    def _edge_control_score(self, state: GameStateHex, my: str, opp: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        score = 0.0

        # Penalize opponent presence/chains on our target edges.
        if my == "B":
            for edge_col in (0, dim1 - 1):
                opp_run = 0
                my_run = 0
                for i in range(dim0):
                    p = env.get((i, edge_col))
                    if p is not None and p.piece_type == opp:
                        opp_run += 1
                        my_run = 0
                        score -= 2.4
                        score -= 1.2 * opp_run
                    elif p is not None and p.piece_type == my:
                        my_run += 1
                        opp_run = 0
                        score += 1.0 + 0.4 * my_run
                    else:
                        opp_run = 0
                        my_run = 0
        else:
            for edge_row in (0, dim0 - 1):
                opp_run = 0
                my_run = 0
                for j in range(dim1):
                    p = env.get((edge_row, j))
                    if p is not None and p.piece_type == opp:
                        opp_run += 1
                        my_run = 0
                        score -= 2.4
                        score -= 1.2 * opp_run
                    elif p is not None and p.piece_type == my:
                        my_run += 1
                        opp_run = 0
                        score += 1.0 + 0.4 * my_run
                    else:
                        opp_run = 0
                        my_run = 0
        return score

    def _adjacency_score(self, state: GameStateHex, my: str, opp: str) -> float:
        env = state.rep.env
        score = 0.0
        for (i, j), piece in env.items():
            if piece is None:
                continue
            if piece.piece_type == my:
                for n_type, _ in state.rep.get_neighbours(i, j).values():
                    if n_type == my:
                        score += 0.08
            elif piece.piece_type == opp:
                for n_type, _ in state.rep.get_neighbours(i, j).values():
                    if n_type == opp:
                        score -= 0.08
        return score

    # ---------------- Opening defense ----------------

    def _edge_march_response(self, state: GameStateHex, step: int):
        if step < 1 or step > 8:
            return None

        my = self.piece_type
        opp = "B" if my == "R" else "R"
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        possible = {a.data["position"] for a in state.get_possible_stateless_actions()}

        if my == "B":
            # Blue must not let Red own the right edge uncontested.
            target_col = dim1 - 1
            rows = [i for i in range(dim0) if (p := env.get((i, target_col))) is not None and p.piece_type == opp]
            if not rows:
                return None

            consec = self._longest_consecutive(rows)
            urgent = consec >= 2 or (step <= 2 and len(rows) >= 1)
            if not urgent:
                return None

            candidates = []
            for i in rows:
                for pos in ((i, target_col - 1), (max(0, i - 1), target_col - 1), (min(dim0 - 1, i + 1), target_col - 1)):
                    if 0 <= pos[0] < dim0 and 0 <= pos[1] < dim1 and pos in possible:
                        candidates.append(pos)
            if candidates:
                return min(candidates, key=lambda p: (abs(p[0] - (dim0 - 1) / 2.0), p[1]))

        else:
            # Red must react if Blue quickly occupies bottom edge on Red's destination side.
            target_row = dim0 - 1
            cols = [j for j in range(dim1) if (p := env.get((target_row, j))) is not None and p.piece_type == opp]
            if not cols:
                return None

            consec = self._longest_consecutive(cols)
            urgent = consec >= 2 or (step <= 2 and len(cols) >= 1)
            if not urgent:
                return None

            candidates = []
            for j in cols:
                for pos in ((target_row - 1, j), (target_row - 1, max(0, j - 1)), (target_row - 1, min(dim1 - 1, j + 1))):
                    if 0 <= pos[0] < dim0 and 0 <= pos[1] < dim1 and pos in possible:
                        candidates.append(pos)
            if candidates:
                return min(candidates, key=lambda p: (abs(p[1] - (dim1 - 1) / 2.0), p[0]))

        return None

    def _longest_consecutive(self, values):
        if not values:
            return 0
        vals = sorted(set(values))
        best = 1
        run = 1
        for i in range(1, len(vals)):
            if vals[i] == vals[i - 1] + 1:
                run += 1
                best = max(best, run)
            else:
                run = 1
        return best

    # ---------------- Path-aware ordering ----------------

    def _order_actions_path_aware(self, state: GameStateHex, actions: list[Action]) -> list[Action]:
        my = self.piece_type
        opp = "B" if my == "R" else "R"

        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        my_path = self._shortest_path_cells(state, my)
        opp_path = self._shortest_path_cells(state, opp)
        env = state.rep.env
        candidates = set()

        for c in my_path:
            if env.get(c) is None:
                candidates.add(c)
        for c in opp_path:
            if env.get(c) is None:
                candidates.add(c)

        for (i, j) in list(candidates) + my_path + opp_path:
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
            filtered = actions

        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        opp_path_set = set(opp_path)
        my_path_set = set(my_path)

        def pri(a: Action) -> float:
            pos = self._action_position(a)
            if pos is None:
                return 1e9
            i, j = pos
            center = abs(i - cx) + abs(j - cy)
            bonus = 0.0
            if pos in opp_path_set:
                bonus -= 3.0
            if pos in my_path_set:
                bonus -= 2.0
            neigh_my = 0
            neigh_opp = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == my:
                    neigh_my += 1
                elif n_type == opp:
                    neigh_opp += 1

            edge_bias = 0.0
            if my == "R":
                edge_bias = min(i, dim0 - 1 - i) * 0.12
            else:
                edge_bias = min(j, dim1 - 1 - j) * 0.12

            return center - 0.9 * neigh_my - 0.35 * neigh_opp + edge_bias + bonus

        return sorted(filtered, key=pri)

    def _k_for_state(self, state: GameStateHex) -> int:
        empties = sum(1 for _ in state.rep.get_empty())
        if empties > 150:
            return min(self._max_k, 18)
        if empties > 80:
            return min(self._max_k, 22)
        return min(self._max_k, 26)

    # ---------------- Dijkstra ----------------

    def _dijkstra_distance(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        INF = 10 ** 9
        dist = [[INF for _ in range(dim1)] for _ in range(dim0)]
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

    def _shortest_path_cells(self, state: GameStateHex, piece: str) -> list[tuple[int, int]]:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        INF = 10 ** 9
        dist = [[INF for _ in range(dim1)] for _ in range(dim0)]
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

    # ---------------- Time budget ----------------

    def _alloc_think_time(self, state: GameStateHex, remaining_time: float) -> float:
        empties = sum(1 for _ in state.rep.get_empty())
        moves_left = max(1, empties // 2)
        base = remaining_time / moves_left

        # Use the 15-minute budget more seriously, but stay conservative enough
        # to avoid sudden time trouble in long games.
        if empties > 120:
            t = min(6.0, base * 0.95)
        elif empties > 70:
            t = min(7.0, base * 1.05)
        else:
            t = min(3.5, base * 1.20)

        reserve = 8.0 if remaining_time > 60 else max(2.0, remaining_time * 0.15)
        return max(0.08, min(t, max(0.08, remaining_time - reserve)))

    # ---------------- TT / Zobrist ----------------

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
        env = state.rep.env
        for (i, j), piece in env.items():
            if piece is None:
                continue
            pt = piece.piece_type
            h ^= self._zobrist[pt][i][j]

        try:
            stm = state.next_player.piece_type
            if stm == "R":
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
        if d >= depth:
            return v
        return None

    def _tt_put(self, state: GameStateHex, depth: int, value: float):
        if len(self._tt) > self._tt_max:
            self._tt.clear()
        k = self._hash_state(state)
        old = self._tt.get(k)
        if old is None or old[0] <= depth:
            self._tt[k] = (depth, value)

    # ---------------- Tactical layer ----------------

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

        for (i, j) in opp_path:
            if env.get((i, j)) is None and (i, j) in pos_to_action:
                return pos_to_action[(i, j)]
        return None

    # ---------------- Seahorse helpers ----------------

    def _next_state(self, action: Action) -> GameStateHex:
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

    def _safe_step(self, state: GameStateHex) -> int:
        if hasattr(state, "get_step"):
            try:
                return state.get_step()
            except Exception:
                pass
        dim0, dim1 = state.rep.dimensions
        return dim0 * dim1 - sum(1 for _ in state.rep.get_empty())