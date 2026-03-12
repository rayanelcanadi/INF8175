from __future__ import annotations

import heapq
import math
import random
import time
from typing import Iterable, List, Tuple

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction


Coord = Tuple[int, int]
INF = 10**9


class SearchTimeout(Exception):
    pass


class MyPlayer(PlayerHex):
    """
    Hex agent based on iterative deepening alpha-beta with a shortest-path heuristic.

    Design goals:
    - keep everything inside my_player.py to stay easy to submit;
    - avoid forbidden resources (GPU / multithreading);
    - stay robust under the global 15-minute budget by using a conservative per-move time slice.
    """

    def __init__(self, piece_type: str, name: str = "AlphaBetaHex", *args) -> None:
        super().__init__(piece_type, name, *args)
        self._rng = random.Random(8175)
        self._tt: dict[tuple, tuple[int, float]] = {}

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs,
    ) -> Action:
        legal_actions = list(current_state.get_possible_stateless_actions())
        if not legal_actions:
            raise RuntimeError("No legal action available.")

        dim = current_state.get_rep().get_dimensions()[0]
        empties = [a.data["position"] for a in legal_actions]
        occupied = dim * dim - len(empties)

        if occupied == 0:
            center = (dim // 2, dim // 2)
            if center in empties:
                return StatelessAction({"piece": self.piece_type, "position": center})
            return StatelessAction({"piece": self.piece_type, "position": empties[0]})

        budget = self._time_budget(current_state, remaining_time)
        deadline = time.perf_counter() + budget

        root_actions = self._ordered_actions(current_state, self.piece_type, limit=18)
        if not root_actions:
            return legal_actions[0]

        best_action = root_actions[0]
        best_score = -math.inf
        depth = 1

        try:
            while depth <= 3:
                current_best = best_action
                current_best_score = -math.inf
                alpha = -math.inf
                beta = math.inf

                for action in root_actions:
                    self._check_time(deadline)
                    next_state = current_state.apply_action(action)
                    score = self._alphabeta(
                        next_state,
                        depth - 1,
                        alpha,
                        beta,
                        maximizing=False,
                        root_piece=self.piece_type,
                        deadline=deadline,
                    )
                    if score > current_best_score:
                        current_best_score = score
                        current_best = action
                    alpha = max(alpha, current_best_score)

                best_action = current_best
                best_score = current_best_score
                root_actions = self._reorder_root_actions(current_state, root_actions, deadline)
                depth += 1
        except SearchTimeout:
            pass

        # Safe fallback: always return a legal stateless action.
        if best_action not in legal_actions:
            return legal_actions[0]
        return best_action

    # ---------- Search ----------

    def _alphabeta(
        self,
        state: GameStateHex,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        root_piece: str,
        deadline: float,
    ) -> float:
        self._check_time(deadline)

        if state.is_done():
            winner_score = state.scores[self.get_id()] if self.get_id() in state.scores else 0.0
            if winner_score == 1.0:
                return 1_000_000 + depth
            return -1_000_000 - depth

        key = self._hash_state(state, depth, maximizing, root_piece)
        cached = self._tt.get(key)
        if cached is not None:
            return cached[1]

        if depth == 0:
            val = self._evaluate(state, root_piece)
            self._tt[key] = (depth, val)
            return val

        active_piece = state.get_active_player().get_piece_type()
        actions = self._ordered_actions(state, active_piece, limit=12)
        if not actions:
            val = self._evaluate(state, root_piece)
            self._tt[key] = (depth, val)
            return val

        if maximizing:
            value = -math.inf
            for action in actions:
                child = state.apply_action(action)
                value = max(
                    value,
                    self._alphabeta(child, depth - 1, alpha, beta, False, root_piece, deadline),
                )
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
        else:
            value = math.inf
            for action in actions:
                child = state.apply_action(action)
                value = min(
                    value,
                    self._alphabeta(child, depth - 1, alpha, beta, True, root_piece, deadline),
                )
                beta = min(beta, value)
                if beta <= alpha:
                    break

        self._tt[key] = (depth, value)
        return value

    def _reorder_root_actions(
        self,
        state: GameStateHex,
        actions: List[StatelessAction],
        deadline: float,
    ) -> List[StatelessAction]:
        scored = []
        for action in actions:
            if time.perf_counter() >= deadline:
                break
            child = state.apply_action(action)
            scored.append((self._evaluate(child, self.piece_type), action))
        if not scored:
            return actions
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored]

    # ---------- Heuristic ----------

    def _evaluate(self, state: GameStateHex, root_piece: str) -> float:
        opp_piece = "B" if root_piece == "R" else "R"
        my_cost = self._connection_cost(state, root_piece)
        opp_cost = self._connection_cost(state, opp_piece)

        if my_cost == 0:
            return 500_000.0
        if opp_cost == 0:
            return -500_000.0

        central = self._central_control(state, root_piece) - self._central_control(state, opp_piece)
        local = self._local_connectivity(state, root_piece) - self._local_connectivity(state, opp_piece)
        imbalance = opp_cost - my_cost
        return 1000.0 * imbalance + 4.0 * local + 1.5 * central

    def _connection_cost(self, state: GameStateHex, piece: str) -> int:
        rep = state.get_rep()
        dim = rep.get_dimensions()[0]
        env = rep.get_env()
        dist = [[INF for _ in range(dim)] for _ in range(dim)]
        pq: list[tuple[int, Coord]] = []

        if piece == "R":
            for j in range(dim):
                cost = self._cell_cost(env, (0, j), piece)
                if cost < INF:
                    dist[0][j] = cost
                    heapq.heappush(pq, (cost, (0, j)))
            goal = lambda i, _j: i == dim - 1
        else:
            for i in range(dim):
                cost = self._cell_cost(env, (i, 0), piece)
                if cost < INF:
                    dist[i][0] = cost
                    heapq.heappush(pq, (cost, (i, 0)))
            goal = lambda _i, j: j == dim - 1

        while pq:
            cur_d, (i, j) = heapq.heappop(pq)
            if cur_d != dist[i][j]:
                continue
            if goal(i, j):
                return cur_d
            for _name, (n_type, (ni, nj)) in rep.get_neighbours(i, j).items():
                if n_type == "OUTSIDE":
                    continue
                add = self._type_cost(n_type, piece)
                if add >= INF:
                    continue
                nd = cur_d + add
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    heapq.heappush(pq, (nd, (ni, nj)))
        return INF

    def _cell_cost(self, env: dict, pos: Coord, piece: str) -> int:
        item = env.get(pos)
        if item is None:
            return 1
        return 0 if item.get_type() == piece else INF

    def _type_cost(self, cell_type, piece: str) -> int:
        if cell_type == "EMPTY":
            return 1
        if cell_type == piece:
            return 0
        return INF

    def _central_control(self, state: GameStateHex, piece: str) -> float:
        rep = state.get_rep()
        dim = rep.get_dimensions()[0]
        env = rep.get_env()
        center = (dim - 1) / 2.0
        score = 0.0
        for (i, j), item in env.items():
            if item.get_type() != piece:
                continue
            score += dim - (abs(i - center) + abs(j - center))
        return score

    def _local_connectivity(self, state: GameStateHex, piece: str) -> float:
        rep = state.get_rep()
        env = rep.get_env()
        score = 0.0
        seen_edges = set()
        for (i, j), item in env.items():
            if item.get_type() != piece:
                continue
            own_n = 0
            empty_n = 0
            for _name, (n_type, pos) in rep.get_neighbours(i, j).items():
                if n_type == piece:
                    edge = tuple(sorted(((i, j), pos)))
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        own_n += 1
                elif n_type == "EMPTY":
                    empty_n += 1
            score += 2.0 * own_n + 0.2 * empty_n
        return score

    # ---------- Move ordering ----------

    def _ordered_actions(self, state: GameStateHex, piece: str, limit: int) -> List[StatelessAction]:
        legal_actions = list(state.get_possible_stateless_actions())
        if len(legal_actions) <= limit:
            return legal_actions

        rep = state.get_rep()
        dim = rep.get_dimensions()[0]
        env = rep.get_env()
        opp = "B" if piece == "R" else "R"
        occupied = set(env.keys())

        candidate_positions = set()
        if occupied:
            for (i, j) in occupied:
                candidate_positions.add((i, j))
                for _name, (_t, pos) in rep.get_neighbours(i, j).items():
                    if 0 <= pos[0] < dim and 0 <= pos[1] < dim and pos not in occupied:
                        candidate_positions.add(pos)
        else:
            center = (dim // 2, dim // 2)
            candidate_positions.add(center)

        scored: list[tuple[float, Coord]] = []
        center = (dim - 1) / 2.0

        for action in legal_actions:
            pos = action.data["position"]
            if candidate_positions and pos not in candidate_positions:
                continue
            i, j = pos
            score = 0.0
            score -= 0.6 * (abs(i - center) + abs(j - center))
            for _name, (n_type, _npos) in rep.get_neighbours(i, j).items():
                if n_type == piece:
                    score += 3.0
                elif n_type == opp:
                    score += 2.0
                elif n_type == "EMPTY":
                    score += 0.25
            if piece == "R":
                score += 0.4 * min(i, dim - 1 - i)
            else:
                score += 0.4 * min(j, dim - 1 - j)
            scored.append((score, pos))

        if not scored:
            return legal_actions[:limit]

        scored.sort(key=lambda x: x[0], reverse=True)
        top_positions = {pos for _, pos in scored[:limit]}
        ordered = [a for a in legal_actions if a.data["position"] in top_positions]
        ordered.sort(
            key=lambda a: next(s for s, p in scored if p == a.data["position"]),
            reverse=True,
        )
        return ordered[:limit]

    # ---------- Utilities ----------

    def _hash_state(self, state: GameStateHex, depth: int, maximizing: bool, root_piece: str) -> tuple:
        env = state.get_rep().get_env()
        board = tuple(sorted((pos, piece.get_type()) for pos, piece in env.items()))
        return (board, state.get_active_player().get_piece_type(), depth, maximizing, root_piece)

    def _time_budget(self, state: GameStateHex, remaining_time: float) -> float:
        dim = state.get_rep().get_dimensions()[0]
        total_cells = dim * dim
        step = state.get_step()
        moves_left_for_me = max(8, (total_cells - step + 1) // 2)
        average = max(0.15, remaining_time / moves_left_for_me)
        reserve = min(remaining_time * 0.15, 20.0)
        budget = min(8.0, max(0.20, average * 0.8))
        if remaining_time < 20:
            budget = min(budget, 0.5)
        return max(0.10, min(budget, max(0.10, remaining_time - reserve)))

    def _check_time(self, deadline: float) -> None:
        if time.perf_counter() >= deadline:
            raise SearchTimeout()
