import math
import time
import heapq
from typing import Dict, List, Optional, Tuple

from player_hex import PlayerHex
from seahorse.game.action import Action
from game_state_hex import GameStateHex


WIN_SCORE = 10**9
INF = 10**6
Position = Tuple[int, int]


class SearchTimeout(Exception):
    pass


class MyPlayer(PlayerHex):
    """
    Hex AI based on:
    - iterative deepening alpha-beta
    - transposition table
    - move ordering
    - weighted shortest-path evaluation
    - frontier-based candidate move reduction
    - lightweight bridge / virtual-connection heuristics
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer", *args, **kwargs):
        super().__init__(piece_type, name, *args, **kwargs)
        self._tt: Dict[Tuple, Tuple[int, float, Optional[Position]]] = {}
        self._history: Dict[Position, int] = {}
        self._start_time: float = 0.0
        self._soft_deadline: float = 0.0
        self._root_best_move: Optional[Position] = None
        self._root_depth_reached: int = 0

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs
    ) -> Action:
        self._start_time = time.perf_counter()
        self._soft_deadline = self._start_time + self._allocate_time(current_state, remaining_time)
        self._root_best_move = None
        self._root_depth_reached = 0

        if len(self._tt) > 50000:
            self._tt.clear()
        possible_actions = list(current_state.get_possible_stateful_actions())
        if not possible_actions:
            raise RuntimeError("No legal actions available.")
        if len(possible_actions) == 1:
            return possible_actions[0]

        env = current_state.get_rep().get_env()
        dim = current_state.get_rep().get_dimensions()[0]
        my_id = self.get_id()

        # Opening: central control matters a lot in Hex.
        if len(env) == 0:
            centers = [
                (dim // 2 - 1, dim // 2 - 1),
                (dim // 2 - 1, dim // 2),
                (dim // 2, dim // 2 - 1),
                (dim // 2, dim // 2),
            ]
            return min(
                possible_actions,
                key=lambda a: min(self._hex_distance(self._action_position(a), c) for c in centers)
            )

        # Tactical check 1: immediate win
        for action in possible_actions:
            next_state = action.get_next_game_state()
            if next_state.is_done() and next_state.get_scores().get(my_id, 0) == 1:
                return action

        # Tactical check 2: immediate opponent win threats
        opponent_piece = self._opponent_piece(self.piece_type)
        opponent_winning_cells = self._immediate_winning_cells(current_state, opponent_piece)

        if opponent_winning_cells:
            blocking_actions = [
                a for a in possible_actions
                if self._action_position(a) in opponent_winning_cells
            ]
            if len(blocking_actions) == 1:
                return blocking_actions[0]
            if blocking_actions:
                possible_actions = blocking_actions

        ordered_actions = self._order_actions(current_state, possible_actions, opponent_winning_cells)
        best_action = ordered_actions[0]
        best_score = -math.inf

        depth = 1
        while True:
            try:
                score, action = self._search_root(
                    current_state,
                    ordered_actions,
                    depth,
                    opponent_winning_cells,
                )
                if action is not None:
                    best_action = action
                    best_score = score
                    self._root_best_move = self._action_position(action)
                    self._root_depth_reached = depth
                    ordered_actions = self._order_actions(
                        current_state,
                        possible_actions,
                        opponent_winning_cells,
                    )
                depth += 1
                if abs(best_score) >= WIN_SCORE // 2:
                    break
            except SearchTimeout:
                break

        return best_action


    def _search_root(
        self,
        state: GameStateHex,
        actions: List[Action],
        depth: int,
        opponent_winning_cells: Optional[set[Position]] = None,
    ) -> Tuple[float, Optional[Action]]:
        alpha = -math.inf
        beta = math.inf
        best_value = -math.inf
        best_action = None

        ordered = self._order_actions(state, actions, opponent_winning_cells)

        for action in ordered:
            self._check_time()
            value = self._alphabeta(
                action.get_next_game_state(),
                depth - 1,
                alpha,
                beta,
            )
            if value > best_value:
                best_value = value
                best_action = action
            alpha = max(alpha, best_value)

        return best_value, best_action
    
    

    def _alphabeta(self, state: GameStateHex, depth: int, alpha: float, beta: float) -> float:
        self._check_time()

        key = self._hash_state(state)
        cached = self._tt.get(key)
        if cached is not None:
            cached_depth, cached_score, _ = cached
            if cached_depth >= depth:
                return cached_score

        if state.is_done() or depth == 0:
            score = self._evaluate(state)
            self._tt[key] = (depth, score, None)
            return score

        active_piece = state.get_active_player().get_piece_type()
        maximizing = active_piece == self.piece_type

        actions = list(state.get_possible_stateful_actions())
        actions = self._order_actions(state, actions)

        limit = self._beam_width(state, depth)
        if len(actions) > limit:
            actions = actions[:limit]

        best_move = None

        if maximizing:
            value = -math.inf
            for action in actions:
                child = action.get_next_game_state()
                value = max(value, self._alphabeta(child, depth - 1, alpha, beta))
                if value > alpha:
                    alpha = value
                    best_move = self._action_position(action)
                if alpha >= beta:
                    pos = self._action_position(action)
                    self._history[pos] = self._history.get(pos, 0) + depth * depth
                    break
        else:
            value = math.inf
            for action in actions:
                child = action.get_next_game_state()
                value = min(value, self._alphabeta(child, depth - 1, alpha, beta))
                if value < beta:
                    beta = value
                    best_move = self._action_position(action)
                if alpha >= beta:
                    pos = self._action_position(action)
                    self._history[pos] = self._history.get(pos, 0) + depth * depth
                    break

        self._tt[key] = (depth, value, best_move)
        return value

    def _evaluate(self, state: GameStateHex) -> float:
        my_id = self.get_id()
        if state.is_done():
            return WIN_SCORE if state.get_scores().get(my_id, 0) == 1 else -WIN_SCORE

        my_dist, my_reach = self._shortest_path_metrics(state, self.piece_type)
        opp_piece = self._opponent_piece(self.piece_type)
        opp_dist, opp_reach = self._shortest_path_metrics(state, opp_piece)

        my_groups = self._count_groups(state, self.piece_type)
        opp_groups = self._count_groups(state, opp_piece)

        my_edges = self._edge_contacts(state, self.piece_type)
        opp_edges = self._edge_contacts(state, opp_piece)

        my_bridges = self._virtual_bridge_potential(state, self.piece_type)
        opp_bridges = self._virtual_bridge_potential(state, opp_piece)

        my_centrality = self._central_control(state, self.piece_type)
        opp_centrality = self._central_control(state, opp_piece)

        score = 0.0
        score += 40.0 * (opp_dist - my_dist)
        score += 3.0 * (my_reach - opp_reach)
        score += 14.0 * (opp_groups - my_groups)
        score += 8.0 * (my_edges - opp_edges)
        score += 3.5 * (my_bridges - opp_bridges)
        score += 1.2 * (my_centrality - opp_centrality)

        if state.get_active_player().get_piece_type() == self.piece_type:
            score += 0.2
        else:
            score -= 0.2

        return score

    def _shortest_path_metrics(self, state: GameStateHex, piece_type: str) -> Tuple[float, int]:
        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        dist: Dict[Position, int] = {}
        heap: List[Tuple[int, Position]] = []
        reachable = 0

        def cell_cost(pos: Position) -> Optional[int]:
            piece = env.get(pos)
            if piece is None:
                return 1
            t = piece.get_type()
            if t == piece_type:
                return 0
            return None

        if piece_type == "R":
            starts = [(0, j) for j in range(dim)]
            target = lambda p: p[0] == dim - 1
        else:
            starts = [(i, 0) for i in range(dim)]
            target = lambda p: p[1] == dim - 1

        for pos in starts:
            cost = cell_cost(pos)
            if cost is None:
                continue
            if cost < dist.get(pos, INF):
                dist[pos] = cost
                heapq.heappush(heap, (cost, pos))

        best = INF
        while heap:
            cur, pos = heapq.heappop(heap)
            if cur != dist.get(pos):
                continue
            reachable += 1
            if target(pos):
                best = cur
                break
            for _name, (kind, nxt) in state.get_neighbours(*pos).items():
                if kind == "OUTSIDE":
                    continue
                cost = cell_cost(nxt)
                if cost is None:
                    continue
                nd = cur + cost
                if nd < dist.get(nxt, INF):
                    dist[nxt] = nd
                    heapq.heappush(heap, (nd, nxt))

        if best == INF:
            best = dim * dim
        return float(best), reachable

    def _count_groups(self, state: GameStateHex, piece_type: str) -> int:
        env = state.get_rep().get_env()
        seen = set()
        groups = 0

        for pos, piece in env.items():
            if piece.get_type() != piece_type or pos in seen:
                continue
            groups += 1
            stack = [pos]
            seen.add(pos)
            while stack:
                cur = stack.pop()
                for _name, (kind, nxt) in state.get_neighbours(*cur).items():
                    if kind == piece_type and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)

        return groups

    def _edge_contacts(self, state: GameStateHex, piece_type: str) -> int:
        env = state.get_rep().get_env()
        dim = state.get_rep().get_dimensions()[0]
        count = 0

        for (i, j), piece in env.items():
            if piece.get_type() != piece_type:
                continue
            if piece_type == "R":
                if i == 0 or i == dim - 1:
                    count += 1
            else:
                if j == 0 or j == dim - 1:
                    count += 1

        return count

    def _virtual_bridge_potential(self, state: GameStateHex, piece_type: str) -> int:
        env = state.get_rep().get_env()
        score = 0

        bridge_patterns = [
            ((1, 0), (0, 1), (1, 1)),
            ((0, 1), (-1, 1), (-1, 2)),
            ((-1, 0), (0, -1), (-1, -1)),
            ((0, -1), (1, -1), (1, -2)),
            ((1, -1), (1, 0), (2, -1)),
            ((-1, 1), (-1, 0), (-2, 1)),
        ]

        for (i, j), piece in env.items():
            if piece.get_type() != piece_type:
                continue
            for c1, c2, endpoint_delta in bridge_patterns:
                end = (i + endpoint_delta[0], j + endpoint_delta[1])
                carrier1 = (i + c1[0], j + c1[1])
                carrier2 = (i + c2[0], j + c2[1])

                if not state.in_board(end) or not state.in_board(carrier1) or not state.in_board(carrier2):
                    continue

                end_piece = env.get(end)
                if end_piece is None or end_piece.get_type() != piece_type:
                    continue

                k1 = env.get(carrier1)
                k2 = env.get(carrier2)

                if (k1 is None or k1.get_type() == piece_type) and (k2 is None or k2.get_type() == piece_type):
                    score += 1

        return score // 2

    def _central_control(self, state: GameStateHex, piece_type: str) -> float:
        dim = state.get_rep().get_dimensions()[0]
        center = (dim - 1) / 2.0
        total = 0.0

        for (i, j), piece in state.get_rep().get_env().items():
            if piece.get_type() != piece_type:
                continue
            total -= abs(i - center) + abs(j - center)

        return total

    def _immediate_winning_cells(self, state: GameStateHex, piece_type: str) -> set[Position]:
        winners = set()

        candidate_positions = self._candidate_positions(state)
        for pos in candidate_positions:
            if self._has_connection_with_virtual_move(state, pos, piece_type):
                winners.add(pos)

        return winners

    def _has_connection_with_virtual_move(self, state: GameStateHex, move: Position, piece_type: str) -> bool:
        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        visited = set()

        def occupied_by_me(pos: Position) -> bool:
            if pos == move:
                return True
            piece = env.get(pos)
            return piece is not None and piece.get_type() == piece_type

        stack = []
        if piece_type == "R":
            for j in range(dim):
                pos = (0, j)
                if occupied_by_me(pos):
                    stack.append(pos)
                    visited.add(pos)
            goal = lambda p: p[0] == dim - 1
        else:
            for i in range(dim):
                pos = (i, 0)
                if occupied_by_me(pos):
                    stack.append(pos)
                    visited.add(pos)
            goal = lambda p: p[1] == dim - 1

        while stack:
            cur = stack.pop()
            if goal(cur):
                return True
            for _name, (kind, nxt) in state.get_neighbours(*cur).items():
                if kind == "OUTSIDE" or nxt in visited:
                    continue
                if occupied_by_me(nxt):
                    visited.add(nxt)
                    stack.append(nxt)

        return False

    def _order_actions(
        self,
        state: GameStateHex,
        actions: List[Action],
        urgent_blocks: Optional[set[Position]] = None,
    ) -> List[Action]:
        env = state.get_rep().get_env()
        dim = state.get_rep().get_dimensions()[0]
        active_piece = state.get_active_player().get_piece_type()
        maximizing = active_piece == self.piece_type

        if len(env) >= 2:
            candidate_positions = self._candidate_positions(state)
            filtered = [a for a in actions if self._action_position(a) in candidate_positions]
            if filtered:
                actions = filtered

        tt_move = None
        cached = self._tt.get(self._hash_state(state))
        if cached is not None:
            tt_move = cached[2]

        center = (dim - 1) / 2.0

        def key(action: Action):
            pos = self._action_position(action)
            i, j = pos
            next_state = action.get_next_game_state()

            terminal_bonus = 0
            if next_state.is_done():
                terminal_bonus = WIN_SCORE // 10 if next_state.get_scores().get(self.get_id(), 0) == 1 else -WIN_SCORE // 10

            block_bonus = 3000 if urgent_blocks and pos in urgent_blocks else 0
            tt_bonus = 2000 if tt_move is not None and pos == tt_move else 0
            hist_bonus = self._history.get(pos, 0)

            same_adj = 0
            opp_adj = 0
            empty_adj = 0
            for _name, (kind, _nxt) in state.get_neighbours(i, j).items():
                if kind == active_piece:
                    same_adj += 1
                elif kind == self._opponent_piece(active_piece):
                    opp_adj += 1
                elif kind == "EMPTY":
                    empty_adj += 1

            center_bonus = -(abs(i - center) + abs(j - center))
            edge_bonus = -abs(i - center) if active_piece == "R" else -abs(j - center)

            quick_eval = 0.0
            if len(actions) <= 20:
                quick_eval = self._evaluate(next_state)
                if not maximizing:
                    quick_eval = -quick_eval
            return (
                terminal_bonus
                + block_bonus
                + tt_bonus
                + hist_bonus
                + 40 * same_adj
                - 12 * opp_adj
                + 4 * empty_adj
                + 3 * center_bonus
                + 2 * edge_bonus
                + quick_eval
            )

        return sorted(actions, key=key, reverse=True)

    def _candidate_positions(self, state: GameStateHex) -> set[Position]:
        env = state.get_rep().get_env()
        dim = state.get_rep().get_dimensions()[0]

        if not env:
            return {
                (dim // 2 - 1, dim // 2 - 1),
                (dim // 2 - 1, dim // 2),
                (dim // 2, dim // 2 - 1),
                (dim // 2, dim // 2),
            }

        empties = set(state.get_rep().get_empty())
        candidates = set()
        radius = 2 if len(env) < 40 else 1

        for stone in env.keys():
            si, sj = stone
            for i in range(max(0, si - radius), min(dim, si + radius + 1)):
                for j in range(max(0, sj - radius), min(dim, sj + radius + 1)):
                    pos = (i, j)
                    if pos in empties and self._hex_distance(stone, pos) <= radius:
                        candidates.add(pos)

        return candidates if candidates else empties


    def _beam_width(self, state: GameStateHex, depth: int) -> int:
        total = state.get_rep().get_dimensions()[0] * state.get_rep().get_dimensions()[1]
        empties = total - len(state.get_rep().get_env())

        if empties > 150:
            return 14 if depth >= 3 else 20
        if empties > 100:
            return 18 if depth >= 3 else 26
        if empties > 50:
            return 22 if depth >= 3 else 30
        return 36


    def _allocate_time(self, state: GameStateHex, remaining_time: float) -> float:
        total = state.get_rep().get_dimensions()[0] * state.get_rep().get_dimensions()[1]
        empties = total - len(state.get_rep().get_env())
        my_turns_left = max(1, (empties + 1) // 2)
        baseline = remaining_time / (my_turns_left + 4)

        if empties > 160:
            factor = 1.4
        elif empties > 100:
            factor = 1.1
        elif empties > 50:
            factor = 0.9
        else:
            factor = 0.7

        budget = baseline * factor
        budget = max(0.25, min(8.0, budget))

        if remaining_time < 20:
            budget = max(0.1, min(1.0, remaining_time / 8))

        return budget

    def _check_time(self) -> None:
        if time.perf_counter() >= self._soft_deadline - 0.01:
            raise SearchTimeout()

    def _hash_state(self, state: GameStateHex) -> Tuple:
        env_items = tuple(
            sorted((pos, piece.get_type()) for pos, piece in state.get_rep().get_env().items())
        )
        return (state.get_active_player().get_piece_type(), env_items)

    def _action_position(self, action: Action) -> Position:
        current_env = action.get_current_game_state().get_rep().get_env()
        next_env = action.get_next_game_state().get_rep().get_env()
        diff = set(next_env.keys()) - set(current_env.keys())
        if len(diff) == 1:
            return diff.pop()
        raise RuntimeError("Could not extract action position.")

    @staticmethod
    def _opponent_piece(piece_type: str) -> str:
        return "B" if piece_type == "R" else "R"

    @staticmethod
    def _hex_distance(a: Position, b: Position) -> int:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return max(abs(dx), abs(dy), abs(dx + dy))