from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

Pos = Tuple[int, int]


@dataclass
class MCTSNode:
    state: GameStateHex
    parent: Optional["MCTSNode"] = None
    move: Optional[Pos] = None
    player_to_move: Optional[str] = None
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: Dict[Pos, "MCTSNode"] = field(default_factory=dict)
    untried_moves: List[Pos] = field(default_factory=list)
    amaf_visits: Dict[Pos, int] = field(default_factory=dict)
    amaf_value_sum: Dict[Pos, float] = field(default_factory=dict)

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    def fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0


class MyPlayer(PlayerHex):
    """
    MCTS Hex player strengthened with ideas inspired by strong Hex programs:
    - good root pre-search (instant win / forced block)
    - heavy playouts instead of random playouts
    - move priors and progressive bias
    - light RAVE/AMAF blending
    - candidate pruning based on connection-cost heuristics

    This stays within the project constraints:
    - Python only
    - no GPU
    - no multithreading
    - only my_player.py needs to be changed
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer", *args) -> None:
        super().__init__(piece_type, name, *args)

        self._rng = random.Random(8175)
        self._last_root_stats: Dict[Pos, Tuple[int, float, float]] = {}

        # Time management.
        self._safety_margin = 0.25
        self._min_turn_time = 0.04
        self._max_turn_fraction = 0.24
        self._unstable_extension_ratio = 0.50

        # MCTS tuning.
        self._exploration_c = 0.95
        self._progressive_bias = 0.80
        self._rave_k = 220.0
        self._expand_threshold = 1

        # Candidate limits.
        self._root_candidates_early = 24
        self._root_candidates_mid = 18
        self._root_candidates_late = 12
        self._node_candidates = 14
        self._rollout_candidates = 8

        # Rollout / leaf evaluation.
        self._rollout_switch_empties = 22
        self._simulation_depth_cap = 120
        self._epsilon_rollout = 0.10

        # Per-turn caches, reset inside compute_action.
        self._conn_cache: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str, Optional[Pos]], float] = {}
        self._winner_cache: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str, Pos], bool] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs,
    ) -> Action:
        self._conn_cache = {}
        self._winner_cache = {}

        legal_actions = list(current_state.get_possible_stateless_actions())
        if not legal_actions:
            raise RuntimeError("No legal actions available.")
        if len(legal_actions) == 1:
            return legal_actions[0]

        my_color = self.piece_type
        opp_color = self._opponent(my_color)
        legal_by_pos = {tuple(a.data["position"]): a for a in legal_actions}
        legal_positions = list(legal_by_pos.keys())
        dim = current_state.get_rep().get_dimensions()[0]
        empties = len(legal_positions)

        # 1) Immediate tactical checks.
        win_pos = self._find_immediate_win_position(current_state, my_color, legal_positions)
        if win_pos is not None:
            return legal_by_pos[win_pos]

        block_pos = self._find_immediate_win_position(current_state, opp_color, legal_positions)
        if block_pos is not None:
            return legal_by_pos[block_pos]

        # 2) Strong opening preference.
        opening = self._opening_move(current_state, legal_by_pos)
        if opening is not None:
            return opening

        # 3) If very low on time, trust heuristic ordering.
        budget = self._allocate_time_budget(current_state, remaining_time, empties, dim)
        root_ranked = self._generate_candidate_moves(
            current_state,
            my_color,
            legal_positions,
            limit=self._root_limit_for_phase(empties, dim),
            center_weight=0.14,
            tactical_weight=1.25,
        )
        if not root_ranked:
            return next(iter(legal_by_pos.values()))
        if budget < 0.08:
            return legal_by_pos[root_ranked[0][0]]

        root = MCTSNode(
            state=current_state,
            parent=None,
            move=None,
            player_to_move=current_state.get_active_player().get_piece_type(),
            prior=0.0,
            untried_moves=[p for p, _ in reversed(root_ranked)],
        )

        deadline = time.perf_counter() + budget
        iterations = 0

        while time.perf_counter() < deadline:
            node = root
            state = current_state
            path: List[MCTSNode] = [root]
            played_moves_by_player: Dict[str, Set[Pos]] = {"R": set(), "B": set()}

            # Selection.
            while node.children and node.fully_expanded() and not state.is_done():
                node = self._select_child(node)
                state = node.state
                path.append(node)
                if node.move is not None and node.parent is not None and node.parent.player_to_move is not None:
                    played_moves_by_player[node.parent.player_to_move].add(node.move)

            # Expansion.
            if not state.is_done() and node.untried_moves and node.visits >= self._expand_threshold:
                pos = node.untried_moves.pop()
                action = self._action_from_position(state, pos)
                next_state = state.apply_action(action)
                child = MCTSNode(
                    state=next_state,
                    parent=node,
                    move=pos,
                    player_to_move=next_state.get_active_player().get_piece_type(),
                    prior=self._state_prior(next_state, my_color),
                    untried_moves=self._generate_child_untried_moves(next_state),
                )
                node.children[pos] = child
                node = child
                state = next_state
                path.append(node)
                if child.move is not None and child.parent is not None and child.parent.player_to_move is not None:
                    played_moves_by_player[child.parent.player_to_move].add(child.move)

            # Simulation.
            result, rollout_moves = self._simulate(state, my_color, deadline)
            played_moves_by_player["R"].update(rollout_moves["R"])
            played_moves_by_player["B"].update(rollout_moves["B"])

            # Backpropagation + AMAF/RAVE.
            for nd in reversed(path):
                nd.visits += 1
                nd.value_sum += result

                mover = nd.player_to_move
                if mover is not None:
                    for mv in played_moves_by_player[mover]:
                        nd.amaf_visits[mv] = nd.amaf_visits.get(mv, 0) + 1
                        nd.amaf_value_sum[mv] = nd.amaf_value_sum.get(mv, 0.0) + result

            iterations += 1

        # Search extension when unstable: if best-by-visits disagrees with best-by-Q.
        if root.children and remaining_time > 1.5:
            best_visit_move = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
            best_q_move = max(root.children.items(), key=lambda kv: kv[1].q())[0]
            if best_visit_move != best_q_move:
                extra_budget = min(
                    budget * self._unstable_extension_ratio,
                    max(self._min_turn_time, remaining_time * 0.06),
                )
                extra_deadline = time.perf_counter() + extra_budget
                while time.perf_counter() < extra_deadline:
                    node = root
                    state = current_state
                    path: List[MCTSNode] = [root]
                    played_moves_by_player: Dict[str, Set[Pos]] = {"R": set(), "B": set()}
                    while node.children and node.fully_expanded() and not state.is_done():
                        node = self._select_child(node)
                        state = node.state
                        path.append(node)
                        if node.move is not None and node.parent is not None and node.parent.player_to_move is not None:
                            played_moves_by_player[node.parent.player_to_move].add(node.move)
                    if not state.is_done() and node.untried_moves and node.visits >= self._expand_threshold:
                        pos = node.untried_moves.pop()
                        action = self._action_from_position(state, pos)
                        next_state = state.apply_action(action)
                        child = MCTSNode(
                            state=next_state,
                            parent=node,
                            move=pos,
                            player_to_move=next_state.get_active_player().get_piece_type(),
                            prior=self._state_prior(next_state, my_color),
                            untried_moves=self._generate_child_untried_moves(next_state),
                        )
                        node.children[pos] = child
                        node = child
                        state = next_state
                        path.append(node)
                        if child.move is not None and child.parent is not None and child.parent.player_to_move is not None:
                            played_moves_by_player[child.parent.player_to_move].add(child.move)
                    result, rollout_moves = self._simulate(state, my_color, extra_deadline)
                    played_moves_by_player["R"].update(rollout_moves["R"])
                    played_moves_by_player["B"].update(rollout_moves["B"])
                    for nd in reversed(path):
                        nd.visits += 1
                        nd.value_sum += result
                        mover = nd.player_to_move
                        if mover is not None:
                            for mv in played_moves_by_player[mover]:
                                nd.amaf_visits[mv] = nd.amaf_visits.get(mv, 0) + 1
                                nd.amaf_value_sum[mv] = nd.amaf_value_sum.get(mv, 0.0) + result

        if not root.children:
            return legal_by_pos[root_ranked[0][0]]

        self._last_root_stats = {}
        for pos, child in root.children.items():
            self._last_root_stats[pos] = (child.visits, child.q(), child.prior)

        best_pos = max(
            root.children.items(),
            key=lambda kv: (kv[1].visits, kv[1].q(), kv[1].prior),
        )[0]
        return legal_by_pos[best_pos]

    # ------------------------------------------------------------------
    # Time management
    # ------------------------------------------------------------------

    def _allocate_time_budget(
        self,
        state: GameStateHex,
        remaining_time: float,
        empties: int,
        dim: int,
    ) -> float:
        my_turns_left = max(1, (empties + 1) // 2)
        even_split = max(self._min_turn_time, (remaining_time - self._safety_margin) / my_turns_left)

        progress = state.get_step() / float(dim * dim)
        phase_boost = 1.0
        if progress < 0.10:
            phase_boost = 1.45
        elif progress < 0.35:
            phase_boost = 1.18
        elif progress > 0.82:
            phase_boost = 0.72

        budget = even_split * phase_boost
        budget = min(budget, max(self._min_turn_time, remaining_time * self._max_turn_fraction))
        budget = min(budget, max(self._min_turn_time, remaining_time - self._safety_margin))
        return max(self._min_turn_time, budget)

    # ------------------------------------------------------------------
    # Selection / expansion
    # ------------------------------------------------------------------

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        log_parent = math.log(max(1, node.visits))

        def score(item: Tuple[Pos, MCTSNode]) -> float:
            move, child = item
            if child.visits == 0:
                q = 0.5
                u = float("inf")
            else:
                q = child.q()
                u = self._exploration_c * math.sqrt(log_parent / child.visits)

            # RAVE / AMAF blend.
            amaf_n = node.amaf_visits.get(move, 0)
            if amaf_n > 0:
                amaf_q = node.amaf_value_sum.get(move, 0.0) / amaf_n
                beta = math.sqrt(self._rave_k / (3.0 * node.visits + self._rave_k))
                blended = (1.0 - beta) * q + beta * amaf_q
            else:
                blended = q

            progressive = self._progressive_bias * child.prior / (1 + child.visits)
            return blended + u + progressive

        return max(node.children.items(), key=score)[1]

    def _generate_child_untried_moves(self, state: GameStateHex) -> List[Pos]:
        empties = self._empty_positions(state)
        if not empties:
            return []
        active = state.get_active_player().get_piece_type()
        ranked = self._generate_candidate_moves(
            state,
            active,
            empties,
            limit=min(self._node_candidates, len(empties)),
            center_weight=0.10,
            tactical_weight=1.05,
        )
        return [p for p, _ in reversed(ranked)]

    # ------------------------------------------------------------------
    # Rollouts
    # ------------------------------------------------------------------

    def _simulate(self, state: GameStateHex, my_color: str, deadline: float) -> Tuple[float, Dict[str, Set[Pos]]]:
        winner = self._winner_color(state)
        if winner is not None:
            return (1.0 if winner == my_color else 0.0), {"R": set(), "B": set()}

        rollout_state = state
        played = {"R": set(), "B": set()}
        depth = 0

        while not rollout_state.is_done():
            if time.perf_counter() >= deadline:
                break

            empties = self._empty_positions(rollout_state)
            if not empties:
                break

            if len(empties) <= self._rollout_switch_empties or depth >= self._simulation_depth_cap:
                return self._heuristic_terminal_estimate(rollout_state, my_color), played

            active = rollout_state.get_active_player().get_piece_type()
            opp = self._opponent(active)

            # Tactical rollout checks.
            win_pos = self._find_immediate_win_position(rollout_state, active, empties)
            if win_pos is not None:
                rollout_state = rollout_state.apply_action(StatelessAction({"piece": active, "position": win_pos}))
                played[active].add(win_pos)
                depth += 1
                continue

            block_pos = self._find_immediate_win_position(rollout_state, opp, empties)
            if block_pos is not None:
                rollout_state = rollout_state.apply_action(StatelessAction({"piece": active, "position": block_pos}))
                played[active].add(block_pos)
                depth += 1
                continue

            ranked = self._generate_candidate_moves(
                rollout_state,
                active,
                empties,
                limit=min(self._rollout_candidates, len(empties)),
                center_weight=0.08,
                tactical_weight=0.95,
            )
            if not ranked:
                pos = self._rng.choice(empties)
            elif self._rng.random() < self._epsilon_rollout:
                pos = self._rng.choice([p for p, _ in ranked])
            else:
                pos = self._sample_softmax(ranked)

            rollout_state = rollout_state.apply_action(StatelessAction({"piece": active, "position": pos}))
            played[active].add(pos)
            depth += 1

        winner = self._winner_color(rollout_state)
        if winner is not None:
            return (1.0 if winner == my_color else 0.0), played
        return self._heuristic_terminal_estimate(rollout_state, my_color), played

    # ------------------------------------------------------------------
    # Candidate generation / move ordering
    # ------------------------------------------------------------------

    def _root_limit_for_phase(self, empties: int, dim: int) -> int:
        filled = dim * dim - empties
        if filled < 20:
            return self._root_candidates_early
        if filled < 100:
            return self._root_candidates_mid
        return self._root_candidates_late

    def _generate_candidate_moves(
        self,
        state: GameStateHex,
        color: str,
        legal_positions: List[Pos],
        limit: int,
        center_weight: float,
        tactical_weight: float,
    ) -> List[Tuple[Pos, float]]:
        dim = state.get_rep().get_dimensions()[0]
        center = (dim - 1) / 2.0
        opp = self._opponent(color)
        env = state.get_rep().get_env()

        my_before = self._connection_cost(state, color)
        opp_before = self._connection_cost(state, opp)
        frontier = self._frontier_cells(state)

        urgent: List[Tuple[Pos, float]] = []
        normal: List[Tuple[Pos, float]] = []

        for pos in legal_positions:
            my_after = self._connection_cost_with_virtual_move(state, color, pos)
            opp_after = self._connection_cost_with_virtual_move(state, opp, pos)

            improve_me = my_before - my_after
            hurt_opp = opp_before - opp_after
            bridge_me = self._bridge_potential(state, color, pos)
            bridge_opp = self._bridge_potential(state, opp, pos)
            n_my, n_opp = self._colored_neighbor_counts(state, pos, color, opp)

            frontier_bonus = 0.0
            if pos in frontier:
                frontier_bonus = 0.9
            elif len(env) > 10:
                frontier_bonus = -0.30

            axis_bonus = self._axis_progress_bonus(pos, color, dim)
            center_score = -center_weight * (abs(pos[0] - center) + abs(pos[1] - center))
            urgency = 0.0
            if my_after <= 1.0:
                urgency += 6.0
            if opp_after <= 1.0:
                urgency += 5.0

            score = (
                tactical_weight * (1.55 * improve_me + 1.25 * hurt_opp)
                + 0.70 * bridge_me
                + 0.52 * bridge_opp
                + 0.20 * n_my
                + 0.16 * n_opp
                + 0.55 * frontier_bonus
                + 0.22 * axis_bonus
                + center_score
                + urgency
            )

            item = (pos, score)
            if urgency > 0.0:
                urgent.append(item)
            else:
                normal.append(item)

        urgent.sort(key=lambda x: x[1], reverse=True)
        normal.sort(key=lambda x: x[1], reverse=True)
        ranked = urgent + normal

        chosen: List[Tuple[Pos, float]] = []
        used: Set[Pos] = set()
        for pos, score in ranked:
            if len(chosen) >= limit:
                break
            if len(chosen) < min(5, limit):
                chosen.append((pos, score))
                used.add(pos)
                continue
            if all(self._hex_distance(pos, p2) >= 2 for p2, _ in chosen[-5:]):
                chosen.append((pos, score))
                used.add(pos)

        if len(chosen) < min(limit, len(ranked)):
            for pos, score in ranked:
                if len(chosen) >= limit:
                    break
                if pos not in used:
                    chosen.append((pos, score))
                    used.add(pos)

        return chosen

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _state_prior(self, state: GameStateHex, my_color: str) -> float:
        active = state.get_active_player().get_piece_type()
        opp = self._opponent(active)
        d_active = self._connection_cost(state, active)
        d_opp = self._connection_cost(state, opp)
        # Scale into [0,1].
        return self._sigmoid((d_opp - d_active) / 3.2)

    def _heuristic_terminal_estimate(self, state: GameStateHex, my_color: str) -> float:
        winner = self._winner_color(state)
        if winner is not None:
            return 1.0 if winner == my_color else 0.0
        opp = self._opponent(my_color)
        my_cost = self._connection_cost(state, my_color)
        opp_cost = self._connection_cost(state, opp)
        diff = opp_cost - my_cost
        # Add a tiny local control term.
        control = self._local_control(state, my_color) - self._local_control(state, opp)
        return self._sigmoid((diff + 0.18 * control) / 2.8)

    def _local_control(self, state: GameStateHex, color: str) -> float:
        opp = self._opponent(color)
        total = 0.0
        for pos in self._empty_positions(state):
            n_my, n_opp = self._colored_neighbor_counts(state, pos, color, opp)
            total += 0.55 * n_my - 0.45 * n_opp
        return total

    # ------------------------------------------------------------------
    # Connection cost / winner checks
    # ------------------------------------------------------------------

    def _connection_cost(self, state: GameStateHex, color: str) -> float:
        return self._dijkstra_connection_cost(state, color, None)

    def _connection_cost_with_virtual_move(self, state: GameStateHex, color: str, move: Pos) -> float:
        return self._dijkstra_connection_cost(state, color, move)

    def _board_signature(self, state: GameStateHex) -> Tuple[Tuple[int, int, str], ...]:
        env = state.get_rep().get_env()
        return tuple(sorted((i, j, piece.get_type()) for (i, j), piece in env.items()))

    def _dijkstra_connection_cost(self, state: GameStateHex, color: str, virtual_move: Optional[Pos]) -> float:
        sig = self._board_signature(state)
        key = (sig, color, virtual_move)
        cached = self._conn_cache.get(key)
        if cached is not None:
            return cached

        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        opp = self._opponent(color)
        INF = 10 ** 9
        dist = [[INF] * dim for _ in range(dim)]
        pq: List[Tuple[int, Pos]] = []

        def cell_type(pos: Pos) -> str:
            if virtual_move is not None and pos == virtual_move:
                return color
            piece = env.get(pos)
            if piece is None:
                return "EMPTY"
            return piece.get_type()

        if color == "R":
            starts = [(0, j) for j in range(dim)]
            target = lambda p: p[0] == dim - 1
        else:
            starts = [(i, 0) for i in range(dim)]
            target = lambda p: p[1] == dim - 1

        for pos in starts:
            t = cell_type(pos)
            if t == opp:
                continue
            c = 0 if t == color else 1
            dist[pos[0]][pos[1]] = c
            heapq.heappush(pq, (c, pos))

        while pq:
            cur_d, pos = heapq.heappop(pq)
            i, j = pos
            if cur_d != dist[i][j]:
                continue
            if target(pos):
                self._conn_cache[key] = float(cur_d)
                return float(cur_d)
            for _name, (_kind, nxt) in state.get_neighbours(i, j).items():
                ni, nj = nxt
                if ni < 0 or nj < 0 or ni >= dim or nj >= dim:
                    continue
                t = cell_type(nxt)
                if t == opp:
                    continue
                step = 0 if t == color else 1
                nd = cur_d + step
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    heapq.heappush(pq, (nd, nxt))

        self._conn_cache[key] = float(INF)
        return float(INF)

    def _find_immediate_win_position(self, state: GameStateHex, color: str, legal_positions: List[Pos]) -> Optional[Pos]:
        for pos in legal_positions:
            if self._is_winning_virtual_move(state, color, pos):
                return pos
        return None

    def _is_winning_virtual_move(self, state: GameStateHex, color: str, pos: Pos) -> bool:
        sig = self._board_signature(state)
        key = (sig, color, pos)
        cached = self._winner_cache.get(key)
        if cached is not None:
            return cached

        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        visited: Set[Pos] = set()

        def cell_is_color(p: Pos) -> bool:
            if p == pos:
                return True
            piece = env.get(p)
            return piece is not None and piece.get_type() == color

        def dfs(p: Pos) -> bool:
            if p in visited:
                return False
            visited.add(p)
            if color == "R" and p[0] == dim - 1:
                return True
            if color == "B" and p[1] == dim - 1:
                return True
            for _name, (_kind, nxt) in state.get_neighbours(p[0], p[1]).items():
                ni, nj = nxt
                if ni < 0 or nj < 0 or ni >= dim or nj >= dim:
                    continue
                if cell_is_color(nxt) and nxt not in visited:
                    if dfs(nxt):
                        return True
            return False

        if color == "R":
            starts = [(0, j) for j in range(dim)]
        else:
            starts = [(i, 0) for i in range(dim)]

        for st in starts:
            if cell_is_color(st):
                if dfs(st):
                    self._winner_cache[key] = True
                    return True

        self._winner_cache[key] = False
        return False

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    def _frontier_cells(self, state: GameStateHex) -> Set[Pos]:
        env = state.get_rep().get_env()
        frontier: Set[Pos] = set()
        for (i, j) in env.keys():
            for _name, (kind, pos) in state.get_neighbours(i, j).items():
                if kind == "EMPTY":
                    frontier.add(pos)
        return frontier

    def _bridge_potential(self, state: GameStateHex, color: str, pos: Pos) -> float:
        env = state.get_rep().get_env()
        dim = state.get_rep().get_dimensions()[0]
        i, j = pos
        val = 0.0
        patterns = [
            ((i - 1, j), (i, j + 1), (i - 1, j + 1)),
            ((i, j - 1), (i + 1, j), (i + 1, j - 1)),
            ((i - 1, j + 1), (i + 1, j), (i, j + 1)),
            ((i - 1, j), (i + 1, j - 1), (i, j - 1)),
        ]
        opp = self._opponent(color)
        for a, b, m in patterns:
            if not self._in_bounds(a, dim) or not self._in_bounds(b, dim):
                continue
            pa = env.get(a)
            pb = env.get(b)
            own_a = pa is not None and pa.get_type() == color
            own_b = pb is not None and pb.get_type() == color
            if own_a and own_b:
                val += 1.15
            elif own_a or own_b:
                val += 0.30
            if self._in_bounds(m, dim):
                pm = env.get(m)
                if pm is not None and pm.get_type() == opp:
                    val -= 0.25
        return val

    def _colored_neighbor_counts(self, state: GameStateHex, pos: Pos, color: str, opp: str) -> Tuple[int, int]:
        i, j = pos
        my_n = 0
        opp_n = 0
        for _name, (kind, _npos) in state.get_neighbours(i, j).items():
            if kind == color:
                my_n += 1
            elif kind == opp:
                opp_n += 1
        return my_n, opp_n

    def _axis_progress_bonus(self, pos: Pos, color: str, dim: int) -> float:
        if color == "R":
            return 1.0 - abs((dim - 1) / 2.0 - pos[0]) / dim
        return 1.0 - abs((dim - 1) / 2.0 - pos[1]) / dim

    # ------------------------------------------------------------------
    # Openings / utility
    # ------------------------------------------------------------------

    def _opening_move(self, state: GameStateHex, legal_by_pos: Dict[Pos, StatelessAction]) -> Optional[StatelessAction]:
        step = state.get_step()
        dim = state.get_rep().get_dimensions()[0]
        c = dim // 2
        openings = [
            (c, c), (c - 1, c), (c, c - 1), (c - 1, c - 1),
            (c, c + 1), (c + 1, c), (c - 1, c + 1), (c + 1, c - 1),
        ]
        if step <= 1:
            for pos in openings:
                if pos in legal_by_pos:
                    return legal_by_pos[pos]
        return None

    def _winner_color(self, state: GameStateHex) -> Optional[str]:
        if not state.is_done():
            return None
        scores = state.get_scores()
        p0, p1 = state.players
        if scores[p0.id] == 1.0:
            return p0.get_piece_type()
        if scores[p1.id] == 1.0:
            return p1.get_piece_type()
        return None

    def _empty_positions(self, state: GameStateHex) -> List[Pos]:
        return list(state.get_rep().get_empty())

    def _action_from_position(self, state: GameStateHex, pos: Pos) -> StatelessAction:
        piece = state.get_active_player().get_piece_type()
        return StatelessAction({"piece": piece, "position": pos})

    def _sample_softmax(self, ranked: List[Tuple[Pos, float]]) -> Pos:
        if len(ranked) == 1:
            return ranked[0][0]
        top = max(score for _, score in ranked)
        weights = [math.exp(max(-8.0, min(8.0, score - top))) for _, score in ranked]
        total = sum(weights)
        r = self._rng.random() * total
        acc = 0.0
        for (pos, _), w in zip(ranked, weights):
            acc += w
            if acc >= r:
                return pos
        return ranked[-1][0]

    def _opponent(self, color: str) -> str:
        return "B" if color == "R" else "R"

    def _in_bounds(self, pos: Pos, dim: int) -> bool:
        return 0 <= pos[0] < dim and 0 <= pos[1] < dim

    def _hex_distance(self, a: Pos, b: Pos) -> int:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        dz = (a[0] + a[1]) - (b[0] + b[1])
        return max(abs(dx), abs(dy), abs(dz))

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))