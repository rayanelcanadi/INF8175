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
INF = 10 ** 9


@dataclass
class MCTSNode:
    state: GameStateHex
    parent: Optional["MCTSNode"] = None
    move: Optional[Pos] = None
    player_to_move: Optional[str] = None
    prior: float = 0.5
    visits: int = 0
    value_sum: float = 0.0  # always from root player's perspective
    children: Dict[Pos, "MCTSNode"] = field(default_factory=dict)
    untried_moves: List[Pos] = field(default_factory=list)
    amaf_visits: Dict[Pos, int] = field(default_factory=dict)
    amaf_value_sum: Dict[Pos, float] = field(default_factory=dict)

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.5

    def fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0


class MyPlayer(PlayerHex):
    """
    Stronger Hex player for the INF8175 framework.

    Main ideas actually used here:
    - MCTS with a correct adversarial tree policy (opponent nodes minimize root win rate)
    - root tactical checks (win in 1, block in 1, create double threat)
    - root verification with shallow alpha-beta on the best MCTS candidates
    - connection-cost heuristic inspired by classic Hex shortest-path / resistance style ideas
    - heavy playouts with bridge-saving behavior
    - only valid stateless actions; only my_player.py needs to change
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer", *args) -> None:
        super().__init__(piece_type, name, *args)

        self._rng = random.Random(8175)
        self._last_root_stats: Dict[Pos, Tuple[int, float, float]] = {}

        # Time management.
        self._safety_margin = 0.25
        self._min_turn_time = 0.05
        self._max_turn_fraction = 0.28
        self._verify_fraction = 0.22

        # MCTS.
        self._exploration_c = 0.95
        self._progressive_bias = 0.70
        self._rave_k = 180.0
        self._expand_threshold = 1

        # Candidate limits.
        self._root_candidates_early = 30
        self._root_candidates_mid = 24
        self._root_candidates_late = 18
        self._node_candidates = 18
        self._rollout_candidates = 10

        # Rollouts / leaf evaluation.
        self._rollout_switch_empties = 20
        self._simulation_depth_cap = 120
        self._epsilon_rollout = 0.08

        # Search caches reset every move.
        self._conn_cache: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str, Optional[Pos]], float] = {}
        self._winner_cache: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str, Pos], bool] = {}
        self._eval_cache: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str], float] = {}
        self._tt: Dict[Tuple[Tuple[Tuple[int, int, str], ...], str, int], Tuple[float, Optional[Pos]]] = {}
        self._root_color = piece_type

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs,
    ) -> Action:
        self._conn_cache.clear()
        self._winner_cache.clear()
        self._eval_cache.clear()
        self._tt.clear()
        self._root_color = self.piece_type

        legal_actions = list(current_state.get_possible_stateless_actions())
        if not legal_actions:
            raise RuntimeError("No legal actions available.")
        if len(legal_actions) == 1:
            return legal_actions[0]

        legal_by_pos = {tuple(a.data["position"]): a for a in legal_actions}
        legal_positions = list(legal_by_pos.keys())
        dim = current_state.get_rep().get_dimensions()[0]
        empties = len(legal_positions)
        my_color = self.piece_type
        opp_color = self._opponent(my_color)

        # 1) Exact tactical checks.
        win_pos = self._find_immediate_win_position(current_state, my_color, legal_positions)
        if win_pos is not None:
            return legal_by_pos[win_pos]

        block_pos = self._find_immediate_win_position(current_state, opp_color, legal_positions)
        if block_pos is not None:
            return legal_by_pos[block_pos]

        threat_pos = self._find_double_threat_move(current_state, my_color, legal_positions)
        if threat_pos is not None:
            return legal_by_pos[threat_pos]

        opening = self._opening_move(current_state, legal_by_pos)
        if opening is not None:
            return opening

        total_budget = self._allocate_time_budget(current_state, remaining_time, empties, dim)
        ranked = self._generate_candidate_moves(
            current_state,
            my_color,
            legal_positions,
            limit=self._root_limit_for_phase(empties, dim),
            center_weight=0.10,
            tactical_weight=1.30,
        )
        if not ranked:
            return legal_actions[0]
        if total_budget < 0.08:
            return legal_by_pos[ranked[0][0]]

        verify_budget = min(total_budget * self._verify_fraction, max(self._min_turn_time, remaining_time * 0.05))
        mcts_budget = max(self._min_turn_time, total_budget - verify_budget)

        # 2) MCTS search.
        root = MCTSNode(
            state=current_state,
            parent=None,
            move=None,
            player_to_move=current_state.get_active_player().get_piece_type(),
            prior=0.5,
            untried_moves=[p for p, _ in reversed(ranked)],
        )

        mcts_deadline = time.perf_counter() + mcts_budget
        while time.perf_counter() < mcts_deadline:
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

            result, rollout_moves = self._simulate(state, my_color, mcts_deadline)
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
            return legal_by_pos[ranked[0][0]]

        self._last_root_stats.clear()
        for pos, child in root.children.items():
            self._last_root_stats[pos] = (child.visits, child.q(), child.prior)

        # 3) Root alpha-beta verification on the best MCTS moves.
        verify_deadline = time.perf_counter() + verify_budget
        top_children = sorted(root.children.items(), key=lambda kv: (kv[1].visits, kv[1].q()), reverse=True)
        top_positions = [p for p, _ in top_children[: min(6, len(top_children))]]
        if ranked:
            for p, _ in ranked[: min(3, len(ranked))]:
                if p not in top_positions:
                    top_positions.append(p)

        verified_scores: Dict[Pos, float] = {}
        for pos in top_positions:
            if time.perf_counter() >= verify_deadline:
                break
            next_state = current_state.apply_action(StatelessAction({"piece": my_color, "position": pos}))
            # Depth 2 or 3 depending on phase/time.
            depth = 2 if empties > 40 else 3
            score = -self._negamax(
                next_state,
                depth=depth,
                alpha=-1e18,
                beta=1e18,
                color_sign=-1,
                perspective=my_color,
                deadline=verify_deadline,
            )
            verified_scores[pos] = score

        def final_key(item: Tuple[Pos, MCTSNode]) -> Tuple[float, float, float, float]:
            pos, child = item
            verify = verified_scores.get(pos, child.q())
            return (
                0.52 * child.visits + 1000.0 * verify,
                verify,
                child.q(),
                child.prior,
            )

        best_pos = max(root.children.items(), key=final_key)[0]
        return legal_by_pos[best_pos]

    # ------------------------------------------------------------------
    # Time / tree policy
    # ------------------------------------------------------------------

    def _allocate_time_budget(self, state: GameStateHex, remaining_time: float, empties: int, dim: int) -> float:
        my_turns_left = max(1, (empties + 1) // 2)
        even_split = max(self._min_turn_time, (remaining_time - self._safety_margin) / my_turns_left)
        progress = state.get_step() / float(dim * dim)

        phase_boost = 1.0
        if progress < 0.06:
            phase_boost = 1.65
        elif progress < 0.22:
            phase_boost = 1.30
        elif progress < 0.55:
            phase_boost = 1.05
        elif progress > 0.82:
            phase_boost = 0.72

        budget = even_split * phase_boost
        budget = min(budget, max(self._min_turn_time, remaining_time * self._max_turn_fraction))
        budget = min(budget, max(self._min_turn_time, remaining_time - self._safety_margin))
        return max(self._min_turn_time, budget)

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        log_parent = math.log(max(2, node.visits))
        to_play = node.player_to_move

        def score(item: Tuple[Pos, MCTSNode]) -> float:
            move, child = item
            if child.visits == 0:
                q_root = 0.5
                u = 10.0
            else:
                q_root = child.q()
                u = self._exploration_c * math.sqrt(log_parent / child.visits)

            amaf_n = node.amaf_visits.get(move, 0)
            if amaf_n > 0:
                amaf_q_root = node.amaf_value_sum.get(move, 0.0) / amaf_n
                beta = math.sqrt(self._rave_k / (3.0 * max(1, node.visits) + self._rave_k))
                q_root = (1.0 - beta) * q_root + beta * amaf_q_root

            # IMPORTANT: values are stored from root perspective.
            # At opponent nodes we must invert the exploitation term.
            if to_play == self._root_color:
                exploit = q_root
                prior = child.prior
            else:
                exploit = 1.0 - q_root
                prior = 1.0 - child.prior

            progressive = self._progressive_bias * prior / (1 + child.visits)
            return exploit + u + progressive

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
            limit=min(len(empties), self._node_candidates if len(empties) > 20 else 28),
            center_weight=0.08,
            tactical_weight=1.10,
        )
        return [p for p, _ in reversed(ranked)]

    # ------------------------------------------------------------------
    # Tactical search
    # ------------------------------------------------------------------

    def _find_immediate_win_position(self, state: GameStateHex, color: str, legal_positions: List[Pos]) -> Optional[Pos]:
        for pos in legal_positions:
            if self._is_winning_virtual_move(state, color, pos):
                return pos
        return None

    def _find_double_threat_move(self, state: GameStateHex, color: str, legal_positions: List[Pos]) -> Optional[Pos]:
        # A practical tactic: after our move, if we have at least two immediate winning replies,
        # one block is not enough. This is much cheaper than full VC search but often decisive.
        opp = self._opponent(color)
        best: Optional[Tuple[Pos, int, float]] = None
        shortlist = self._generate_candidate_moves(state, color, legal_positions, limit=min(14, len(legal_positions)), center_weight=0.08, tactical_weight=1.35)
        for pos, heuristic in shortlist:
            st1 = state.apply_action(StatelessAction({"piece": color, "position": pos}))
            empties1 = self._empty_positions(st1)
            # If opponent already has a direct win, reject.
            if self._find_immediate_win_position(st1, opp, empties1) is not None:
                continue
            wins = 0
            for nxt in empties1:
                if self._is_winning_virtual_move(st1, color, nxt):
                    wins += 1
                    if wins >= 2:
                        cand = (pos, wins, heuristic)
                        if best is None or cand[1:] > best[1:]:
                            best = cand
                        break
        return None if best is None else best[0]

    def _negamax(
        self,
        state: GameStateHex,
        depth: int,
        alpha: float,
        beta: float,
        color_sign: int,
        perspective: str,
        deadline: float,
    ) -> float:
        if time.perf_counter() >= deadline:
            return color_sign * self._heuristic_value(state, perspective)

        winner = self._winner_color(state)
        if winner is not None:
            val = 1.0 if winner == perspective else -1.0
            return color_sign * val

        if depth <= 0:
            return color_sign * self._heuristic_value(state, perspective)

        sig = self._board_signature(state)
        key = (sig, state.get_active_player().get_piece_type(), depth)
        if key in self._tt:
            return self._tt[key][0]

        active = state.get_active_player().get_piece_type()
        legal = self._empty_positions(state)
        if not legal:
            return color_sign * self._heuristic_value(state, perspective)

        # Tactical exact checks.
        win_pos = self._find_immediate_win_position(state, active, legal)
        if win_pos is not None:
            st = state.apply_action(StatelessAction({"piece": active, "position": win_pos}))
            val = -self._negamax(st, depth - 1, -beta, -alpha, -color_sign, perspective, deadline)
            self._tt[key] = (val, win_pos)
            return val

        ranked = self._generate_candidate_moves(
            state,
            active,
            legal,
            limit=min(len(legal), 14 if depth >= 2 else 20),
            center_weight=0.05,
            tactical_weight=1.20,
        )

        best_val = -1e18
        best_move: Optional[Pos] = None
        for pos, _ in ranked:
            if time.perf_counter() >= deadline:
                break
            st = state.apply_action(StatelessAction({"piece": active, "position": pos}))
            val = -self._negamax(st, depth - 1, -beta, -alpha, -color_sign, perspective, deadline)
            if val > best_val:
                best_val = val
                best_move = pos
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if best_move is None:
            best_val = color_sign * self._heuristic_value(state, perspective)
        self._tt[key] = (best_val, best_move)
        return best_val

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

            save_bridge = self._find_save_bridge_move(rollout_state, active, empties)
            if save_bridge is not None:
                rollout_state = rollout_state.apply_action(StatelessAction({"piece": active, "position": save_bridge}))
                played[active].add(save_bridge)
                depth += 1
                continue

            ranked = self._generate_candidate_moves(
                rollout_state,
                active,
                empties,
                limit=min(self._rollout_candidates, len(empties)),
                center_weight=0.05,
                tactical_weight=1.05,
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
    # Candidate generation / heuristic
    # ------------------------------------------------------------------

    def _root_limit_for_phase(self, empties: int, dim: int) -> int:
        filled = dim * dim - empties
        if filled < 16:
            return self._root_candidates_early
        if filled < 110:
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

        scored: List[Tuple[Pos, float]] = []
        for pos in legal_positions:
            my_after = self._connection_cost_with_virtual_move(state, color, pos)
            opp_after = self._connection_cost_with_virtual_move(state, opp, pos)

            improve_me = my_before - my_after
            hurt_opp = opp_before - opp_after
            bridge_me = self._bridge_potential(state, color, pos)
            bridge_opp = self._bridge_potential(state, opp, pos)
            n_my, n_opp = self._colored_neighbor_counts(state, pos, color, opp)
            axis = self._axis_progress_bonus(pos, color, dim)
            cut = self._cut_potential(state, pos, color)
            edge = self._edge_template_bonus(pos, color, dim)

            frontier_bonus = 0.8 if pos in frontier else -0.15
            center_score = -center_weight * (abs(pos[0] - center) + abs(pos[1] - center))
            urgency = 0.0
            if my_after <= 1.0:
                urgency += 8.0
            if opp_after <= 1.0:
                urgency += 7.0

            score = (
                tactical_weight * (1.70 * improve_me + 1.30 * hurt_opp)
                + 0.90 * bridge_me
                + 0.45 * bridge_opp
                + 0.30 * n_my
                + 0.18 * n_opp
                + 0.45 * axis
                + 0.50 * cut
                + 0.30 * edge
                + frontier_bonus
                + center_score
                + urgency
            )
            scored.append((pos, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        chosen: List[Tuple[Pos, float]] = []
        used: Set[Pos] = set()
        for pos, score in scored:
            if len(chosen) >= limit:
                break
            if len(chosen) < min(6, limit):
                chosen.append((pos, score))
                used.add(pos)
                continue
            if all(self._hex_distance(pos, q) >= 2 for q, _ in chosen[-6:]):
                chosen.append((pos, score))
                used.add(pos)

        if len(chosen) < min(limit, len(scored)):
            for pos, score in scored:
                if len(chosen) >= limit:
                    break
                if pos not in used:
                    chosen.append((pos, score))
                    used.add(pos)
        return chosen

    def _heuristic_value(self, state: GameStateHex, perspective: str) -> float:
        sig = self._board_signature(state)
        key = (sig, perspective)
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached

        winner = self._winner_color(state)
        if winner is not None:
            val = 1.0 if winner == perspective else -1.0
            self._eval_cache[key] = val
            return val

        opp = self._opponent(perspective)
        my_cost = self._connection_cost(state, perspective)
        opp_cost = self._connection_cost(state, opp)
        my_control = self._local_control(state, perspective)
        opp_control = self._local_control(state, opp)
        my_bridge = self._global_bridge_pressure(state, perspective)
        opp_bridge = self._global_bridge_pressure(state, opp)

        raw = (
            1.85 * (opp_cost - my_cost)
            + 0.18 * (my_control - opp_control)
            + 0.30 * (my_bridge - opp_bridge)
        )
        val = 2.0 * self._sigmoid(raw / 3.2) - 1.0
        self._eval_cache[key] = val
        return val

    def _heuristic_terminal_estimate(self, state: GameStateHex, my_color: str) -> float:
        winner = self._winner_color(state)
        if winner is not None:
            return 1.0 if winner == my_color else 0.0
        return 0.5 * (self._heuristic_value(state, my_color) + 1.0)

    def _state_prior(self, state: GameStateHex, my_color: str) -> float:
        # Prior from root perspective.
        val = self._heuristic_value(state, my_color)
        return 0.5 * (val + 1.0)

    # ------------------------------------------------------------------
    # Board evaluation helpers
    # ------------------------------------------------------------------

    def _board_signature(self, state: GameStateHex) -> Tuple[Tuple[int, int, str], ...]:
        env = state.get_rep().get_env()
        return tuple(sorted((i, j, piece.get_type()) for (i, j), piece in env.items()))

    def _connection_cost(self, state: GameStateHex, color: str) -> float:
        return self._dijkstra_connection_cost(state, color, None)

    def _connection_cost_with_virtual_move(self, state: GameStateHex, color: str, move: Pos) -> float:
        return self._dijkstra_connection_cost(state, color, move)

    def _dijkstra_connection_cost(self, state: GameStateHex, color: str, virtual_move: Optional[Pos]) -> float:
        sig = self._board_signature(state)
        key = (sig, color, virtual_move)
        cached = self._conn_cache.get(key)
        if cached is not None:
            return cached

        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        opp = self._opponent(color)
        dist = [[INF] * dim for _ in range(dim)]
        pq: List[Tuple[float, Pos]] = []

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
            base = 0.0 if t == color else 1.0
            dist[pos[0]][pos[1]] = base
            heapq.heappush(pq, (base, pos))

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
                step = 0.0 if t == color else 1.0
                # Slightly favor empty cells supported by our neighbors.
                if t == "EMPTY":
                    support, pressure = self._colored_neighbor_counts_virtual(state, nxt, color, opp, virtual_move)
                    step -= min(0.35, 0.11 * support)
                    step += min(0.25, 0.08 * pressure)
                    step -= min(0.30, 0.10 * self._bridge_potential_virtual(state, color, nxt, virtual_move))
                    step = max(0.05, step)
                nd = cur_d + step
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    heapq.heappush(pq, (nd, nxt))

        self._conn_cache[key] = float(INF)
        return float(INF)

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

        starts = [(0, j) for j in range(dim)] if color == "R" else [(i, 0) for i in range(dim)]
        for st in starts:
            if cell_is_color(st) and dfs(st):
                self._winner_cache[key] = True
                return True

        self._winner_cache[key] = False
        return False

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

    def _frontier_cells(self, state: GameStateHex) -> Set[Pos]:
        env = state.get_rep().get_env()
        frontier: Set[Pos] = set()
        for (i, j) in env.keys():
            for _name, (kind, pos) in state.get_neighbours(i, j).items():
                if kind == "EMPTY":
                    frontier.add(pos)
        if not env:
            dim = state.get_rep().get_dimensions()[0]
            c = dim // 2
            frontier.update({(c, c), (c - 1, c), (c, c - 1), (c - 1, c - 1)})
        return frontier

    def _bridge_potential(self, state: GameStateHex, color: str, pos: Pos) -> float:
        return self._bridge_potential_virtual(state, color, pos, None)

    def _bridge_potential_virtual(self, state: GameStateHex, color: str, pos: Pos, virtual_move: Optional[Pos]) -> float:
        env = state.get_rep().get_env()
        dim = state.get_rep().get_dimensions()[0]
        i, j = pos
        opp = self._opponent(color)

        def ctype(p: Pos) -> str:
            if virtual_move is not None and p == virtual_move:
                return color
            piece = env.get(p)
            if piece is None:
                return "EMPTY"
            return piece.get_type()

        patterns = [
            ((i - 1, j), (i, j + 1), (i - 1, j + 1)),
            ((i, j - 1), (i + 1, j), (i + 1, j - 1)),
            ((i - 1, j + 1), (i + 1, j), (i, j + 1)),
            ((i - 1, j), (i + 1, j - 1), (i, j - 1)),
        ]
        val = 0.0
        for a, b, m in patterns:
            if not self._in_bounds(a, dim) or not self._in_bounds(b, dim):
                continue
            ta, tb = ctype(a), ctype(b)
            if ta == color and tb == color:
                val += 1.20
            elif ta == color or tb == color:
                val += 0.34
            if self._in_bounds(m, dim) and ctype(m) == opp:
                val -= 0.25
        return val

    def _find_save_bridge_move(self, state: GameStateHex, color: str, legal_positions: List[Pos]) -> Optional[Pos]:
        dim = state.get_rep().get_dimensions()[0]
        env = state.get_rep().get_env()
        legal_set = set(legal_positions)

        def own(p: Pos) -> bool:
            piece = env.get(p)
            return piece is not None and piece.get_type() == color

        for pos in legal_positions:
            i, j = pos
            checks = [
                ((i - 1, j), (i, j + 1)),
                ((i, j - 1), (i + 1, j)),
                ((i - 1, j + 1), (i + 1, j)),
                ((i - 1, j), (i + 1, j - 1)),
            ]
            for a, b in checks:
                if self._in_bounds(a, dim) and self._in_bounds(b, dim) and own(a) and own(b):
                    return pos
        return None

    def _colored_neighbor_counts(self, state: GameStateHex, pos: Pos, color: str, opp: str) -> Tuple[int, int]:
        return self._colored_neighbor_counts_virtual(state, pos, color, opp, None)

    def _colored_neighbor_counts_virtual(
        self,
        state: GameStateHex,
        pos: Pos,
        color: str,
        opp: str,
        virtual_move: Optional[Pos],
    ) -> Tuple[int, int]:
        env = state.get_rep().get_env()
        i, j = pos
        my_n = 0
        opp_n = 0
        for _name, (_kind, npos) in state.get_neighbours(i, j).items():
            ni, nj = npos
            if ni < 0 or nj < 0 or ni >= state.get_rep().get_dimensions()[0] or nj >= state.get_rep().get_dimensions()[1]:
                continue
            if virtual_move is not None and npos == virtual_move:
                my_n += 1
                continue
            piece = env.get(npos)
            if piece is None:
                continue
            t = piece.get_type()
            if t == color:
                my_n += 1
            elif t == opp:
                opp_n += 1
        return my_n, opp_n

    def _axis_progress_bonus(self, pos: Pos, color: str, dim: int) -> float:
        if color == "R":
            return 1.0 - abs((dim - 1) / 2.0 - pos[0]) / dim
        return 1.0 - abs((dim - 1) / 2.0 - pos[1]) / dim

    def _edge_template_bonus(self, pos: Pos, color: str, dim: int) -> float:
        i, j = pos
        if color == "R":
            return 0.6 if j in (0, dim - 1) else 0.0
        return 0.6 if i in (0, dim - 1) else 0.0

    def _cut_potential(self, state: GameStateHex, pos: Pos, color: str) -> float:
        opp = self._opponent(color)
        n_my, n_opp = self._colored_neighbor_counts(state, pos, color, opp)
        if n_opp >= 2 and n_my >= 1:
            return 1.2
        if n_opp >= 2:
            return 0.8
        return 0.0

    def _local_control(self, state: GameStateHex, color: str) -> float:
        opp = self._opponent(color)
        total = 0.0
        for pos in self._empty_positions(state):
            n_my, n_opp = self._colored_neighbor_counts(state, pos, color, opp)
            total += 0.50 * n_my - 0.40 * n_opp
        return total

    def _global_bridge_pressure(self, state: GameStateHex, color: str) -> float:
        total = 0.0
        for pos in self._empty_positions(state):
            total += self._bridge_potential(state, color, pos)
        return total / max(1, len(self._empty_positions(state)))

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _opening_move(self, state: GameStateHex, legal_by_pos: Dict[Pos, StatelessAction]) -> Optional[StatelessAction]:
        step = state.get_step()
        dim = state.get_rep().get_dimensions()[0]
        c = dim // 2
        openings = [
            (c, c), (c - 1, c), (c, c - 1), (c - 1, c - 1),
            (c, c + 1), (c + 1, c), (c - 1, c + 1), (c + 1, c - 1),
            (c - 2, c), (c, c - 2),
        ]
        if step <= 1:
            for pos in openings:
                if pos in legal_by_pos:
                    return legal_by_pos[pos]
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