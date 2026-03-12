import math
import time
import heapq
import random
from collections import defaultdict

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction


class MyPlayer(PlayerHex):
    """
    Agent Hex robuste pour plateau 14x14.

    Idée générale:
    - alpha-beta + iterative deepening
    - table de transposition Zobrist
    - génération de candidats intelligents
    - couche tactique (gain immédiat / blocage / éviter les répliques gagnantes)
    - heuristique orientée Hex: chemins minimaux, connexions locales, bridges,
      centralité mesurée et progression vers les bords objectifs
    """

    def __init__(self, piece_type: str, name: str = "HydraPath_AB_v1", *args) -> None:
        super().__init__(piece_type, name, *args)

        self._rng = random.Random(8175)
        self._zobrist = None
        self._tt = {}
        self._tt_max = 180_000
        self._history = defaultdict(float)
        self._killer = defaultdict(lambda: [None, None])

        # Paramètres de largeur
        self._root_k_early = 18
        self._root_k_mid = 20
        self._root_k_late = 24
        self._node_k_early = 14
        self._node_k_mid = 16
        self._node_k_late = 20

        # Motifs de bridge standards dans Hex
        self._bridge_offsets = [
            ((-1, 2), ((0, 1), (-1, 1))),
            ((1, 1), ((0, 1), (1, 0))),
            ((2, -1), ((1, 0), (1, -1))),
            ((1, -2), ((0, -1), (1, -1))),
            ((-1, -1), ((0, -1), (-1, 0))),
            ((-2, 1), ((-1, 0), (-1, 1))),
        ]

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs,
    ) -> Action:
        start = time.perf_counter()
        deadline = start + self._allocate_time(current_state, remaining_time)

        actions = list(current_state.get_possible_stateful_actions())
        if not actions:
            stateless = list(current_state.get_possible_stateless_actions())
            if stateless:
                return stateless[0]
            return StatelessAction({"piece": self.piece_type, "position": (0, 0)})

        # 1) Tactique immédiate
        win_now = self._find_immediate_win(current_state)
        if win_now is not None:
            return win_now

        must_block = self._find_forced_block(current_state)
        if must_block is not None:
            return must_block

        # 2) Ouverture simple et stable
        opening = self._opening_move(current_state, actions)
        if opening is not None:
            return opening

        # 3) Recherche principale
        ordered = self._order_actions(current_state, actions, ply=0, root=True)
        best_action = ordered[0]
        best_score = -math.inf
        completed_depth = 0
        aspiration = None

        depth = 1
        while time.perf_counter() < deadline:
            alpha = -math.inf
            beta = math.inf

            if aspiration is not None and depth >= 3:
                window = 35.0
                alpha = aspiration - window
                beta = aspiration + window

            local_best_action = best_action
            local_best_score = -math.inf
            fully_completed = True

            root_actions = ordered[: self._width_for_state(current_state, root=True)]
            for action in root_actions:
                if time.perf_counter() >= deadline:
                    fully_completed = False
                    break

                next_state = self._next_state(action)
                if next_state is None:
                    continue

                # Réplique tactique directe de l'adversaire
                tactical_penalty = 0.0
                opp_wins = self._count_immediate_wins(next_state, cap=2)
                if opp_wins >= 1:
                    tactical_penalty = 8500.0 + 250.0 * opp_wins

                score = self._min_value(next_state, depth - 1, alpha, beta, deadline, ply=1)
                score -= tactical_penalty

                if score > local_best_score:
                    local_best_score = score
                    local_best_action = action

                alpha = max(alpha, local_best_score)

            # Fenêtre d'aspiration ratée -> réessaie plein intervalle si on a du temps
            if fully_completed and aspiration is not None and depth >= 3:
                if local_best_score <= alpha or local_best_score >= beta:
                    alpha = -math.inf
                    beta = math.inf
                    local_best_score = -math.inf
                    local_best_action = best_action
                    for action in root_actions:
                        if time.perf_counter() >= deadline:
                            fully_completed = False
                            break
                        next_state = self._next_state(action)
                        if next_state is None:
                            continue
                        tactical_penalty = 0.0
                        opp_wins = self._count_immediate_wins(next_state, cap=2)
                        if opp_wins >= 1:
                            tactical_penalty = 8500.0 + 250.0 * opp_wins
                        score = self._min_value(next_state, depth - 1, alpha, beta, deadline, ply=1)
                        score -= tactical_penalty
                        if score > local_best_score:
                            local_best_score = score
                            local_best_action = action
                        alpha = max(alpha, local_best_score)

            if fully_completed and time.perf_counter() < deadline:
                best_action = local_best_action
                best_score = local_best_score
                aspiration = best_score
                completed_depth = depth
                ordered = self._promote_principal_variation(best_action, ordered)
                depth += 1
            else:
                break

        if best_action is None:
            return actions[0]
        return best_action

    # ------------------------------------------------------------------
    # Alpha-beta
    # ------------------------------------------------------------------

    def _max_value(self, state: GameStateHex, depth: int, alpha: float, beta: float, deadline: float, ply: int) -> float:
        if time.perf_counter() >= deadline:
            return self._evaluate(state)
        if depth <= 0 or state.is_done():
            return self._evaluate(state)

        key = self._hash_state(state)
        hit = self._tt_get(key, depth, alpha, beta)
        if hit is not None:
            return hit

        value = -math.inf
        original_alpha = alpha
        best_pos = None

        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return self._evaluate(state)

        ordered = self._order_actions(state, actions, ply=ply, root=False)
        width = self._width_for_state(state, root=False)

        for action in ordered[:width]:
            if time.perf_counter() >= deadline:
                break
            next_state = self._next_state(action)
            if next_state is None:
                continue
            score = self._min_value(next_state, depth - 1, alpha, beta, deadline, ply + 1)
            if score > value:
                value = score
                best_pos = self._action_position(action)
            if value >= beta:
                self._store_killer(ply, best_pos)
                self._bump_history(best_pos, depth)
                self._tt_put(key, depth, value, "LOWER")
                return value
            alpha = max(alpha, value)

        flag = "EXACT"
        if value <= original_alpha:
            flag = "UPPER"
        self._tt_put(key, depth, value, flag)
        return value

    def _min_value(self, state: GameStateHex, depth: int, alpha: float, beta: float, deadline: float, ply: int) -> float:
        if time.perf_counter() >= deadline:
            return self._evaluate(state)
        if depth <= 0 or state.is_done():
            return self._evaluate(state)

        key = self._hash_state(state)
        hit = self._tt_get(key, depth, alpha, beta)
        if hit is not None:
            return hit

        value = math.inf
        original_beta = beta
        best_pos = None

        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return self._evaluate(state)

        ordered = self._order_actions(state, actions, ply=ply, root=False)
        width = self._width_for_state(state, root=False)

        for action in ordered[:width]:
            if time.perf_counter() >= deadline:
                break
            next_state = self._next_state(action)
            if next_state is None:
                continue
            score = self._max_value(next_state, depth - 1, alpha, beta, deadline, ply + 1)
            if score < value:
                value = score
                best_pos = self._action_position(action)
            if value <= alpha:
                self._store_killer(ply, best_pos)
                self._bump_history(best_pos, depth)
                self._tt_put(key, depth, value, "UPPER")
                return value
            beta = min(beta, value)

        flag = "EXACT"
        if value >= original_beta:
            flag = "LOWER"
        self._tt_put(key, depth, value, flag)
        return value

    # ------------------------------------------------------------------
    # Évaluation
    # ------------------------------------------------------------------

    def _evaluate(self, state: GameStateHex) -> float:
        my = self.piece_type
        opp = "B" if my == "R" else "R"

        my_d, my_path = self._dijkstra_distance_and_path(state, my)
        opp_d, opp_path = self._dijkstra_distance_and_path(state, opp)

        if my_d <= 0:
            return 100_000.0
        if opp_d <= 0:
            return -100_000.0

        # Composante principale: différence de coût de connexion
        score = 0.0
        score += (opp_d - my_d) * 28.0

        # Deuxième chemin approché: enlever les cases vides du meilleur chemin et recomputer
        my_res = self._residual_path_cost(state, my, my_path)
        opp_res = self._residual_path_cost(state, opp, opp_path)
        score += (opp_res - my_res) * 10.0

        # Bridges / connexions virtuelles locales
        score += 5.5 * self._bridge_score(state, my)
        score -= 5.5 * self._bridge_score(state, opp)

        # Cohésion locale
        score += 1.2 * self._local_connectivity(state, my)
        score -= 1.2 * self._local_connectivity(state, opp)

        # Progression vers les bords utiles
        score += 0.9 * self._progress_score(state, my)
        score -= 0.9 * self._progress_score(state, opp)

        # Centralité utile, surtout au début/milieu
        score += 0.45 * self._center_mass(state, my)
        score -= 0.45 * self._center_mass(state, opp)

        # Bonus/penalty tactiques rapides: combien de coups gagnants en 1 tour
        current_turn = self._player_to_move_piece(state)
        if current_turn == my:
            score += 200.0 * self._count_immediate_wins(state, cap=2)
        elif current_turn == opp:
            score -= 200.0 * self._count_immediate_wins(state, cap=2)

        return score

    def _residual_path_cost(self, state: GameStateHex, piece: str, best_path) -> float:
        if not best_path:
            return 999.0
        env = state.rep.env
        blocked = {cell for cell in best_path if env.get(cell) is None}
        if not blocked:
            return self._dijkstra_distance(state, piece)
        return self._dijkstra_distance(state, piece, blocked=blocked)

    def _bridge_score(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        score = 0.0

        for (i, j), p in env.items():
            if p is None or p.piece_type != piece:
                continue
            for (di, dj), mids in self._bridge_offsets:
                ti, tj = i + di, j + dj
                if not (0 <= ti < dim0 and 0 <= tj < dim1):
                    continue
                target = env.get((ti, tj))
                if target is None or target.piece_type != piece:
                    continue

                empties = 0
                blocked = 0
                for mdi, mdj in mids:
                    mi, mj = i + mdi, j + mdj
                    if not (0 <= mi < dim0 and 0 <= mj < dim1):
                        blocked += 1
                        continue
                    midp = env.get((mi, mj))
                    if midp is None:
                        empties += 1
                    elif midp.piece_type != piece:
                        blocked += 1
                if blocked == 0:
                    score += 1.0 + 0.35 * empties
                elif blocked == 1 and empties == 1:
                    score += 0.25
        return score

    def _local_connectivity(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        total = 0.0
        for (i, j), p in env.items():
            if p is None or p.piece_type != piece:
                continue
            same_n = 0
            empty_n = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == piece:
                    same_n += 1
                elif n_type == "EMPTY":
                    empty_n += 1
            total += 0.7 * same_n + 0.15 * empty_n
        return total

    def _progress_score(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        vals = []
        for (i, j), p in env.items():
            if p is None or p.piece_type != piece:
                continue
            if piece == "R":
                vals.append(i)
            else:
                vals.append(j)
        if not vals:
            return 0.0
        span = max(vals) - min(vals)
        mean = sum(vals) / len(vals)
        target = (dim0 - 1) / 2.0 if piece == "R" else (dim1 - 1) / 2.0
        return 1.1 * span - 0.08 * abs(mean - target)

    def _center_mass(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        score = 0.0
        count = 0
        for (i, j), p in env.items():
            if p is None or p.piece_type != piece:
                continue
            score -= abs(i - cx) + abs(j - cy)
            count += 1
        return score / max(1, count)

    # ------------------------------------------------------------------
    # Tactique et ouverture
    # ------------------------------------------------------------------

    def _find_immediate_win(self, state: GameStateHex):
        for action in state.get_possible_stateful_actions():
            next_state = self._next_state(action)
            if next_state is not None and next_state.is_done():
                return action
        return None

    def _find_forced_block(self, state: GameStateHex):
        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return None

        safe_actions = []
        threatening_actions = []
        for action in self._order_actions(state, actions, ply=0, root=True)[:20]:
            next_state = self._next_state(action)
            if next_state is None:
                continue
            opp_wins = self._count_immediate_wins(next_state, cap=2)
            if opp_wins == 0:
                safe_actions.append(action)
            else:
                threatening_actions.append((opp_wins, action))

        # Si presque tout perd immédiatement, on choisit un coup qui évite la menace.
        if safe_actions and len(safe_actions) <= max(3, len(actions) // 6):
            return safe_actions[0]
        return None

    def _opening_move(self, state: GameStateHex, actions):
        step = self._get_step(state)
        if step > 3:
            return None

        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        center_band = []
        for a in actions:
            pos = self._action_position(a)
            if pos is None:
                continue
            i, j = pos
            d = abs(i - cx) + abs(j - cy)
            center_band.append((d, a))
        center_band.sort(key=lambda x: x[0])
        if not center_band:
            return None

        if step == 0:
            return center_band[0][1]

        # Bleu: joue central mais aussi proche de la structure rouge pour couper
        if self.piece_type == "B" and step <= 2:
            ordered = self._order_actions(state, actions, ply=0, root=True)
            return ordered[0] if ordered else center_band[0][1]

        return center_band[0][1]

    def _count_immediate_wins(self, state: GameStateHex, cap: int = 99) -> int:
        # Le joueur au trait dans `state` est celui qui jouera les actions renvoyées.
        count = 0
        for action in state.get_possible_stateful_actions():
            next_state = self._next_state(action)
            if next_state is not None and next_state.is_done():
                count += 1
                if count >= cap:
                    return count
        return count

    # ------------------------------------------------------------------
    # Ordonnancement et réduction de coups
    # ------------------------------------------------------------------

    def _order_actions(self, state: GameStateHex, actions, ply: int, root: bool):
        if len(actions) <= 1:
            return actions

        my = self._player_to_move_piece(state)
        opp = "B" if my == "R" else "R"
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0

        my_d, my_path = self._dijkstra_distance_and_path(state, my)
        opp_d, opp_path = self._dijkstra_distance_and_path(state, opp)
        my_path_set = set(my_path)
        opp_path_set = set(opp_path)

        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        candidate_positions = set()

        def add_if_empty(pos):
            if pos in pos_to_action and env.get(pos) is None:
                candidate_positions.add(pos)

        # Cases sur les meilleurs chemins
        for pos in my_path:
            add_if_empty(pos)
        for pos in opp_path:
            add_if_empty(pos)

        # Voisinage autour de ces chemins
        around = list(candidate_positions) + my_path + opp_path
        for (i, j) in around:
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    candidate_positions.add((ni, nj))

        # Voisinage de nos pierres et de celles de l'adversaire
        for (i, j), p in env.items():
            if p is None:
                continue
            if p.piece_type == my or p.piece_type == opp:
                for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                    if n_type == "EMPTY":
                        candidate_positions.add((ni, nj))

        # Complétions de bridge
        for (i, j), p in env.items():
            if p is None:
                continue
            if p.piece_type not in (my, opp):
                continue
            for (di, dj), mids in self._bridge_offsets:
                ti, tj = i + di, j + dj
                if not (0 <= ti < dim0 and 0 <= tj < dim1):
                    continue
                tp = env.get((ti, tj))
                if tp is None or tp.piece_type != p.piece_type:
                    continue
                for mdi, mdj in mids:
                    mi, mj = i + mdi, j + mdj
                    if 0 <= mi < dim0 and 0 <= mj < dim1 and env.get((mi, mj)) is None:
                        candidate_positions.add((mi, mj))

        filtered = [pos_to_action[p] for p in candidate_positions if p in pos_to_action]
        if not filtered:
            filtered = actions

        killer0, killer1 = self._killer.get(ply, [None, None])

        def priority(action):
            pos = self._action_position(action)
            if pos is None:
                return 1e9
            i, j = pos

            score = 0.0
            score += 1.7 * (abs(i - cx) + abs(j - cy))

            if pos in opp_path_set:
                score -= 10.0
            if pos in my_path_set:
                score -= 8.5

            # voisinage
            neigh_my = 0
            neigh_opp = 0
            empty_n = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == my:
                    neigh_my += 1
                elif n_type == opp:
                    neigh_opp += 1
                elif n_type == "EMPTY":
                    empty_n += 1

            score -= 2.1 * neigh_my
            score -= 1.3 * neigh_opp
            score -= 0.2 * empty_n

            # history / killer
            score -= 0.015 * self._history.get(pos, 0.0)
            if killer0 is not None and pos == killer0:
                score -= 6.0
            if killer1 is not None and pos == killer1:
                score -= 3.0

            # bridge completion local
            score -= 1.8 * self._bridge_completion_value(state, pos, my)
            score -= 1.1 * self._bridge_completion_value(state, pos, opp)

            return score

        filtered.sort(key=priority)
        return filtered

    def _bridge_completion_value(self, state: GameStateHex, pos, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        i, j = pos
        value = 0.0
        for (di, dj), mids in self._bridge_offsets:
            ti, tj = i + di, j + dj
            if not (0 <= ti < dim0 and 0 <= tj < dim1):
                continue
            tp = env.get((ti, tj))
            if tp is None or tp.piece_type != piece:
                continue
            for mdi, mdj in mids:
                mi, mj = i + mdi, j + mdj
                if (mi, mj) == pos:
                    value += 1.0
        return value

    def _width_for_state(self, state: GameStateHex, root: bool) -> int:
        empties = sum(1 for _ in state.rep.get_empty())
        if root:
            if empties > 150:
                return self._root_k_early
            if empties > 70:
                return self._root_k_mid
            return self._root_k_late
        else:
            if empties > 150:
                return self._node_k_early
            if empties > 70:
                return self._node_k_mid
            return self._node_k_late

    # ------------------------------------------------------------------
    # Dijkstra / chemins
    # ------------------------------------------------------------------

    def _dijkstra_distance(self, state: GameStateHex, piece: str, blocked=None) -> float:
        d, _ = self._dijkstra_distance_and_path(state, piece, blocked=blocked)
        return d

    def _dijkstra_distance_and_path(self, state: GameStateHex, piece: str, blocked=None):
        blocked = blocked or set()
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions
        INF = 10**9

        dist = [[INF for _ in range(dim1)] for _ in range(dim0)]
        pred = [[None for _ in range(dim1)] for _ in range(dim0)]
        pq = []
        objectives = set()

        if piece == "R":
            for j in range(dim1):
                if (0, j) in blocked:
                    continue
                objectives.add((dim0 - 1, j))
                p = env.get((0, j))
                if p is None:
                    cost = 1
                elif p.piece_type == piece:
                    cost = 0
                else:
                    continue
                dist[0][j] = cost
                heapq.heappush(pq, (cost, (0, j)))
        else:
            for i in range(dim0):
                if (i, 0) in blocked:
                    continue
                objectives.add((i, dim1 - 1))
                p = env.get((i, 0))
                if p is None:
                    cost = 1
                elif p.piece_type == piece:
                    cost = 0
                else:
                    continue
                dist[i][0] = cost
                heapq.heappush(pq, (cost, (i, 0)))

        end = None
        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d != dist[i][j]:
                continue
            if (i, j) in objectives:
                end = (i, j)
                break
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if (ni, nj) in blocked:
                    continue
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
            return 999.0, []

        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            ci, cj = cur
            cur = pred[ci][cj]
        path.reverse()
        return float(dist[end[0]][end[1]]), path

    # ------------------------------------------------------------------
    # Temps / TT / Zobrist
    # ------------------------------------------------------------------

    def _allocate_time(self, state: GameStateHex, remaining_time: float) -> float:
        empties = sum(1 for _ in state.rep.get_empty())
        moves_left = max(1, empties // 2)
        base = remaining_time / moves_left

        if empties > 150:
            t = min(1.10, base * 0.85)
        elif empties > 70:
            t = min(2.20, base * 1.10)
        else:
            t = min(5.50, base * 1.35)

        # marge de sécurité plus importante quand le temps total baisse
        if remaining_time < 25:
            t = min(t, 0.20 * remaining_time)
        elif remaining_time < 60:
            t = min(t, 0.28 * remaining_time)

        return max(0.04, min(t, max(0.04, remaining_time - 0.03)))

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

        stm = self._player_to_move_piece(state)
        if stm == "R":
            h ^= self._zobrist["stm"]
        return h

    def _tt_get(self, key: int, depth: int, alpha: float, beta: float):
        item = self._tt.get(key)
        if item is None:
            return None
        saved_depth, value, flag = item
        if saved_depth < depth:
            return None
        if flag == "EXACT":
            return value
        if flag == "LOWER" and value >= beta:
            return value
        if flag == "UPPER" and value <= alpha:
            return value
        return None

    def _tt_put(self, key: int, depth: int, value: float, flag: str):
        if len(self._tt) > self._tt_max:
            self._tt.clear()
        prev = self._tt.get(key)
        if prev is None or prev[0] <= depth:
            self._tt[key] = (depth, value, flag)

    # ------------------------------------------------------------------
    # Heuristiques de recherche
    # ------------------------------------------------------------------

    def _store_killer(self, ply: int, pos):
        if pos is None:
            return
        k0, k1 = self._killer[ply]
        if pos == k0:
            return
        self._killer[ply] = [pos, k0]

    def _bump_history(self, pos, depth: int):
        if pos is None:
            return
        self._history[pos] += float(depth * depth)

    def _promote_principal_variation(self, action, ordered):
        if action is None or not ordered:
            return ordered
        pos = self._action_position(action)
        if pos is None:
            return ordered
        front = [action]
        rest = []
        for a in ordered:
            if a is action:
                continue
            if self._action_position(a) == pos:
                continue
            rest.append(a)
        return front + rest

    # ------------------------------------------------------------------
    # Helpers seahorse
    # ------------------------------------------------------------------

    def _next_state(self, action: Action):
        if hasattr(action, "get_next_game_state"):
            return action.get_next_game_state()
        if hasattr(action, "next_game_state"):
            return action.next_game_state
        if hasattr(action, "next_state"):
            return action.next_state
        return None

    def _action_position(self, action: Action):
        data = None
        if hasattr(action, "data"):
            data = action.data
        elif hasattr(action, "get_action_data"):
            data = action.get_action_data()
        if isinstance(data, dict) and "position" in data:
            return data["position"]

        try:
            cur_state = action.current_game_state if hasattr(action, "current_game_state") else None
            next_state = self._next_state(action)
            if cur_state is None or next_state is None:
                return None
            env_cur = cur_state.rep.env
            env_next = next_state.rep.env
            diff = set(env_next.keys()) - set(env_cur.keys())
            if len(diff) == 1:
                return next(iter(diff))
            for k in env_next.keys():
                if k not in env_cur:
                    return k
        except Exception:
            return None
        return None

    def _get_step(self, state: GameStateHex) -> int:
        if hasattr(state, "get_step"):
            try:
                return state.get_step()
            except Exception:
                pass
        dim0, dim1 = state.rep.dimensions
        return dim0 * dim1 - sum(1 for _ in state.rep.get_empty())

    def _player_to_move_piece(self, state: GameStateHex) -> str:
        try:
            return state.next_player.piece_type
        except Exception:
            # fallback correct dans la plupart des cas si state appartient à l'agent ou dérivé.
            step = self._get_step(state)
            return "R" if step % 2 == 0 else "B"
