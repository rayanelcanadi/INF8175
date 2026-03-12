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
    Player class for Hex game

    Attributes:
        piece_type (str): piece type of the player "R" for the first player and "B" for the second player
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer", *args) -> None:
        """
        Initialize the PlayerHex instance.

        Args:
            piece_type (str): Type of the player's game piece
            name (str, optional): Name of the player (default is "bob")
        """
        super().__init__(piece_type, name, *args)
        self._max_k = 24  # explored moves per node (but now candidates are smarter)
        self._tt = {}            # transposition table
        self._tt_max = 80_000    # limite (tunable)
        self._zobrist = None     # init lazy
        self._rng = random.Random(0)


    def compute_action(self, current_state: GameStateHex, remaining_time: float = 15*60, **kwargs) -> Action:
        """
        Use the minimax algorithm to choose the best action based on the heuristic evaluation of game states.

        Args:
            current_state (GameState): The current game state.

        Returns:
            Action: The best action as determined by minimax.
        """

        #TODO
        
        # ---------- 1) Budget temps ----------
        start = time.perf_counter()

        # budget simple par coup (tu peux ajuster)
        # ex: max 0.6s par coup, mais jamais > remaining_time
        think_time = self._alloc_think_time(current_state, remaining_time)
        deadline = start + max(0.02, think_time - 0.01)

        # ---------- 2) Fallback rapide (ton path-based en stateless) ----------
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

        my_path = self._shortest_path_cells(current_state, my)
        opp_path = self._shortest_path_cells(current_state, opp)

        pos_to_action = {a.data["position"]: a for a in possible_stateless}

        def best_from_path(path, bonus):
            hq = []
            for (i, j) in path:
                if env.get((i, j)) is None and (i, j) in pos_to_action:
                    center = abs(i - cx) + abs(j - cy)
                    heapq.heappush(hq, (center + bonus, (i, j)))
            return heapq.heappop(hq)[1] if hq else None

        # step robuste (si get_step n'existe pas)
        if hasattr(current_state, "get_step"):
            step = current_state.get_step()
        else:
            step = dim0 * dim1 - len(list(current_state.rep.get_empty()))

        if my == "R" and step <= 2:
            pos = best_from_path(my_path, bonus=-10.0) or best_from_path(opp_path, bonus=0.0)
        else:
            pos = best_from_path(opp_path, bonus=-10.0) or best_from_path(my_path, bonus=0.0)

        if pos is None:
            fallback_action = min(
                possible_stateless,
                key=lambda a: abs(a.data["position"][0]-cx) + abs(a.data["position"][1]-cy)
            )
        else:
            fallback_action = pos_to_action[pos]

        # ---------- V3 Tactical layer ----------
        win_now = self._immediate_win_action(current_state)
        if win_now is not None:
            return win_now

        block_now = self._immediate_block_action(current_state)
        if block_now is not None:
            return block_now
        
        # ---------- 3) Vrai Tâche 2: minimax alpha-beta sur actions STATEFUL ----------
        actions = list(current_state.get_possible_stateful_actions())
       
        # fallback_stateful = même position que fallback_action, mais en version STATEFUL
        fallback_stateful = None
        try:
            fb_pos = fallback_action.data["position"]
            pos_to_stateful = {self._action_position(a): a for a in actions}
            fallback_stateful = pos_to_stateful.get(fb_pos)
        except Exception:
            pass
        
        if not actions:
            return fallback_action  # sécurité

        actions = self._order_actions_path_aware(current_state, actions)

        best_action = actions[0]
        best_value = -math.inf

        # iterative deepening: depth 1,2,3... tant qu'il reste du temps
        depth = 1
        while time.perf_counter() < deadline:
            local_best_a = best_action
            local_best_v = -math.inf

            alpha = -math.inf
            beta = math.inf

            # top-level : on essaie les meilleurs coups d'abord (ordering déjà fait)
            k = self._k_for_state(current_state)
            for a in actions[:k]:
                if time.perf_counter() >= deadline:
                    break

                nxt = self._next_state(a)
                if nxt is None:
                    continue
                v = self._min_value(nxt, depth - 1, alpha, beta, deadline)
                if v > local_best_v:
                    local_best_v = v
                    local_best_a = a

                alpha = max(alpha, local_best_v)

            # si on a terminé cette profondeur sans dépasser le temps, on "commit"
            if time.perf_counter() < deadline:
                best_action = local_best_a
                best_value = local_best_v
                depth += 1
            else:
                break

        # ---------- 4) Sécurité: si minimax n'a pas vraiment eu le temps ----------
        # (ex: depth=1 pas fini)
        if best_action is None:
            return fallback_stateful or actions[0]

        return best_action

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
                # Option A (simple) : pas de tt_put sur cut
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
                # Option A (simple) : pas de tt_put sur cut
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

        # Main: make our connection easy, opponent hard
        score = (opp_d - my_d) * 12.0

        # Small center tie-break
        dim0, dim1 = state.rep.dimensions
        cx = (dim0 - 1) / 2.0
        cy = (dim1 - 1) / 2.0
        score += self._center_bias(state, cx, cy, my, opp)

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

    # ---------------- Path-aware ordering / candidates ----------------

    def _order_actions_path_aware(self, state: GameStateHex, actions: list[Action]) -> list[Action]:
        """
        Keep only "important" moves:
        - empty cells on our shortest path
        - empty cells on opponent shortest path (blocking)
        - empties near those paths (neighbors)
        - if still not enough, add near-our-stones empties
        Then sort by cheap priority.
        """
        my = self.piece_type
        opp = "B" if my == "R" else "R"

        # Map position -> action
        pos_to_action = {}
        for a in actions:
            pos = self._action_position(a)
            if pos is not None:
                pos_to_action[pos] = a

        # Compute shortest paths (list of coords, includes filled and empty)
        my_path = self._shortest_path_cells(state, my)
        opp_path = self._shortest_path_cells(state, opp)

        env = state.rep.env

        candidates = set()

        # Take empty cells on paths
        for c in my_path:
            if env.get(c) is None:
                candidates.add(c)
        for c in opp_path:
            if env.get(c) is None:
                candidates.add(c)

        # Add neighbors around path cells (helps bridge/defense)
        for (i, j) in list(candidates) + my_path + opp_path:
            for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                if n_type == "EMPTY":
                    candidates.add((ni, nj))

        # If too small, add empties near our stones (local growth)
        if len(candidates) < 12:
            for (i, j), piece in env.items():
                if piece is not None and piece.piece_type == my:
                    for n_type, (ni, nj) in state.rep.get_neighbours(i, j).values():
                        if n_type == "EMPTY":
                            candidates.add((ni, nj))

        # Convert candidates to actions, keep only those that exist as legal actions
        filtered = [pos_to_action[p] for p in candidates if p in pos_to_action]
        if not filtered:
            # fallback: no filtering possible
            filtered = actions

        # Priority sort: prefer blocks and path moves, then center-ish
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

            # Path bonuses (lower is better)
            bonus = 0.0
            if pos in opp_path_set:
                bonus -= 3.0  # blocking is very valuable
            if pos in my_path_set:
                bonus -= 2.0  # building our path valuable

            # adjacency to our stones
            neigh_my = 0
            for n_type, _ in state.rep.get_neighbours(i, j).values():
                if n_type == my:
                    neigh_my += 1

            return center - 0.8 * neigh_my + bonus

        return sorted(filtered, key=pri)

    def _k_for_state(self, state: GameStateHex) -> int:
        empties = sum(1 for _ in state.rep.get_empty())
        if empties > 150:
            return min(self._max_k, 18)
        if empties > 80:
            return min(self._max_k, 22)
        return min(self._max_k, 26)

    # ---------------- Dijkstra: distance + path ----------------

    def _dijkstra_distance(self, state: GameStateHex, piece: str) -> float:
        env = state.rep.env
        dim0, dim1 = state.rep.dimensions

        INF = 10**9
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

        INF = 10**9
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
 

    # ---------------- V3 time budget ----------------

    def _alloc_think_time(self, state: GameStateHex, remaining_time: float) -> float:
        empties = sum(1 for _ in state.rep.get_empty())
        # estimation très simple du nombre de coups restants pour nous
        moves_left = max(1, empties // 2)
        base = remaining_time / moves_left

        # phases (tunable)
        if empties > 150:      # early
            t = min(0.45, base * 0.9)
        elif empties > 80:     # mid
            t = min(1.1, base * 1.1)
        else:                  # late
            t = min(2.8, base * 1.4)

        return max(0.08, min(t, remaining_time))

    # ---------------- V3 zobrist + TT ----------------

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
            self._tt.clear()  # purge simple safe
        k = self._hash_state(state)
        old = self._tt.get(k)
        if old is None or old[0] <= depth:
            self._tt[k] = (depth, value)

    # ---------------- V3 tactical layer ----------------

    def _immediate_win_action(self, state: GameStateHex):
        # Si un coup termine la partie immédiatement, on le prend
        for a in state.get_possible_stateful_actions():
            nxt = self._next_state(a)
            if nxt is not None and nxt.is_done():
                return a
        return None

    def _immediate_block_action(self, state: GameStateHex):
        """
        Approche simple: on cherche les cases "critiques" sur le chemin le plus court de l'adversaire,
        et si on peut jouer dessus maintenant, on le fait.
        (Ce n'est pas le blocage parfait, mais c'est un gros boost gratuit.)
        """
        actions = list(state.get_possible_stateful_actions())
        if not actions:
            return None

        # map position -> action stateful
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
    

    # ---------------- seahorse helpers ----------------

    def _next_state(self, action: Action) -> GameStateHex:
        if hasattr(action, "get_next_game_state"):
            return action.get_next_game_state()
        if hasattr(action, "next_game_state"):
            return action.next_game_state
        if hasattr(action, "next_state"):
            return action.next_state
        # Should not happen with stateful actions
        return None  # type: ignore

    def _action_position(self, action: Action):
        # 1) Cas stateless (comme greedy)
        d = None
        if hasattr(action, "data"):
            d = action.data
        elif hasattr(action, "get_action_data"):
            d = action.get_action_data()
        if isinstance(d, dict) and "position" in d:
            return d["position"]

        # 2) Cas stateful : on déduit le coup via (env_next - env_cur)
        try:
            cur_state = action.current_game_state if hasattr(action, "current_game_state") else None
            nxt_state = self._next_state(action)
            if cur_state is None or nxt_state is None:
                return None

            env_cur = cur_state.rep.env
            env_nxt = nxt_state.rep.env

            # La case jouée est la nouvelle clé ajoutée dans env_nxt
            diff = set(env_nxt.keys()) - set(env_cur.keys())
            if len(diff) == 1:
                return next(iter(diff))

            # fallback: chercher une case dont le owner/piece a changé (au cas où)
            for k in env_nxt.keys():
                if k not in env_cur:
                    return k
            return None
        except Exception:
            return None