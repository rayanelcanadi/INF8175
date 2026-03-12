# ============================================================
# INF8175 - Projet Hex H2026
# Agent  : MyPlayer
# Auteurs: [Votre nom] [Votre matricule]
#
# Architecture :
#   MCTS + UCT + RAVE (All-Moves-As-First / AMAF)
#   inspiré de MoHex (champion ICGA Computer Olympiad)
#
#   Techniques clés :
#   1. MCTS avec sélection UCT (Upper Confidence Bound for Trees)
#   2. RAVE (Rapid Action Value Estimation) pour warm-up rapide
#   3. Bridge save pattern : sauvegarder les ponts virtuels
#      (la seule heuristique Hex-spécifique de MoHex en rollout)
#   4. Rollouts guidés : SP (chemin le plus court via Dijkstra)
#   5. Détection urgence : bloquer l'adversaire à 1 coup de gagner
#   6. Coup d'ouverture : centre du plateau
#   7. Gestion budgétaire du temps (15 min totales)
#
# Références :
#   - Arneson, Hayward, Henderson (2010) "Monte Carlo Tree Search in Hex"
#     IEEE Transactions on Comp. Intelligence and AI in Games, 2(4)
#   - Huang, Arneson, Hayward, Mueller, Pawlewicz (2013)
#     "MoHex 2.0: A Pattern-Based MCTS Hex Player"
#   - Young, Hayward (2016) "A Reverse Hex Solver"
#
# NOTE : Tous les attributs préfixés par _ n'apparaissent pas
#        dans les JSON de partie (consigne Abyss section 7.1).
# ============================================================

import time
import math
import random
import heapq
from collections import defaultdict

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

# ─── Constantes globales ─────────────────────────────────────
INF = float('inf')

# Paramètres MCTS/RAVE (calibrés d'après les papiers MoHex)
UCT_C  = 0.0    # MoHex utilise 0 : RAVE domine, pas besoin d'exploration UCT
RAVE_K = 200.0  # beta → 0.5 quand n_rave = RAVE_K (plus petit = RAVE pèse plus)


# ────────────────────────────────────────────────────────────
# Classe noeud MCTS
# ────────────────────────────────────────────────────────────
class _MCTSNode:
    """
    Noeud de l'arbre MCTS.

    Statistiques stockées :
      n     : nombre de visites (UCT)
      w     : nombre de victoires du joueur ayant créé ce noeud (UCT)
      n_rave: nombre de visites RAVE (AMAF)
      w_rave: nombre de victoires RAVE (AMAF)
    """
    __slots__ = ('move', 'player', 'parent', 'children',
                 'untried', 'n', 'w', 'n_rave', 'w_rave')

    def __init__(self, move=None, player=None, parent=None):
        self.move     = move     # (row, col) du coup joué pour atteindre ce noeud
        self.player   = player   # piece_type ('R' ou 'B') qui a joué ce coup
        self.parent   = parent
        self.children = []
        self.untried  = None     # liste des coups non encore explorés (init lazy)
        # Statistiques UCT
        self.n        = 0
        self.w        = 0.0
        # Statistiques RAVE/AMAF
        self.n_rave   = 0
        self.w_rave   = 0.0

    def uct_value(self, parent_n: int) -> float:
        """
        Valeur UCT + RAVE combinée (formule de Gelly & Silver 2007).

        β = sqrt(k / (3n + k)) décroît vers 0 quand n augmente.
        Quand n est petit → β ≈ 1 → on fait confiance à RAVE.
        Quand n est grand → β ≈ 0 → on fait confiance à UCT.
        """
        if self.n == 0:
            # Jamais visité : priorité maximale (+ petit bruit aléatoire)
            return INF

        # Valeur UCT
        exploit = self.w / self.n
        explore = UCT_C * math.sqrt(math.log(parent_n) / self.n) if UCT_C > 0 else 0

        # Valeur RAVE
        rave_val = self.w_rave / self.n_rave if self.n_rave > 0 else 0.5

        # Poids β (formule MoHex)
        beta = math.sqrt(RAVE_K / (3.0 * self.n + RAVE_K))

        return (1.0 - beta) * (exploit + explore) + beta * rave_val

    def best_child_robust(self):
        """Retourne l'enfant le plus robuste (max visites) pour le coup final."""
        return max(self.children, key=lambda c: c.n)

    def is_fully_expanded(self) -> bool:
        return self.untried is not None and len(self.untried) == 0

    def is_leaf(self) -> bool:
        return len(self.children) == 0


# ────────────────────────────────────────────────────────────
# Pièce légère pour simulations internes
# ────────────────────────────────────────────────────────────
class _Piece:
    """
    Version allégée d'une pièce pour les simulations internes.
    Évite l'overhead de la classe seahorse Piece.
    """
    __slots__ = ('t',)

    def __init__(self, piece_type: str):
        self.t = piece_type

    def get_type(self) -> str:
        return self.t


# ────────────────────────────────────────────────────────────
# Agent principal
# ────────────────────────────────────────────────────────────
class MyPlayer(PlayerHex):
    """
    Agent Hex basé sur MCTS + UCT + RAVE,
    avec bridge save pattern et rollouts guidés par Dijkstra.

    Le joueur Rouge (R) relie la ligne 0 à la ligne dim-1 (haut → bas).
    Le joueur Bleu  (B) relie la colonne 0 à la colonne dim-1 (gauche → droite).
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer", *args, **kwargs):
        super().__init__(piece_type, name, *args, **kwargs)
        # Dimension du plateau (initialisée au premier appel)
        self._dim = 0
        # Générateur aléatoire reproductible
        self._rng = random.Random(42)
        # Pré-calcul des voisins pour accélération
        self._neighbors_cache = {}

    # ──────────────────────────────────────────────────────
    # Point d'entrée
    # ──────────────────────────────────────────────────────
    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs
    ) -> Action:
        """
        Choisit le meilleur coup en utilisant MCTS + RAVE.

        Args:
            current_state : état actuel du jeu
            remaining_time: temps restant en secondes (budget total 15 min)

        Returns:
            Action : le meilleur coup trouvé
        """
        t_start = time.time()

        # Initialisation de la dimension au premier appel
        dim = current_state.get_rep().get_dimensions()[0]
        if self._dim == 0:
            self._dim = dim
            self._precompute_neighbors(dim)

        step = current_state.get_step()

        # Récupérer toutes les actions possibles
        possible_actions = list(current_state.get_possible_stateless_actions())

        # Cas triviaux
        if len(possible_actions) == 0:
            return list(current_state.get_possible_stateful_actions())[0]
        if len(possible_actions) == 1:
            return possible_actions[0]

        # ── Coup d'ouverture : centre du plateau ────────────
        # Le centre est le meilleur premier coup en Hex
        if step == 0:
            center = dim // 2
            return StatelessAction({
                "piece": self.piece_type,
                "position": (center, center)
            })

        # ── Construire l'env simplifié pour les simulations ─
        raw_env   = current_state.get_rep().get_env()
        sim_env   = self._build_sim_env(raw_env)
        my_piece  = current_state.get_active_player().get_piece_type()
        opp_piece = "B" if my_piece == "R" else "R"
        n_free    = len(possible_actions)

        # ── Détection urgence : adversaire à 1 coup de gagner
        opp_dist = self._dijkstra_dist(sim_env, dim, opp_piece)
        if opp_dist <= 1:
            # L'adversaire peut gagner maintenant (ou presque) → bloquer !
            block = self._find_best_block(sim_env, dim, opp_piece, my_piece)
            if block is not None:
                return StatelessAction({
                    "piece": self.piece_type,
                    "position": block
                })

        # ── Budget temps ─────────────────────────────────────
        budget   = self._time_budget(remaining_time, step, dim, n_free)
        deadline = t_start + budget

        # ── MCTS principal ───────────────────────────────────
        best_move = self._run_mcts(sim_env, dim, my_piece, opp_piece, deadline)

        # Fallback si MCTS échoue (ne devrait pas arriver)
        if best_move is None:
            best_move = self._dijkstra_best_move(sim_env, dim, my_piece)

        return StatelessAction({
            "piece": self.piece_type,
            "position": best_move
        })

    # ──────────────────────────────────────────────────────
    # MCTS principal
    # ──────────────────────────────────────────────────────
    def _run_mcts(
        self, env: dict, dim: int,
        my_piece: str, opp_piece: str,
        deadline: float
    ):
        """
        Exécute MCTS jusqu'à la deadline.
        Retourne la position du meilleur coup.
        """
        # Créer la racine
        root = _MCTSNode(move=None, player=opp_piece, parent=None)
        # Les coups disponibles, triés du pire au meilleur (pop = meilleur)
        root.untried = self._sorted_moves(env, dim, my_piece, opp_piece)

        simulations = 0
        while time.time() < deadline:
            # Phase 1 : Sélection + Expansion
            node, sim_env, turn = self._select_and_expand(root, env, dim, my_piece)

            # Phase 2 : Simulation (rollout)
            winner, moves_played = self._rollout(sim_env, dim, turn)

            # Phase 3 : Rétropropagation
            result = 1.0 if winner == my_piece else 0.0
            self._backpropagate(node, result, moves_played, my_piece)
            simulations += 1

        # Choisir le coup le plus robuste (max visites)
        if not root.children:
            return None

        best = root.best_child_robust()
        return best.move

    # ──────────────────────────────────────────────────────
    # Sélection + Expansion
    # ──────────────────────────────────────────────────────
    def _select_and_expand(self, root, env0, dim, my_piece):
        """
        Descend dans l'arbre par UCT+RAVE jusqu'à trouver un noeud
        non complètement expansé, puis expand un enfant.

        Retourne (noeud_feuille, env_copie, tour_du_joueur).
        """
        node   = root
        sim_env = dict(env0)  # copie légère du dict
        # Le tour à la racine : c'est my_piece qui doit jouer
        # depth 0 → my_piece joue; depth 1 → opp; etc.
        depth  = 0

        while True:
            turn = my_piece if depth % 2 == 0 else ("B" if my_piece == "R" else "R")

            # Si noeud non encore initialisé → init lazy
            if node.untried is None:
                free = [p for p in self._all_cells(dim) if p not in sim_env]
                node.untried = self._sorted_moves_from_list(free, sim_env, dim, turn)

            # Si des coups non explorés → expansion
            if node.untried:
                move = node.untried.pop()  # meilleur coup non exploré
                sim_env = dict(sim_env)
                sim_env[move] = _Piece(turn)
                child = _MCTSNode(move=move, player=turn, parent=node)
                node.children.append(child)
                return child, sim_env, "B" if turn == "R" else "R"

            # Tous explorés → sélection UCT+RAVE
            if not node.children:
                # Noeud terminal
                return node, sim_env, turn

            best = max(node.children, key=lambda c: c.uct_value(node.n))
            sim_env = dict(sim_env)
            sim_env[best.move] = _Piece(best.player)
            node  = best
            depth += 1

    # ──────────────────────────────────────────────────────
    # Rollout (simulation)
    # ──────────────────────────────────────────────────────
    def _rollout(self, env0: dict, dim: int, first_turn: str):
        """
        Simule une partie complète depuis env0 avec first_turn qui joue.

        Politique de rollout (guidée, pas aléatoire pure) :
          1. Bridge save : si l'adversaire attaque un pont, le sauver
          2. 50% : jouer sur son propre chemin le plus court (SP)
          3. 25% : bloquer le chemin adverse
          4. 25% : case vide biaisée vers le centre

        Le SP est recalculé toutes les 5 poses pour économiser du temps.

        Retourne (winner_piece_type, [(move, piece_type), ...]).
        """
        sim    = dict(env0)
        turn   = first_turn
        opp    = "B" if turn == "R" else "R"
        moves  = []
        center = (dim - 1) / 2.0

        # Précalcul initial des chemins courts
        sp_turn = list(self._sp_empty_cells(sim, dim, turn))
        sp_opp  = list(self._sp_empty_cells(sim, dim, opp))
        refresh = 0

        for _ in range(dim * dim):
            # Vérifier victoire
            if self._check_winner(sim, dim):
                break

            free = [p for p in self._all_cells(dim) if p not in sim]
            if not free:
                break

            # Refresh du SP toutes les 5 poses
            if refresh >= 5:
                sp_turn = list(self._sp_empty_cells(sim, dim, turn))
                sp_opp  = list(self._sp_empty_cells(sim, dim, opp))
                refresh = 0

            # ── 1. Bridge save pattern ──────────────────────
            pos = self._bridge_save(sim, dim, turn, moves)

            # ── 2-4. Politique guidée ───────────────────────
            if pos is None:
                r = self._rng.random()

                if r < 0.50 and sp_turn:
                    # 50% : jouer sur son propre chemin court
                    candidates = [p for p in sp_turn if p not in sim]
                    if candidates:
                        pos = self._rng.choice(candidates)

                if pos is None and r < 0.75 and sp_opp:
                    # 25% : bloquer le chemin adverse
                    candidates = [p for p in sp_opp if p not in sim]
                    if candidates:
                        pos = self._rng.choice(candidates)

                if pos is None:
                    # 25% : aléatoire biaisé vers le centre
                    n_sample = max(1, len(free) // 4)
                    sample   = self._rng.sample(free, n_sample)
                    pos = min(sample,
                              key=lambda p: abs(p[0]-center) + abs(p[1]-center))

            sim[pos] = _Piece(turn)
            moves.append((pos, turn))

            # Alterner joueur et SP
            turn, opp       = opp, turn
            sp_turn, sp_opp = sp_opp, sp_turn
            refresh        += 1

        # Déterminer le gagnant
        winner = self._get_winner(sim, dim)
        return winner, moves

    # ──────────────────────────────────────────────────────
    # Bridge save pattern (MoHex, +100 Elo)
    # ──────────────────────────────────────────────────────
    def _bridge_save(self, sim: dict, dim: int, turn: str, moves: list):
        """
        Détecte si l'adversaire vient d'attaquer un pont virtuel de 'turn'.
        Si oui, retourne la case de sauvegarde (l'autre entrée du pont).

        Un pont virtuel : deux pièces de 'turn' en (A, B) avec deux
        cellules vides intermédiaires (e1, e2) telles que :
          - A et B sont à distance 2 en hexagonale
          - e1, e2 sont voisins communs de A et B
        Si l'adversaire joue e1, on joue e2 (et vice-versa).
        """
        if not moves:
            return None
        last_pos, last_player = moves[-1]
        if last_player == turn:
            return None  # c'est notre propre coup, pas une attaque

        # Parcourir toutes nos pièces et chercher les ponts
        for (pi, pj), piece in list(sim.items()):
            if not isinstance(piece, _Piece) or piece.t != turn:
                continue
            # Chercher les ponts depuis (pi, pj)
            for (p2, e1, e2) in self._get_bridges(pi, pj, dim):
                # Vérifier que p2 est aussi notre pièce
                p2_cell = sim.get(p2)
                if not isinstance(p2_cell, _Piece) or p2_cell.t != turn:
                    continue
                # e1 et e2 doivent être libres (ou l'un attaqué)
                e1_free = e1 not in sim
                e2_free = e2 not in sim
                if e1_free and e2_free:
                    continue  # pont intact, pas d'urgence
                # L'adversaire attaque e1 → on sauve e2
                if last_pos == e1 and e2_free:
                    return e2
                # L'adversaire attaque e2 → on sauve e1
                if last_pos == e2 and e1_free:
                    return e1

        return None

    def _get_bridges(self, i: int, j: int, dim: int):
        """
        Retourne les 6 patterns de ponts virtuels depuis (i,j).

        En Hex, un pont virtuel connecte deux cellules à distance
        hexagonale 2, avec 2 cellules intermédiaires communes.
        Les 6 directions de ponts standard :
        """
        # Chaque pattern : (delta_target, (e1_delta), (e2_delta))
        patterns = [
            ((-1,  2), (-1,  1), ( 0,  1)),  # haut-droite
            ((-2,  1), (-1,  0), (-1,  1)),  # haut
            ((-1, -1), (-1,  0), ( 0, -1)),  # haut-gauche
            (( 1, -2), ( 0, -1), ( 1, -1)),  # bas-gauche
            (( 2, -1), ( 1,  0), ( 1, -1)),  # bas
            (( 1,  1), ( 0,  1), ( 1,  0)),  # bas-droite
        ]
        bridges = []
        for (dr, dc), (r1, c1), (r2, c2) in patterns:
            p2 = (i + dr, j + dc)
            e1 = (i + r1, j + c1)
            e2 = (i + r2, j + c2)
            # Vérifier que toutes les cases sont dans le plateau
            if (0 <= p2[0] < dim and 0 <= p2[1] < dim and
                    0 <= e1[0] < dim and 0 <= e1[1] < dim and
                    0 <= e2[0] < dim and 0 <= e2[1] < dim):
                bridges.append((p2, e1, e2))
        return bridges

    # ──────────────────────────────────────────────────────
    # Rétropropagation
    # ──────────────────────────────────────────────────────
    def _backpropagate(
        self, node: _MCTSNode, result: float,
        moves_played: list, my_piece: str
    ):
        """
        Remonte le résultat dans l'arbre.
        Met aussi à jour les statistiques RAVE (AMAF).

        result = 1.0 si my_piece a gagné, 0.0 sinon.
        """
        # Collecter les positions jouées par chaque joueur dans le rollout
        my_positions  = {pos for pos, pt in moves_played if pt == my_piece}
        opp_positions = {pos for pos, pt in moves_played if pt != my_piece}

        n = node
        while n is not None:
            n.n += 1

            # Mettre à jour w : du point de vue du joueur qui a joué ce noeud
            if n.player == my_piece:
                n.w += result
            elif n.player is not None:  # n.player est None seulement pour la racine
                n.w += (1.0 - result)

            # Mettre à jour RAVE pour les enfants de ce noeud
            for child in n.children:
                if child.move in my_positions:
                    child.n_rave += 1
                    child.w_rave += result
                elif child.move in opp_positions:
                    child.n_rave += 1
                    child.w_rave += (1.0 - result)

            n = n.parent

    # ──────────────────────────────────────────────────────
    # Dijkstra : distance minimale vers victoire
    # ──────────────────────────────────────────────────────
    def _dijkstra_dist(self, env: dict, dim: int, piece_type: str) -> float:
        """
        Calcule la distance minimale (nombre de cases vides) pour
        que piece_type connecte ses deux bords.

        R : row 0 → row dim-1
        B : col 0 → col dim-1

        Coût d'une case :
          - 0 si c'est une pièce de 'piece_type' (déjà posée)
          - 1 si case vide
          - INF si c'est une pièce adverse (mur infranchissable)
        """
        opp = "B" if piece_type == "R" else "R"
        dist: dict = {}
        pq = []

        # Sources (bord d'entrée)
        if piece_type == "R":
            sources = ((0, j) for j in range(dim))
        else:
            sources = ((i, 0) for i in range(dim))

        for cell in sources:
            p = env.get(cell)
            if isinstance(p, _Piece) and p.t == opp:
                continue  # bloqué par l'adversaire
            cost = 0 if (isinstance(p, _Piece) and p.t == piece_type) else 1
            if dist.get(cell, INF) > cost:
                dist[cell] = cost
                heapq.heappush(pq, (cost, cell))

        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d > dist.get((i, j), INF):
                continue
            # Bord de sortie atteint ?
            if piece_type == "R" and i == dim - 1:
                return d
            if piece_type == "B" and j == dim - 1:
                return d
            # Expanser les voisins
            for ni, nj in self._neighbors_cache.get((i, j), []):
                p = env.get((ni, nj))
                if isinstance(p, _Piece) and p.t == opp:
                    continue
                step = 0 if (isinstance(p, _Piece) and p.t == piece_type) else 1
                nd = d + step
                if nd < dist.get((ni, nj), INF):
                    dist[(ni, nj)] = nd
                    heapq.heappush(pq, (nd, (ni, nj)))

        return INF  # aucun chemin

    def _sp_empty_cells(self, env: dict, dim: int, piece_type: str) -> set:
        """
        Retourne l'ensemble des cases VIDES sur le chemin le plus court
        de piece_type. Utilisé pour guider les rollouts.
        """
        opp = "B" if piece_type == "R" else "R"
        dist: dict = {}
        prev: dict = {}
        pq = []

        if piece_type == "R":
            sources = list(range(dim))
            at_goal = lambda i, j: i == dim - 1
        else:
            sources = list(range(dim))
            at_goal = lambda i, j: j == dim - 1

        for s in sources:
            cell = (0, s) if piece_type == "R" else (s, 0)
            p = env.get(cell)
            if isinstance(p, _Piece) and p.t == opp:
                continue
            cost = 0 if (isinstance(p, _Piece) and p.t == piece_type) else 1
            if dist.get(cell, INF) > cost:
                dist[cell] = cost
                prev[cell] = None
                heapq.heappush(pq, (cost, cell))

        goal = None
        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d > dist.get((i, j), INF):
                continue
            if at_goal(i, j):
                goal = (i, j)
                break
            for ni, nj in self._neighbors_cache.get((i, j), []):
                p = env.get((ni, nj))
                if isinstance(p, _Piece) and p.t == opp:
                    continue
                step = 0 if (isinstance(p, _Piece) and p.t == piece_type) else 1
                nd = d + step
                if nd < dist.get((ni, nj), INF):
                    dist[(ni, nj)] = nd
                    prev[(ni, nj)] = (i, j)
                    heapq.heappush(pq, (nd, (ni, nj)))

        if goal is None:
            return set()

        # Reconstruire le chemin et retourner les cases vides
        path = set()
        cur = goal
        while cur is not None:
            if env.get(cur) is None:  # case vide
                path.add(cur)
            cur = prev.get(cur)
        return path

    def _dijkstra_best_move(self, env: dict, dim: int, piece_type: str):
        """Fallback : meilleure case vide sur le SP."""
        sp = self._sp_empty_cells(env, dim, piece_type)
        center = (dim - 1) / 2.0
        if sp:
            return min(sp, key=lambda p: abs(p[0]-center) + abs(p[1]-center))
        free = [p for p in self._all_cells(dim) if p not in env]
        return min(free, key=lambda p: abs(p[0]-center) + abs(p[1]-center))

    def _find_best_block(
        self, env: dict, dim: int,
        opp_piece: str, my_piece: str
    ):
        """
        Trouve la meilleure case à jouer pour bloquer l'adversaire.
        Simule chaque coup sur le SP adverse et choisit celui qui
        maximise (dist_opp_after - dist_me_after).
        """
        sp = self._sp_empty_cells(env, dim, opp_piece)
        if not sp:
            return None
        best_pos   = None
        best_score = -INF
        for pos in sp:
            sim = dict(env)
            sim[pos] = _Piece(my_piece)
            d_opp = self._dijkstra_dist(sim, dim, opp_piece)
            d_me  = self._dijkstra_dist(sim, dim, my_piece)
            # Score : on veut allonger leur chemin et raccourcir le nôtre
            score = d_opp - d_me
            if score > best_score:
                best_score = score
                best_pos   = pos
        return best_pos

    # ──────────────────────────────────────────────────────
    # Détection de victoire
    # ──────────────────────────────────────────────────────
    def _check_winner(self, env: dict, dim: int) -> bool:
        """Vérifie si quelqu'un a gagné (DFS rapide)."""
        return (self._has_won(env, dim, "R") or
                self._has_won(env, dim, "B"))

    def _get_winner(self, env: dict, dim: int) -> str:
        """Retourne le gagnant ('R', 'B') ou le joueur avec le SP le plus court."""
        if self._has_won(env, dim, "R"):
            return "R"
        if self._has_won(env, dim, "B"):
            return "B"
        # Pas de vainqueur → trancher par Dijkstra
        dr = self._dijkstra_dist(env, dim, "R")
        db = self._dijkstra_dist(env, dim, "B")
        return "R" if dr <= db else "B"

    def _has_won(self, env: dict, dim: int, piece_type: str) -> bool:
        """DFS pour vérifier si piece_type a un chemin gagnant."""
        if piece_type == "R":
            # Chercher les pièces en row 0
            starts = [(0, j) for j in range(dim)
                      if isinstance(env.get((0, j)), _Piece)
                      and env[(0, j)].t == "R"]
            at_goal = lambda i, j: i == dim - 1
        else:
            # Chercher les pièces en col 0
            starts = [(i, 0) for i in range(dim)
                      if isinstance(env.get((i, 0)), _Piece)
                      and env[(i, 0)].t == "B"]
            at_goal = lambda i, j: j == dim - 1

        visited = set()
        stack   = starts[:]
        while stack:
            i, j = stack.pop()
            if (i, j) in visited:
                continue
            visited.add((i, j))
            if at_goal(i, j):
                return True
            for ni, nj in self._neighbors_cache.get((i, j), []):
                if (ni, nj) not in visited:
                    p = env.get((ni, nj))
                    if isinstance(p, _Piece) and p.t == piece_type:
                        stack.append((ni, nj))
        return False

    # ──────────────────────────────────────────────────────
    # Tri des coups (move ordering)
    # ──────────────────────────────────────────────────────
    def _sorted_moves(
        self, env: dict, dim: int,
        my_piece: str, opp_piece: str
    ) -> list:
        """
        Retourne les coups libres triés du pire au meilleur
        (pop() retourne le meilleur).

        Priorité :
          1. Cases sur le SP de l'adversaire (bloquer)
          2. Cases sur notre SP (avancer)
          3. Cases centrales
        """
        free = [p for p in self._all_cells(dim) if p not in env]
        return self._sorted_moves_from_list(free, env, dim, my_piece)

    def _sorted_moves_from_list(
        self, moves: list, env: dict,
        dim: int, my_piece: str
    ) -> list:
        """Trie une liste de coups par priorité (centre + SP).

        Sur plateau quasi-vide (< 8 pièces), on ignore le SP car il
        pointe vers un coin arbitraire et biaise l'exploration.
        Sur plateau peuplé, on combine centralité + SP.
        """
        opp_piece = "B" if my_piece == "R" else "R"
        center    = (dim - 1) / 2.0
        n_pieces  = len(env)

        if n_pieces >= 8:
            sp_me  = self._sp_empty_cells(env, dim, my_piece)
            sp_opp = self._sp_empty_cells(env, dim, opp_piece)
        else:
            # Plateau quasi-vide : seulement centralité
            sp_me  = set()
            sp_opp = set()

        def score(pos):
            i, j = pos
            # Centralité : score dominant [0, 1]
            cent = (dim - abs(i - center) - abs(j - center)) / (2.0 * dim)
            # Bonus SP (seulement sur plateau peuplé)
            on_my_sp  = 0.25 * (pos in sp_me)
            on_opp_sp = 0.35 * (pos in sp_opp)
            return cent + on_my_sp + on_opp_sp

        # Trier en ordre croissant (pop = dernier = meilleur)
        return sorted(moves, key=score)

    # ──────────────────────────────────────────────────────
    # Utilitaires
    # ──────────────────────────────────────────────────────
    def _build_sim_env(self, raw_env: dict) -> dict:
        """Convertit l'env seahorse en dict {pos: _Piece} pour simulations."""
        return {pos: _Piece(p.get_type()) for pos, p in raw_env.items()}

    def _precompute_neighbors(self, dim: int):
        """Pré-calcule les voisins hexagonaux de chaque case."""
        for i in range(dim):
            for j in range(dim):
                neighbors = []
                for r, c in ((i-1, j+1), (i-1, j),
                             (i+1, j-1), (i+1, j),
                             (i,   j-1), (i,   j+1)):
                    if 0 <= r < dim and 0 <= c < dim:
                        neighbors.append((r, c))
                self._neighbors_cache[(i, j)] = neighbors

    def _all_cells(self, dim: int):
        """Générateur de toutes les cellules du plateau."""
        for i in range(dim):
            for j in range(dim):
                yield (i, j)

    def _time_budget(
        self, remaining_time: float,
        step: int, dim: int, n_free: int
    ) -> float:
        """
        Calcule le budget temps pour CE coup.

        Stratégie :
        - Début de partie (peu de pièces) : prendre plus de temps car
          les coups sont plus critiques et le branching factor est élevé
        - Fin de partie : aller vite, peu de coups restants

        Réserve de sécurité : 5 secondes
        """
        total    = dim * dim
        frac     = step / total  # progression dans la partie [0, 1]
        safe     = max(0.5, remaining_time - 5.0)
        ml       = max(1, n_free)

        # Diviseur dépend de la phase de jeu
        if frac < 0.20:
            divisor = max(1.0, ml * 0.30)   # début : beaucoup de temps/coup
        elif frac < 0.55:
            divisor = max(1.0, ml * 0.60)   # milieu
        else:
            divisor = max(1.0, ml * 0.85)   # fin : économiser

        budget = safe / divisor
        budget = min(budget, 60.0)   # max 60s par coup
        budget = max(budget, 0.15)   # min 150ms
        return budget