# ============================================================
# INF8175 - Projet Hex - Hiver 2026
# Auteurs : [Matricule1] [Matricule2]
# ============================================================
# Architecture :
#   - Negamax + Alpha-Beta Pruning
#   - Iterative Deepening (budget de 15 min géré dynamiquement)
#   - Table de transposition (Zobrist hashing)
#   - Heuristique Dijkstra (différence de distance aux bords)
#   - Move ordering : coup TT + cases critiques (chemins optimaux)
#   - Move filtering : cases pertinentes (chemin optimal + voisins)
#   - Ouverture : premier coup toujours au centre
# ============================================================

import time
import heapq
import random

from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction


# ─────────────────────────────────────────────────────────────
#  Constantes
# ─────────────────────────────────────────────────────────────
INF        = float('inf')
WIN_SCORE  =  1_000_000
LOSE_SCORE = -1_000_000
TIME_SAFETY = 0.88

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2

# Nombre de candidats explorés selon la phase et la profondeur
MAX_ROOT  = 20   # à la racine
MAX_INNER = 15   # aux nœuds internes

# ─────────────────────────────────────────────────────────────
#  Zobrist hashing (calculé une seule fois à l'import)
# ─────────────────────────────────────────────────────────────
_DIM   = 14
_rz    = random.Random(0xABCDEF2026)
_ZOB: dict = {
    (i, j, t): _rz.getrandbits(64)
    for i in range(_DIM)
    for j in range(_DIM)
    for t in ('R', 'B')
}

def _board_hash(env: dict) -> int:
    h = 0
    for (i, j), p in env.items():
        h ^= _ZOB.get((i, j, p.get_type()), 0)
    return h


# ─────────────────────────────────────────────────────────────
#  Pièce légère (pour la recherche, sans créer de GameState)
# ─────────────────────────────────────────────────────────────
class _Piece:
    __slots__ = ('_t',)
    def __init__(self, t: str): self._t = t
    def get_type(self) -> str:  return self._t


# ─────────────────────────────────────────────────────────────
#  Topologie hexagonale (identique à board_hex.py)
# ─────────────────────────────────────────────────────────────
_DIRS = ((-1, 1), (-1, 0), (1, -1), (1, 0), (0, -1), (0, 1))

def _nbrs(i: int, j: int, dim: int):
    for di, dj in _DIRS:
        ni, nj = i + di, j + dj
        if 0 <= ni < dim and 0 <= nj < dim:
            yield ni, nj


# ─────────────────────────────────────────────────────────────
#  Dijkstra : longueur du chemin optimal
# ─────────────────────────────────────────────────────────────
def _shortest_path(env: dict, dim: int, pt: str) -> float:
    """
    Nombre minimal de cases vides à occuper pour relier les bords.
    Rouge (R) : ligne 0 → ligne dim-1
    Bleu  (B) : col  0 → col  dim-1
    Coût : 0 (notre couleur), 1 (vide), ignoré (adversaire).
    Retourne 0 si déjà connecté, INF si bloqué.
    """
    opp = 'B' if pt == 'R' else 'R'
    dist: dict = {}
    pq:   list = []

    if pt == 'R':
        for j in range(dim):
            p = env.get((0, j))
            if p is not None and p.get_type() == opp: continue
            c = 0 if p is not None else 1
            if c < dist.get((0, j), INF):
                dist[(0, j)] = c
                heapq.heappush(pq, (c, 0, j))
    else:
        for i in range(dim):
            p = env.get((i, 0))
            if p is not None and p.get_type() == opp: continue
            c = 0 if p is not None else 1
            if c < dist.get((i, 0), INF):
                dist[(i, 0)] = c
                heapq.heappush(pq, (c, i, 0))

    while pq:
        d, i, j = heapq.heappop(pq)
        if d > dist.get((i, j), INF): continue
        if (pt == 'R' and i == dim - 1) or (pt == 'B' and j == dim - 1):
            return d
        for ni, nj in _nbrs(i, j, dim):
            p = env.get((ni, nj))
            if p is not None and p.get_type() == opp: continue
            nc = 0 if p is not None else 1
            nd = d + nc
            if nd < dist.get((ni, nj), INF):
                dist[(ni, nj)] = nd
                heapq.heappush(pq, (nd, ni, nj))

    return INF


# ─────────────────────────────────────────────────────────────
#  Fonction d'évaluation
# ─────────────────────────────────────────────────────────────
def _evaluate(env: dict, dim: int, my: str, opp: str) -> float:
    """
    score = dist_adversaire - dist_moi
    Positif = avantage pour nous.
    """
    my_d  = _shortest_path(env, dim, my)
    opp_d = _shortest_path(env, dim, opp)

    if my_d  == 0:   return  WIN_SCORE
    if opp_d == 0:   return  LOSE_SCORE
    if my_d  == INF: return  LOSE_SCORE
    if opp_d == INF: return  WIN_SCORE

    return float(opp_d - my_d)


# ─────────────────────────────────────────────────────────────
#  Cases critiques via Dijkstra
# ─────────────────────────────────────────────────────────────
def _critical_cells(env: dict, dim: int, pt: str) -> set:
    """
    Cases vides sur ou proches du chemin optimal de `pt`.
    Ce sont les cases les plus stratégiques à jouer ou bloquer.
    """
    opp = 'B' if pt == 'R' else 'R'
    dist: dict = {}
    pq:   list = []

    if pt == 'R':
        for j in range(dim):
            p = env.get((0, j))
            if p is not None and p.get_type() == opp: continue
            c = 0 if p is not None else 1
            if c < dist.get((0, j), INF):
                dist[(0, j)] = c
                heapq.heappush(pq, (c, 0, j))
    else:
        for i in range(dim):
            p = env.get((i, 0))
            if p is not None and p.get_type() == opp: continue
            c = 0 if p is not None else 1
            if c < dist.get((i, 0), INF):
                dist[(i, 0)] = c
                heapq.heappush(pq, (c, i, 0))

    while pq:
        d, i, j = heapq.heappop(pq)
        if d > dist.get((i, j), INF): continue
        for ni, nj in _nbrs(i, j, dim):
            p = env.get((ni, nj))
            if p is not None and p.get_type() == opp: continue
            nc = 0 if p is not None else 1
            nd = d + nc
            if nd < dist.get((ni, nj), INF):
                dist[(ni, nj)] = nd
                heapq.heappush(pq, (nd, ni, nj))

    occupied = set(env.keys())
    if pt == 'R':
        best_d = min((dist.get((dim-1, j), INF) for j in range(dim)), default=INF)
    else:
        best_d = min((dist.get((i, dim-1), INF) for i in range(dim)), default=INF)

    if best_d == INF:
        return set()

    # Cases vides à distance <= best_d + 1 (inclure alternatives proches)
    return {pos for pos, d in dist.items() if d <= best_d + 1 and pos not in occupied}


# ─────────────────────────────────────────────────────────────
#  Génération et tri des coups
# ─────────────────────────────────────────────────────────────
def _cdist(i: int, j: int, dim: int) -> float:
    c = (dim - 1) / 2.0
    return abs(i - c) + abs(j - c)


def _get_moves(env: dict, dim: int, step: int,
               my: str, opp: str, max_n: int) -> list:
    """
    Retourne les `max_n` meilleurs coups candidats triés.
    Combine : cases critiques (chemins Dijkstra) + cases voisines.
    """
    occupied = set(env.keys())

    # Début absolu : tout le plateau (mais limité à max_n)
    if step <= 1:
        moves = [(i, j) for i in range(dim) for j in range(dim)
                 if (i, j) not in occupied]
        moves.sort(key=lambda p: _cdist(p[0], p[1], dim))
        return moves[:max_n]

    # Cases critiques des deux joueurs
    crit = _critical_cells(env, dim, my) | _critical_cells(env, dim, opp)

    # Cases voisines des pièces posées
    adj: set = set()
    for (i, j) in occupied:
        for ni, nj in _nbrs(i, j, dim):
            if (ni, nj) not in occupied:
                adj.add((ni, nj))

    cands = crit | adj

    # Garantir un minimum
    if len(cands) < 8:
        for i in range(dim):
            for j in range(dim):
                if (i, j) not in occupied:
                    cands.add((i, j))

    moves = list(cands)
    moves.sort(key=lambda p: _cdist(p[0], p[1], dim))
    return moves[:max_n]


# ─────────────────────────────────────────────────────────────
#  Timeout interne
# ─────────────────────────────────────────────────────────────
class _Timeout(Exception):
    pass


# ─────────────────────────────────────────────────────────────
#  Agent principal
# ─────────────────────────────────────────────────────────────
class MyPlayer(PlayerHex):
    """
    Agent INF8175 Hex - Hiver 2026.

    Negamax Alpha-Beta + Iterative Deepening + Table de transposition
    + Heuristique Dijkstra + Move ordering (TT + chemins critiques).
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer"):
        super().__init__(piece_type, name)
        # Table de transposition : hash → (depth, flag, score, best_move)
        self._tt: dict = {}

    # ──────────────────────────────────────────────────────────
    #  Méthode principale
    # ──────────────────────────────────────────────────────────
    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs
    ) -> Action:
        env      = current_state.rep.env
        dim      = current_state.rep.dimensions[0]
        step     = current_state.get_step()
        my       = self.piece_type
        opp      = 'B' if my == 'R' else 'R'

        # ── Ouverture : jouer le centre directement ───────────
        center = (dim // 2, dim // 2)
        if step == 0 and center not in env:
            return StatelessAction({"piece": my, "position": center})
        if step == 1:
            # Réponse optimale : jouer à côté du centre
            for pos in [(center[0], center[1]),
                        (center[0]-1, center[1]+1),
                        (center[0], center[1]+1),
                        (center[0]+1, center[1])]:
                if pos not in env:
                    return StatelessAction({"piece": my, "position": pos})

        # ── Win-in-1 : victoire immédiate possible ? ─────────
        win1 = self._win_in_1(env, dim, my)
        if win1 is not None:
            return StatelessAction({"piece": my, "position": win1})

        # ── Block-in-1 : empêcher l'adversaire de gagner ─────
        block1 = self._win_in_1(env, dim, opp)
        if block1 is not None:
            return StatelessAction({"piece": my, "position": block1})

        # ── Allocation du temps ───────────────────────────────
        empty         = dim * dim - len(env)
        my_moves_left = max(1, empty // 2)

        if step <= 6:
            budget = min(remaining_time * 0.10, remaining_time / my_moves_left * 3)
        elif step <= 40:
            budget = remaining_time * TIME_SAFETY / my_moves_left * 1.2
        else:
            budget = remaining_time * TIME_SAFETY / my_moves_left

        budget   = max(0.05, min(budget, remaining_time * 0.20))
        deadline = time.time() + budget

        # ── Coup de secours (greedy 1-ply) ───────────────────
        fallback    = self._greedy(env, dim, step, my, opp)
        best_action = StatelessAction({"piece": my, "position": fallback})

        # ── Iterative Deepening Alpha-Beta ────────────────────
        for depth in range(1, 60):
            if time.time() >= deadline:
                break
            try:
                pos, score = self._root(
                    env, dim, step, my, opp, depth, deadline
                )
                if pos is not None:
                    best_action = StatelessAction({"piece": my, "position": pos})
                if score >= WIN_SCORE // 2:
                    break   # victoire certaine
            except _Timeout:
                break

        return best_action

    # ──────────────────────────────────────────────────────────
    #  Recherche racine (récupère aussi le meilleur coup)
    # ──────────────────────────────────────────────────────────
    def _root(self, env, dim, step, my, opp, depth, deadline):
        alpha      = -INF
        beta       =  INF
        best_pos   = None
        best_score = -INF
        oa         = alpha

        h0      = _board_hash(env)
        te0     = self._tt.get(h0)
        tt_move = te0[3] if te0 else None

        moves = _get_moves(env, dim, step, my, opp, MAX_ROOT)
        if tt_move and tt_move in set(moves):
            moves = [tt_move] + [m for m in moves if m != tt_move]

        for pos in moves:
            if time.time() >= deadline:
                raise _Timeout()

            env[pos] = _Piece(my)

            if _shortest_path(env, dim, my) == 0:
                del env[pos]
                self._tt[h0] = (depth, _TT_EXACT, WIN_SCORE, pos)
                return pos, WIN_SCORE

            score = -self._negamax(
                env, dim, step+1, opp, my, depth-1, -beta, -alpha, deadline
            )
            del env[pos]

            if score > best_score:
                best_score = score
                best_pos   = pos
            if score > alpha:
                alpha = score

        flag = (_TT_UPPER if best_score <= oa else
                _TT_LOWER if best_score >= beta else _TT_EXACT)
        self._tt[h0] = (depth, flag, best_score, best_pos)
        return best_pos, best_score

    # ──────────────────────────────────────────────────────────
    #  Negamax récursif avec Alpha-Beta
    # ──────────────────────────────────────────────────────────
    def _negamax(self, env, dim, step, cur, opp,
                 depth, alpha, beta, deadline) -> float:
        if time.time() >= deadline:
            raise _Timeout()

        # Table de transposition
        h  = _board_hash(env)
        te = self._tt.get(h)
        tt_move = None
        if te is not None:
            td, tf, ts, tt_move = te
            if td >= depth:
                if   tf == _TT_EXACT:               return ts
                elif tf == _TT_LOWER and ts > alpha: alpha = ts
                elif tf == _TT_UPPER and ts < beta:  beta  = ts
                if alpha >= beta:                    return ts

        # Nœud feuille
        if depth == 0:
            s = _evaluate(env, dim, cur, opp)
            self._tt[h] = (0, _TT_EXACT, s, None)
            return s

        # Génération et ordering des coups
        moves = _get_moves(env, dim, step, cur, opp, MAX_INNER)
        if tt_move and tt_move in set(moves):
            moves = [tt_move] + [m for m in moves if m != tt_move]

        best  = -INF
        bmove = None
        oa    = alpha

        for pos in moves:
            if time.time() >= deadline:
                raise _Timeout()

            env[pos] = _Piece(cur)

            if _shortest_path(env, dim, cur) == 0:
                del env[pos]
                best  = WIN_SCORE
                bmove = pos
                break

            score = -self._negamax(
                env, dim, step+1, opp, cur, depth-1, -beta, -alpha, deadline
            )
            del env[pos]

            if score > best:
                best  = score
                bmove = pos
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break   # Beta cutoff

        flag = (_TT_UPPER if best <= oa else
                _TT_LOWER if best >= beta else _TT_EXACT)
        self._tt[h] = (depth, flag, best, bmove)

        if len(self._tt) > 500_000:
            self._tt.clear()

        return best

    # ──────────────────────────────────────────────────────────
    #  Win-in-1 : détection de victoire/défaite immédiate
    # ──────────────────────────────────────────────────────────
    def _win_in_1(self, env: dict, dim: int, pt: str):
        """
        Retourne la position qui permet à `pt` de gagner en 1 coup,
        ou None si aucune telle position n'existe.
        Fonctionne en O(dim * Dijkstra) : très rapide.
        """
        # Si la distance actuelle est 1, il suffit de trouver la case manquante
        if _shortest_path(env, dim, pt) != 1:
            return None
        # Chercher la case vide sur le chemin gagnant
        opp = 'B' if pt == 'R' else 'R'
        occupied = set(env.keys())
        for i in range(dim):
            for j in range(dim):
                if (i, j) in occupied:
                    continue
                env[(i, j)] = _Piece(pt)
                if _shortest_path(env, dim, pt) == 0:
                    del env[(i, j)]
                    return (i, j)
                del env[(i, j)]
        return None

    # ──────────────────────────────────────────────────────────
    #  Greedy 1-ply (coup de secours)
    # ──────────────────────────────────────────────────────────
    def _greedy(self, env: dict, dim: int, step: int,
                my: str, opp: str):
        moves = _get_moves(env, dim, step, my, opp, MAX_ROOT)
        if not moves:
            for i in range(dim):
                for j in range(dim):
                    if (i, j) not in env:
                        return (i, j)
        best_pos = moves[0]
        best_s   = -INF
        for pos in moves:
            env[pos] = _Piece(my)
            s = _evaluate(env, dim, my, opp)
            del env[pos]
            if s > best_s:
                best_s   = s
                best_pos = pos
        return best_pos