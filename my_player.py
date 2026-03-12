from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction
from game_state_hex import GameStateHex

from src_2175748_2175748.inference_policy import (
    PolicyModelNumpy,
    encode_state_from_env,
)


@dataclass
class Node:
    state: GameStateHex
    parent: "Node | None" = None
    action: StatelessAction | None = None
    prior: float = 0.0
    children: list["Node"] = field(default_factory=list)
    unexpanded: list[tuple[StatelessAction, float]] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0

    @property
    def q(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def is_terminal(self) -> bool:
        return self.state.is_done()


class MyPlayer(PlayerHex):
    """
    Agent hybride:
    - Policy NN pour prioriser les coups
    - MCTS (PUCT) en milieu de partie
    - Alpha-beta en fin de partie
    """

    _shared_model: PolicyModelNumpy | None = None
    BOARD_SIZE = 14

    def __init__(self, piece_type: str, name: str = "HybridMCTS"):
        super().__init__(piece_type, name)

    @classmethod
    def _get_model(cls) -> PolicyModelNumpy:
        if cls._shared_model is None:
            model_path = (
                Path(__file__).resolve().parent
                / "src_2175748_2175748"
                / "hex_policy_weights.npz"
            )
            cls._shared_model = PolicyModelNumpy.from_file(model_path)
        return cls._shared_model

    def compute_action(
        self,
        current_state: GameStateHex,
        remaining_time: float = 15 * 60,
        **kwargs
    ) -> Action:
        legal_actions = self._legal_actions(current_state)

        if not legal_actions:
            raise ValueError("No legal actions available.")

        if len(legal_actions) == 1:
            return legal_actions[0]

        # Fin de partie: recherche exacte plus utile
        if len(legal_actions) <= 9:
            best_action = self._choose_with_alphabeta(current_state, depth=3)
            if best_action is not None:
                return best_action

        # Ouverture très simple: laisser le réseau choisir vite
        if current_state.get_step() <= 2:
            return self._best_ml_action(current_state)

        # MCTS guidé par la policy
        sims = self._choose_num_simulations(remaining_time, len(legal_actions))
        root = Node(state=current_state)
        root.unexpanded = self._policy_priors(current_state)

        if not root.unexpanded:
            return legal_actions[0]

        for _ in range(sims):
            self._run_simulation(root)

        if not root.children:
            # Fallback sécurité
            return self._best_ml_action(current_state)

        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.action

    # ------------------------------------------------------------------
    # Helpers de base
    # ------------------------------------------------------------------

    def _legal_actions(self, state: GameStateHex) -> list[StatelessAction]:
        return list(state.generate_possible_stateless_actions())

    def _legal_positions(self, actions: list[StatelessAction]) -> list[tuple[int, int]]:
        return [tuple(a.data["position"]) for a in actions]

    def _best_ml_action(self, state: GameStateHex) -> StatelessAction:
        model = self._get_model()
        actions = self._legal_actions(state)
        positions = self._legal_positions(actions)
        env = state.get_rep().get_env()
        x = encode_state_from_env(env, state.get_active_player().get_piece_type())
        best_pos = model.predict_legal_move(x, positions)

        for action in actions:
            if tuple(action.data["position"]) == best_pos:
                return action

        return actions[0]

    def _choose_num_simulations(self, remaining_time: float, n_legal: int) -> int:
        if remaining_time > 600:
            base = 90
        elif remaining_time > 300:
            base = 70
        elif remaining_time > 120:
            base = 50
        else:
            base = 30

        if n_legal <= 20:
            base += 15
        elif n_legal >= 100:
            base -= 10

        return max(20, base)

    # ------------------------------------------------------------------
    # Policy priors
    # ------------------------------------------------------------------

    def _policy_priors(self, state: GameStateHex) -> list[tuple[StatelessAction, float]]:
        """
        Retourne les actions légales triées par probabilité décroissante.
        """
        model = self._get_model()
        actions = self._legal_actions(state)
        if not actions:
            return []

        env = state.get_rep().get_env()
        current_piece = state.get_active_player().get_piece_type()
        x = encode_state_from_env(env, current_piece)
        logits = model.logits(x)

        scored = []
        values = []
        for action in actions:
            r, c = tuple(action.data["position"])
            idx = r * self.BOARD_SIZE + c
            v = float(logits[idx])
            values.append(v)
            scored.append((action, v))

        # softmax stable sur coups légaux seulement
        m = max(values)
        exps = [math.exp(v - m) for _, v in scored]
        s = sum(exps)
        priors = [(action, e / s) for (action, _), e in zip(scored, exps)]

        priors.sort(key=lambda x: x[1], reverse=True)

        # garde plus de diversité mais coupe un peu
        top_k = min(18, len(priors))
        priors = priors[:top_k]

        # renormalise après coupe
        total = sum(p for _, p in priors)
        if total > 0:
            priors = [(a, p / total) for a, p in priors]

        return priors

    # ------------------------------------------------------------------
    # MCTS
    # ------------------------------------------------------------------

    def _run_simulation(self, root: Node) -> None:
        node = root

        # Selection
        while True:
            if node.is_terminal():
                value = self._terminal_value(node.state)
                self._backprop(node, value)
                return

            if node.unexpanded:
                child = self._expand_one(node)
                value = self._evaluate_leaf(child.state)
                self._backprop(child, value)
                return

            if not node.children:
                value = self._evaluate_leaf(node.state)
                self._backprop(node, value)
                return

            node = self._select_child(node)

    def _expand_one(self, node: Node) -> Node:
        action, prior = node.unexpanded.pop(0)
        next_state = node.state.apply_action(action)
        child = Node(
            state=next_state,
            parent=node,
            action=action,
            prior=prior,
        )
        child.unexpanded = self._policy_priors(next_state)
        node.children.append(child)
        return child

    def _select_child(self, node: Node) -> Node:
        c_puct = 1.35
        sqrt_parent = math.sqrt(max(1, node.visits))

        best_child = None
        best_score = -10**18

        for child in node.children:
            u = c_puct * child.prior * sqrt_parent / (1 + child.visits)
            score = child.q + u
            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    def _backprop(self, node: Node, value: float) -> None:
        """
        value = vue depuis MON agent.
        On remonte sans alterner le signe, car l'évaluation est toujours
        calculée depuis la perspective de self.
        """
        while node is not None:
            node.visits += 1
            node.value_sum += value
            node = node.parent

    def _evaluate_leaf(self, state: GameStateHex) -> float:
        if state.is_done():
            return self._terminal_value(state)

        # Fin de partie proche: mini recherche tactique
        actions = self._legal_actions(state)
        if len(actions) <= 8:
            score = self._alphabeta_value(state, depth=2, alpha=-1e9, beta=1e9)
            return max(-1.0, min(1.0, score))

        # Sinon rollout guidé ML
        return self._guided_rollout(state, max_depth=10)

    def _terminal_value(self, state: GameStateHex) -> float:
        scores = state.get_scores()
        my_score = float(scores.get(self.get_id(), 0))
        opp_score = 0.0
        for pid, sc in scores.items():
            if pid != self.get_id():
                opp_score = float(sc)
                break

        if my_score > opp_score:
            return 1.0
        if my_score < opp_score:
            return -1.0
        return 0.0

    # ------------------------------------------------------------------
    # Rollout guidé par le modèle
    # ------------------------------------------------------------------

    def _guided_rollout(self, state: GameStateHex, max_depth: int = 10) -> float:
        current = state
        depth = 0

        while not current.is_done() and depth < max_depth:
            actions = self._legal_actions(current)
            if not actions:
                break

            priors = self._policy_priors(current)
            if not priors:
                chosen = random.choice(actions)
            else:
                # mélange exploitation/exploration
                top_actions = [a for a, _ in priors[: min(4, len(priors))]]
                if random.random() < 0.80:
                    chosen = top_actions[0]
                else:
                    chosen = random.choice(top_actions)

            current = current.apply_action(chosen)
            depth += 1

        if current.is_done():
            return self._terminal_value(current)

        return self._heuristic_value(current)

    def _heuristic_value(self, state: GameStateHex) -> float:
        """
        Heuristique légère:
        compare la meilleure logit légale de mon point de vue
        et celle de l'adversaire sur le même plateau.
        """
        model = self._get_model()
        env = state.get_rep().get_env()
        actions = self._legal_actions(state)
        if not actions:
            return 0.0

        legal_positions = self._legal_positions(actions)

        my_x = encode_state_from_env(env, self.get_piece_type())
        my_logits = model.logits(my_x)

        opp_piece = "B" if self.get_piece_type() == "R" else "R"
        opp_x = encode_state_from_env(env, opp_piece)
        opp_logits = model.logits(opp_x)

        my_best = -1e9
        opp_best = -1e9
        for r, c in legal_positions:
            idx = r * self.BOARD_SIZE + c
            my_best = max(my_best, float(my_logits[idx]))
            opp_best = max(opp_best, float(opp_logits[idx]))

        diff = my_best - opp_best

        # borne dans [-1, 1]
        return math.tanh(diff / 4.0)

    # ------------------------------------------------------------------
    # Alpha-beta de fin de partie
    # ------------------------------------------------------------------

    def _choose_with_alphabeta(self, state: GameStateHex, depth: int = 3) -> StatelessAction | None:
        actions = self._ordered_actions_for_search(state)
        if not actions:
            return None

        maximizing = (state.get_active_player().get_piece_type() == self.get_piece_type())

        best_action = None
        if maximizing:
            best_value = -1e9
            alpha, beta = -1e9, 1e9
            for action in actions:
                child = state.apply_action(action)
                value = self._alphabeta_value(child, depth - 1, alpha, beta)
                if value > best_value:
                    best_value = value
                    best_action = action
                alpha = max(alpha, best_value)
        else:
            best_value = 1e9
            alpha, beta = -1e9, 1e9
            for action in actions:
                child = state.apply_action(action)
                value = self._alphabeta_value(child, depth - 1, alpha, beta)
                if value < best_value:
                    best_value = value
                    best_action = action
                beta = min(beta, best_value)

        return best_action

    def _alphabeta_value(self, state: GameStateHex, depth: int, alpha: float, beta: float) -> float:
        if state.is_done():
            return self._terminal_value(state)

        actions = self._ordered_actions_for_search(state)
        if depth == 0 or not actions:
            return self._heuristic_value(state)

        maximizing = (state.get_active_player().get_piece_type() == self.get_piece_type())

        if maximizing:
            value = -1e9
            for action in actions:
                child = state.apply_action(action)
                value = max(value, self._alphabeta_value(child, depth - 1, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = 1e9
            for action in actions:
                child = state.apply_action(action)
                value = min(value, self._alphabeta_value(child, depth - 1, alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    def _ordered_actions_for_search(self, state: GameStateHex) -> list[StatelessAction]:
        priors = self._policy_priors(state)
        if priors:
            return [a for a, _ in priors]

        return self._legal_actions(state)