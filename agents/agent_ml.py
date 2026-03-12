from __future__ import annotations

from pathlib import Path

from player_hex import PlayerHex
from seahorse.game.action import Action
from game_state_hex import GameStateHex

from src_2175748_2175748.inference_policy import (
    PolicyModelNumpy,
    encode_state_from_env,
)


class MyPlayer(PlayerHex):
    """Policy-only machine-learning Hex player."""

    _shared_model: PolicyModelNumpy | None = None

    def __init__(self, piece_type: str, name: str = "MyPlayerML"):
        super().__init__(piece_type, name)

    @classmethod
    def _get_model(cls) -> PolicyModelNumpy:
        """Charge le modèle une seule fois par processus."""
        if cls._shared_model is None:
            model_path = (
                Path(__file__).resolve().parent.parent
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
        model = self._get_model()

        rep = current_state.get_rep()
        env = rep.get_env()
        x = encode_state_from_env(env, self.get_piece_type())

        legal_actions = list(current_state.generate_possible_stateless_actions())
        if not legal_actions:
            raise ValueError("No legal actions available.")

        legal_positions = [tuple(action.data["position"]) for action in legal_actions]
        best_pos = model.predict_legal_move(x, legal_positions)

        for action in legal_actions:
            if tuple(action.data["position"]) == best_pos:
                return action

        return legal_actions[0]