from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

BOARD_SIZE = 14
N_CELLS = BOARD_SIZE * BOARD_SIZE


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


def _conv2d_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    x: (C_in, H, W)
    weight: (C_out, C_in, K, K)
    bias: (C_out,)
    return: (C_out, H, W)
    """
    c_in, h, w = x.shape
    c_out, c_in_w, k, _ = weight.shape
    if c_in != c_in_w:
        raise ValueError('Channel mismatch in conv2d_same.')

    pad = k // 2
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode='constant')
    out = np.zeros((c_out, h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            patch = padded[:, i:i + k, j:j + k]
            out[:, i, j] = np.tensordot(weight, patch, axes=((1, 2, 3), (0, 1, 2))) + bias
    return out


@dataclass
class PolicyWeights:
    conv1_w: np.ndarray
    conv1_b: np.ndarray
    conv2_w: np.ndarray
    conv2_b: np.ndarray
    conv3_w: np.ndarray
    conv3_b: np.ndarray
    head_w: np.ndarray
    head_b: np.ndarray
    prior_R: np.ndarray | None = None
    prior_B: np.ndarray | None = None

    @classmethod
    def load(cls, path: str | Path) -> 'PolicyWeights':
        data = np.load(path)
        files = set(data.files)
        return cls(
            conv1_w=data['conv1_w'].astype(np.float32),
            conv1_b=data['conv1_b'].astype(np.float32),
            conv2_w=data['conv2_w'].astype(np.float32),
            conv2_b=data['conv2_b'].astype(np.float32),
            conv3_w=data['conv3_w'].astype(np.float32),
            conv3_b=data['conv3_b'].astype(np.float32),
            head_w=data['head_w'].astype(np.float32),
            head_b=data['head_b'].astype(np.float32),
            prior_R=data['prior_R'].astype(np.float32) if 'prior_R' in files else None,
            prior_B=data['prior_B'].astype(np.float32) if 'prior_B' in files else None,
        )


class PolicyModelNumpy:
    def __init__(self, weights: PolicyWeights):
        self.weights = weights

    @classmethod
    def from_file(cls, path: str | Path) -> 'PolicyModelNumpy':
        return cls(PolicyWeights.load(path))

    def logits(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (3, BOARD_SIZE, BOARD_SIZE):
            raise ValueError(f'Expected input shape (3,14,14), got {x.shape}')
        h = relu(_conv2d_same(x, self.weights.conv1_w, self.weights.conv1_b))
        h = relu(_conv2d_same(h, self.weights.conv2_w, self.weights.conv2_b))
        h = relu(_conv2d_same(h, self.weights.conv3_w, self.weights.conv3_b))
        logits_map = _conv2d_same(h, self.weights.head_w, self.weights.head_b).reshape(-1)
        orientation = float(x[2, 0, 0])
        if orientation > 0 and self.weights.prior_R is not None:
            logits_map = logits_map + self.weights.prior_R.reshape(-1)
        elif orientation < 0 and self.weights.prior_B is not None:
            logits_map = logits_map + self.weights.prior_B.reshape(-1)
        return logits_map

    def predict_legal_move(self, x: np.ndarray, legal_positions: Iterable[tuple[int, int]]) -> tuple[int, int]:
        logits = self.logits(x)
        mask = np.full((N_CELLS,), -1e9, dtype=np.float32)
        legal_positions = list(legal_positions)
        if not legal_positions:
            raise ValueError('No legal positions available.')
        for r, c in legal_positions:
            mask[r * BOARD_SIZE + c] = 0.0
        scores = logits + mask
        best_idx = int(np.argmax(scores))
        return divmod(best_idx, BOARD_SIZE)


def encode_state_from_env(env: dict, current_piece: str) -> np.ndarray:
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for (r, c), piece in env.items():
        piece_type = piece.get_type() if hasattr(piece, 'get_type') else str(piece)
        if piece_type == 'R':
            board[r, c] = 1
        elif piece_type == 'B':
            board[r, c] = -1
    current_player = 1 if current_piece == 'R' else -1
    own = (board == current_player).astype(np.float32)
    opp = (board == -current_player).astype(np.float32)
    orient = np.full((BOARD_SIZE, BOARD_SIZE), float(current_player), dtype=np.float32)
    return np.stack([own, opp, orient], axis=0)
