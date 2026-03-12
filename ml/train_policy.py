from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BOARD_SIZE = 14
N_CELLS = BOARD_SIZE * BOARD_SIZE


class TinyHexPolicyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=1)
        self.head = nn.Conv2d(32, 1, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.head(x)
        return x.view(x.shape[0], -1)


def split_by_game_ids(game_ids: np.ndarray, seed: int = 42):
    unique_games = sorted(set(str(g) for g in game_ids.tolist()))
    rng = random.Random(seed)
    rng.shuffle(unique_games)

    n_total = len(unique_games)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    train_games = set(unique_games[:n_train])
    val_games = set(unique_games[n_train:n_train + n_val])
    test_games = set(unique_games[n_train + n_val:])

    train_idx = np.array([i for i, g in enumerate(game_ids) if str(g) in train_games], dtype=np.int64)
    val_idx = np.array([i for i, g in enumerate(game_ids) if str(g) in val_games], dtype=np.int64)
    test_idx = np.array([i for i, g in enumerate(game_ids) if str(g) in test_games], dtype=np.int64)
    return train_idx, val_idx, test_idx, {
        'train_games': sorted(train_games),
        'val_games': sorted(val_games),
        'test_games': sorted(test_games),
    }


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_acc = 0.0
    total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            batch_n = xb.shape[0]
            total_loss += loss.item() * batch_n
            total_acc += accuracy_from_logits(logits, yb) * batch_n
            total_n += batch_n
    return total_loss / max(total_n, 1), total_acc / max(total_n, 1)


def export_weights(model: TinyHexPolicyCNN, out_path: Path) -> None:
    state = model.state_dict()
    np.savez_compressed(
        out_path,
        conv1_w=state['conv1.weight'].cpu().numpy(),
        conv1_b=state['conv1.bias'].cpu().numpy(),
        conv2_w=state['conv2.weight'].cpu().numpy(),
        conv2_b=state['conv2.bias'].cpu().numpy(),
        conv3_w=state['conv3.weight'].cpu().numpy(),
        conv3_b=state['conv3.bias'].cpu().numpy(),
        head_w=state['head.weight'].cpu().numpy(),
        head_b=state['head.bias'].cpu().numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Train a tiny Hex policy CNN.')
    parser.add_argument('--dataset', required=True, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--epochs', default=12, type=int)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=1e-3, type=float)
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.dataset, allow_pickle=True)
    X = data['X'].astype(np.float32)
    y = data['y'].astype(np.int64)
    game_ids = data['game_ids']

    train_idx, val_idx, test_idx, split_info = split_by_game_ids(game_ids, seed=args.seed)
    with (out_dir / 'split.json').open('w', encoding='utf-8') as f:
        json.dump(split_info, f, indent=2)

    X_train = torch.from_numpy(X[train_idx])
    y_train = torch.from_numpy(y[train_idx])
    X_val = torch.from_numpy(X[val_idx])
    y_val = torch.from_numpy(y[val_idx])
    X_test = torch.from_numpy(X[test_idx])
    y_test = torch.from_numpy(y[test_idx])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)

    device = torch.device('cpu')
    model = TinyHexPolicyCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        total_n = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()

            batch_n = xb.shape[0]
            running_loss += loss.item() * batch_n
            running_acc += accuracy_from_logits(logits, yb) * batch_n
            total_n += batch_n

        train_loss = running_loss / max(total_n, 1)
        train_acc = running_acc / max(total_n, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f'Epoch {epoch:02d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f'TEST | loss={test_loss:.4f} acc={test_acc:.4f}')

    torch.save(model.state_dict(), out_dir / 'hex_policy_torch.pt')
    export_weights(model, out_dir / 'hex_policy_weights.npz')

    metrics = {
        'test_loss': test_loss,
        'test_acc': test_acc,
        'n_train_examples': int(len(train_idx)),
        'n_val_examples': int(len(val_idx)),
        'n_test_examples': int(len(test_idx)),
        'n_train_games': len(split_info['train_games']),
        'n_val_games': len(split_info['val_games']),
        'n_test_games': len(split_info['test_games']),
    }
    with (out_dir / 'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)


if __name__ == '__main__':
    main()
