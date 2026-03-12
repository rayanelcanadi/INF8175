from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

BOARD_SIZE = 14


@dataclass
class ParsedGame:
    game_id: str
    source: str
    origin_file: str
    winner_name: str
    winner_color: str
    player_R: str
    player_B: str
    moves: List[Tuple[int, int]]


def split_games(text: str) -> list[str]:
    chunks = re.split(r'(?=^# FILE \d+/\d+: .+$)', text, flags=re.MULTILINE)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def summary_field(chunk: str, key: str) -> str | None:
    match = re.search(rf'^\s*{re.escape(key)}\s*:\s*(.+?)\s*$', chunk, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def parse_moves(chunk: str) -> list[tuple[int, int]]:
    pattern = re.compile(r'^\s*\d+\s+.+?\s+[RBP]\s+\((\d+)\s*,\s*(\d+)\)\s+', re.MULTILINE)
    return [(int(m.group(1)), int(m.group(2))) for m in pattern.finditer(chunk)]


def infer_winner_color(winner_name: str, player_R: str, player_B: str) -> str:
    if winner_name == player_R:
        return 'R'
    if winner_name == player_B:
        return 'B'
    raise ValueError(f'Winner name not matched: {winner_name!r}')


def parse_game(chunk: str, origin_file: str, game_idx: int) -> ParsedGame:
    board_size = summary_field(chunk, 'board_size')
    if board_size != '14x14':
        raise ValueError(f'Unexpected board size: {board_size}')

    winner_name = summary_field(chunk, 'winner')
    player_R = summary_field(chunk, 'player_R')
    player_B = summary_field(chunk, 'player_B')
    if not winner_name or not player_R or not player_B:
        raise ValueError('Missing summary fields')

    moves = parse_moves(chunk)
    if not moves:
        raise ValueError('No moves found')

    seen: set[tuple[int, int]] = set()
    for move in moves:
        if move in seen:
            raise ValueError(f'Duplicate move: {move}')
        seen.add(move)

    source = 'abyss' if ('abyss' in origin_file.lower() or '[ABYSS]' in chunk) else 'local'
    return ParsedGame(
        game_id=f'{origin_file}::{game_idx}',
        source=source,
        origin_file=origin_file,
        winner_name=winner_name,
        winner_color=infer_winner_color(winner_name, player_R, player_B),
        player_R=player_R,
        player_B=player_B,
        moves=moves,
    )


def parse_reports(reports_dir: Path) -> list[ParsedGame]:
    games: list[ParsedGame] = []
    for path in sorted(reports_dir.glob('merged_report*.txt')):
        text = path.read_text(encoding='utf-8', errors='replace')
        chunks = split_games(text)
        for idx, chunk in enumerate(chunks, start=1):
            try:
                games.append(parse_game(chunk, path.name, idx))
            except Exception as exc:
                print(f'[WARN] skip {path.name}::{idx} -> {exc}')
    return games


def encode_board(board: np.ndarray, current_player: int) -> np.ndarray:
    own = (board == current_player).astype(np.float32)
    opp = (board == -current_player).astype(np.float32)
    orient = np.full((BOARD_SIZE, BOARD_SIZE), float(current_player), dtype=np.float32)
    return np.stack([own, opp, orient], axis=0)


def build_examples(games: Iterable[ParsedGame], winner_only: bool = True):
    X, y, game_ids, plys, players = [], [], [], [], []

    for game in games:
        board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        current_player = 1  # R starts
        for ply_idx, (r, c) in enumerate(game.moves):
            current_char = 'R' if current_player == 1 else 'B'
            if (not winner_only) or (current_char == game.winner_color):
                X.append(encode_board(board, current_player))
                y.append(r * BOARD_SIZE + c)
                game_ids.append(game.game_id)
                plys.append(ply_idx)
                players.append(current_char)
            board[r, c] = current_player
            current_player *= -1

    return {
        'X': np.asarray(X, dtype=np.float32),
        'y': np.asarray(y, dtype=np.int64),
        'game_ids': np.asarray(game_ids, dtype=object),
        'ply_indices': np.asarray(plys, dtype=np.int32),
        'current_players': np.asarray(players, dtype=object),
    }


def save_games_jsonl(games: Iterable[ParsedGame], path: Path) -> None:
    with path.open('w', encoding='utf-8') as f:
        for game in games:
            f.write(json.dumps(asdict(game), ensure_ascii=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description='Build Hex supervised policy dataset from reports.')
    parser.add_argument('--reports_dir', required=True, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--winner_only', action='store_true')
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    games = parse_reports(reports_dir)
    print(f'[INFO] parsed games: {len(games)}')

    save_games_jsonl(games, output_dir / 'games.jsonl')
    ds = build_examples(games, winner_only=args.winner_only)
    np.savez_compressed(output_dir / 'policy_examples.npz', **ds)
    print(f"[INFO] X shape: {ds['X'].shape}")
    print(f"[INFO] y shape: {ds['y'].shape}")


if __name__ == '__main__':
    main()
