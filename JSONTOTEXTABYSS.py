"""
JSONTOTXT_abyss.py
------------------
Parses Abyss Hex game fight JSON files (fights/*.json)
and produces human-readable text reports.

Usage:
    # Single file
    python JSONTOTXT_abyss.py fights/fight_6.json

    # Single file, custom output dir
    python JSONTOTXT_abyss.py fights/fight_6.json --output-dir my_reports/

    # Batch: process all .json in a folder
    python JSONTOTXT_abyss.py --input-dir fights/

    # Batch with custom output dir
    python JSONTOTXT_abyss.py --input-dir fights/ --output-dir my_reports/
"""

import json
import ast
import sys
import os
from pathlib import Path


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Support local-wrapped format {"stdout": "..."} just in case
    if "stdout" in raw and isinstance(raw.get("stdout"), str):
        return json.loads(raw["stdout"])
    return raw


def get_new_piece(prev_env: dict, curr_env: dict):
    """Return the coordinate of the newly placed piece (as tuple)."""
    for k in curr_env:
        if k not in prev_env:
            return ast.literal_eval(k)   # "(r, c)" → (r, c)
    return None


def time_used(prev_time: float, curr_time: float) -> float:
    return round(prev_time - curr_time, 4)


def short_name(name: str, max_len: int = 24) -> str:
    """Truncate long agent names for table display."""
    return name if len(name) <= max_len else name[:max_len - 1] + "…"


# ──────────────────────────────────────────────
# Main parser
# ──────────────────────────────────────────────

def parse_game(data: dict):
    steps = data["steps"]
    summary = data.get("final_summary", {})

    # ── Player info ──────────────────────────
    p0 = steps[0]["players"][0]
    p1 = steps[0]["players"][1]
    players = {
        p0["id"]: {"name": p0["name"], "piece": p0["piece_type"]},
        p1["id"]: {"name": p1["name"], "piece": p1["piece_type"]},
    }
    board_dim = steps[0]["rep"]["dim"]

    # ── Build move list ───────────────────────
    moves = []
    prev_env  = {}
    str_ids   = {str(pid) for pid in players}
    prev_time = {sid: 900.0 for sid in str_ids}

    for s in steps:
        step_num  = s["step"]
        curr_env  = s["rep"]["env"]
        rem_time  = {str(k): v for k, v in s["remaining_time"].items()}

        if step_num == 0:
            prev_env  = curr_env
            prev_time = rem_time
            continue

        prev_active_id  = steps[step_num - 1]["active_player"]["id"]
        prev_active_sid = str(prev_active_id)

        coord = get_new_piece(prev_env, curr_env)
        if coord is None:
            prev_env  = curr_env
            prev_time = rem_time
            continue

        t_used = time_used(prev_time[prev_active_sid], rem_time[prev_active_sid])

        moves.append({
            "move_number"   : step_num,
            "player"        : players[prev_active_id]["name"],
            "piece"         : players[prev_active_id]["piece"],
            "row"           : coord[0],
            "col"           : coord[1],
            "coord"         : f"({coord[0]},{coord[1]})",
            "time_used_s"   : t_used,
            "remaining_time": round(rem_time[prev_active_sid], 2),
            "r_pieces_total": sum(1 for v in curr_env.values() if v["piece_type"] == "R"),
            "b_pieces_total": sum(1 for v in curr_env.values() if v["piece_type"] == "B"),
        })

        prev_env  = curr_env
        prev_time = rem_time

    # ── Match summary ─────────────────────────
    scores     = summary.get("scores", {})
    winner_id  = summary.get("winners_id", [None])[0]
    winner_name = players[winner_id]["name"] if winner_id and winner_id in players else "?"
    status     = summary.get("status", "?")

    r_sid = str(p0["id"])
    b_sid = str(p1["id"])

    r_score = scores.get(r_sid, scores.get(p0["id"], "?"))
    b_score = scores.get(b_sid, scores.get(p1["id"], "?"))

    match_summary = {
        "board_size"          : f"{board_dim[0]}x{board_dim[1]}",
        "status"              : status,
        "total_moves"         : len(moves),
        "winner"              : winner_name,
        "player_R"            : players[p0["id"]]["name"],
        "player_B"            : players[p1["id"]]["name"],
        "score_R"             : r_score,
        "score_B"             : b_score,
        "time_left_R"         : round(float(prev_time[r_sid]), 2),
        "time_left_B"         : round(float(prev_time[b_sid]), 2),
        "time_used_R"         : round(900 - float(prev_time[r_sid]), 2),
        "time_used_B"         : round(900 - float(prev_time[b_sid]), 2),
        "avg_time_per_move_R" : None,
        "avg_time_per_move_B" : None,
    }

    r_moves = [m for m in moves if m["piece"] == "R"]
    b_moves = [m for m in moves if m["piece"] == "B"]
    if r_moves:
        match_summary["avg_time_per_move_R"] = round(
            sum(m["time_used_s"] for m in r_moves) / len(r_moves), 4)
    if b_moves:
        match_summary["avg_time_per_move_B"] = round(
            sum(m["time_used_s"] for m in b_moves) / len(b_moves), 4)

    return moves, match_summary


# ──────────────────────────────────────────────
# Output writer
# ──────────────────────────────────────────────

def write_text_report(moves, summary, path):
    lines = []
    lines.append("=" * 70)
    lines.append("                    HEX GAME REPORT  [ABYSS]")
    lines.append("=" * 70)
    lines.append("")

    lines.append("── MATCH SUMMARY ────────────────────────────────────────────────────")
    for k, v in summary.items():
        lines.append(f"  {k:<28}: {v}")
    lines.append("")

    lines.append("── MOVE LOG ─────────────────────────────────────────────────────────")
    NAME_W = 26
    header = (f"{'Move':>5}  {'Player':<{NAME_W}}  {'P':>1}  {'Coord':>9}"
              f"  {'Time(s)':>8}  {'Rem.Time':>9}  {'R tot':>5}  {'B tot':>5}")
    lines.append(header)
    lines.append("-" * len(header))
    for m in moves:
        lines.append(
            f"{m['move_number']:>5}  {short_name(m['player'], NAME_W):<{NAME_W}}  "
            f"{m['piece']:>1}  {m['coord']:>9}  "
            f"{m['time_used_s']:>8.4f}  {m['remaining_time']:>9.2f}  "
            f"{m['r_pieces_total']:>5}  {m['b_pieces_total']:>5}"
        )
    lines.append("")
    lines.append("=" * 70)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def process_file(input_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem
    data = load_json(input_path)
    moves, summary = parse_game(data)
    report_path = os.path.join(output_dir, f"{stem}_report.txt")
    write_text_report(moves, summary, report_path)
    return report_path, summary


def parse_args(raw_args):
    input_dir  = None
    output_dir = "outputs_abyss"
    input_file = None

    i = 0
    while i < len(raw_args):
        if raw_args[i] == "--output-dir":
            output_dir = raw_args[i + 1]; i += 2
        elif raw_args[i] == "--input-dir":
            input_dir = raw_args[i + 1]; i += 2
        else:
            input_file = raw_args[i]; i += 1

    return input_file, input_dir, output_dir


def main():
    input_file, input_dir, output_dir = parse_args(sys.argv[1:])

    # ── Single file mode ──────────────────────
    if input_file:
        report_path, summary = process_file(input_file, output_dir)
        print(f"[OK] {report_path}")
        print()
        for k, v in summary.items():
            print(f"  {k:<28}: {v}")
        return

    # ── Batch mode ────────────────────────────
    search_dir = input_dir if input_dir else "."
    json_files = sorted(Path(search_dir).glob("*.json"))

    if not json_files:
        print(f"Error: no .json files found in '{search_dir}'.")
        sys.exit(1)

    print(f"Found {len(json_files)} file(s) in '{search_dir}' -> output: '{output_dir}'")
    print()
    errors = []
    for jf in json_files:
        try:
            report_path, summary = process_file(str(jf), output_dir)
            winner = summary.get("winner", "?")
            n_moves = summary.get("total_moves", "?")
            print(f"  [OK]  {Path(jf).stem}_report.txt  ({n_moves} moves, winner: {winner})")
        except Exception as e:
            errors.append((jf, e))
            print(f"  [ERR] {jf.name}: {e}")

    print()
    print(f"Done. {len(json_files) - len(errors)}/{len(json_files)} converted.")


if __name__ == "__main__":
    main()