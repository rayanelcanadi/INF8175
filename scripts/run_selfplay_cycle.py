import os
import subprocess
import argparse


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--retrain-every", type=int, default=10)

    args = parser.parse_args()

    for i in range(args.games):

        print("Game", i)

        if i % 2 == 0:
            p1 = "my_player.py"
            p2 = "agents/ml.py"
        else:
            p1 = "agents/ml.py"
            p2 = "my_player.py"

        subprocess.run([
            "python",
            "main_hex.py",
            "-t", "local",
            "-r",
            "-g",
            p1,
            p2
        ])

        if i % args.retrain_every == 0 and i > 0:

            subprocess.run([
                "python",
                "scripts/retrain_from_fights.py"
            ])


if __name__ == "__main__":
    main()