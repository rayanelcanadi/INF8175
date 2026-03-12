import subprocess

print("Convert JSON → TXT")

subprocess.run(["python", "JSONTOTXT.py"])

print("Merge reports")

subprocess.run(["python", "mergetxt.py"])

print("Build dataset")

subprocess.run([
    "python",
    "ml/parser_dataset.py",
    "--reports",
    "reports/merged_report.txt",
    "--out",
    "ml/dataset.npz",
    "--winner_only"
])

print("Train model")

subprocess.run([
    "python",
    "ml/train_policy.py",
    "--dataset",
    "ml/dataset.npz",
    "--epochs",
    "8"
])

print("Training finished")