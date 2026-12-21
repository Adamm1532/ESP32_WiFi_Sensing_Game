import os
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

FOLDER = "Live_prediction_dataset/User1_noChange/Data"
OUTPUT_FOLDER = "Live_prediction_dataset/User1_noChange"
CM_FOLDER = os.path.join(OUTPUT_FOLDER, "Confusion_Matrices")

POSE_MAP = {0: "crouching", 1: "ski_pose", 2: "standing", 3: "x_pose"}
POSES = ["crouching", "ski_pose", "standing", "x_pose"]

MODELS = {
    "CNN": ("CNN_prediction", "CNN_time"),
    "SVM": ("SVM_prediction", "SVM_time"),
    "MLP": ("MLP_prediction", "MLP_time"),
}

os.makedirs(CM_FOLDER, exist_ok=True)

columns_to_load = ["Ground_truth"]
for pred_col, time_col in MODELS.values():
    columns_to_load += [pred_col, time_col]


def evaluate(df):
    truth = df["Ground_truth"]

    overall_rows = []
    for name, (pred_col, _) in MODELS.items():
        pred = df[pred_col]
        overall_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(truth, pred),
            "Precision (macro)": precision_score(truth, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(truth, pred, average="macro", zero_division=0),
            "F1 (macro)": f1_score(truth, pred, average="macro", zero_division=0),
            "F1 (weighted)": f1_score(truth, pred, average="weighted", zero_division=0),
        })
    overall = pd.DataFrame(overall_rows).set_index("Model")

    per_pose = pd.DataFrame(index=POSES, columns=list(MODELS.keys()), dtype=float)
    for name, (pred_col, _) in MODELS.items():
        for pose in POSES:
            rows = df[df["Ground_truth"] == pose]
            if len(rows) == 0:
                continue
            per_pose.loc[pose, name] = (rows[pred_col] == pose).sum() / len(rows)

    time_rows = []
    for name, (_, time_col) in MODELS.items():
        t = df[time_col] * 1000
        time_rows.append({
            "Model": name,
            "Mean (ms)": t.mean(),
            "Median (ms)": t.median(),
            "Max (ms)": t.max(),
        })
    times = pd.DataFrame(time_rows).set_index("Model")

    return overall, per_pose, times


def mean_std(tables):
    stacked = pd.concat(tables, keys=range(len(tables)))
    grouped = stacked.groupby(level=1, sort=False)
    return grouped.mean(), grouped.std().fillna(0.0)


def fmt(mean, std, decimals):
    return mean.round(decimals).astype(str) + " ± " + std.round(decimals).astype(str)


def plot_cm(truth, pred, title, path):
    matrix = confusion_matrix(truth, pred, labels=POSES)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=POSES, yticklabels=POSES)
    plt.xlabel("Predicted pose")
    plt.ylabel("True pose")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


csv_files = sorted(glob.glob(os.path.join(FOLDER, "*.csv")))
if len(csv_files) == 0:
    print(f"No .csv files found in {FOLDER}")
    sys.exit(1)
print(f"Found {len(csv_files)} files in {FOLDER}")

attempts = {}
for path in csv_files:
    attempt_name = os.path.splitext(os.path.basename(path))[0]
    attempt_df = pd.read_csv(path, usecols=columns_to_load)
    for pred_col, _ in MODELS.values():
        attempt_df[pred_col] = attempt_df[pred_col].map(POSE_MAP)
    attempts[attempt_name] = attempt_df

results = {}
for attempt_name, attempt_df in attempts.items():
    results[attempt_name] = evaluate(attempt_df)
    for name, (pred_col, _) in MODELS.items():
        plot_cm(attempt_df["Ground_truth"], attempt_df[pred_col],
                f"{name} confusion matrix ({attempt_name})",
                os.path.join(CM_FOLDER, f"confusion_matrix_{name}_{attempt_name}.pdf"))

all_df = pd.concat(attempts.values(), ignore_index=True)
concat_overall, concat_per_pose, concat_times = evaluate(all_df)
for name, (pred_col, _) in MODELS.items():
    plot_cm(all_df["Ground_truth"], all_df[pred_col],
            f"{name} confusion matrix (all attempts concatenated)",
            os.path.join(OUTPUT_FOLDER, f"confusion_matrix_{name}_concatenated.pdf"))

# Averages and std dev across attempts
overall_mean, overall_std = mean_std([r[0] for r in results.values()])
pose_mean, pose_std = mean_std([r[1] for r in results.values()])
time_mean, time_std = mean_std([r[2] for r in results.values()])

lines = []
lines.append(f"{len(attempts)} attempt(s), {len(all_df)} samples in total")
lines.append("Values are mean ± sample standard deviation (ddof=1) across attempts.\n")

lines.append("OVERALL METRICS (MEAN ± STD ACROSS ATTEMPTS)")
lines.append(fmt(overall_mean, overall_std, 3).to_string())
lines.append("")

lines.append("ACCURACY PER POSE (MEAN ± STD ACROSS ATTEMPTS)")
lines.append(fmt(pose_mean, pose_std, 3).to_string())
lines.append("")

lines.append("PREDICTION TIME (MEAN ± STD ACROSS ATTEMPTS)")
lines.append(fmt(time_mean, time_std, 2).to_string())
lines.append("")

lines.append("=" * 60)
lines.append("PER-ATTEMPT METRICS")
lines.append("=" * 60)
for attempt_name, (overall, per_pose, times) in results.items():
    lines.append(f"\n----- {attempt_name} ({len(attempts[attempt_name])} samples) -----")
    lines.append("Overall metrics")
    lines.append(overall.round(3).to_string())
    lines.append("\nAccuracy per pose")
    lines.append(per_pose.round(3).to_string())
    lines.append("\nPrediction time")
    lines.append(times.round(2).to_string())

lines.append("\n" + "=" * 60)
lines.append("CONCATENATED METRICS (ALL ATTEMPTS POOLED, FOR REFERENCE)")
lines.append("=" * 60)
lines.append(concat_overall.round(3).to_string())
lines.append("")
lines.append(concat_per_pose.round(3).to_string())
lines.append("")
for name, (pred_col, _) in MODELS.items():
    lines.append(f"\n===== {name} (concatenated) =====")
    lines.append(classification_report(all_df["Ground_truth"], all_df[pred_col],
                                       labels=POSES, zero_division=0))

report_path = os.path.join(OUTPUT_FOLDER, "results.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(fmt(overall_mean, overall_std, 3).to_string())
print(f"Saved results to {OUTPUT_FOLDER}")