import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
    description="Plot whole-image WebP benchmark results."
)
parser.add_argument(
    "csv_file",
    nargs="?",
    default="results.csv",
    help="benchmark CSV to plot (default: results.csv)",
)
args = parser.parse_args()
csv_path = Path(args.csv_file)
if not csv_path.is_file():
    parser.error(
        f"CSV file not found: {csv_path}. Run final_eval.exe with an input "
        "image and output CSV, or pass the path to an existing benchmark CSV."
    )

results = pd.read_csv(csv_path)
required_columns = {
    "mode",
    "encode_ms",
    "decode_ms",
    "raw_space_saved_pct",
    "source_space_saved_pct",
}
missing_columns = required_columns.difference(results.columns)
if missing_columns:
    parser.error(
        f"{csv_path} is not a compatible benchmark CSV; missing required "
        "columns: "
        + ", ".join(sorted(missing_columns))
        + ". Regenerate it with the updated final_eval.cpp."
    )

average_results = results.groupby("mode")[
    [
        "encode_ms",
        "decode_ms",
        "raw_space_saved_pct",
        "source_space_saved_pct",
    ]
].mean()

fig, (time_axis, space_axis) = plt.subplots(1, 2, figsize=(10, 4))

average_results[["encode_ms", "decode_ms"]].plot(
    kind="bar", ax=time_axis, color=["tab:blue", "tab:orange"]
)
time_axis.set_xlabel("Encoder mode")
time_axis.set_ylabel("Average time (ms)")
time_axis.set_title("Whole-image WebP timing")
time_axis.tick_params(axis="x", rotation=0)

average_results[["raw_space_saved_pct", "source_space_saved_pct"]].plot(
    kind="bar", ax=space_axis, color=["tab:green", "tab:red"]
)
space_axis.set_xlabel("Encoder mode")
space_axis.set_ylabel("Space saved (%)")
space_axis.set_title("Space saved: raw pixels vs source file")
space_axis.tick_params(axis="x", rotation=0)

fig.tight_layout()
plt.show()
