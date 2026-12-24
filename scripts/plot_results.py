#!/usr/bin/env python3
"""Собирает сохранённые замеры в таблицу и строит график времени."""

import csv
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"Последовательно": "#555555", "OpenMP": "#3973ac", "MPI": "#d47a28", "Гибридный": "#4b8c5a"}


def read_runs(path):
    runs = []
    current = None
    nodes = None
    for line in path.read_text().splitlines():
        if line.startswith("config="):
            nodes = int(re.search(r"\bnodes=(\d+)", line).group(1))
        elif line.startswith("mode="):
            if " " not in line:
                if current:
                    runs.append(current)
                current = {"mode": line.split("=", 1)[1], "nodes": nodes}
        elif current and "=" in line:
            key, value = line.split("=", 1)
            current[key] = value
    if current:
        runs.append(current)
    return runs


runs = read_runs(ROOT / "results/local_raw.txt") + read_runs(ROOT / "results/mpi_raw.txt")
labels = {"seq": "Последовательно", "omp": "OpenMP", "mpi": "MPI", "hybrid": "Гибридный"}
rows = []
for run in runs:
    mode = run["mode"]
    ranks = int(run["processes"])
    threads = int(run["threads_per_process"])
    workers = ranks * threads
    label = labels[mode]
    if mode == "seq":
        label = "Последовательно"
    rows.append({
        "Вариант": label,
        "Процессы": ranks,
        "Потоки на процесс": threads,
        "Всего работников": workers,
        "Медиана, с": float(run["median_seconds"]),
        "Минимум, с": float(run["min_seconds"]),
        "Максимум, с": float(run["max_seconds"]),
        "Loss": float(run["loss"]),
        "Максимальная ошибка": float(run["max_abs_error"]),
    })

baseline = next(row["Медиана, с"] for row in rows if row["Вариант"] == "Последовательно")
for row in rows:
    row["Ускорение"] = baseline / row["Медиана, с"]

output_csv = ROOT / "results/performance.csv"
with output_csv.open("w", newline="", encoding="utf-8-sig") as output:
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def decimal_comma(value, _position):
    return f"{value:g}".replace(".", ",")


def time_chart(labels, medians, colors, output, *, limits):
    fig, axis = plt.subplots(figsize=(7.1, 4.35), layout="constrained")
    positions = list(range(len(labels)))
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Время, с")
    axis.xaxis.set_major_formatter(FuncFormatter(decimal_comma))
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#dfe4ea")
    lower, upper = limits
    axis.set_xlim(0, max(upper) + 1.5)
    for pos, median, left, right, color in zip(positions, medians, lower, upper, colors):
        axis.errorbar(median, pos, xerr=[[median - left], [right - median]],
                      fmt="o", capsize=4, color=color)
    fig.savefig(ROOT / "results" / output)
    plt.close(fig)


time_chart(
    [f"{row['Вариант']} ({row['Процессы']} × {row['Потоки на процесс']})" for row in rows],
    [row["Медиана, с"] for row in rows],
    [COLORS[row["Вариант"]] for row in rows],
    "performance_mac.pdf",
    limits=([row["Минимум, с"] for row in rows], [row["Максимум, с"] for row in rows]),
)


def mac_scaling_chart(efficiency):
    fig, axis = plt.subplots(figsize=(7.1, 3.63), layout="constrained")
    axis.set_xlabel("Число исполнителей")
    axis.set_ylabel("Эффективность" if efficiency else "Ускорение")
    axis.set_xticks([1, 2, 4, 8])
    axis.set_xlim(0.7, 8.5)
    axis.set_ylim((0.5, 1.06) if efficiency else (0.5, 8.5))
    axis.yaxis.set_major_formatter(FuncFormatter(decimal_comma))
    axis.set_axisbelow(True)
    axis.grid(color="#e3e7ec")

    def value(row):
        return row["Ускорение"] / row["Всего работников"] if efficiency else row["Ускорение"]

    for name, marker in [("OpenMP", "o"), ("MPI", "s"), ("Гибридный", "^")]:
        points = sorted((row for row in rows if row["Вариант"] == name),
                        key=lambda row: row["Всего работников"])
        axis.plot([row["Всего работников"] for row in points], [value(row) for row in points],
                  color=COLORS[name], marker=marker, linewidth=1.8, markersize=6,
                  linestyle="none" if name == "Гибридный" else "-", label=name)
    axis.plot([1, 8], [1, 1] if efficiency else [1, 8],
              color="#747b85", linestyle="--", linewidth=1.2,
              label="Идеальная эффективность" if efficiency else "Линейное ускорение")
    axis.annotate("2 × 2", (4, value(next(row for row in rows if row["Вариант"] == "Гибридный"))),
                  xytext=(6, -13), textcoords="offset points", fontsize=10)
    eight_worker_hybrid = [value(row) for row in rows
                           if row["Вариант"] == "Гибридный" and row["Всего работников"] == 8]
    axis.annotate("2 × 4 и 4 × 2", (8, min(eight_worker_hybrid)),
                  xytext=(-11, -13), textcoords="offset points", ha="right", fontsize=10,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6})
    axis.legend(loc="lower left" if efficiency else "upper left", frameon=False, fontsize=10)
    filename = "efficiency_mac.pdf" if efficiency else "speedup_mac.pdf"
    fig.savefig(ROOT / "results" / filename)
    plt.close(fig)


mac_scaling_chart(efficiency=False)
mac_scaling_chart(efficiency=True)

virtual_runs = read_runs(ROOT / "results/two_vm_control_raw.txt")
virtual_baseline = next(float(run["median_seconds"]) for run in virtual_runs
                        if run["mode"] == "seq")
summary_fields = [
    "Режим", "Узлы", "Процессы", "Потоки на процесс", "Число замеров",
    "Медиана, с", "Минимум, с", "Максимум, с", "Loss",
    "Максимальная ошибка", "Ускорение", "Эффективность",
]
with (ROOT / "results/two_vm_summary.csv").open("w", newline="", encoding="utf-8") as output:
    writer = csv.DictWriter(output, fieldnames=summary_fields, lineterminator="\n")
    writer.writeheader()
    for run in virtual_runs:
        median = float(run["median_seconds"])
        workers = int(run["processes"]) * int(run["threads_per_process"])
        speedup = virtual_baseline / median
        writer.writerow({
            "Режим": labels[run["mode"]],
            "Узлы": run["nodes"],
            "Процессы": run["processes"],
            "Потоки на процесс": run["threads_per_process"],
            "Число замеров": run["trials"],
            "Медиана, с": median,
            "Минимум, с": run["min_seconds"],
            "Максимум, с": run["max_seconds"],
            "Loss": run["loss"],
            "Максимальная ошибка": run["max_abs_error"],
            "Ускорение": speedup,
            "Эффективность": speedup / workers,
        })

time_chart(
    [f"{labels[run['mode']]} ({run['processes']} × {run['threads_per_process']}, "
     f"{run['nodes']} {'узел' if run['nodes'] == 1 else 'узла'})" for run in virtual_runs],
    [float(run["median_seconds"]) for run in virtual_runs],
    [COLORS[labels[run["mode"]]] for run in virtual_runs],
    "performance_virtual_nodes.pdf",
    limits=([float(run["min_seconds"]) for run in virtual_runs],
            [float(run["max_seconds"]) for run in virtual_runs]),
)
