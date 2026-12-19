#!/usr/bin/env python3
"""Собирает сохранённые замеры в таблицу и строит график времени."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"Последовательно": "#555555", "OpenMP": "#3973ac", "MPI": "#d47a28", "Гибридный": "#4b8c5a"}


def read_runs(path):
    runs = []
    current = None
    for line in path.read_text().splitlines():
        if line.startswith("mode="):
            if " " not in line:
                if current:
                    runs.append(current)
                current = {"mode": line.split("=", 1)[1]}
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

fig, axis = plt.subplots(figsize=(10, 5.5))
positions = list(range(len(rows)))
axis.barh(positions, [row["Медиана, с"] for row in rows],
          color=[COLORS[row["Вариант"]] for row in rows])
axis.set_yticks(positions)
axis.set_yticklabels([
    f"{row['Вариант']} ({row['Процессы']}×{row['Потоки на процесс']})" for row in rows
])
axis.invert_yaxis()
axis.set_xlabel("Медианное время, с")
axis.set_title("Время вычисления loss и градиентов")
axis.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(ROOT / "results/performance.png", dpi=180)

# Сопоставляем ускорение с идеальным случаем и считаем долю этого ускорения.
fig, (speed_axis, efficiency_axis) = plt.subplots(1, 2, figsize=(11, 4.4))
series = {
    "OpenMP": [row for row in rows if row["Вариант"] == "OpenMP"],
    "MPI": [row for row in rows if row["Вариант"] == "MPI"],
}
for name, points in series.items():
    points.sort(key=lambda row: row["Всего работников"])
    workers = [row["Всего работников"] for row in points]
    speedups = [row["Ускорение"] for row in points]
    efficiencies = [row["Ускорение"] / row["Всего работников"] for row in points]
    speed_axis.plot(workers, speedups, marker="o", label=name)
    efficiency_axis.plot(workers, efficiencies, marker="o", label=name)
hybrid = [row for row in rows if row["Вариант"] == "Гибридный"]
for row in hybrid:
    workers = row["Всего работников"]
    speed = row["Ускорение"]
    efficiency = speed / workers
    offset = -0.12 if row["Процессы"] == 2 and row["Потоки на процесс"] == 4 else 0.12
    x = workers + offset if workers == 8 else workers
    speed_axis.scatter(x, speed, marker="^", color=COLORS["Гибридный"],
                       label="Гибридный" if row is hybrid[0] else None)
    efficiency_axis.scatter(x, efficiency, marker="^", color=COLORS["Гибридный"],
                            label="Гибридный" if row is hybrid[0] else None)
    speed_axis.annotate(f"{row['Процессы']}×{row['Потоки на процесс']}",
                        (x, speed),
                        xytext=(0, 9 if row["Процессы"] == 2 else -13),
                        textcoords="offset points",
                        ha="center", fontsize=8)
speed_axis.plot([1, 2, 4, 8], [1, 2, 4, 8], "k--", alpha=0.55, label="Идеальное ускорение")
speed_axis.set_title("Ускорение")
speed_axis.set_xlabel("Потоки или MPI-процессы")
speed_axis.set_ylabel("T₁ / Tₚ")
speed_axis.set_xticks([1, 2, 4, 8])
speed_axis.grid(alpha=0.25)
speed_axis.legend(fontsize=8)
efficiency_axis.set_title("Эффективность")
efficiency_axis.set_xlabel("Потоки или MPI-процессы")
efficiency_axis.set_ylabel("Ускорение / число работников")
efficiency_axis.set_xticks([1, 2, 4, 8])
efficiency_axis.set_ylim(0, 1.1)
efficiency_axis.grid(alpha=0.25)
efficiency_axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "results/speedup_efficiency.png", dpi=180)
