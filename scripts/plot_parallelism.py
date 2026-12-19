#!/usr/bin/env python3
"""Рисует схему распределения строк и сбора частичных результатов."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def box(ax, x, y, width, height, label, color="#e9f0f7", size=9):
    shape = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.1, edgecolor="#43566b", facecolor=color,
    )
    ax.add_patch(shape)
    ax.text(x + width / 2, y + height / 2, label,
            ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=11,
        linewidth=1.1, color="#43566b",
    ))


fig, axes = plt.subplots(4, 1, figsize=(8.2, 7.6))
fig.suptitle("Как распределяются строки и собираются результаты",
             fontsize=13, y=0.985)

rows = [
    (
        "Последовательно",
        "Все N объектов\n(признаки и метки)",
        "Один поток считает\nвсе объекты",
        "Один поток складывает\nпотери и градиенты",
        "Итог: L и ∇L",
    ),
    (
        "OpenMP",
        "Данные общие\nдля потоков",
        "Потоки получают\nразные строки; каждый\nкопит свои суммы",
        "Основной поток\nскладывает суммы\nвсех потоков",
        "Итог: L и ∇L",
    ),
    (
        "MPI",
        "Каждый процесс читает\nполный файл и выбирает\nсвой диапазон строк",
        "MPI-процессы считают\nсвои строки и копят\nчастичные суммы",
        "MPI_Reduce складывает\nрезультаты процессов\nна процессе с рангом 0",
        "Итог: L и ∇L",
    ),
    (
        "Гибридный",
        "У каждого процесса\nполная копия данных;\nMPI делит строки",
        "Внутри процесса\nOpenMP делит строки\nмежду потоками",
        "Сначала суммы потоков,\nзатем MPI_Reduce между\nпроцессами",
        "Итог: L и ∇L",
    ),
]

for ax, (name, source, work, combine, result) in zip(axes, rows):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.94, name, weight="bold", va="top", fontsize=9)
    box(ax, 0.02, 0.08, 0.21, 0.70, source, "#e9f0f7", 8.4)
    box(ax, 0.27, 0.08, 0.23, 0.70, work, "#f7efdc", 8.4)
    box(ax, 0.54, 0.08, 0.25, 0.70, combine, "#f4e6f2", 8.1)
    box(ax, 0.83, 0.08, 0.15, 0.70, result, "#e4f1e7", 8.0)
    arrow(ax, 0.23, 0.27, 0.43)
    arrow(ax, 0.50, 0.54, 0.43)
    arrow(ax, 0.79, 0.83, 0.43)

fig.text(
    0.5, 0.025,
    "L — средняя потеря; ∇L — градиент по параметрам сети. MPI распределяет работу между процессами; OpenMP — между потоками внутри процесса.",
    ha="center", fontsize=8.5,
)
fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.95), h_pad=1.1)
fig.savefig(ROOT / "results/parallelization.png", dpi=220, bbox_inches="tight")
