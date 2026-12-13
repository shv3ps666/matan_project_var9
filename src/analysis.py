"""
Учебный проект по математическому анализу (Университет ИТМО, 1 курс, DevOps).
Вариант 9. Экстремум функции: сколько серверов арендовать в облаке.

Скрипт:
1. Загружает входные параметры из data/parameters.json.
2. Выполняет все вычисления (непрерывный и целочисленный оптимум, затраты в месяц,
   допустимый коридор бюджета <= 50 $/ч, эксперимент по цене аренды a,
   масштабирование трафика b в 4 раза и суточное моделирование автоскейлинга).
3. Экспортирует расчётные таблицы в CSV в папку data/.
4. Строит и сохраняет 5 графиков высокого разрешения в папку plots/.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"


def load_parameters(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def total_cost(n: float | np.ndarray, a: float, b: float) -> float | np.ndarray:
    """Суммарные часовые затраты C(n) = a * n + b / n."""
    return a * n + b / n


def continuous_optimum(a: float, b: float) -> tuple[float, float]:
    """Точка минимума n* = sqrt(b / a) и минимальные затраты C(n*) = 2 * sqrt(a * b)."""
    n_star = math.sqrt(b / a)
    c_min = 2.0 * math.sqrt(a * b)
    return n_star, c_min


def integer_optimum(a: float, b: float) -> tuple[int, float]:
    """Оптимальное целое число серверов (сравнение floor(n*) и ceil(n*))."""
    n_star, _ = continuous_optimum(a, b)
    n_low = max(1, math.floor(n_star))
    n_high = math.ceil(n_star)
    c_low = float(total_cost(n_low, a, b))
    c_high = float(total_cost(n_high, a, b))
    if c_low <= c_high:
        return n_low, c_low
    return n_high, c_high


def budget_range(limit: float, a: float, b: float) -> tuple[float, float, int, int]:
    """Интервал [n1, n2] и целые границы [n_min, n_max], где C(n) <= limit."""
    disc = limit**2 - 4.0 * a * b
    if disc < 0:
        raise ValueError("Лимит бюджета меньше минимально возможных затрат.")
    sqrt_d = math.sqrt(disc)
    n1 = (limit - sqrt_d) / (2.0 * a)
    n2 = (limit + sqrt_d) / (2.0 * a)
    return n1, n2, math.ceil(n1), math.floor(n2)


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#CBD5E1",
        "grid.linestyle": ":",
        "grid.linewidth": 0.75,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
    })


def save_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def plot_cost_components(a: float, b: float, budget: float) -> Path:
    n = np.linspace(2.3, 29.0, 600)
    n_star, c_min = continuous_optimum(a, b)
    n1, n2, _, _ = budget_range(budget, a, b)
    n_b = np.linspace(n1, n2, 200)

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=300)
    ax.fill_between(
        n_b,
        total_cost(n_b, a, b),
        budget,
        color="#10B981",
        alpha=0.17,
        label=f"Зона бюджета C(n) ≤ {budget:.0f} $/ч (целые n ∈ [7; 18])",
    )
    ax.plot(n, total_cost(n, a, b), color="#0E4D5E", lw=2.5, label=r"Суммарные затраты $C(n) = 2n + \frac{250}{n}$")
    ax.plot(n, a * n, color="#D97706", lw=1.75, ls="--", label=r"Аренда и накл. асимптота $y = 2n$")
    ax.plot(n, b / n, color="#7C3AED", lw=1.75, ls="-.", label=r"Потери от задержек $y = \frac{250}{n}$")
    ax.axhline(budget, color="#059669", lw=1.2, ls=":")
    ax.vlines(n_star, 0, c_min, color="#94A3B8", lw=1.2, ls=":")

    ax.scatter([n_star], [c_min], color="#DC2626", s=70, zorder=6, label=f"Минимум $n^* \\approx {n_star:.2f}$, $C_{{min}} \\approx {c_min:.2f}$ \\$/ч")
    ax.scatter([n_star], [c_min / 2.0], color="#475569", s=45, zorder=5)
    ax.scatter([n1, n2], [budget, budget], color="#059669", s=42, zorder=5)

    ax.annotate(
        f"Минимум ({n_star:.2f}; {c_min:.2f})\nцелое: n = 11 (44.73 $/ч)",
        xy=(n_star, c_min),
        xytext=(n_star + 2.2, c_min + 20.0),
        fontsize=9.3,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )
    ax.annotate(
        f"Баланс: 2n* = 250/n* = {c_min / 2:.2f} $/ч",
        xy=(n_star, c_min / 2.0),
        xytext=(n_star + 4.2, c_min / 2.0 - 11.5),
        fontsize=8.8,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1"),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
    )
    ax.text(n1 - 0.1, budget + 4.0, f"{n1:.2f}", color="#059669", fontsize=9, ha="center", fontweight="bold")
    ax.text(n2 + 0.3, budget + 4.0, f"{n2:.2f}", color="#059669", fontsize=9, ha="center", fontweight="bold")

    ax.set_title("Суммарные затраты C(n) = 2n + 250/n и их составляющие")
    ax.set_xlabel("Число серверов, n (шт.)")
    ax.set_ylabel("Затраты в час, C ($/ч)")
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    out = PLOTS_DIR / "01_cost_components.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_family_curves(tariffs: list[float], b: float) -> Path:
    n = np.linspace(1.7, 28.0, 500)
    colors = ["#0284C7", "#0E4D5E", "#D97706", "#DC2626"]
    label_coords = {
        1.0: (16.5, 11.0),
        2.0: (15.0, 56.0),
        4.0: (10.8, 86.0),
        8.0: (7.5, 124.0),
    }

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=300)
    n_locus = np.linspace(3.8, 21.0, 300)
    ax.plot(n_locus, 2.0 * b / n_locus, color="#64748B", ls=":", lw=1.7, label=r"Траектория минимумов $C_{min}(n^*) = \frac{500}{n^*}$")

    for av, col in zip(tariffs, colors):
        ns, cm = continuous_optimum(av, b)
        n_opt, _ = integer_optimum(av, b)
        ax.plot(n, total_cost(n, av, b), color=col, lw=2.2, label=f"$a = {int(av)}$ \\$/ч  ($n^* = {ns:.2f}$, $C_{{\\min}} = {cm:.2f}$ \\$/ч)")
        ax.scatter([ns], [cm], color=col, edgecolor="white", lw=1.2, s=75, zorder=6)
        tx, ty = label_coords[av]
        ax.annotate(
            f"a={int(av)}: ({ns:.2f}; {cm:.2f})\nцел. n={n_opt}",
            xy=(ns, cm),
            xytext=(tx, ty),
            fontsize=8.8,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
        )

    ax.set_title("Семейство кривых затрат C(n) = a·n + 250/n при a = 1, 2, 4, 8")
    ax.set_xlabel("Число серверов, n (шт.)")
    ax.set_ylabel("Суммарные затраты в час, C ($/ч)")
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 175)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    out = PLOTS_DIR / "02_family_curves.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_optimal_n_vs_a(tariffs: list[float], b: float) -> Path:
    a_grid = np.linspace(0.75, 9.5, 450)
    n_cont = np.sqrt(b / a_grid)
    n_int = [integer_optimum(float(av), b)[0] for av in a_grid]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    ax.plot(a_grid, n_cont, color="#0E4D5E", lw=2.4, label=r"Непрерывный оптимум $n^*(a) = \sqrt{\frac{250}{a}}$")
    ax.step(a_grid, n_int, where="mid", color="#0284C7", lw=1.5, ls="--", alpha=0.85, label="Целочисленный оптимум")

    coords = {
        1.0: (1.55, 16.5),
        2.0: (2.55, 13.0),
        3.0: (1.25, 6.2),
        4.0: (4.55, 10.2),
        8.0: (6.95, 8.5),
    }
    for av in tariffs:
        ns, _ = continuous_optimum(av, b)
        no, _ = integer_optimum(av, b)
        is_exp = av in (2.0, 3.0, 8.0)
        col = "#DC2626" if is_exp else "#475569"
        ax.scatter([av], [ns], color=col, edgecolor="white", lw=1.1, s=75 if is_exp else 55, zorder=6)
        tx, ty = coords[av]
        tag = " (база)" if av == 2.0 else (" (эксп.)" if av in (3.0, 8.0) else "")
        ax.annotate(
            f"a = {int(av)}${tag}\nn* = {ns:.2f} (цел. {no})",
            xy=(av, ns),
            xytext=(tx, ty),
            fontsize=8.8,
            fontweight="bold" if is_exp else "normal",
            color="#991B1B" if is_exp else "#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2" if is_exp else "white", ec="#FCA5A5" if is_exp else "#CBD5E1"),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
        )

    ax.set_title("Зависимость оптимального числа серверов n* от стоимости аренды a")
    ax.set_xlabel("Стоимость аренды одного сервера, a ($/ч)")
    ax.set_ylabel("Оптимальное число серверов, n* (шт.)")
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0, 20)
    ax.legend(loc="upper right", fontsize=9.2)

    fig.tight_layout()
    out = PLOTS_DIR / "03_optimal_n_vs_a.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_traffic_4x(a: float, b: float, mult: float) -> Path:
    n = np.linspace(3.0, 42.0, 500)
    ns1, cm1 = continuous_optimum(a, b)
    ns2, cm2 = continuous_optimum(a, b * mult)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)
    ax.plot(n, total_cost(n, a, b), color="#0E4D5E", lw=2.4, label=f"Базовый поток b = {int(b)} (n* ≈ {ns1:.2f}, цел. 11)")
    ax.plot(n, total_cost(n, a, b * mult), color="#DC2626", lw=2.4, label=f"Рост ×{int(mult)}: b = {int(b * mult)} (n* ≈ {ns2:.2f}, цел. 22)")
    ax.plot(n, a * n, color="#94A3B8", lw=1.3, ls="--", label="Общая наклонная асимптота y = 2n")
    ax.scatter([ns1, ns2], [cm1, cm2], color=["#0E4D5E", "#DC2626"], s=72, zorder=6)
    ax.vlines([ns1, ns2], 0, [cm1, cm2], color="#CBD5E1", ls=":", lw=1.2)
    ax.annotate(
        f"Оптимум вырос в √{int(mult)} = 2 раза\n(11 → 22 сервера; C: 44.7 → 89.5 $/ч)",
        xy=(ns2, cm2),
        xytext=(ns1 + 1.0, cm2 + 28.0),
        fontsize=9.2,
        fontweight="bold",
        color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
    )

    ax.set_title("Сдвиг минимума затрат при 4-кратном росте потока покупателей b")
    ax.set_xlabel("Число серверов, n (шт.)")
    ax.set_ylabel("Суммарные затраты в час, C ($/ч)")
    ax.set_xlim(0, 42)
    ax.set_ylim(0, 170)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    out = PLOTS_DIR / "04_traffic_4x.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def run_autoscaling_simulation(a: float, sim: dict) -> tuple[Path, dict[str, float]]:
    hours = np.linspace(0.0, 24.0, 241)
    b_t = (
        sim["base_night_b"]
        + sim["day_bump_b"] * np.exp(-0.5 * ((hours - sim["day_bump_center_hour"]) / sim["day_bump_sigma"]) ** 2)
        + sim["evening_peak_b"] * np.exp(-0.5 * ((hours - sim["evening_peak_center_hour"]) / sim["evening_peak_sigma"]) ** 2)
    )
    n_auto = np.sqrt(b_t / a)
    c_auto = 2.0 * np.sqrt(a * b_t)
    n_avg = float(sim["fixed_avg_servers"])
    n_peak = float(sim["fixed_peak_servers"])
    c_avg = total_cost(n_avg, a, b_t)
    c_peak = total_cost(n_peak, a, b_t)

    daily_auto = float(np.trapezoid(c_auto, hours))
    daily_avg = float(np.trapezoid(c_avg, hours))
    daily_peak = float(np.trapezoid(c_peak, hours))

    # Сохраняем почасовые точки (каждый целый час 0..24) в CSV
    csv_rows = []
    for h_idx in range(0, len(hours), 10):
        csv_rows.append([
            f"{hours[h_idx]:.1f}",
            f"{b_t[h_idx]:.2f}",
            f"{n_auto[h_idx]:.2f}",
            f"{c_auto[h_idx]:.2f}",
            f"{c_avg[h_idx]:.2f}",
            f"{c_peak[h_idx]:.2f}",
        ])
    save_csv(
        DATA_DIR / "daily_autoscaling.csv",
        ["hour", "b_t", "n_opt_t", "cost_autoscaling_usd_h", "cost_fixed_11_usd_h", "cost_fixed_21_usd_h"],
        csv_rows,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)

    ax1.fill_between(hours, 0, n_auto, color="#0E4D5E", alpha=0.14)
    ax1.plot(hours, n_auto, color="#0E4D5E", lw=2.3, label=r"Автоскейлинг $n^*(t) = \sqrt{b(t)/a}$")
    ax1.axhline(n_avg, color="#D97706", lw=1.7, ls="--", label=f"Фикс по среднему (n = {int(n_avg)})")
    ax1.axhline(n_peak, color="#7C3AED", lw=1.7, ls=":", label=f"Фикс по пику (n = {int(n_peak)})")
    ax1.set_title("Оптимальное число серверов в течение суток")
    ax1.set_xlabel("Время суток, ч")
    ax1.set_ylabel("Число серверов, n (шт.)")
    ax1.set_xlim(0, 24)
    ax1.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax1.set_ylim(0, 26)
    ax1.legend(loc="upper left", fontsize=8.6)

    ax2.plot(hours, c_auto, color="#059669", lw=2.4, label=f"Автоскейлинг (сутки: {daily_auto:.0f} $)")
    ax2.plot(hours, c_avg, color="#DC2626", lw=1.9, ls="--", label=f"Фикс n = {int(n_avg)} (сутки: {daily_avg:.0f} $)")
    ax2.plot(hours, c_peak, color="#7C3AED", lw=1.8, ls=":", label=f"Фикс n = {int(n_peak)} (сутки: {daily_peak:.0f} $)")
    ax2.set_title("Часовые затраты: автоскейлинг против фикс. n")
    ax2.set_xlabel("Время суток, ч")
    ax2.set_ylabel("Суммарные затраты, $/ч")
    ax2.set_xlim(0, 24)
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax2.set_ylim(0, 118)
    ax2.legend(loc="upper left", fontsize=8.6)

    fig.tight_layout(w_pad=2.4)
    out = PLOTS_DIR / "05_daily_autoscaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out, {"auto": daily_auto, "fixed_avg": daily_avg, "fixed_peak": daily_peak}


def main() -> None:
    params = load_parameters(DATA_DIR / "parameters.json")
    base = params["base_parameters"]
    exp = params["experiments"]
    sim = params["autoscaling_simulation"]

    a = float(base["a_rent_per_hour_usd"])
    b = float(base["b_loss_coeff_usd_server_per_hour"])
    hours_month = int(base["days_in_month"]) * int(base["hours_per_day"])
    budget = float(base["budget_limit_usd_per_hour"])

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 74)
    print("ВАРИАНТ 9: ОПТИМИЗАЦИЯ ЧИСЛА ОБЛАЧНЫХ СЕРВЕРОВ")
    print("=" * 74)

    # 1. Базовый минимум
    n_star, c_min = continuous_optimum(a, b)
    n_opt, c_opt = integer_optimum(a, b)
    print(f"\n[1] Непрерывный оптимум (a = {a} $/ч, b = {b} $*серв/ч):")
    print(f"    n*          = 5*sqrt(5) = {n_star:.6f} серверов")
    print(f"    C(n*)       = 20*sqrt(5) = {c_min:.6f} $/ч")
    print(f"    C_мес(n*)   = {c_min * hours_month:.2f} $/мес ({hours_month} ч)")

    # 2. Таблица целых значений n = 5..20
    discrete_rows = []
    for n_val in range(5, 21):
        rent = a * n_val
        loss = b / n_val
        tot = rent + loss
        discrete_rows.append([
            n_val,
            f"{rent:.2f}",
            f"{loss:.4f}",
            f"{tot:.4f}",
            f"{tot * hours_month:.2f}",
            "yes" if tot <= budget else "no",
        ])
    save_csv(
        DATA_DIR / "discrete_comparison.csv",
        ["n_servers", "rent_usd_h", "loss_usd_h", "total_cost_usd_h", "monthly_cost_usd", "within_budget_50"],
        discrete_rows,
    )
    print(f"\n[2] Сравнение соседних целых чисел:")
    print(f"    n = 11: C(11) = {total_cost(11, a, b):.6f} $/ч ({total_cost(11, a, b) * hours_month:.2f} $/мес)")
    print(f"    n = 12: C(12) = {total_cost(12, a, b):.6f} $/ч ({total_cost(12, a, b) * hours_month:.2f} $/мес)")
    print(f"    --> Выбрано n_opt = {n_opt} серверов (C = {c_opt:.4f} $/ч)")

    # 3. Бюджет <= 50 $/ч
    n1, n2, n_min_int, n_max_int = budget_range(budget, a, b)
    print(f"\n[3] Бюджет C(n) <= {budget:.0f} $/ч:")
    print(f"    Непрерывный интервал: [{n1:.5f}; {n2:.5f}]")
    print(f"    Целые значения:       n от {n_min_int} до {n_max_int} включительно")

    # 4. Эксперимент по тарифу a
    tariff_rows = []
    print("\n[4] Эксперимент по стоимости аренды a (b = 250):")
    print(f"    {'a ($/ч)':>8} | {'n*':>8} | {'n_opt':>5} | {'C(n*)':>8} | {'C(n_opt)':>8} | {'C_мес ($)':>10}")
    print("    " + "-" * 62)
    for av in exp["tariff_values_usd_per_hour"]:
        ns, cm = continuous_optimum(av, b)
        no, co = integer_optimum(av, b)
        c_m = co * hours_month
        tariff_rows.append([av, f"{ns:.4f}", no, f"{cm:.4f}", f"{co:.4f}", f"{c_m:.2f}"])
        print(f"    {av:8.1f} | {ns:8.4f} | {no:5d} | {cm:8.4f} | {co:8.4f} | {c_m:10.2f}")
    save_csv(
        DATA_DIR / "tariff_experiment.csv",
        ["a_usd_h", "n_star_cont", "n_opt_int", "c_min_cont_usd_h", "c_opt_int_usd_h", "monthly_cost_int_usd"],
        tariff_rows,
    )

    # 5. Рост трафика в 4 раза
    mult = float(exp["traffic_multiplier"])
    ns4, cm4 = continuous_optimum(a, b * mult)
    no4, co4 = integer_optimum(a, b * mult)
    print(f"\n[5] Рост трафика b в {int(mult)} раза (b = {b * mult:.0f}):")
    print(f"    n*_new = {ns4:.4f} ({ns4 / n_star:.2f}x), целое n_opt = {no4} (C = {co4:.4f} $/ч)")
    print(f"    C_min_new = {cm4:.4f} $/ч ({cm4 / c_min:.2f}x)")

    # Генерация всех 5 графиков
    p1 = plot_cost_components(a, b, budget)
    p2 = plot_family_curves(exp["family_curve_tariffs"], b)
    p3 = plot_optimal_n_vs_a(exp["tariff_values_usd_per_hour"], b)
    p4 = plot_traffic_4x(a, b, mult)
    p5, daily = run_autoscaling_simulation(a, sim)

    print("\n[6] Суточное моделирование автоскейлинга:")
    print(f"    Автоскейлинг:      {daily['auto']:.2f} $/сутки")
    print(f"    Фикс n = 11:       {daily['fixed_avg']:.2f} $/сутки")
    print(f"    Фикс n = 21:       {daily['fixed_peak']:.2f} $/сутки")

    print("\nСгенерированы CSV-файлы в data/ и 5 графиков в plots/:")
    for p in (p1, p2, p3, p4, p5):
        print(f"  - {p.relative_to(ROOT_DIR)}")
    print("=" * 74)


if __name__ == "__main__":
    main()
