"""
Гибридный метод оптимизации: алгоритм искусственной пчелиной колонии (ABC)
+ покоординатное разбиение (идея динамического программирования), вариант 12.
Автор: Конанчук И. А., поток 1.1.

Интерфейс:
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=24,          # число источников пищи (рабочих пчёл = наблюдателей)
    limit=40,             # базовый порог стагнации источника для разведчика (умножается на размерность)
    gbest_c=1.0,          # коэффициент притяжения к лучшему источнику (Gbest-ABC)
    sep_grid=4,           # размер сетки (4x4 = 16 точек) для проверки сепарабельности
    sep_tol=1e-8,         # относительный допуск проверки аддитивной сепарабельности
    stall_cycles=15,      # число циклов без улучшения при сжатом рое для останова 1D-этапа
    local_share=1.0,      # доля бюджета на покоординатные 1D-этапы (0.0 отключает разбиение -> 2D ABC)
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Все обращения к f идут через eval."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- проверка разбиения
def check_separable(B: Budget, rng, grid_n=4, tol=1e-8) -> bool:
    """Проверяет, раскладывается ли f(x1, x2) в сумму f1(x1) + f2(x2).

    Для аддитивно сепарабельной функции на любом прямоугольнике выполнено:
    (f(x1, x2) - f(x1, x2')) - (f(x1', x2) - f(x1', x2')) = 0.
    Если есть ограничения-неравенства или функция плоская на сетке, возвращаем False.
    """
    if B.constraints or B.left < grid_n * grid_n * 4:
        return False

    edges1 = np.linspace(B.lo[0], B.hi[0], grid_n + 1)
    edges2 = np.linspace(B.lo[1], B.hi[1], grid_n + 1)
    xs1 = rng.uniform(edges1[:-1], edges1[1:])
    xs2 = rng.uniform(edges2[:-1], edges2[1:])

    pts = np.empty((grid_n * grid_n, 2), dtype=float)
    Z = np.empty((grid_n, grid_n), dtype=float)
    idx = 0
    for i in range(grid_n):
        for j in range(grid_n):
            pt = np.array([xs1[i], xs2[j]], dtype=float)
            pts[idx] = pt
            idx += 1
            Z[i, j] = B.eval(pt)

    B.snap("проверка разбиения", pts)

    if not np.all(np.isfinite(Z)):
        return False

    max_abs = float(np.max(np.abs(Z)))
    variation = float(np.max(Z) - np.min(Z))
    if variation <= 1e-12 * max(1.0, max_abs):
        return False

    eps = max(tol * variation, 1e-11 * max_abs)
    for i in range(1, grid_n):
        for j in range(1, grid_n):
            diff = abs((Z[i, j] - Z[i, 0]) - (Z[0, j] - Z[0, 0]))
            if diff > eps:
                return False
    return True


# ------------------------------------------------------------- единый алгоритм ABC
def abc_search(
    B: Budget,
    rng,
    budget: int,
    pop_size: int = 24,
    limit: int = 40,
    gbest_c: float = 1.0,
    stall_cycles: int = 0,
    axis: int | None = None,
    anchor: np.ndarray | None = None,
    stage_name: str | None = None,
    snap_start: str | None = None,
    snap_mid: str | None = None,
    snap_end: str | None = None,
) -> np.ndarray:
    """Алгоритм искусственной пчелиной колонии (ABC) для 1D-подзадачи и 2D-поиска.

    axis=0 или 1: поиск вдоль одной координаты при фиксированной второй из anchor.
    axis=None: обычный двумерный поиск по всей прямоугольной области.
    """
    fallback = anchor.copy() if anchor is not None else (B.lo + B.hi) / 2
    if budget <= 0 or B.left <= 0:
        return fallback

    if stage_name:
        B.stage(stage_name)

    start_nfe = B.nfe
    stop = min(B.max_nfe, start_nfe + budget)
    mid_nfe = start_nfe + (stop - start_nfe) // 2
    mid_taken = False

    sn = min(pop_size, stop - start_nfe)
    lo, hi = B.lo, B.hi
    span = hi - lo

    if sn < 2:
        best_pt, best_val = fallback.copy(), np.inf
        while B.nfe < stop:
            pt = rng.uniform(lo, hi)
            if axis is not None:
                pt[1 - axis] = fallback[1 - axis]
            val = B.eval(pt)
            if val < best_val:
                best_val, best_pt = val, pt
        return best_pt

    dim = 1 if axis is not None else 2
    limit_d = limit * dim

    # Начальные источники пищи
    pop = np.empty((sn, 2), dtype=float)
    if axis is None:
        pop[:] = rng.uniform(lo, hi, size=(sn, 2))
    else:
        pop[:, 1 - axis] = fallback[1 - axis]
        pop[:, axis] = rng.uniform(lo[axis], hi[axis], size=sn)

    vals = np.empty(sn, dtype=float)
    trials = np.zeros(sn, dtype=int)
    for i in range(sn):
        vals[i] = B.eval(pop[i])

    if snap_start:
        B.snap(snap_start, pop)

    # Ранговые веса для пчёл-наблюдателей: не зависят от сдвига и масштаба f
    rank_weights = np.arange(sn, 0, -1, dtype=float)
    rank_weights /= rank_weights.sum()

    best_idx = int(np.argmin(vals))
    stage_best = vals[best_idx]
    no_improve = 0
    top_k = max(2, sn // 2)

    def try_neighbor(i: int, partner_off: int, phi: float, psi: float, mode_r: float, coord_j: int):
        nonlocal best_idx
        k = partner_off + (1 if partner_off >= i else 0)
        cand = pop[i].copy()
        if axis is not None:
            j = axis
            v = pop[i, j] + phi * (pop[i, j] - pop[k, j]) + psi * (pop[best_idx, j] - pop[i, j])
            cand[j] = lo[j] if v < lo[j] else (hi[j] if v > hi[j] else v)
        elif mode_r < 0.5:
            # Классический шаг ABC по одной случайной координате
            j = coord_j
            v = pop[i, j] + phi * (pop[i, j] - pop[k, j]) + psi * (pop[best_idx, j] - pop[i, j])
            cand[j] = lo[j] if v < lo[j] else (hi[j] if v > hi[j] else v)
        else:
            # Векторный шаг вдоль прямой между источниками (помогает в диагональных оврагах)
            v0 = pop[i, 0] + phi * (pop[i, 0] - pop[k, 0]) + psi * (pop[best_idx, 0] - pop[i, 0])
            v1 = pop[i, 1] + phi * (pop[i, 1] - pop[k, 1]) + psi * (pop[best_idx, 1] - pop[i, 1])
            cand[0] = lo[0] if v0 < lo[0] else (hi[0] if v0 > hi[0] else v0)
            cand[1] = lo[1] if v1 < lo[1] else (hi[1] if v1 > hi[1] else v1)

        fv = B.eval(cand)
        if fv < vals[i]:
            pop[i] = cand
            vals[i] = fv
            trials[i] = 0
            if fv < vals[best_idx]:
                best_idx = i
        else:
            trials[i] += 1

    while B.nfe < stop:
        prev_best = stage_best
        m = 2 * sn
        partners = rng.integers(0, sn - 1, size=m)
        phis = rng.uniform(-1.0, 1.0, size=m)
        psis = rng.uniform(0.0, gbest_c, size=m) if gbest_c > 0 else np.zeros(m)
        modes = rng.random(size=m)
        coords = rng.integers(0, 2, size=m)

        # 1. Фаза рабочих пчёл
        for i in range(sn):
            if B.nfe >= stop:
                break
            try_neighbor(i, int(partners[i]), float(phis[i]), float(psis[i]),
                         float(modes[i]), int(coords[i]))
        if B.nfe >= stop:
            break

        # 2. Фаза пчёл-наблюдателей (рулетка по рангам)
        order = np.argsort(vals)
        probs = np.empty(sn, dtype=float)
        probs[order] = rank_weights
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        picks = np.searchsorted(cdf, rng.random(size=sn))

        for t in range(sn):
            if B.nfe >= stop:
                break
            idx = sn + t
            try_neighbor(int(picks[t]), int(partners[idx]), float(phis[idx]), float(psis[idx]),
                         float(modes[idx]), int(coords[idx]))
        if B.nfe >= stop:
            break

        # 3. Фаза пчелы-разведчика (сброс застрявшего источника, исключая лидера)
        candidates = trials.copy()
        candidates[best_idx] = -1
        worst = int(np.argmax(candidates))
        if trials[worst] >= limit_d:
            if axis is None:
                pop[worst] = rng.uniform(lo, hi)
            else:
                pop[worst, 1 - axis] = fallback[1 - axis]
                pop[worst, axis] = rng.uniform(lo[axis], hi[axis])
            vals[worst] = B.eval(pop[worst])
            trials[worst] = 0
            if vals[worst] < vals[best_idx]:
                best_idx = worst

        if snap_mid and not mid_taken and B.nfe >= mid_nfe:
            B.snap(snap_mid, pop)
            mid_taken = True

        stage_best = vals[best_idx]
        if prev_best - stage_best > 1e-12 * max(1.0, abs(prev_best)):
            no_improve = 0
        else:
            no_improve += 1
            if stall_cycles > 0 and no_improve >= stall_cycles:
                top = pop[np.argsort(vals)[:top_k]]
                if axis is not None:
                    spread = float(np.ptp(top[:, axis])) / span[axis]
                else:
                    spread = float(np.max(np.ptp(top, axis=0) / span))
                if spread < 1e-6:
                    break

    if snap_end:
        B.snap(snap_end, pop)

    return pop[best_idx].copy()


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    pop_size = int(p["pop_size"])
    limit = int(p["limit"])
    gbest_c = float(p["gbest_c"])
    stall_cycles = int(p["stall_cycles"])
    local_share = float(np.clip(p["local_share"], 0.0, 1.0))

    # Режим без разбиения (local_share == 0.0): обычный ABC в 2D на весь бюджет
    if local_share <= 0.0:
        abc_search(
            B, rng, B.left,
            pop_size=pop_size, limit=limit, gbest_c=gbest_c, stall_cycles=0,
            axis=None,
            stage_name="ABC 2D",
            snap_start="старт ABC 2D",
            snap_mid="середина ABC 2D",
            snap_end="финиш ABC 2D",
        )
        return B.result()

    # Проверка сепарабельности через Budget.eval
    separable = check_separable(B, rng, grid_n=int(p["sep_grid"]), tol=float(p["sep_tol"]))

    if not separable:
        # Для несепарабельных функций и задач с ограничениями: обычный 2D ABC
        abc_search(
            B, rng, B.left,
            pop_size=pop_size, limit=limit, gbest_c=gbest_c, stall_cycles=0,
            axis=None,
            stage_name="ABC 2D (общая функция)",
            snap_start="старт ABC 2D",
            snap_mid="середина ABC 2D",
            snap_end="финиш ABC 2D",
        )
        return B.result()

    # Если задана доля предварительного 2D-этапа (например, режим local_share=0.95 в demo.py)
    if local_share < 1.0:
        n_2d = int(B.left * (1.0 - local_share))
        if n_2d > 0:
            abc_search(
                B, rng, n_2d,
                pop_size=pop_size, limit=limit, gbest_c=gbest_c, stall_cycles=0,
                axis=None,
                stage_name="ABC 2D (старт)",
                snap_start="старт ABC 2D",
            )

    anchor = B.best_x.copy() if B.best_x is not None else (B.lo + B.hi) / 2

    # Этап 1: одномерный ABC по x1 (x2 фиксирована)
    half_budget = B.left // 2
    best_x1 = abc_search(
        B, rng, half_budget,
        pop_size=pop_size, limit=limit, gbest_c=gbest_c, stall_cycles=stall_cycles,
        axis=0, anchor=anchor,
        stage_name="ABC по x1",
        snap_start="старт ABC по x1",
    )

    # Этап 2: одномерный ABC по x2 (x1 фиксирована в найденном минимуме)
    abc_search(
        B, rng, B.left,
        pop_size=pop_size, limit=limit, gbest_c=gbest_c, stall_cycles=stall_cycles,
        axis=1, anchor=best_x1,
        stage_name="ABC по x2",
        snap_start="старт ABC по x2",
        snap_end="финиш ABC по x2",
    )

    return B.result()
