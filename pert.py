import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

class PERTError(ValueError):
    """Ошибка входных данных / структуры графа."""
    pass


@dataclass
class WorkStats:
    id: str
    t_e: float          # классическое ожидание PERT
    var: float          # классическая дисперсия
    alpha: float        # параметр формы бета
    beta: float
    lo: float           # нижняя граница (t_o)
    hi: float           # верхняя граница (t_p)
    criticality: float = 0.0   # доля итераций на критическом пути
    sensitivity: float = 0.0   # корреляция Пирсона с T
    slack_mean: float = 0.0    # средний резерв времени


def _validate(works):
    if not works:
        raise PERTError("Список работ пуст.")
    ids = set()
    for w in works:
        wid = w.get('id')
        if not wid:
            raise PERTError("У работы пустой id.")
        if wid in ids:
            raise PERTError(f"Дублирующийся id: {wid}")
        ids.add(wid)
        to, tm, tp = w['t_o'], w['t_m'], w['t_p']
        if not (to <= tm <= tp):
            raise PERTError(f"Работа {wid}: должно быть t_o ≤ t_m ≤ t_p")
        if to < 0:
            raise PERTError(f"Работа {wid}: t_o < 0.")
    for w in works:
        for p in w['preds']:
            if p not in ids:
                raise PERTError(f"Работа {w['id']}: предшественник '{p}' не найден.")
            if p == w['id']:
                raise PERTError(f"Работа {w['id']} ссылается сама на себя.")


def topo_sort(works):
    by_id = {w['id']: w for w in works}
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {wid: WHITE for wid in by_id}
    order, stack = [], []

    def dfs(wid):
        color[wid] = GRAY
        stack.append(wid)
        for p in by_id[wid]['preds']:
            if color[p] == GRAY:
                cycle = stack[stack.index(p):] + [p]
                raise PERTError("Обнаружен цикл: " + " → ".join(cycle))
            if color[p] == WHITE:
                dfs(p)
        stack.pop()
        color[wid] = BLACK
        order.append(wid)

    for wid in by_id:
        if color[wid] == WHITE:
            dfs(wid)
    return order


def _beta_params_modified(w, lam=4.0):
    """
    Модифицированное бета-распределение (Vose, 2008).
    Возвращает (alpha, beta, lo, hi).
    """
    t_o, t_m, t_p = w['t_o'], w['t_m'], w['t_p']
    if t_p == t_o:
        return 1.0, 1.0, t_o, t_o
    mu = (t_o + lam * t_m + t_p) / (lam + 2)
    d1 = (t_m - mu) * (t_p - t_o)
    d2 = mu - t_o
    d3 = t_p - mu
    if abs(d1) < 1e-12 or abs(d2) < 1e-12 or abs(d3) < 1e-12:
        # Вырожденный случай — используем симметричную бету
        return 2.0, 2.0, t_o, t_p
    alpha = ((mu - t_o) * (2 * t_m - t_o - t_p)) / d1
    beta = alpha * d3 / d2
    # Ограничиваем снизу, чтобы избежать вырождения в дельта-функцию
    return max(alpha, 1.0 + 1e-9), max(beta, 1.0 + 1e-9), t_o, t_p


def monte_carlo_pert(works, T_target, N=10000, seed=42):
    _validate(works)
    if N < 100:
        raise PERTError("N должно быть ≥ 100.")
    order = topo_sort(works)
    by_id = {w['id']: w for w in works}
    rng = np.random.default_rng(seed)

    # --- 1. Параметры распределений ---
    params = {}
    for w in works:
        a, b, lo, hi = _beta_params_modified(w)
        params[w['id']] = WorkStats(
            id=w['id'],
            t_e=(w['t_o'] + 4 * w['t_m'] + w['t_p']) / 6,
            var=((w['t_p'] - w['t_o']) / 6) ** 2,
            alpha=a, beta=b, lo=lo, hi=hi,
        )

    # --- 2. Генерация выборок ---
    samples = {}
    for wid, p in params.items():
        if p.hi <= p.lo + 1e-12:
            samples[wid] = np.full(N, p.lo)
        else:
            x = rng.beta(p.alpha, p.beta, size=N)
            samples[wid] = x * (p.hi - p.lo) + p.lo

    # --- 3. Прямой проход: ES / EF ---
    ES, EF = {}, {}
    for wid in order:
        w = by_id[wid]
        if w['preds']:
            ES[wid] = np.maximum.reduce([EF[p] for p in w['preds']])
        else:
            ES[wid] = np.zeros(N)
        EF[wid] = ES[wid] + samples[wid]

    succ = defaultdict(list)
    for w in works:
        for p in w['preds']:
            succ[p].append(w['id'])
    finals = [w['id'] for w in works if not succ[w['id']]]
    T = np.maximum.reduce([EF[f] for f in finals])

    # --- 4. Обратный проход: LS / LF / slack ---
    LS, LF = {}, {}
    for wid in reversed(order):
        if succ[wid]:
            LF[wid] = np.minimum.reduce([LS[s] for s in succ[wid]])
        else:
            LF[wid] = T.copy()
        LS[wid] = LF[wid] - samples[wid]

    # --- 5. Стохастическая критичность и чувствительность ---
    for wid in order:
        slack = LS[wid] - ES[wid]
        params[wid].criticality = float(np.mean(slack < 1e-9))
        params[wid].slack_mean = float(np.mean(slack))

        s = samples[wid]
        if np.std(s) < 1e-12 or np.std(T) < 1e-12:
            params[wid].sensitivity = 0.0
        else:
            corr = np.corrcoef(s, T)[0, 1]
            params[wid].sensitivity = float(corr) if np.isfinite(corr) else 0.0

    # --- 6. Детерминированная оценка (по t_e) ---
    det_EF = {}
    for wid in order:
        pred_max = max((det_EF[p] for p in by_id[wid]['preds']), default=0.0)
        det_EF[wid] = pred_max + params[wid].t_e
    T_det = max(det_EF.values())

    # --- 7. Дополнительные метрики ---
    # EMV (expected monetary value риска) — если заданы стоимости
    # Здесь просто оставим как задел.

    # Вероятность уложиться в срок с учётом запаса
    P_target = float(np.mean(T <= T_target))
    
    # Условное мат. ожидание превышения (CVaR / Expected Shortfall)
    over = T[T > T_target]
    expected_overrun = float(np.mean(over - T_target)) if len(over) else 0.0

    return {
        'mean': float(np.mean(T)),
        'std': float(np.std(T, ddof=1)) if N > 1 else 0.0,
        'T_det': float(T_det),
        'P_target': P_target,
        'expected_overrun': expected_overrun,
        'q10': float(np.quantile(T, 0.10)),
        'q50': float(np.quantile(T, 0.50)),
        'q80': float(np.quantile(T, 0.80)),
        'q90': float(np.quantile(T, 0.90)),
        'q95': float(np.quantile(T, 0.95)),
        'work_criticality': {wid: params[wid].criticality for wid in order},
        'sensitivity': {wid: params[wid].sensitivity for wid in order},
        'slack_mean': {wid: params[wid].slack_mean for wid in order},
        'T_array': T.tolist(),
        'N': N,
        'T_target': T_target,
    }


def histogram(T, bins=40):
    T = np.asarray(T, dtype=float)
    # Обрезаем выбросы для читаемости графика
    lo, hi = float(np.percentile(T, 1)), float(np.percentile(T, 99))
    counts, edges = np.histogram(T, bins=bins, range=(lo, hi))
    cum_counts = np.cumsum(counts)
    cum_prob = (cum_counts / cum_counts[-1]).tolist()
    return {
        'edges': edges.tolist(),
        'counts': counts.tolist(),
        'cum_prob': cum_prob,
    }