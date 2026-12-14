import numpy as np
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any

class PERTError(ValueError):
    """Ошибка входных данных / структуры графа."""
    pass

@dataclass
class WorkStats:
    id: str
    t_e: float
    var: float
    alpha: float
    beta: float
    lo: float
    hi: float
    criticality: float = 0.0
    sensitivity: float = 0.0
    slack_mean: float = 0.0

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
    t_o, t_m, t_p = w['t_o'], w['t_m'], w['t_p']
    if t_p == t_o:
        return 1.0, 1.0, t_o, t_o
    mu = (t_o + lam * t_m + t_p) / (lam + 2)
    d1 = (t_m - mu) * (t_p - t_o)
    d2 = mu - t_o
    d3 = t_p - mu
    if abs(d1) < 10**(-12) or abs(d2) < 10**(-12) or abs(d3) < 10**(-12):
        return 2.0, 2.0, t_o, t_p
    alpha = ((mu - t_o) * (2 * t_m - t_o - t_p)) / d1
    beta = alpha * d3 / d2
    return max(alpha, 1.0 + 0.000000001), max(beta, 1.0 + 0.000000001), t_o, t_p

def norm_cdf(x: float, mu: float, sigma: float) -> float:
    """Кумулятивная функция стандартного нормального распределения."""
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))

def monte_carlo_pert(works: List[Dict[str, Any]], T_target: float, N: int = 10000, seed: int = 42) -> Dict[str, Any]:
    _validate(works)
    if N < 100:
        raise PERTError("N должно быть ≥ 100.")
    
    order = topo_sort(works)
    by_id = {w['id']: w for w in works}
    rng = np.random.default_rng(seed)

    # параметры распредлений
    params = {}
    for w in works:
        a, b, lo, hi = _beta_params_modified(w)
        params[w['id']] = WorkStats(
            id=w['id'], t_e=(w['t_o'] + 4 * w['t_m'] + w['t_p']) / 6,
            var=((w['t_p'] - w['t_o']) / 6) ** 2, alpha=a, beta=b, lo=lo, hi=hi,
        )

    # жетерминированный критический путь (для классического)
    det_ES, det_EF, det_pred = {}, {}, {}
    for wid in order:
        w = by_id[wid]
        if w['preds']:
            best_p = max(w['preds'], key=lambda p: det_EF[p])
            det_ES[wid] = det_EF[best_p]
            det_pred[wid] = best_p
        else:
            det_ES[wid] = 0.0
            det_pred[wid] = None
        det_EF[wid] = det_ES[wid] + params[wid].t_e

    end_node = max(det_EF, key=det_EF.get)
    T_classic_mean = det_EF[end_node]
    
    cp = []
    curr = end_node
    while curr is not None:
        cp.append(curr)
        curr = det_pred[curr]
    cp.reverse()
    
    T_classic_var = sum(params[wid].var for wid in cp)
    T_classic_std = math.sqrt(T_classic_var)
    P_target_classic = norm_cdf(T_target, T_classic_mean, T_classic_std)

    # генерация выборок 
    samples = {}
    for wid, p in params.items():
        if p.hi <= p.lo + 1e-12:
            samples[wid] = np.full(N, p.lo)
        else:
            x = rng.beta(p.alpha, p.beta, size=N)
            samples[wid] = x * (p.hi - p.lo) + p.lo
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

    LS, LF = {}, {}
    for wid in reversed(order):
        if succ[wid]:
            LF[wid] = np.minimum.reduce([LS[s] for s in succ[wid]])
        else:
            LF[wid] = T.copy()
        LS[wid] = LF[wid] - samples[wid]

    for wid in order:
        slack = LS[wid] - ES[wid]
        params[wid].criticality = float(np.mean(slack < 1e-9))
        params[wid].slack_mean = float(np.mean(slack))
        s = samples[wid]
        if np.std(s) < 10**(-12) or np.std(T) < 10**(-12):
            params[wid].sensitivity = 0.0
        else:
            corr = np.corrcoef(s, T)[0, 1]
            params[wid].sensitivity = float(corr) if np.isfinite(corr) else 0.0

    P_target = float(np.mean(T <= T_target))
    over = T[T > T_target]
    expected_overrun = float(np.mean(over - T_target)) if len(over) else 0.0

    return {
        'mean': float(np.mean(T)),
        'std': float(np.std(T, ddof=1)) if N > 1 else 0.0,
        'T_det': float(T_classic_mean),
        'classic_mean': float(T_classic_mean),
        'classic_std': float(T_classic_std),
        'classic_prob': float(P_target_classic),
        'critical_path': cp,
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
    lo, hi = float(np.percentile(T, 1)), float(np.percentile(T, 99))
    counts, edges = np.histogram(T, bins=bins, range=(lo, hi))
    cum_counts = np.cumsum(counts)
    cum_prob = (cum_counts / cum_counts[-1]).tolist()
    return {'edges': edges.tolist(), 'counts': counts.tolist(), 'cum_prob': cum_prob}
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
        if not (float(to).is_integer() and float(tm).is_integer() and float(tp).is_integer()):
            raise PERTError(f"Работа {wid}: длительности (t_o, t_m, t_p) должны быть целыми числами.")
        
        to, tm, tp = int(to), int(tm), int(tp)
        w['t_o'], w['t_m'], w['t_p'] = to, tm, tp
        
        if not (to <= tm <= tp):
            raise PERTError(f"Работа {wid}: должно быть t_o ≤ t_m ≤ t_p")
        if to < 1:
            raise PERTError(f"Работа {wid}: минимальная длительность t_o должна быть ≥ 1 дня.")
            
    for w in works:
        for p in w['preds']:
            if p not in ids:
                raise PERTError(f"Работа {w['id']}: предшественник '{p}' не найден.")
            if p == w['id']:
                raise PERTError(f"Работа {w['id']} ссылается сама на себя.")