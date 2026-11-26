from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class Params:
    Q: float = 450.0
    b: float = 8.0
    beta: float = 20.0
    T_cb: float = 45.0 / 60.0
    wait_cb: float = 5.0 / 60.0
    T_rh: float = 40.0 / 60.0
    wait_rh: float = 0.0
    T_sav: float = 38.0 / 60.0
    wait_sav: float = 0.0
    alpha_sav: float = 0.0
    c_cb_departure: float = 20.0
    departures: float = 9.0
    c_rh: float = 3.0
    c_sav: float = 2.0
    I: float = 505.24


def _solve_affine(func, n):
    z = np.zeros(n)
    f0 = np.asarray(func(z), dtype=float)
    jac = np.column_stack([np.asarray(func(np.eye(n)[j]), dtype=float) - f0 for j in range(n)])
    return np.linalg.solve(jac, -f0)


def direct_cost_offsets(par: Params):
    return np.array([
        par.beta * (par.T_cb + par.wait_cb),
        par.beta * (par.T_rh + par.wait_rh),
        par.beta * (par.T_sav + par.wait_sav) + par.alpha_sav,
    ])


def shares(prices, par: Params):
    d = np.asarray(prices, dtype=float) + direct_cost_offsets(par)
    b = par.b
    return np.array([
        1.0 / 3.0 + (d[1] + d[2] - 2.0 * d[0]) / (2.0 * b),
        1.0 / 3.0 + (d[0] + d[2] - 2.0 * d[1]) / (2.0 * b),
        1.0 / 3.0 + (d[0] + d[1] - 2.0 * d[2]) / (2.0 * b),
    ])


def profits(prices, par: Params):
    q = par.Q * shares(prices, par)
    return np.array([
        prices[0] * q[0] - par.c_cb_departure * par.departures,
        (prices[1] - par.c_rh) * q[1],
        (prices[2] - par.c_sav) * q[2] - par.I,
    ])


def sav_best_response(p1, p2, par: Params):
    k1, k2, k3 = direct_cost_offsets(par)
    return (p1 + p2 + 2.0 * par.c_sav + 2.0 * par.b / 3.0 + k1 + k2 - 2.0 * k3) / 4.0


def solve_aps(par: Params):
    def leader_focs(x):
        p1, p2 = x
        p3 = sav_best_response(p1, p2, par)
        s = shares([p1, p2, p3], par)
        return np.array([
            s[0] - 7.0 * p1 / (8.0 * par.b),
            s[1] - 7.0 * (p2 - par.c_rh) / (8.0 * par.b),
        ])
    p1, p2 = _solve_affine(leader_focs, 2)
    p3 = sav_best_response(p1, p2, par)
    return np.array([p1, p2, p3])


def solve_bertrand(par: Params):
    def focs(p):
        s = shares(p, par)
        return np.array([
            s[0] - p[0] / par.b,
            s[1] - (p[1] - par.c_rh) / par.b,
            s[2] - (p[2] - par.c_sav) / par.b,
        ])
    return _solve_affine(focs, 3)


def follower_prices(p3, par: Params):
    def focs(x):
        p = np.array([x[0], x[1], p3])
        s = shares(p, par)
        return np.array([
            s[0] - x[0] / par.b,
            s[1] - (x[1] - par.c_rh) / par.b,
        ])
    return _solve_affine(focs, 2)


def solve_sav_leader(par: Params):
    r0 = follower_prices(0.0, par)
    r1 = follower_prices(1.0, par)
    slope = r1 - r0

    def sav_profit(p3):
        p12 = r0 + slope * p3
        return profits([p12[0], p12[1], p3], par)[2]

    y0, y1, ym1 = sav_profit(0.0), sav_profit(1.0), sav_profit(-1.0)
    a = (y1 + ym1 - 2.0 * y0) / 2.0
    bcoef = (y1 - ym1) / 2.0
    p3 = -bcoef / (2.0 * a)
    p12 = r0 + slope * p3
    return np.array([p12[0], p12[1], p3])


def solve_status_quo(par: Params):
    k1 = par.beta * (par.T_cb + par.wait_cb)
    k2 = par.beta * (par.T_rh + par.wait_rh)
    def focs(x):
        p1, p2 = x
        xstar = 0.5 + (p2 - p1 + k2 - k1) / (2.0 * par.b)
        return np.array([
            xstar - p1 / (2.0 * par.b),
            (1.0 - xstar) - (p2 - par.c_rh) / (2.0 * par.b),
        ])
    return _solve_affine(focs, 2)


def outcome(prices, par: Params):
    p = np.asarray(prices, dtype=float)
    s = shares(p, par)
    return {
        "prices": [round(float(x), 3) for x in p],
        "demands": [round(float(x), 3) for x in par.Q * s],
        "shares_pct": [round(float(100.0 * x), 2) for x in s],
        "profits": [round(float(x), 3) for x in profits(p, par)],
    }


def all_outcomes(par: Params):
    return {
        "APS": outcome(solve_aps(par), par),
        "Bertrand": outcome(solve_bertrand(par), par),
        "SAV leader": outcome(solve_sav_leader(par), par),
    }


def make_scenarios():
    base = Params()
    scenarios = {"baseline": base}
    for beta in (10.0, 20.0, 30.0, 40.0):
        scenarios[f"beta_{beta:g}"] = Params(**{**asdict(base), "beta": beta})
    for b in (6.0, 8.0, 10.0, 12.0):
        scenarios[f"b_{b:g}"] = Params(**{**asdict(base), "b": b})
    for c in (1.0, 2.0, 3.0):
        scenarios[f"c_sav_{c:g}"] = Params(**{**asdict(base), "c_sav": c})
    for ts in (38.0, 40.0, 42.0, 45.0):
        scenarios[f"T_sav_{ts:g}min"] = Params(**{**asdict(base), "T_sav": ts / 60.0})
    for a in (0.0, 1.0, 2.0, 3.0):
        scenarios[f"alpha_{a:g}"] = Params(**{**asdict(base), "alpha_sav": a})
    for wr, ws in ((0.0, 0.0), (3.0, 3.0), (5.0, 5.0), (5.0, 8.0)):
        scenarios[f"wait_rh_{wr:g}_sav_{ws:g}min"] = Params(**{
            **asdict(base), "wait_rh": wr / 60.0, "wait_sav": ws / 60.0
        })
    return scenarios


def main():
    scenarios = make_scenarios()
    results = {name: {"params": asdict(par), "outcomes": all_outcomes(par)} for name, par in scenarios.items()}
    out = Path("paper_work/sensitivity_results.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["baseline"], indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
