"""Circle demand, entry opportunity, and coordinated deterrence."""
from dataclasses import replace

import numpy as np

from model_sensitivity import direct_cost_offsets, shares, solve_status_quo, solve_aps

LOCATIONS = np.arange(3) / 3
ENDS = np.arange(7) / 6
DIST = np.abs(ENDS[:, None] - LOCATIONS)
DIST = np.minimum(DIST, 1 - DIST)
EPS = 1e-9


def ties(fares, p):
    generalized = np.asarray(fares) + direct_cost_offsets(p)
    return float(np.ptp(generalized)) < p.b / 3 - EPS


def competitor_segments(fares, p, varied=2):
    """Lengths with endpoint willingness to pay for the varied service."""
    offsets = direct_cost_offsets(p)
    rivals = [i for i in range(3) if i != varied]
    costs = DIST * p.b + np.asarray(fares) + offsets
    first, second = rivals
    segments = []
    for k, (left, right) in enumerate(zip(costs, costs[1:])):
        gap_a, gap_b = left[first] - left[second], right[first] - right[second]
        fractions = [0., 1.]
        if gap_a * gap_b < -1e-18:
            fractions.insert(1, gap_a / (gap_a - gap_b))
        for lo, hi in zip(fractions, fractions[1:]):
            rival = first if gap_a + (lo + hi) / 2 * (gap_b - gap_a) <= 0 else second
            base = left[rival] - offsets[varied] - p.b * DIST[k, varied]
            slope = right[rival] - left[rival] - p.b * (DIST[k+1, varied] - DIST[k, varied])
            segments.append((base + lo*slope, base + hi*slope, (hi-lo)/6, rival))
    return segments


def share_at(fare, segments, varied=2, side=0):
    result = 0.
    for a, b, length, rival in segments:
        low, high = min(a, b), max(a, b)
        if high-low < EPS:
            if fare < low-EPS or (abs(fare-low) <= EPS and (side < 0 or (side == 0 and varied < rival))):
                result += length
        else:
            result += length * min(1., max(0., (high-fare)/(high-low)))
    return result


def best_gross(fares, p, varied=2):
    """Return profit supremum before fixed costs and the fare or left limit."""
    segments = competitor_segments(fares, p, varied)
    unit = (0., p.c_rh, p.c_sav)[varied]
    breaks = sorted({0., *(round(x, 12) for a, b, _, _ in segments for x in (a, b) if x > 0)})
    best = (0., max(breaks), "attained")
    for lo, hi in zip(breaks, breaks[1:]):
        s_lo = share_at(lo, segments, varied, +1)
        s_hi = share_at(hi, segments, varied, -1)
        slope = (s_hi-s_lo)/(hi-lo)
        candidates = [(lo, s_lo, "right limit"), (hi, s_hi, "left limit")]
        if slope < -EPS:
            fare = (lo+unit-s_lo/slope)/2
            if lo < fare < hi:
                candidates.append((fare, s_lo+slope*(fare-lo), "attained"))
        for fare, share, branch in candidates:
            value = p.Q*(fare-unit)*share
            if value > best[0]+EPS:
                realized = p.Q*(fare-unit)*share_at(fare, segments, varied)
                best = (value, fare, "attained" if abs(value-realized) < 1e-7 else branch)
    return best


def status_metrics(fares, p):
    d = fares + direct_cost_offsets(p)[:2]
    q = p.Q * np.array([np.clip(.5+(d[1]-d[0])/(2*p.b), 0, 1), 0.])
    q[1] = p.Q-q[0]
    pi = (fares-np.array([0.,p.c_rh]))*q - np.array([p.departures*p.c_cb_departure,0.])
    return q, pi


def entry_gross(incumbent_fares, p):
    return best_gross([*incumbent_fares,0.],p)


def bps(p):
    """Numerical maximum over fare differences, with exact entry at each trial.

    Incumbent fares cannot exceed the status quo. For a fixed difference,
    shares are fixed and combined incumbent profit increases with their sum.
    """
    caps = solve_status_quo(p)
    offsets = direct_cost_offsets(p)
    lower = max(p.c_rh-caps[0], -p.b+offsets[0]-offsets[1]+1e-8)
    upper = min(caps[1], p.b+offsets[0]-offsets[1]-1e-8)

    def candidate(delta):
        cb_share = .5+(delta+offsets[1]-offsets[0])/(2*p.b)
        lo = max(0., p.c_rh-delta, p.c_cb_departure*p.departures/(p.Q*cb_share))
        hi = min(caps[0],caps[1]-delta)
        if hi < lo or entry_gross((lo,lo+delta),p)[0] > p.I+1e-7:
            return None
        if entry_gross((hi,hi+delta),p)[0] > p.I:
            for _ in range(34):
                mid = (lo+hi)/2
                if entry_gross((mid,mid+delta),p)[0] > p.I:
                    hi = mid
                else:
                    lo = mid
            hi = lo
        fare = np.array([hi,hi+delta])
        q, pi = status_metrics(fare,p)
        return float(sum(pi)), fare, q, pi

    # In the interior deterrence branch the optimal difference is known.
    # Include it as well as a grid and refine every detected local maximum.
    analytical = (p.c_rh + offsets[0]-offsets[1])/2
    points = sorted(set(np.linspace(lower,upper,61)) | {float(np.clip(analytical,lower,upper))})
    values = [candidate(d) for d in points]
    result = None

    def record(c):
        nonlocal result
        if c is not None and (result is None or c[0]>result[0]):
            result=c

    for n, val in enumerate(values):
        record(val)
        if val is None:
            continue
        neighbor = [values[i] for i in (n-1,n+1) if 0<=i<len(values)]
        if any(x is not None and x[0] > val[0] for x in neighbor):
            continue
        l, r = points[max(0,n-1)], points[min(len(points)-1,n+1)]
        for _ in range(26):
            x, y = (2*l+r)/3, (l+2*r)/3
            a, b = candidate(x),candidate(y)
            record(a)
            record(b)
            if (a[0] if a else -np.inf) < (b[0] if b else -np.inf):
                l=x
            else:
                r=y
    known = candidate(analytical)
    if known is not None and result is not None and result[0]-known[0] < 1e-6:
        return known
    return result


def corridor(p):
    fares = solve_aps(p)
    offsets = direct_cost_offsets(p)
    intervals = []
    for varied in range(3):
        fixed = [j for j in range(3) if j != varied]
        generalized = fares + offsets
        lower = max(generalized[j]-p.b/3-offsets[varied] for j in fixed)
        upper = min(generalized[j]+p.b/3-offsets[varied] for j in fixed)
        bounds = [(lower,"geometry"),(upper,"geometry")]
        basis = fares.copy()
        basis[varied] = 0.
        s0 = shares(basis,p)
        slope = np.full(3,1/(2*p.b))
        slope[varied] = -1/p.b
        for j,(unit,fixed_cost) in enumerate(zip([0,p.c_rh,p.c_sav],[p.departures*p.c_cb_departure,0,p.I])):
            margin = np.polynomial.Polynomial([-unit,1]) if j==varied else np.polynomial.Polynomial([fares[j]-unit])
            poly = p.Q*margin*np.polynomial.Polynomial([s0[j],slope[j]])-fixed_cost
            for z in poly.roots():
                if abs(np.imag(z)) < EPS and lower < float(np.real(z)) < upper:
                    bounds.append((float(np.real(z)),["CB profit","RH profit","SAV profit"][j]))
        bounds.sort()
        lo, hi = next((a,b) for a,b in zip(bounds,bounds[1:]) if a[0] < fares[varied] < b[0])
        intervals.append((lo,hi))
    return intervals


def with_budget(params, budget):
    return replace(params, I=budget)
