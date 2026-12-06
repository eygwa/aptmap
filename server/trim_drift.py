"""Consensus-based trimming of "freak drift" traces, before they go to aptgan.

Idea: real walkways get walked by several people, so a correctly placed point usually has other
traces passing near it. RoNIN's error grows with distance walked, so a trace that drifts badly
starts out agreeing with everyone (the door bundle) and then wanders off into space nobody else
walked. We cut each trace at the point where it leaves the consensus for good, and drop traces
that barely agree with anyone at all.

    support(i, point)  = how many OTHER traces pass within RADIUS_M of that point
    supported          = support >= MIN_OTHERS_FRAC of the other traces (at least 1)
    cut point          = earliest point after which < TAIL_FRAC of the remaining path is supported
                         (only if that tail is at least MIN_TAIL_M long)
    drop               = kept part shorter than MIN_KEEP_M, or < MIN_TRACE_FRAC supported overall

Rounds: a dropped trace no longer lends (false) support to the others, so this repeats until
nothing changes. Support always comes from the WHOLE of every not-dropped trace: counting only the
kept parts made trims cascade (each cut tail removed support from the rest until nothing was left).
Every trace, dropped or not, is re-judged each round, so a drop can be undone.

Everything is weighted by metres walked, so the inserted rest pauses (repeated positions) don't
count as lots of agreeing or disagreeing points.

Known limit: a part of the space that only ONE trace ever visited has no support by definition and
gets cut. Lower MIN_OTHERS_FRAC / raise RADIUS_M if real one-off areas are being lost.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from rasterize import RES, to_cells

RADIUS_M = 1.0          # another trace within this distance counts as agreeing
MIN_OTHERS_FRAC = 0.1   # this share of the other traces nearby -> point is supported (min 1)
TAIL_FRAC = 0.25      # cut where the rest of the trace is less than this supported
MIN_TAIL_M = 10.0     # don't cut off tails shorter than this (end-of-walk noise)
MIN_KEEP_M = 10.0     # drop a trace whose kept part is shorter than this
MIN_TRACE_FRAC = 0.3  # drop a trace whose kept part is less than this supported
MIN_TRACES = 8        # fewer traces than this: too sparse to call anything "consensus", don't trim
ROUNDS = 12            # max; stops as soon as nothing changes (27 traces settle in ~7)


def _canvas(traces, margin=RADIUS_M + 1):
    pts = np.concatenate(traces)
    lo = pts.min(axis=0) - margin
    hi = pts.max(axis=0) + margin
    W, H = np.ceil((hi - lo) / RES).astype(int)
    return lo, (int(H), int(W))


def _near_mask(tr, origin, shape, radius):
    """cells within `radius` m of the trace"""
    r, c, ok = to_cells(tr, origin, shape)
    hit = np.zeros(shape, bool)
    hit[r[ok], c[ok]] = True
    return distance_transform_edt(~hit) * RES <= radius


def point_support(traces, radius=RADIUS_M):
    """For each trace, (T,) count of OTHER traces within `radius` m of each of its points."""
    origin, shape = _canvas(traces)
    masks = [_near_mask(t, origin, shape, radius) for t in traces]
    total = np.sum(masks, axis=0, dtype=np.int32)
    out = []
    for t, m in zip(traces, masks):
        r, c, ok = to_cells(t, origin, shape)
        s = np.zeros(len(t), np.int32)
        s[ok] = total[r[ok], c[ok]] - m[r[ok], c[ok]]   # leave this trace out
        out.append(s)
    return out


def _step_m(tr):
    """metres walked on the step into each point (0 for the first point and during pauses)"""
    return np.concatenate([[0.0], np.hypot(*np.diff(tr, axis=0).T)])


def cut_index(tr, supported, tail_frac=TAIL_FRAC, min_tail_m=MIN_TAIL_M) -> int:
    """Number of points to keep: everything before the earliest point whose remaining path is
    < tail_frac supported (by metres walked), if that remaining path is >= min_tail_m long."""
    w = _step_m(tr)
    tail_len = np.cumsum(w[::-1])[::-1]                    # metres from point k to the end
    tail_sup = np.cumsum((w * supported)[::-1])[::-1]
    frac = np.divide(tail_sup, tail_len, out=np.ones_like(tail_len), where=tail_len > 0)
    bad = np.nonzero((frac < tail_frac) & (tail_len >= min_tail_m))[0]
    return int(bad[0]) if len(bad) else len(tr)


def min_others_for(n_traces: int, frac: float = MIN_OTHERS_FRAC) -> int:
    """other traces needed nearby for a point to count as supported"""
    return max(1, int(round(frac * (n_traces - 1))))


def trim_traces(traces, radius=RADIUS_M, min_others_frac=MIN_OTHERS_FRAC, rounds=ROUNDS,
                min_keep_m=MIN_KEEP_M, min_trace_frac=MIN_TRACE_FRAC):
    """Trim/drop drifted traces against the consensus of the others.

    Returns (kept, report):
        kept    list of trimmed (T', 2) arrays, in the original order, dropped ones left out
        report  one dict per input trace: index, status ("kept" / "trimmed" / "dropped"),
                kept_m, total_m, support (fraction of the kept path that is supported)
    """
    n = len(traces)
    if sum(len(t) > 1 for t in traces) < MIN_TRACES:
        kept = [t for t in traces if len(t) > 1]
        return kept, [{"index": i, "status": "kept" if len(t) > 1 else "dropped",
                       "kept_m": round(float(_step_m(t).sum()), 1) if len(t) > 1 else 0.0,
                       "total_m": round(float(_step_m(t).sum()), 1), "support": None}
                      for i, t in enumerate(traces)]
    keep_n = [len(t) for t in traces]
    alive = [len(t) > 1 for t in traces]
    frac_sup = [0.0] * n
    for _ in range(rounds):
        voters = [i for i in range(n) if alive[i]]
        if len(voters) < 2:
            break
        k_need = min_others_for(len(voters), min_others_frac)
        # one canvas/mask per trace, counts from the whole of every alive trace
        origin, shape = _canvas([traces[i] for i in range(n) if len(traces[i]) > 1])
        masks = {i: _near_mask(traces[i], origin, shape, radius) for i in range(n) if len(traces[i]) > 1}
        total = np.sum([masks[i] for i in voters], axis=0, dtype=np.int32)
        new_keep, new_alive = list(keep_n), list(alive)
        for i, t in enumerate(traces):
            if len(t) < 2:
                new_alive[i] = False
                continue
            r, c, ok = to_cells(t, origin, shape)
            others = np.zeros(len(t), np.int32)
            others[ok] = total[r[ok], c[ok]] - (masks[i][r[ok], c[ok]] if alive[i] else 0)
            supported = others >= k_need
            k = cut_index(t, supported)
            w = _step_m(t[:k])
            frac_sup[i] = float((w * supported[:k]).sum() / w.sum()) if w.sum() > 0 else 0.0
            new_keep[i] = k
            new_alive[i] = w.sum() >= min_keep_m and frac_sup[i] >= min_trace_frac
        if new_keep == keep_n and new_alive == alive:
            break
        keep_n, alive = new_keep, new_alive

    kept = [traces[i][:keep_n[i]] for i in range(n) if alive[i]]
    report = []
    for i, t in enumerate(traces):
        status = "dropped" if not alive[i] else ("trimmed" if keep_n[i] < len(t) else "kept")
        report.append({"index": i, "status": status,
                       "kept_m": round(float(_step_m(t[:keep_n[i]]).sum()), 1) if alive[i] else 0.0,
                       "total_m": round(float(_step_m(t).sum()), 1), "support": round(frac_sup[i], 2)})
    return kept, report
