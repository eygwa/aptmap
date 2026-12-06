"""Consensus-based trimming of "freak drift" traces, before they go to aptgan.

Idea: real walkways get walked by several people, so a correctly placed point usually has other
traces passing near it. RoNIN's error grows with distance walked, so a trace that drifts badly
starts out agreeing with everyone (the door bundle) and then wanders off into space nobody else
walked. We cut each trace at the point where it leaves the consensus for good, and drop traces
that barely agree with anyone at all.

    support(i, point)  = how many OTHER traces pass within RADIUS_M of that point
    supported          = support >= MIN_OTHERS
    cut point          = earliest point after which < TAIL_FRAC of the remaining path is supported
                         (only if that tail is at least MIN_TAIL_M long)
    drop               = kept part shorter than MIN_KEEP_M, or < MIN_TRACE_FRAC supported overall

Rounds: trimming a freak trace also removes its (false) support for others, so this repeats a
few times on the trimmed set until nothing changes.

Everything is weighted by metres walked, so the inserted rest pauses (repeated positions) don't
count as lots of agreeing or disagreeing points.

Known limit: a part of the space that only ONE trace ever visited has no support by definition and
gets cut. Lower MIN_OTHERS / raise RADIUS_M if real one-off areas are being lost.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from rasterize import RES, to_cells

RADIUS_M = 2.0        # another trace within this distance counts as agreeing
MIN_OTHERS = 2        # this many other traces nearby -> point is supported
TAIL_FRAC = 0.25      # cut where the rest of the trace is less than this supported
MIN_TAIL_M = 10.0     # don't cut off tails shorter than this (end-of-walk noise)
MIN_KEEP_M = 10.0     # drop a trace whose kept part is shorter than this
MIN_TRACE_FRAC = 0.3  # drop a trace whose kept part is less than this supported
ROUNDS = 4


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


def trim_traces(traces, radius=RADIUS_M, min_others=MIN_OTHERS, rounds=ROUNDS,
                min_keep_m=MIN_KEEP_M, min_trace_frac=MIN_TRACE_FRAC):
    """Trim/drop drifted traces against the consensus of the others.

    Returns (kept, report):
        kept    list of trimmed (T', 2) arrays, in the original order, dropped ones left out
        report  one dict per input trace: index, kept_m, total_m, support (fraction of kept path
                with >= min_others other traces nearby), status ("kept" / "trimmed" / "dropped")
    """
    keep_n = [len(t) for t in traces]          # points kept per trace
    alive = [len(t) > 1 for t in traces]
    for _ in range(rounds):
        idx = [i for i in range(len(traces)) if alive[i]]
        if len(idx) < min_others + 1:
            break
        cur = [traces[i][:keep_n[i]] for i in idx]
        sup = point_support(cur, radius)
        changed = False
        for i, t, s in zip(idx, cur, sup):
            # cut relative to the FULL original trace, so a tail cut in an early round can come back
            # if the traces that disagreed with it got trimmed later
            full = traces[i]
            s_full = np.concatenate([s >= min_others, np.zeros(len(full) - len(t), bool)])
            k = cut_index(full, s_full)
            w = _step_m(full[:k])
            frac = (w * s_full[:k]).sum() / w.sum() if w.sum() > 0 else 0.0
            ok = w.sum() >= min_keep_m and frac >= min_trace_frac
            if k != keep_n[i] or ok != alive[i]:
                changed = True
            keep_n[i], alive[i] = k, ok
        if not changed:
            break

    # final support numbers on the result
    idx = [i for i in range(len(traces)) if alive[i]]
    kept = [traces[i][:keep_n[i]] for i in idx]
    sup = dict(zip(idx, point_support(kept, radius))) if len(kept) > 1 else {}
    report = []
    for i, t in enumerate(traces):
        total = _step_m(t).sum()
        w = _step_m(t[:keep_n[i]])
        frac = float((w * (sup[i] >= min_others)).sum() / w.sum()) if i in sup and w.sum() > 0 else 0.0
        status = "dropped" if not alive[i] else ("trimmed" if keep_n[i] < len(t) else "kept")
        report.append({"index": i, "status": status, "kept_m": round(float(w.sum()), 1),
                       "total_m": round(float(total), 1), "support": round(frac, 2)})
    return kept, report
