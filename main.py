"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input), each a single
JSON line {"timestamps": [...], "values": [...]}, and writes one JSON line
{"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.

Method (all in log10 space, so the classifier is scale-invariant):
  1. Split off low "floor" readings logged while the sensor is inactive:
     the largest gap in the sorted log-values inside the lower 80%, accepted
     only when the two clusters' medians are far apart and the low cluster
     is sandwiched in time, or huge, or tiny in absolute terms.
  2. Apply insufficient-data rules A (fewer than 15 active readings) and
     B (active span under 14 days) on the active readings, glitches kept.
  3. Remove isolated one-reading glitches (both neighbours far away).
  4. Compare early baseline, late level and peak level (robust quantiles
     and rolling medians) to tell spike / step / rise / flat apart, then
     apply rule C (a short elevated tail at the very end) before falling
     back to no_change.  Onset is the first sustained departure from the
     early baseline (for a spike, the start of the elevated episode).
Only the Python standard library is used.  Everything is deterministic.
"""

import bisect
import json
import math
import os
import statistics

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _med(xs):
    return statistics.median(xs)


def _pct(xs, p):
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    k = (n - 1) * p
    f = int(k)
    c = min(f + 1, n - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _sigma(xs, centre):
    return max(0.02, 1.4826 * _med([abs(x - centre) for x in xs]))


def _floor_mask(times, lg):
    """True for readings that look like inactive floor readings."""
    n = len(lg)
    order = sorted(range(n), key=lambda i: lg[i])
    s = [lg[i] for i in order]
    cands = []
    for i in range(2, n):
        if i > 0.98 * n:
            break
        gap = s[i] - s[i - 1]
        if gap < 0.18:
            continue
        if _med(s[i:]) - _med(s[:i]) < 0.40:
            continue
        cands.append((gap, i))
    cands.sort(reverse=True)
    for _gap, i in cands:
        low = set(order[:i])
        lt = [times[j] for j in range(n) if j in low]
        ut = [times[j] for j in range(n) if j not in low]
        # Sandwiched: the upper cluster has readings on both sides of the
        # low cluster's middle, so the low readings are interleaved
        # inactive periods, not a separate regime at either end.  The
        # middle (not the extremes) is used: a single floor reading at
        # the final timestamp must not disqualify the split.
        sandwich = min(ut) < _med(lt) < max(ut)
        tiny = 10 ** _med([lg[j] for j in low]) <= 0.15
        ratio = _med(s[i:]) - _med(s[:i])
        # The upper cluster must hold a plausible active set: a lone glitch
        # or two must never be mistaken for the active readings, and a
        # pair of high outliers must not turn the whole baseline into
        # "floor".  (A genuinely tiny active set is still caught by the
        # tiny/ratio tests below, which do not need the sandwich.)
        if sandwich and len(ut) >= max(4, int(0.10 * n)):
            return [j not in low for j in range(n)]
        if ratio >= 0.90 and len(ut) >= 4:
            return [j not in low for j in range(n)]
        if tiny and len(ut) >= 3:
            return [j not in low for j in range(n)]
    return [True] * n


def _glitch_mask(lg):
    """True for isolated one-reading spikes/dips (both neighbours far away)."""
    n = len(lg)
    bad = [False] * n
    for i in range(1, n - 1):
        lo = min(lg[i - 1], lg[i + 1])
        hi = max(lg[i - 1], lg[i + 1])
        if lg[i] > hi + 0.35 or lg[i] < lo - 0.35:
            bad[i] = True
    return bad


def _rolling_med(lg, half=2):
    n = len(lg)
    return [_med(lg[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]


def _early_seg(times, lg):
    """Log values from the first fifth of the time span (min 6 readings)."""
    cut = times[0] + 0.20 * (times[-1] - times[0])
    seg = [lg[i] for i in range(len(lg)) if times[i] < cut]
    return seg if len(seg) >= 6 else lg[:6]


def _early_level(times, lg):
    """Baseline: 25th percentile of the first fifth of the time span.

    The low quantile (after trimming high outliers) sits at the baseline
    even when a restart transient lifts the window's median.
    """
    return _pct(_trimmed(_early_seg(times, lg)), 0.25)


def _early_med(times, lg):
    """Typical baseline level: trimmed median of the first fifth."""
    return _med(_trimmed(_early_seg(times, lg)))


def _late_level(times, lg):
    """End level: 25th percentile of the last 15% of the time span."""
    cut = times[-1] - 0.15 * (times[-1] - times[0])
    seg = [lg[i] for i in range(len(lg)) if times[i] > cut]
    if len(seg) < 6:
        seg = lg[-6:]
    return _pct(_trimmed(seg), 0.25)


def _trimmed(xs):
    """Values with high outliers removed (one-sided, for level estimates)."""
    if not xs:
        return xs
    m = _med(xs)
    sig = max(0.02, 1.4826 * _med([abs(x - m) for x in xs]))
    kept = [x for x in xs if x <= m + 2.5 * sig]
    return kept if kept else xs


def _tail_rule_c(active_t, clean_t, clean_y, base, sig):
    """Rule C: a clear upward departure only at the very end, 2-5 readings.

    Returns True when the tail is a short elevated run whose midpoint-to-end
    distance is under 7 days, and it is not a decaying restart transient
    nor a return to an earlier high regime.
    """
    n = len(clean_y)
    delta = max(0.15, 2.5 * sig)
    for k in range(5, 1, -1):
        if n - k < 6:
            continue
        pre = clean_y[:n - k]
        level = _med(pre)
        tail = clean_y[n - k:]
        # The tail as a whole must be elevated; one noisy low reading
        # must not kill it, and the median must clear the noise bar.
        if _med(tail) <= level + delta:
            continue
        if sum(1 for y in tail if y > level + 0.15) < k - 1:
            continue
        if clean_y[n - k - 1] > level + delta:
            continue  # departure actually started earlier; try shorter k
        t_first = clean_t[n - k]
        j = bisect.bisect_left(active_t, t_first) - 1
        if j < 0:
            continue
        mid = 0.5 * (active_t[j] + t_first)
        if active_t[-1] - mid >= 7.0:
            continue
        # A decaying restart transient slopes down fast; a noisy flat
        # tail only wobbles.  Slope over the tail, in dex per day.
        tt = clean_t[n - k:]
        mt = sum(tt) / len(tt)
        my = sum(tail) / len(tail)
        den = sum((x - mt) ** 2 for x in tt)
        slope = (sum((x - mt) * (y - my) for x, y in zip(tt, tail)) / den
                 if den > 0 else 0.0)
        if slope < -0.06:
            continue  # decaying transient, not a departure
        tail_med = _med(tail)
        for w in range(0, n - k - 7, 4):
            seg = clean_y[w:w + 8]
            if clean_t[w + 7] - clean_t[w] >= 5.0 and abs(_med(seg) - tail_med) < 0.08:
                break  # this level existed earlier: a return, not C
        else:
            return True
    return False


def _spike_onset(clean_t, sm, th, pk):
    """First crossing of the departure threshold before the peak."""
    i = pk
    while i > 0 and sm[i - 1] > th:
        i -= 1
    return clean_t[i]


def _step_onset(clean_t, clean_y, sm, th):
    """First departure that stays elevated over the next twenty days."""
    n = len(clean_y)
    for i in range(n):
        if sm[i] <= th:
            continue
        t0 = clean_t[i]
        a = bisect.bisect_left(clean_t, t0, i, n)
        b = bisect.bisect_left(clean_t, t0 + 10.0, a, n)
        c = bisect.bisect_left(clean_t, t0 + 20.0, b, n)
        win1 = clean_y[a:b]
        win2 = clean_y[b:c]
        if win1 and win2 and _med(win1) > th and _med(win2) > th:
            return clean_t[i]
        if win1 and not win2 and _med(win1) > th and clean_t[-1] - t0 < 20.0:
            return clean_t[i]
    for i in range(n):
        if sm[i] > th:
            return clean_t[i]
    return clean_t[-1]


def _earlier_regime(clean_t, clean_y, onset, base, late, total):
    """True when the late level already held for 10+ days long before the
    onset, with the level dropping back to baseline in between: a return
    to an earlier regime, not a fresh change.  A brief transient or a
    slow drift toward the plateau does not count: the window's level must
    match the late level within a fraction of the total change."""
    n = len(clean_t)
    tol = max(0.03, 0.4 * total)
    j = 0
    last_start = None
    while j < n and clean_t[j] < onset - 10.0:
        if last_start is not None and clean_t[j] - last_start < 2.0:
            j += 1
            continue
        last_start = clean_t[j]
        k = bisect.bisect_left(clean_t, clean_t[j] + 10.0, j, n)
        if k - j >= 6 and abs(_med(_trimmed(clean_y[j:k])) - late) < tol:
            m0 = bisect.bisect_right(clean_t, clean_t[k - 1], k, n)
            m1 = bisect.bisect_left(clean_t, onset - 5.0, m0, n)
            mid = clean_y[m0:m1]
            if mid and _med(mid) < base + 0.10:
                return True
        j += 1
    return False


def _kink_onset(clean_t, clean_y, base, tx):
    """Flat-then-linear kink: where a slow rise really starts.

    Fits binned medians with a flat level up to the kink and a free
    rising line after it.  The flat level is the 75th percentile of the
    pre-kink bins, not their median: a baseline with two recurring
    operating levels has its median between them, and the higher level
    would otherwise look like a departure and drag the kink early.
    Bins below the flat level cost nothing, so a pre-onset dip cannot
    pull the kink early either.  Returns None when no kink fits.
    """
    n = len(clean_y)
    span = clean_t[-1] - clean_t[0]
    nb = max(8, min(25, int(span // 4.0) + 1))
    bins = []
    for b in range(nb):
        lo = clean_t[0] + span * b / nb
        hi = clean_t[0] + span * (b + 1) / nb
        seg = [clean_y[i] for i in range(n)
               if lo <= clean_t[i] < hi or (b == nb - 1 and clean_t[i] == hi)]
        segt = [clean_t[i] for i in range(n)
                if lo <= clean_t[i] < hi or (b == nb - 1 and clean_t[i] == hi)]
        if seg:
            bins.append((sum(segt) / len(segt), _med(seg), len(seg)))
    best = None
    scored = []
    for ki in range(2, len(bins) - 1):
        if bins[ki][0] < tx - 25.0:
            continue
        k = bins[ki][0]
        pre = bins[:ki]
        post = bins[ki:]
        c = _pct([y for _, y, _ in pre], 0.75)
        sw = sum(w for _, _, w in post)
        st = sum(w * t for t, _, w in post)
        sy = sum(w * y for _, y, w in post)
        stt = sum(w * t * t for t, _, w in post)
        sty = sum(w * t * y for t, y, w in post)
        den = sw * stt - st * st
        if den <= 0:
            continue
        b = (sw * sty - st * sy) / den
        a = (sy - b * st) / sw
        if b <= 0.0:
            continue
        loss = 0.0
        for t, y, w in pre:
            if y > c:
                loss += w * (y - c) ** 2
        for t, y, w in post:
            loss += w * (y - (a + b * t)) ** 2
        scored.append((loss, k, b))
    if not scored:
        return None
    # The loss falls as the kink moves later (fewer post-kink bins to fit),
    # so the argmin is biased late for a linear rise: take the earliest
    # kink whose loss is within a quarter of the best.
    floor_loss = min(s[0] for s in scored)
    for loss, k, s in scored:
        if loss <= floor_loss * 1.25:
            return k, s
    return None


def _refine_rise_onset(clean_t, clean_y, sm, base, th, b75, tx):
    """Pull a slow rise's onset back from its late level-crossing.

    The crossing lags the true kink by roughly (threshold - onset level)
    / slope.  When that lag is small the crossing is already right and is
    kept; when it is large, a flat-then-linear kink fit is used instead,
    accepted only if the level rises promptly after the kink (a pre-onset
    dip recovers flat, so it cannot pass) and the kink's line reaches the
    threshold within a fortnight of the crossing.
    """
    n = len(clean_t)
    pts = [(clean_t[i], sm[i]) for i in range(n)
           if tx - 10.0 <= clean_t[i] <= tx + 15.0]
    if len(pts) < 3:
        return tx
    mt = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mt) ** 2 for p in pts)
    slope = sum((p[0] - mt) * (p[1] - my) for p in pts) / den if den > 0 else 0.0
    if slope <= 0.002:
        return tx
    if (th - b75) / slope < 2.5:
        return tx
    got = _kink_onset(clean_t, clean_y, base, tx)
    if got is None:
        return tx
    k, ks = got
    if not (tx - 25.0 <= k <= tx - 2.0):
        return tx
    early = [(clean_t[i], sm[i]) for i in range(n)
             if k <= clean_t[i] <= k + 12.0]
    if len(early) >= 4:
        emt = sum(p[0] for p in early) / len(early)
        emy = sum(p[1] for p in early) / len(early)
        eden = sum((p[0] - emt) ** 2 for p in early)
        eslope = (sum((p[0] - emt) * (p[1] - emy) for p in early) / eden
                  if eden > 0 else 0.0)
        if eslope <= 0.35 * ks:
            return tx
    if abs(k + (th - base) / ks - tx) > 15.0:
        return tx
    return k


def _rise_or_step(clean_t, clean_y, onset, base, late):
    """Step if the post-onset level plateaus, rise if it keeps climbing."""
    start = next(i for i in range(len(clean_t)) if clean_t[i] >= onset)
    post = clean_y[start:]
    m = len(post)
    if m < 8:
        return "step_stable"
    qs = []
    for b in range(4):
        seg = post[b * m // 4:(b + 1) * m // 4]
        qs.append(_med(seg) if seg else qs[-1])
    total = late - base
    if qs[3] - qs[0] > 0.45 * total:
        return "sustained_rise"
    if qs[3] - qs[2] > max(0.04, 0.12 * total):
        return "sustained_rise"
    return "step_stable"


def classify(times, values):
    """Return (label, onset_time or None) for one series."""
    lg = [math.log10(v) for v in values]
    keep = _floor_mask(times, lg)
    at = [times[i] for i in range(len(times)) if keep[i]]
    ay = [lg[i] for i in range(len(times)) if keep[i]]
    n = len(at)
    if n < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    bad = _glitch_mask(ay)
    ct = [at[i] for i in range(n) if not bad[i]]
    cy = [ay[i] for i in range(n) if not bad[i]]
    nc = len(ct)
    if nc < 15:  # de-glitching removed too much; fall back to unfiltered
        ct, cy, nc = at, ay, n
    base = _early_level(ct, cy)
    late = _late_level(ct, cy)
    # Baseline noise and upper edge from the first 40% of readings, with
    # high outliers trimmed off: an early onset puts post-change readings
    # in that window, and a restart transient lifts it too, and both
    # would inflate the departure threshold and hide a real step.
    kE = max(6, int(0.40 * nc))
    early = _trimmed(cy[:kE])
    sig = _sigma(early, _med(early))
    # Departure threshold: just above the baseline's upper edge, so a
    # noisy or two-level baseline does not trip it early.
    b75 = _pct(early, 0.75)
    th = b75 + max(0.8 * sig, 0.05)
    bmed = _early_med(ct, cy)
    sm = _rolling_med(cy)
    sm3 = _rolling_med(cy, 1)
    # The peak is searched over the interior only: the first/last readings
    # are never de-glitched, so an edge outlier must not become the peak.
    peak = max(sm3[3:nc - 3]) if nc > 7 else max(sm3)
    total = late - base

    # Spike: a peak well above both the typical baseline and the late
    # level, with the late level recovered most of the way back down, and
    # the elevation a single bounded episode with baseline on both sides.
    # The peak must clear the noise: a flat series with heavy noise can
    # cluster a few readings 0.15 dex up by chance.
    # (Recurring operating levels fail the before/after checks, and a step
    # with an overshoot fails the after check: its level stays high.)
    if (peak - bmed > max(0.20, 2.5 * sig)
            and peak - max(bmed, late) > 0.15
            and (late - bmed) < 0.6 * (peak - bmed)):
        pk = sm3.index(peak, 3) if nc > 7 else sm3.index(peak)
        # Episode boundary: a third of the way from baseline to peak, so
        # a spike that recovers only part-way still ends, while a noise
        # bump well below the peak does not join the episode.  The
        # 3-reading median is used: the 5-reading median dilutes a short
        # spike to a single reading.
        edge = bmed + 0.35 * (peak - bmed)
        lo = pk
        run = 0
        while lo > 0:
            if sm3[lo - 1] > edge:
                lo -= 1
                run = 0
            elif run < 2:
                lo -= 1
                run += 1
            else:
                break
        lo += run
        hi = pk
        run = 0
        while hi < nc - 1:
            if sm3[hi + 1] > edge:
                hi += 1
                run = 0
            elif run < 2:
                hi += 1
                run += 1
            else:
                break
        hi -= run
        ep = [cy[j] for j in range(lo, hi + 1)]
        dense = sum(1 for y in ep if y > bmed + 0.15) / max(1, len(ep))
        # A genuine spike is one bounded episode: recurring operating
        # levels scatter elevated readings all through the series, so
        # most readings far from the episode are elevated there.  Only
        # readings well away from the episode count: the bump's own
        # shoulders and a noisy baseline sit close to it.
        outside = [cy[j] for j in range(nc)
                   if ct[j] < ct[lo] - 10.0 or ct[j] > ct[hi] + 10.0]
        outside_high = (sum(1 for y in outside if y > bmed + 0.15)
                        / max(1, len(outside)))
        # The level just before/after the episode must sit at the
        # baseline; the 25th percentile is used so a brief noise bump
        # right beside the spike does not disqualify it.
        before_ok = lo > 2 and abs(_pct(cy[max(0, lo - 5):lo], 0.25) - bmed) < 0.12
        after_ok = hi < nc - 2 and abs(_pct(cy[hi + 1:hi + 6], 0.25) - bmed) < 0.15
        if (hi - lo + 1 >= 4 and ct[hi] - ct[lo] >= 2.0 and dense >= 0.6
                and outside_high < 0.25
                and _pct(sm3[lo:hi + 1], 0.75) > bmed + 0.20 and before_ok and after_ok):
            return "spike_recovery", _spike_onset(ct, sm3, th, pk)

    # A real step/rise: late level clearly above the early baseline.
    se = sig * math.sqrt(1.0 / kE + 1.0 / max(6, int(0.25 * nc)))
    if total > max(0.08, 3.5 * se):
        onset = _step_onset(ct, cy, sm, th)
        # A slow rise's level-crossing lags its true start by days, which
        # can shrink the post-onset group below the confirmation minimum
        # and make the rise look like a plateau.  Try the kink refinement
        # before confirming: accept it only when the level is still
        # climbing late in the post-onset period (a ramp step reaches its
        # plateau early and fails that test).
        refined = _refine_rise_onset(ct, cy, sm, base, th, b75, onset)
        if refined < onset - 2.0:
            span = ct[-1] - refined
            early_q = [cy[j] for j in range(nc)
                       if refined <= ct[j] < refined + 0.25 * span]
            late_q = [cy[j] for j in range(nc)
                      if ct[j] > ct[-1] - 0.25 * span]
            if (early_q and late_q
                    and _med(late_q) - _med(early_q) > 0.15 * total):
                onset = refined
        pre = [ct[j] for j in range(nc) if ct[j] < onset]
        post = [ct[j] for j in range(nc) if ct[j] >= onset]
        confirmed = (
            len(pre) >= 6
            and len(pre) > 1
            and pre[-1] - pre[0] >= 10.0
            and len(post) >= 7
            and len(post) > 1
            and post[-1] - post[0] >= 14.0
        )
        # The high level already held long before the onset, with a drop
        # back to baseline in between: a return to an earlier regime.
        if _earlier_regime(ct, cy, onset, base, late, total):
            return "no_change", None
        # Recurring operating levels: highs scattered through the early part
        # (a brief transient cluster does not count: its highs are bunched).
        cut = ct[0] + 0.12 * (ct[-1] - ct[0])
        early = [(ct[j], cy[j]) for j in range(nc) if ct[j] < cut]
        if len(early) >= 6:
            hi_t = [tt for tt, y in early if y > base + 0.5 * total]
            hi_frac = len(hi_t) / len(early)
            if (hi_frac > 0.30 and len(hi_t) >= 4
                    and hi_t[-1] - hi_t[0] >= 0.4 * (cut - ct[0])):
                return "no_change", None
        if not confirmed:
            if _tail_rule_c(at, ct, cy, base, sig):
                return "insufficient_data", None
            if total <= 0.25:
                return "no_change", None
        label = _rise_or_step(ct, cy, onset, base, late)
        return label, onset

    if _tail_rule_c(at, ct, cy, base, sig):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                case = json.loads(fh.read())
            label, onset = classify(case["timestamps"], case["values"])
        except Exception:
            label, onset = "no_change", None
        if onset is not None:
            onset = round(float(onset), 4)
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
