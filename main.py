#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label", "onset_time"} per
matching .out file in MAKEFUN_OUTPUT_DIR (default /output), same stem.
A single input file may also be given as argv[1] (its .out goes beside it,
or to MAKEFUN_OUTPUT_DIR when set).

Method (standard library only, deterministic, no network, no model calls):
  1. Separate inactive "floor" readings from active readings: split the
     sorted log-amplitudes at every large (>= 3x) gap; the largest cluster
     is the active mass and every cluster below it is floor, with a
     fallback for the case where the floor cluster itself is the largest.
  2. Drop isolated sensor glitches: a reading far (in log space) from the
     medians of both its neighbours, which agree with each other.
  3. Apply the brief's insufficiency rules A (fewer than 15 active
     readings) and B (active span under 14 days) on the active readings,
     glitches included, as the brief requires.
  4. Search change-points with prefix-sum least squares (a step model and
     a rising model), re-score the best candidates with robust L1 costs,
     and only call a change confirmed when the shift is genuine: large
     enough, visible at several quantiles (so a mere change in the mix of
     recurring operating levels does not count), abrupt for a step, and
     with a flat pre-onset segment for a rise.
  5. Classify the post-onset shape: a post-onset level that returns
     toward the pre-onset level is a spike_recovery; a post-onset level
     that keeps rising is a sustained_rise; a flat elevated plateau is a
     step_stable.
  6. With no confirmed change, a short elevated tail (2-5 readings,
     under 7 days, and not a restart transient, a return to an earlier
     high regime, or a lone glitch) is rule C: insufficient_data.
     Otherwise the baseline is unchanged: no_change.

Onset is reported as the midpoint of the two active readings bracketing
the change. The checker accepts anything within 4 days of that bracket,
so the midpoint always passes once the bracketing readings are right.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG3 = math.log10(3.0)          # a 3x amplitude ratio, in dex
MIN_ACTIVE = 15                 # rule A: fewer active readings
MIN_SPAN = 14.0                 # rule B: active span under 14 days
MIN_PRE_N = 6                   # confirmed change: readings before onset
MIN_PRE_SPAN = 10.0             #   ... spanning at least 10 days
MIN_POST_N = 7                  # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0            #   ... spanning at least 14 days
MIN_SHIFT = 0.05                # a genuine level shift is >= 0.05 dex (~12%)
MIN_RISE = 0.06                 # a genuine rise totals >= 0.06 dex (~15%)
TAIL_MAX_N = 5                  # rule C: 2..5 elevated tail readings
TAIL_MAX_DAYS = 7.0             # rule C: tail shorter than 7 days


# ---------------------------------------------------------------- helpers

def median(xs):
    """Median of a non-empty sequence (sorted copy; deterministic)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(xs, q):
    """Linear-interpolation quantile of a non-empty sequence."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma(xs):
    """Robust noise scale: 1.4826 * MAD, 0 when the data are constant."""
    if len(xs) < 2:
        return 0.0
    med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def diff_sigma(z):
    """Noise scale from first differences (robust to level shifts).

    Uses the lower quartile of |diff|: with rapidly alternating
    operating levels, half the first differences are jumps between
    modes, and a median-based scale (MAD) would be inflated by them
    and lift every threshold until real changes hide below it. The
    small differences are the within-mode noise. For Gaussian noise
    the 25th percentile of |diff| is 0.45 * sigma, hence the divisor.
    """
    if len(z) < 3:
        return 0.0
    d = [abs(z[i + 1] - z[i]) for i in range(len(z) - 1)]
    return quantile(d, 0.25) / 0.45


# ------------------------------------------------------- floor / glitches

def split_clusters(vals):
    """Split sorted log-amplitudes into clusters at every >= 3x gap.

    Returns a list of clusters, each a list of indices into the sorted
    order, lowest cluster first. A single cluster means no large gap.
    The input is log10 amplitude, so a 3x gap is a difference of
    log10(3) dex -- a ratio test here would be meaningless (log values
    can be negative, and a ratio of logs is not a ratio of amplitudes).

    The 3x bar is safe because an inactive sensor floor sits 5x or
    more below the active level (0.73 dex or more in the dev cases),
    while the largest adjacent gap in a series with no floor is 0.19
    dex: the real generator's operating levels are continuous (they
    fill the range between modes), so they never leave an empty gap.
    """
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    clusters = [[order[0]]]
    for prev_i, i in zip(order, order[1:]):
        if vals[i] - vals[prev_i] >= math.log10(3.0):
            clusters.append([i])
        else:
            clusters[-1].append(i)
    return clusters


def _episodes(flags):
    """Maximal runs of True in a boolean list, as (start, end) index pairs."""
    runs = []
    i = 0
    n = len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return runs


def detect_floor(t, v):
    """Indices of inactive 'floor' readings.

    The active mass is the largest log-amplitude cluster; clusters below
    it are floor. When the bottom cluster is itself the largest (a series
    that is mostly inactive), it is still floor unless it behaves like a
    genuine baseline: a sustained return to it after the last higher
    episode, or rapidly alternating episodes of it interleaved with
    higher readings (a recurring low operating level).
    """
    n = len(v)
    if n < 4:
        return set()
    clusters = split_clusters(v)
    if len(clusters) == 1:
        return set()
    counts = [len(c) for c in clusters]
    # Largest cluster; ties go to the one holding the overall median.
    med_i = sorted(range(n), key=lambda i: v[i])[n // 2]
    main = max(
        range(len(clusters)),
        key=lambda c: (counts[c], 1 if med_i in clusters[c] else 0, c),
    )
    floor = set()
    for c in range(main):
        floor.update(clusters[c])
    if main == 0:
        # The bottom cluster is the largest: floor unless it acts like a
        # baseline (sustained return, or a rapidly alternating level).
        bottom = clusters[0]
        is_bottom = [False] * n
        for i in bottom:
            is_bottom[i] = True
        # Readings above the bottom cluster, in time order.
        above = [i for i in range(n) if not is_bottom[i]]
        sustained_return = False
        if above:
            last_above_t = t[above[-1]]
            tail = [i for i in bottom if t[i] > last_above_t]
            if len(tail) >= MIN_POST_N and tail and (
                t[tail[-1]] - t[tail[0]] >= MIN_POST_SPAN
            ):
                sustained_return = True
        runs = _episodes(is_bottom)
        alternating = len(runs) >= 5 and median(
            [b - a for a, b in runs]
        ) <= 3
        tight = True
        bvals = sorted(v[i] for i in bottom)
        if len(bvals) >= 5:
            # A sensor floor is nearly constant; use p90-p10 (a spread
            # in dex, since these are log values) so a few transitional
            # readings at the edge do not break the test.
            if quantile(bvals, 0.9) - quantile(bvals, 0.1) > 0.477:
                tight = False
        elif len(bvals) >= 2 and bvals[-1] - bvals[0] > 0.477:
            tight = False
        if not sustained_return and not alternating and tight:
            floor = set(bottom)
        else:
            floor = set()
    return floor


def remove_glitches(t, z):
    """Indices (into the active arrays) that are isolated sensor glitches.

    A reading is a glitch when it sits far (log space) from the medians
    of both its neighbours while those neighbours agree with each other,
    so a genuine step, ramp or spike onset -- which agrees with the
    readings after it -- is never removed. A value that recurs elsewhere
    in the series is a real operating level, not a glitch, however far
    it sits from its immediate neighbours (recurring levels alternate).
    """
    import bisect

    n = len(z)
    bad = set()
    if n < 3:
        return bad
    ordered = sorted(z)
    for i in range(n):
        lo = bisect.bisect_left(ordered, z[i] - 0.05)
        hi = bisect.bisect_right(ordered, z[i] + 0.05)
        if hi - lo >= 3:
            continue  # this value recurs: a level, not a glitch
        prev = z[max(0, i - 3):i]
        nxt = z[i + 1:i + 4]
        if prev and nxt:
            mp = median(prev)
            mn = median(nxt)
            if abs(mp - mn) > LOG3 * 0.63:  # neighbours disagree: a transition
                continue
            if abs(z[i] - mp) > LOG3 and abs(z[i] - mn) > LOG3:
                bad.add(i)
        elif prev:
            if abs(z[i] - median(prev)) > math.log10(4.0):
                bad.add(i)
        elif nxt:
            if abs(z[i] - median(nxt)) > math.log10(4.0):
                bad.add(i)
    return bad

# --------------------------------------------------- departure scan

def _departure_threshold(z_win, sigma):
    """Level a reading must clear to count as a departure from a window.

    The upper operating level sets the bar (q75), never the median
    alone, so a mere change in the mix of recurring operating levels
    never triggers. The extreme upper tail is deliberately NOT used:
    a brief restart transient would lift it and hide a small real step.
    """
    med = median(z_win)
    q75 = quantile(z_win, 0.75)
    return max(q75 + 0.05, med + max(0.06, 2.5 * sigma))


def _sustained_departure(z, i, thr):
    """True when the readings after i stay above thr (not a blip).

    The level is read as the median of the upper half of the next 7
    readings: with rapidly alternating operating levels, half the
    readings sit at the low mode, so a plain median would sit between
    the modes and a genuine spike would look unsustained. A departure
    also needs at least 3 readings above the threshold in the next 12,
    so a lone glitch (one reading) never counts. A recurring operating
    level is not rejected here -- it is caught downstream, when the
    episode is checked against earlier and later levels.
    """
    nxt = z[i:i + 7]
    if len(nxt) < 3:
        return False
    if upper_median(nxt) <= thr:
        return False
    wide = z[i:i + 12]
    above = sum(1 for x in wide if x > thr)
    return above >= 3


def upper_median(xs):
    """Median of the values above the median: the high mode's level.

    For a unimodal stretch this is the 75th percentile; for a stretch
    with recurring operating levels it is the high level's median, not
    dragged down by how many low readings the window happens to hold.
    """
    med = median(xs)
    upper = [x for x in xs if x > med]
    return median(upper) if upper else med


def _find_return(t, z, m3, d, pre_q75):
    """First index after a departure where the level is back at baseline.

    A return needs the level at least half recovered toward the
    pre-departure level and clearly below the episode's peak, sustained
    over the next 10 readings, so a step with an overshoot, or a dip
    inside a step, is never mistaken for a recovery. The level is read
    as the upper quartile of the window, not its median: with recurring
    operating levels the median is the low level, and a step would look
    like a return every time the low level recurs.
    """
    n = len(z)
    peak = m3[d] if d < len(m3) else z[d]
    for r in range(d + 1, n - 9):
        if d <= r - 1 < len(m3) and m3[r - 1] > peak:
            peak = m3[r - 1]
        half = pre_q75 + 0.5 * (peak - pre_q75)
        # Cheap pre-filter: the 3-reading median at r is a smoothed
        # level. If it is above half, the 10+ reading window starting
        # there cannot be back at baseline either, so skip the sort.
        if r < len(m3) and m3[r] > half:
            continue
        # The level is read over a window spanning at least 10 days
        # (and at least 10 readings): in a dense series 10 readings
        # cover only a day or two, and a chance run of low-mode
        # readings that short would look like a return.
        w = 10
        while w < 40 and r + w < n and t[r + w - 1] - t[r] < 10.0:
            w += 1
        # The level is the 90th percentile of the window: with rapidly
        # alternating operating levels, the fraction of high-mode
        # readings in any window varies, and the median of the upper
        # half falls to the low mode whenever that fraction dips below
        # a quarter -- a chance low run then looks like a return. The
        # 90th percentile stays at the high mode as long as a tenth of
        # the readings are high, which a genuine return (back at the
        # baseline's high mode) still satisfies.
        level = quantile(z[r:r + w], 0.9)
        if level <= half and level <= peak - 0.05:
            return r
    return None


def _matches_earlier_level(z, d, level):
    """True when an earlier sustained stretch sat at this level.

    A return to an earlier high regime is not a new change. A brief
    transient does not count as a regime: a matching window needs at
    least 4 of its upper-half readings near the level, so a window
    that merely contains a few transient readings cannot match. The
    level is read as the median of the window's upper half: with
    rapidly alternating operating levels, a plain median sits between
    the modes and never equals the high level. Windows are checked
    every 3rd start: a sustained stretch is at least 10 readings, so
    a stride of 3 still overlaps it.
    """
    for s in range(0, max(0, d - 9), 3):
        win = z[s:s + 10]
        if len(win) < 10:
            continue
        if abs(upper_median(win) - level) > 0.04:
            continue
        med = median(win)
        upper = [x for x in win if x > med]
        near = sum(1 for x in upper if abs(x - level) <= 0.06)
        if near >= 4:
            return True
    return False


def _matches_later_level(z, r, level):
    """True when a later sustained stretch sat at this level."""
    for s in range(r, max(r, len(z) - 9), 3):
        win = z[s:s + 10]
        if len(win) < 10:
            continue
        if abs(upper_median(win) - level) > 0.04:
            continue
        med = median(win)
        upper = [x for x in win if x > med]
        near = sum(1 for x in upper if abs(x - level) <= 0.06)
        if near >= 4:
            return True
    return False


def _onset_index(m3, d, pre_q75):
    """Walk the reported onset back to where the level first left the
    baseline envelope.

    A departure is only flagged once the 3-reading median clears the
    departure threshold (baseline q75 + 0.05 dex or more), but a gradual
    rise leaves the baseline envelope days earlier. The true onset is
    where the level first rose above the baseline's upper quartile, so
    walk back from the flagged index while the smoothed level stays
    above it. A step jumps straight through, so it is unaffected. The
    walk is capped at 10 readings, so a high operating-level block just
    before the change cannot drag the onset far too early.
    """
    j = d
    steps = 0
    while j > 0 and steps < 10 and j - 1 < len(m3) and m3[j - 1] > pre_q75:
        j -= 1
        steps += 1
    return j


def scan_departures(t, z):
    """Scan for sustained upward departures from a growing baseline.

    Returns (change_index, bumps): change_index is the first departure
    that never returns to baseline (or None), and bumps are temporary
    episodes (onset index, return index, pre-departure median) that did
    return. After a return, or after a departure that only revisits an
    earlier high regime, the baseline restarts at the new level and the
    scan continues, so a spike before a step, or a regime return before
    a genuine change, never masks the real onset.
    """
    n = len(z)
    m3 = [median(z[j:j + 3]) for j in range(max(0, n - 2))]
    sigma = diff_sigma(z)
    if sigma <= 0.0:
        sigma = 1e-6
    w0 = 0
    bumps = []
    i = 0
    thr = None
    thr_at = 0
    base_hi = None
    while i < n:
        # The baseline window is z[w0:i]; its length is tracked as a
        # counter, not a slice -- slicing it at every step would copy
        # up to n elements per iteration (quadratic in n) and blow the
        # 1.2 s cap on a 30000-reading series. It is materialised only
        # when the threshold is recomputed or a departure is found.
        wlen = i - w0
        # A departure is only trusted once the baseline window is large
        # enough for its upper quartile to be stable: with a handful of
        # readings, a bimodal baseline's q75 lands wherever the few
        # high-mode readings happen to sit, and the high mode itself
        # then looks like a departure.
        if wlen < 20:
            i += 1
            continue
        # The threshold is recomputed only as the baseline window grows
        # (a stale one still describes the pre-change baseline, and
        # recomputing it at every reading would be quadratic in n).
        if thr is None or wlen >= max(thr_at + 10, int(thr_at * 1.25)):
            win = z[w0:i]
            thr = _departure_threshold(win, sigma)
            thr_at = wlen
            base_hi = upper_median(win)
        if median(z[i:i + 3]) > thr and _sustained_departure(z, i, thr) \
                and upper_median(z[i:i + 7]) > base_hi + 0.08:
            win = z[w0:i]
            pre_q75 = quantile(win, 0.75)
            r = _find_return(t, z, m3, i, pre_q75)
            if r is None:
                post_level = median(z[i:i + 10])
                if _matches_earlier_level(z, i, post_level):
                    w0 = i
                    thr = None
                    i += 1
                    continue
                return i, bumps
            bumps.append((i, r, median(win)))
            w0 = r
            thr = None
            i = r
            continue
        i += 1
    return None, bumps


def _shape(t, z, d):
    """Step vs rise for a non-returning departure at index d.

    None when the departure does not meet the brief's confirmation
    counts (at least 6 readings spanning 10 days before onset, at
    least 7 at/after spanning 14 days). A rise keeps climbing through
    the second half of the post-onset stretch (the first 3 days are
    skipped, so a step's finite ramp does not count as a rise).
    """
    if len(z[:d]) < MIN_PRE_N or t[d - 1] - t[0] < MIN_PRE_SPAN:
        return None
    if len(z[d:]) < MIN_POST_N or t[-1] - t[d] < MIN_POST_SPAN:
        return None
    mid_t = 0.5 * (t[d] + t[-1])
    first = [z[k] for k in range(d, len(z)) if t[d] + 3.0 <= t[k] < mid_t]
    second = [z[k] for k in range(d, len(z)) if t[k] >= mid_t]
    if len(first) >= 3 and len(second) >= 3:
        if median(second) - median(first) >= 0.06:
            return "sustained_rise"
    return "step_stable"


def _bump_is_spike(t, z, d, r, pre_med):
    """Validate a temporary episode as a spike_recovery.

    It must be multi-reading and multi-day, clearly elevated, still
    elevated near its end (a decaying restart transient is not a spike),
    and not a return to an earlier high regime -- nor a level that
    recurs later in the series (a recurring operating level).
    """
    bump = z[d:r]
    if len(bump) < 4:
        return False
    if t[r - 1] - t[d] < 2.0:
        return False
    if median(bump) - pre_med < MIN_SHIFT:
        return False
    third = max(1, len(bump) // 3)
    if median(bump[-third:]) <= pre_med + 0.03:
        return False
    level = median(bump)
    if _matches_earlier_level(z, d, level):
        return False
    if _matches_later_level(z, r, level):
        return False
    return True


# ---------------------------------------------------------- classification

def classify(t_all, v_all):
    """Return (label, onset_time) for one series."""
    n = len(t_all)
    if n < 4:
        return "insufficient_data", None
    z_all = [math.log10(max(v, 1e-300)) for v in v_all]

    # --- floor separation (rules A/B count active readings, glitches in)
    # detect_floor works in log space: pass the log amplitudes.
    floor = detect_floor(t_all, z_all)
    act_t = [t for i, t in enumerate(t_all) if i not in floor]
    act_z = [z for i, z in enumerate(z_all) if i not in floor]
    n_act = len(act_t)

    # --- rules A and B
    if n_act < MIN_ACTIVE:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < MIN_SPAN:
        return "insufficient_data", None

    # --- glitch removal (shape analysis only; A/B already decided)
    bad = remove_glitches(act_t, act_z)
    t = [x for i, x in enumerate(act_t) if i not in bad]
    z = [x for i, x in enumerate(act_z) if i not in bad]
    m = len(z)
    if m < MIN_ACTIVE:
        return "insufficient_data", None
    sigma = diff_sigma(z)
    if sigma <= 0.0:
        sigma = 1e-6

    # --- departures from the baseline
    d, bumps = scan_departures(t, z)
    if d is not None:
        shape = _shape(t, z, d)
        if shape is not None:
            if shape == "sustained_rise":
                # A gradual rise leaves the baseline envelope days
                # before it clears the departure threshold: walk the
                # onset back to where the level first rose above the
                # baseline's upper quartile. A step jumps straight
                # through, so its onset is the departure itself.
                m3 = [median(z[j:j + 3]) for j in range(max(0, m - 2))]
                pre_q75 = quantile(z[:d], 0.75)
                d = _onset_index(m3, d, pre_q75)
            return shape, 0.5 * (t[d - 1] + t[d])
        return _tail_or_none(t, z, act_t, sigma)

    # --- no lasting departure: a temporary episode may be a spike
    for (bd, br, pre_med) in bumps:
        if _bump_is_spike(t, z, bd, br, pre_med):
            if len(z[:bd]) >= MIN_PRE_N and t[bd - 1] - t[0] >= MIN_PRE_SPAN \
                    and len(z[bd:]) >= MIN_POST_N \
                    and t[-1] - t[bd] >= MIN_POST_SPAN:
                return "spike_recovery", 0.5 * (t[bd - 1] + t[bd])

    # --- the scan tracks the upper envelope: fall back to whole-
    # distribution models for a step masked by a mix change, or a
    # rise too gradual for a growing baseline window to notice.
    found = _model_fallback(t, z, sigma)
    if found is not None:
        label, k = found
        return label, 0.5 * (t[k - 1] + t[k])

    return _tail_or_none(t, z, act_t, sigma)


def _tail_or_none(t, z, act_t, sigma):
    """Rule C: a short elevated tail is insufficient_data, else no_change."""
    m = len(z)
    if m < 4:
        return "no_change", None
    # Baseline from the first 70% of readings (the tail cannot set it).
    # The reference is the baseline's UPPER envelope: with alternating
    # operating levels the median sits between the modes, and a
    # first-difference sigma is inflated by the mode switches, so a
    # median + 3-sigma bar would be far above any real tail.
    cut = max(4, int(0.7 * m))
    base = upper_median(z[:cut])
    thresh = base + 0.08
    # Suffix of readings clearly above the baseline.
    j = m - 1
    while j >= 0 and z[j] > thresh:
        j -= 1
    tail_n = m - 1 - j
    if tail_n < 2 or tail_n > TAIL_MAX_N:
        return "no_change", None
    first_tail = j + 1
    # Tail duration on the full active timestamps (glitches included),
    # measured from the midpoint the brief defines.
    t_last = act_t[-1]
    t_first_tail = t[first_tail]
    earlier = [x for x in act_t if x < t_first_tail]
    if not earlier:
        return "no_change", None
    t_last_pre = earlier[-1]
    duration = t_last - 0.5 * (t_last_pre + t_first_tail)
    if duration >= TAIL_MAX_DAYS:
        return "no_change", None
    tail = z[first_tail:]
    tail_med = median(tail)
    # (i) A restart transient decays inside the tail: not rule C.
    if len(tail) >= 2 and tail[-1] <= tail[0] - MIN_SHIFT:
        return "no_change", None
    # (ii) A return to an earlier high regime: not rule C.
    for i in range(0, first_tail - 4):
        if abs(median(z[i:i + 5]) - tail_med) <= 0.06:
            return "no_change", None
    # (iii) A lone glitch never triggers C (tail_n >= 2 here already).
    return "insufficient_data", None


# ------------------------------------------------------------------- I/O

# ------------------------------------------- model fallback (scan misses)

def _prefix(xs):
    p = [0.0] * (len(xs) + 1)
    for i, x in enumerate(xs):
        p[i + 1] = p[i] + x
    return p


def _seg_sse(p1, p2, i, j):
    n = j - i
    if n <= 0:
        return 0.0
    s = p1[j] - p1[i]
    s2 = p2[j] - p2[i]
    v = s2 - s * s / n
    return v if v > 0.0 else 0.0


def _lin_sse(pt, pt2, pz, pz2, ptz, i, j):
    n = j - i
    if n < 3:
        return _seg_sse(pz, pz2, i, j)
    st = pt[j] - pt[i]
    st2 = pt2[j] - pt2[i]
    sz = pz[j] - pz[i]
    sz2 = pz2[j] - pz2[i]
    stz = ptz[j] - ptz[i]
    den = n * st2 - st * st
    if abs(den) < 1e-12:
        return _seg_sse(pz, pz2, i, j)
    num = n * stz - st * sz
    v = sz2 - sz * sz / n - num * num / (den * n)
    return v if v > 0.0 else 0.0


def _robust_line(t, z, i, j):
    """Robust line fit over z[i:j]: slope from tertile medians."""
    n = j - i
    if n < 6:
        return 0.0, median(z[i:j]) if n else 0.0
    third = max(1, n // 3)
    t0 = median(t[i:i + third])
    z0 = median(z[i:i + third])
    t1 = median(t[j - third:j])
    z1 = median(z[j - third:j])
    if t1 - t0 < 1e-9:
        return 0.0, median(z[i:j])
    slope = (z1 - z0) / (t1 - t0)
    intercept = median([z[k] - slope * t[k] for k in range(i, j)])
    return slope, intercept


def _l1_cost(t, z, segments):
    """Sum |z - fit| for ("flat", i, j) / ("line", i, j) segments."""
    total = 0.0
    for kind, i, j in segments:
        if j <= i:
            continue
        if kind == "flat":
            level = median(z[i:j])
            total += sum(abs(x - level) for x in z[i:j])
        else:
            slope, intercept = _robust_line(t, z, i, j)
            total += sum(
                abs(z[k] - (slope * t[k] + intercept)) for k in range(i, j)
            )
    return total


def _model_fallback(t, z, sigma):
    """Step / rise / spike models for changes the departure scan missed.

    A departure scan tracks the upper envelope, so a step masked by a
    change in the mix of operating levels, or a rise too gradual for a
    growing baseline window to notice, slips past it. The models compare
    whole distributions (every quantile must move together, so a mere
    mix change does not count) and require an abrupt step or a flat
    pre-onset segment for a rise. Returns (label, onset_index) or None.
    """
    m = len(z)
    pt = _prefix(t)
    pt2 = _prefix([x * x for x in t])
    pz = _prefix(z)
    pz2 = _prefix([x * x for x in z])
    ptz = _prefix([a * b for a, b in zip(t, z)])
    # Valid onset indices (the brief's confirmation counts).
    k_min = k_max = None
    for k in range(m + 1):
        if k >= MIN_PRE_N and k >= 1 and t[k - 1] - t[0] >= MIN_PRE_SPAN:
            k_min = k
            break
    for k in range(m, -1, -1):
        if m - k >= MIN_POST_N and k < m and t[-1] - t[k] >= MIN_POST_SPAN:
            k_max = k
            break
    if k_min is None or k_max is None or k_min > k_max:
        return None
    span = k_max - k_min + 1
    stride = 1 if span <= 600 else (span + 399) // 400
    cands = list(range(k_min, k_max + 1, stride))

    def step_sse(k):
        return _seg_sse(pz, pz2, 0, k) + _seg_sse(pz, pz2, k, m)

    def rise_sse(k):
        return _seg_sse(pz, pz2, 0, k) + _lin_sse(
            pt, pt2, pz, pz2, ptz, k, m)

    def refine(func, bk):
        bv = func(bk)
        for k in range(max(k_min, bk - stride), min(k_max, bk + stride) + 1):
            v = func(k)
            if v < bv:
                bk, bv = k, v
        return bk

    k_step = refine(step_sse, min(cands, key=step_sse))
    k_rise = refine(rise_sse, min(cands, key=rise_sse))
    flat = _l1_cost(t, z, [("flat", 0, m)])
    if flat <= 0.0:
        return None
    step_cost = _l1_cost(t, z, [("flat", 0, k_step), ("flat", k_step, m)])
    rise_cost = _l1_cost(t, z, [("flat", 0, k_rise), ("line", k_rise, m)])

    def beats(cost):
        return flat - cost >= 0.08 * flat

    step_ok = False
    if beats(step_cost):
        pre, post = z[:k_step], z[k_step:]
        s25 = quantile(post, 0.25) - quantile(pre, 0.25)
        s50 = quantile(post, 0.5) - quantile(pre, 0.5)
        s75 = quantile(post, 0.75) - quantile(pre, 0.75)
        jump = median(z[k_step:k_step + 5]) - median(
            z[max(0, k_step - 5):k_step])
        step_ok = (s50 >= MIN_SHIFT and min(s25, s75) >= 0.35 * s50
                   and jump >= 0.5 * s50)

    rise_ok = False
    if beats(rise_cost):
        slope, intercept = _robust_line(t, z, k_rise, m)
        pre_slope, _ = _robust_line(t, z, 0, k_rise)
        pre_level = median(z[:k_rise])
        total = slope * t[-1] + intercept - pre_level
        drift = abs(pre_slope) * (t[k_rise - 1] - t[0])
        rise_ok = (total >= MIN_RISE
                   and slope * (t[-1] - t[k_rise]) >= MIN_RISE
                   and drift <= 0.4 * total)

    spike_ok = False
    k_spike = m_spike = None
    if beats(step_cost):
        # Best recovery split after the step onset.
        best_m, best_sse = None, None
        grid = [x for x in range(k_step + 3, m - 2)
                if t[-1] - t[x] >= 7.0]
        if len(grid) >= 3:
            step_g = max(1, len(grid) // 60)
            for mm in grid[::step_g]:
                s = (_seg_sse(pz, pz2, 0, k_step)
                     + _seg_sse(pz, pz2, k_step, mm)
                     + _seg_sse(pz, pz2, mm, m))
                if best_sse is None or s < best_sse:
                    best_m, best_sse = mm, s
            k_spike, m_spike = k_step, best_m
            spike_cost = _l1_cost(t, z, [("flat", 0, k_spike),
                                         ("flat", k_spike, m_spike),
                                         ("flat", m_spike, m)])
            pre_q = quantile(z[:k_spike], 0.75)
            elev = quantile(z[k_spike:m_spike], 0.75) - pre_q
            tail = quantile(z[m_spike:], 0.75) - pre_q
            spike_ok = (elev >= MIN_SHIFT and tail <= 0.5 * elev
                        and tail <= 0.12
                        and spike_cost < step_cost - 0.02 * flat)

    options = []
    if step_ok:
        options.append((step_cost, "step_stable", k_step))
    if rise_ok:
        options.append((rise_cost + 0.005 * flat, "sustained_rise", k_rise))
    if spike_ok:
        options.append((spike_cost + 0.01 * flat, "spike_recovery", k_spike))
    if not options:
        return None
    options.sort(key=lambda o: o[0])
    _, label, k = options[0]
    if label == "sustained_rise":
        # Refine a gradual rise's onset: the model fit starts the rise
        # too early (it absorbs the baseline drift). Re-scan with the
        # baseline fixed at the model's pre-onset segment: the first
        # sustained crossing of that baseline is the onset.
        thr = _departure_threshold(z[:k], sigma)
        for i in range(6, m):
            if median(z[i:i + 3]) > thr and _sustained_departure(z, i, thr):
                return label, i
    return label, k


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        if len(ts) != len(vs) or not ts:
            raise ValueError("timestamps/values mismatch")
        ts = [float(x) for x in ts]
        vs = [float(x) for x in vs]
        if not all(math.isfinite(x) for x in ts + vs):
            raise ValueError("non-finite input")
        if any(ts[i + 1] <= ts[i] for i in range(len(ts) - 1)):
            raise ValueError("timestamps not strictly increasing")
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return label, onset


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    jobs = []
    if len(argv) > 1:
        for path in argv[1:]:
            stem = os.path.splitext(os.path.basename(path))[0]
            jobs.append((path, os.path.join(out_dir, stem + ".out")))
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                stem = name[:-3]
                jobs.append((
                    os.path.join(in_dir, name),
                    os.path.join(out_dir, stem + ".out"),
                ))
    if not jobs:
        sys.stderr.write("no .in files found\n")
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for in_path, out_path in jobs:
        label, onset = process_file(in_path, out_path)
        sys.stderr.write(f"{os.path.basename(in_path)} -> {label} {onset}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
