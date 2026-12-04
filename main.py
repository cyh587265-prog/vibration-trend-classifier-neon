#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (stdlib only, deterministic)."""
from bisect import bisect_left, bisect_right
import json
import math
import os
from pathlib import Path


def median(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    s = sorted(xs)
    m = n // 2
    return s[m] if n & 1 else 0.5 * (s[m - 1] + s[m])


def quantile_sorted(s, q):
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def mad_scale(xs, med=None):
    n = len(xs)
    if n < 2:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def huber(r, d):
    a = abs(r)
    return 0.5 * a * a if a <= d else d * (a - 0.5 * d)


def solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting for tiny k x k system (k <= 4)."""
    k = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-10:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, k + 1):
            M[col][j] /= div
        for r in range(k):
            if r != col and M[r][col] != 0.0:
                fac = M[r][col]
                for j in range(col, k + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][k] for i in range(k)]


def theil_sen_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    if n > 40:
        step = (n - 1) / 39.0
        idxs = [int(round(i * step)) for i in range(40)]
        ts = [ts[i] for i in idxs]
        ys = [ys[i] for i in idxs]
        n = 40
    slopes = []
    for i in range(n):
        ti = ts[i]
        yi = ys[i]
        for j in range(i + 1, n):
            dt = ts[j] - ti
            if dt > 1e-6:
                slopes.append((ys[j] - yi) / dt)
    return median(slopes) if slopes else 0.0


def detect_active_mask(ts, ys):
    """Return boolean list is_active excluding low inactive floor readings."""
    n = len(ys)
    if n == 0:
        return []
    sy = sorted(ys)
    if sy[-1] - sy[0] < 0.85:
        return [True] * n

    gaps = []
    for i in range(1, n):
        g = sy[i] - sy[i - 1]
        if g >= 0.30:
            gaps.append((g, 0.5 * (sy[i - 1] + sy[i])))
    gaps.sort(reverse=True)
    cands = [c for _, c in gaps[:10]]

    hi_cap = sy[max(0, n - 1 - max(2, min(10, n // 20)))]
    lo_val = sy[0]
    if n >= 30 and hi_cap - lo_val >= 0.9:
        nbins = 64
        bw = (hi_cap - lo_val) / nbins
        hist = [0] * nbins
        for y in ys:
            if y <= hi_cap:
                b = min(nbins - 1, max(0, int((y - lo_val) / bw)))
                hist[b] += 1
        sh = [0.0] * nbins
        for b in range(nbins):
            s = hist[b] * 2
            c = 2
            if b > 0:
                s += hist[b - 1]
                c += 1
            if b + 1 < nbins:
                s += hist[b + 1]
                c += 1
            sh[b] = s / c
        for b in range(2, nbins - 2):
            if sh[b] <= sh[b - 1] and sh[b] <= sh[b + 1]:
                lp = max(sh[:b])
                rp = max(sh[b + 1:])
                if lp > 0 and rp > 0 and sh[b] < 0.15 * min(lp, rp):
                    cands.append(lo_val + (b + 0.5) * bw)

    cands.sort()
    uniq_cands = []
    for c in cands:
        if not uniq_cands or c - uniq_cands[-1] > 0.06:
            uniq_cands.append(c)
    if len(uniq_cands) > 10:
        uniq_cands = uniq_cands[:10]

    best_cut = None
    best_score = -1.0

    for c in uniq_cands:
        idx_split = bisect_left(sy, c)
        n_low = idx_split
        n_high = n - idx_split
        if n_low < 1 or n_high < 3:
            continue
        med_l = quantile_sorted(sy[:n_low], 0.5)
        q15_h = quantile_sorted(sy[n_low:], 0.15)
        q10_h = quantile_sorted(sy[n_low:], 0.10)
        gap = sy[n_low] - sy[n_low - 1]

        v_lo = bisect_left(sy, c - 0.15)
        v_hi = bisect_right(sy, c + 0.15)
        valley_cnt = v_hi - v_lo
        avg_density = n * 0.30 / max(1e-6, sy[-1] - sy[0])
        valley_ratio = valley_cnt / max(1.0, avg_density)

        n_runs_l = 0
        n_runs_h = 0
        max_run_h = 0
        cur_run_h = 0
        prev_is_h = None
        first_h_t = None
        last_h_t = None
        for i in range(n):
            is_h = ys[i] >= c
            if is_h:
                if first_h_t is None:
                    first_h_t = ts[i]
                last_h_t = ts[i]
                cur_run_h += 1
                if cur_run_h > max_run_h:
                    max_run_h = cur_run_h
            else:
                cur_run_h = 0
            if is_h != prev_is_h:
                if is_h:
                    n_runs_h += 1
                else:
                    n_runs_l += 1
                prev_is_h = is_h

        # Guard 1: isolated upward glitches mistaken for "active" while normal data is "floor"
        if max_run_h == 1 and n_high < 0.07 * n and n_low >= 20:
            continue
        if n_high < 0.07 * n and n_low >= 30 and n_runs_h >= max(2, n_high - 1):
            continue

        sep = q15_h - med_l
        # Guard 2: spike + glitches triggering false Rule A when L is majority active baseline
        if n_high < 15 and n_low >= 20 and n_high < 0.25 * n and sep < 1.85:
            continue

        valid = False
        if n_runs_l == 2 and n_runs_h == 1:
            if sep >= 2.2 and (gap >= 1.1 or (n >= 150 and valley_ratio < 0.08)):
                valid = True
        elif n_low <= 3:
            if (q10_h - med_l) >= 1.75 and gap >= 1.1:
                valid = True
        elif n_runs_l >= 2 and n_runs_h >= 2:
            if sep >= 1.05 and (gap >= 0.35 or (n >= 150 and valley_ratio < 0.12)):
                valid = True
        elif n_runs_l == 1 and n_runs_h == 2:
            if sep >= 1.05 and (gap >= 0.40 or (n >= 150 and valley_ratio < 0.12)):
                valid = True
        else:
            h_span = (last_h_t - first_h_t) if first_h_t is not None else 0.0
            if h_span < 14.0:
                if sep >= 1.15 and (gap >= 0.45 or (n >= 150 and valley_ratio < 0.12)):
                    valid = True
            else:
                if sep >= 1.85 and (gap >= 0.85 or (n >= 150 and valley_ratio < 0.10)):
                    valid = True

        if valid:
            sc = gap + 0.45 * sep - (0.3 * valley_ratio if valley_ratio > 0.15 else 0.0)
            if sc > best_score:
                best_score = sc
                best_cut = c

    if best_cut is None:
        return [True] * n

    active = [y >= best_cut for y in ys]

    act_ys = sorted(y for y, a in zip(ys, active) if a)
    if len(act_ys) >= 10:
        q20_act = quantile_sorted(act_ys, 0.20)
        trans_cut = q20_act - 0.90
        for _ in range(2):
            changed = False
            nxt = active[:]
            for i in range(n):
                if active[i] and ys[i] < trans_cut:
                    if (i > 0 and not active[i - 1]) or (i + 1 < n and not active[i + 1]):
                        nxt[i] = False
                        changed = True
            active = nxt
            if not changed:
                break
    return active


def remove_glitches(ta, ya):
    m = len(ya)
    if m < 5:
        return [False] * m
    diffs = [abs(ya[i] - ya[i - 1]) for i in range(1, m)]
    s_loc = max(median(diffs) / (0.6745 * 1.41421356), 0.045)
    thr_in = max(0.36, 4.2 * s_loc)
    thr_end = max(0.45, 5.0 * s_loc)
    glitch = [False] * m

    for i in range(1, m - 1):
        dl = ya[i] - ya[i - 1]
        dr = ya[i] - ya[i + 1]
        if dl * dr > 0.0:
            if min(abs(dl), abs(dr)) > thr_in:
                nb = ya[max(0, i - 3):i] + ya[i + 1:min(m, i + 4)]
                if abs(ya[i] - median(nb)) > thr_in:
                    glitch[i] = True

    if abs(ya[0] - ya[1]) > thr_end and abs(ya[0] - median(ya[1:min(m, 5)])) > thr_end:
        glitch[0] = True
    if abs(ya[-1] - ya[-2]) > thr_end and abs(ya[-1] - median(ya[max(0, m - 5):m - 1])) > thr_end:
        glitch[-1] = True
    return glitch


def remove_cycles(tc, yc):
    """Jointly estimate and remove daily (1d) and weekly (7d) cycles in O(m)."""
    m = len(tc)
    if m < 35 or tc[-1] - tc[0] < 21.0:
        return yc[:]

    if m > 1000:
        step = (m - 1) / 999.0
        idxs = [int(round(i * step)) for i in range(1000)]
        ts_s = [tc[i] for i in idxs]
        cur_s = [yc[i] for i in idxs]
    else:
        ts_s = tc
        cur_s = yc
    ms = len(ts_s)

    # Detrend with +-9d local median (preserves both 1d and 7d cycles while removing slow trend/step)
    res_t = []
    res_y = []
    lo = 0
    hi = 0
    half_w = 9.0
    for i in range(ms):
        ti = ts_s[i]
        while lo < ms and ts_s[lo] < ti - half_w:
            lo += 1
        while hi < ms and ts_s[hi] <= ti + half_w:
            hi += 1
        wlen = hi - lo
        if wlen >= 5:
            if wlen <= 25:
                med_w = median(cur_s[lo:hi])
            else:
                st = max(1, wlen // 15)
                med_w = median(cur_s[lo:hi:st])
            res_t.append(ti)
            res_y.append(cur_s[i] - med_w)
    if len(res_t) < 28:
        return yc[:]

    rm = median(res_y)
    before_mad = mad_scale(res_y, rm)
    if before_mad < 0.015:
        return yc[:]
    clip = 2.5 * before_mad

    w1 = 2.0 * math.pi
    w7 = 2.0 * math.pi / 7.0

    # Fit joint 4-param model [cos(w1*t), sin(w1*t), cos(w7*t), sin(w7*t)]
    A = [[0.0] * 4 for _ in range(4)]
    b = [0.0] * 4
    for ti, ri in zip(res_t, res_y):
        rc = max(-clip, min(clip, ri - rm))
        f = (math.cos(w1 * ti), math.sin(w1 * ti), math.cos(w7 * ti), math.sin(w7 * ti))
        for r in range(4):
            b[r] += f[r] * rc
            for c in range(4):
                A[r][c] += f[r] * f[c]
    # Small ridge for stability
    for r in range(4):
        A[r][r] += 1.0
    coef = solve_linear_system(A, b)
    if coef is None:
        return yc[:]

    a1, b1, a7, b7 = coef
    amp1 = math.hypot(a1, b1)
    amp7 = math.hypot(a7, b7)
    if amp1 < 0.03:
        a1 = b1 = 0.0
    if amp7 < 0.03:
        a7 = b7 = 0.0
    if a1 == 0.0 and b1 == 0.0 and a7 == 0.0 and b7 == 0.0:
        return yc[:]

    after_res = [
        ri - (a1 * math.cos(w1 * ti) + b1 * math.sin(w1 * ti) + a7 * math.cos(w7 * ti) + b7 * math.sin(w7 * ti))
        for ti, ri in zip(res_t, res_y)
    ]
    after_mad = mad_scale(after_res)
    if after_mad <= 0.90 * before_mad:
        return [
            y - (a1 * math.cos(w1 * t) + b1 * math.sin(w1 * t) + a7 * math.cos(w7 * t) + b7 * math.sin(w7 * t))
            for t, y in zip(tc, yc)
        ]
    return yc[:]


def flag_restart_transients(tc, yc, after_pause):
    """Flag brief decaying post-inactivity/post-gap restart transients (mid-series and tail)."""
    mc = len(tc)
    is_rt = [False] * mc
    if mc < 10:
        return is_rt
    diffs = [abs(yc[i] - yc[i - 1]) for i in range(1, mc)]
    s_loc = max(median(diffs) / (0.6745 * 1.41421356), 0.03)

    for i in range(3, mc):
        if not after_pause[i]:
            continue
        t0 = tc[i]
        pre_slice = yc[max(0, i - 8):i]
        y_pre = median(pre_slice)
        s_pre = max(mad_scale(pre_slice, y_pre), s_loc, 0.025)

        # Case A: Tail restart transient (occurs right at the end, <= 5.5 days left, genuinely decaying!)
        if tc[-1] - t0 <= 5.5 and (mc - i) <= 6:
            if yc[i] > y_pre + max(0.14, 1.8 * s_pre):
                tail_seg = yc[i:]
                if len(tail_seg) >= 2:
                    drop = tail_seg[0] - tail_seg[-1]
                    no_rebound = (len(tail_seg) == 2 or tail_seg[-1] <= min(tail_seg) + 0.05)
                    if (drop > 0.07 and no_rebound) or (tail_seg[0] == max(tail_seg) and drop > 0.02 and no_rebound and tail_seg[-1] <= tail_seg[-2] + 0.02):
                        for j in range(i, mc):
                            if yc[j] > y_pre + max(0.08, 1.2 * s_pre):
                                is_rt[j] = True
                        continue

        # Case B: Mid-series restart transient (decays back to settled baseline within 4.8 days)
        settle_vals = []
        for j in range(i + 1, mc):
            if after_pause[j]:
                break
            dt = tc[j] - t0
            if dt > 14.0:
                break
            if dt >= 2.0:
                settle_vals.append(yc[j])
        if not settle_vals:
            continue
        y_settle = median(settle_vals)
        ref_y = min(y_pre, y_settle) if abs(y_pre - y_settle) < 0.16 else y_settle
        s_ref = max(mad_scale(settle_vals, y_settle) if len(settle_vals) >= 4 else s_loc, s_loc, 0.025)
        if yc[i] <= ref_y + max(0.12, 1.8 * s_ref):
            continue

        ret_idx = None
        peak_t = t0
        peak_y = yc[i]
        for j in range(i, mc):
            if j > i and after_pause[j]:
                break
            dt = tc[j] - t0
            if dt > 6.0:
                break
            if yc[j] > peak_y and dt <= 4.5:
                peak_y = yc[j]
                peak_t = tc[j]
            if dt > 0.25 and yc[j] <= ref_y + max(0.09, 1.3 * s_ref):
                if dt <= 4.8:
                    nxt_ok = True
                    if j + 1 < mc and not after_pause[j + 1] and yc[j + 1] > ref_y + max(0.16, 2.0 * s_ref):
                        nxt_ok = False
                    if nxt_ok:
                        ret_idx = j
                        break
        if ret_idx is not None and (peak_t - t0) <= 1.8 and (tc[ret_idx] - t0) <= 4.8:
            for j in range(i, ret_idx):
                if yc[j] > ref_y + max(0.08, 1.2 * s_ref):
                    is_rt[j] = True
    return is_rt


def bin_time_nodes(tc, yc, is_rt):
    """Aggregate non-restart clean points into <= 160 time-uniform nodes."""
    pts = [(t, y) for t, y, rt in zip(tc, yc, is_rt) if not rt]
    if len(pts) < 12:
        pts = list(zip(tc, yc))
    span = pts[-1][0] - pts[0][0]
    bin_w = max(0.30, span / 160.0)

    tb = []
    yb = []
    b_cnt = []
    b_t0 = []
    b_t1 = []
    cur_t = [pts[0][0]]
    cur_y = [pts[0][1]]
    t_start = pts[0][0]
    for t, y in pts[1:]:
        if t - t_start <= bin_w:
            cur_t.append(t)
            cur_y.append(y)
        else:
            tb.append(median(cur_t))
            yb.append(median(cur_y))
            b_cnt.append(len(cur_y))
            b_t0.append(cur_t[0])
            b_t1.append(cur_t[-1])
            cur_t = [t]
            cur_y = [y]
            t_start = t
    tb.append(median(cur_t))
    yb.append(median(cur_y))
    b_cnt.append(len(cur_y))
    b_t0.append(cur_t[0])
    b_t1.append(cur_t[-1])
    if len(tb) < 10 and len(pts) >= 12:
        # Bursty sampling collapsed into < 10 coarse bins; keep individual readings (up to 160)
        if len(pts) > 160:
            st = (len(pts) - 1) / 159.0
            sel = [pts[int(round(i * st))] for i in range(160)]
        else:
            sel = pts
        tb = [p[0] for p in sel]
        yb = [p[1] for p in sel]
        b_cnt = [1] * len(sel)
        b_t0 = tb[:]
        b_t1 = tb[:]
    return tb, yb, b_cnt, b_t0, b_t1


def _fit_log1p_1p(fs, dys, ws, c_init):
    c = max(0.08, min(500.0, c_init))
    for _ in range(3):
        num = 0.0
        den = 1e-12
        for i in range(len(fs)):
            cf = c * fs[i]
            if cf <= -0.95:
                continue
            j = fs[i] / (1.0 + cf)
            w = 1.0 if ws is None else ws[i]
            num += w * j * (dys[i] - math.log1p(cf))
            den += w * j * j
        step = num / den
        c = max(0.05, min(1000.0, c + step))
        if abs(step) < 1e-3 * (1.0 + c):
            break
    return c


def eval_rise_hinge_loss(ts_post, ys_post, t0, mu_pre, h_d, ws_post=None):
    """Fit physically-matched identifiable monotonic hinges in amplitude & log space."""
    span = ts_post[-1] - t0
    m = len(ts_post)
    if span <= 1e-6 or m < 2:
        return float("inf"), ("exp", 0.0), 0.0
    us = [(t - t0) / span for t in ts_post]
    dys = [y - mu_pre for y in ys_post]
    ws = [1.0] * m if ws_post is None else ws_post

    best_loss = float("inf")
    best_model = ("exp", 0.0)
    best_gain = 0.0

    # 1) Exponential rise in v (linear in log-space)
    s_uu = sum(ws[i] * us[i] * us[i] for i in range(m))
    s_uy = sum(ws[i] * us[i] * dys[i] for i in range(m))
    c_exp = max(0.0, s_uy / max(s_uu, 1e-12))
    if c_exp >= 0.14:
        loss = sum(ws[i] * huber(dys[i] - c_exp * us[i], h_d) for i in range(m))
        if loss < best_loss:
            best_loss, best_model, best_gain = loss, ("exp", c_exp), c_exp

    c0_amp = math.expm1(min(6.0, max(0.15, c_exp)))

    # 2) Linear and concave (0.55*sqrt(u) + 0.45*u) in amplitude v
    shapes = (
        ("lin", us),
        ("ccv", [0.55 * (math.sqrt(u) if u > 0.0 else 0.0) + 0.45 * u for u in us]),
    )
    for name, fs in shapes:
        c = _fit_log1p_1p(fs, dys, ws_post, c0_amp)
        gain = math.log1p(c)
        if gain < 0.14:
            continue
        loss = sum(ws[i] * huber(dys[i] - math.log1p(c * fs[i]), h_d) for i in range(m))
        if loss < best_loss:
            best_loss, best_model, best_gain = loss, (name, c), gain

    # 3) Two-stage continuous broken stick in log-space (2-param, slight BIC penalty)
    uk = 0.48
    s11 = s12 = s22 = r1 = r2 = 0.0
    for i in range(m):
        u = us[i]
        w = ws[i]
        p1 = u if u < uk else uk
        p2 = (u - uk) if u > uk else 0.0
        s11 += w * p1 * p1
        s12 += w * p1 * p2
        s22 += w * p2 * p2
        r1 += w * p1 * dys[i]
        r2 += w * p2 * dys[i]
    det = s11 * s22 - s12 * s12
    if det > 1e-12:
        c1 = (s22 * r1 - s12 * r2) / det
        c2 = (s11 * r2 - s12 * r1) / det
        tot = c1 * uk + c2 * (1.0 - uk)
        if tot >= 0.16 and c1 >= 0.30 * tot and c2 >= 0.15 * tot:
            loss = 0.25 * h_d + sum(
                ws[i] * huber(dys[i] - (c1 * (us[i] if us[i] < uk else uk) + c2 * ((us[i] - uk) if us[i] > uk else 0.0)), h_d)
                for i in range(m)
            )
            if loss < best_loss:
                best_loss, best_model, best_gain = loss, ("stick", uk, c1, c2), tot

    return best_loss, best_model, best_gain


def eval_hinge_pred(model, u):
    name = model[0]
    if name == "exp":
        return model[1] * u
    if name == "lin":
        return math.log1p(model[1] * u)
    if name == "ccv":
        return math.log1p(model[1] * (0.55 * (math.sqrt(u) if u > 0.0 else 0.0) + 0.45 * u))
    _, uk, c1, c2 = model
    return c1 * (u if u < uk else uk) + c2 * ((u - uk) if u > uk else 0.0)


def count_visits(ts, ys, thr, min_pts=2, min_gap_days=2.0):
    """Return list of (t0, t1, cnt, med_y) for contiguous episodes where y >= thr."""
    n = len(ys)
    episodes = []
    in_v = False
    vals = []
    t_start = 0.0
    for i in range(n):
        if ys[i] >= thr:
            if not in_v:
                in_v = True
                vals = [ys[i]]
                t_start = ts[i]
            else:
                vals.append(ys[i])
        else:
            if in_v:
                if len(vals) >= min_pts:
                    if episodes and t_start - episodes[-1][1] < min_gap_days:
                        prev = episodes[-1]
                        episodes[-1] = (prev[0], ts[i - 1], prev[2] + len(vals), max(prev[3], median(vals)))
                    else:
                        episodes.append((t_start, ts[i - 1], len(vals), median(vals)))
                in_v = False
                vals = []
    if in_v and len(vals) >= min_pts:
        if episodes and t_start - episodes[-1][1] < min_gap_days:
            prev = episodes[-1]
            episodes[-1] = (prev[0], ts[n - 1], prev[2] + len(vals), max(prev[3], median(vals)))
        else:
            episodes.append((t_start, ts[n - 1], len(vals), median(vals)))
    return episodes


def estimate_ar1(res):
    n = len(res)
    if n < 8:
        return 0.0
    m = sum(res) / n
    num = 0.0
    den = 0.0
    for i in range(n):
        d = res[i] - m
        den += d * d
        if i > 0:
            num += d * (res[i - 1] - m)
    if den < 1e-12:
        return 0.0
    return max(0.0, min(0.78, num / den))


def valid_onset_time(ta, t_split):
    n_pre = bisect_left(ta, t_split)
    n_post = len(ta) - n_pre
    if n_pre < 6 or n_post < 7:
        return False
    if ta[n_pre - 1] - ta[0] < 9.5:
        return False
    if ta[-1] - ta[n_pre] < 13.0:
        return False
    return True


def detect_rule_c_tail(ta, tc, yc_adj, orig_idx, after_pause, is_rt):
    mc = len(tc)
    if mc < 10:
        return None
    t_last_active = ta[-1]

    for k in range(5, 1, -1):
        if mc - k < 8:
            continue
        start_c = mc - k
        first_elev_a = orig_idx[start_c]
        if first_elev_a <= 0:
            continue
        last_pre_a = first_elev_a - 1
        mid_t = 0.5 * (ta[last_pre_a] + ta[first_elev_a])
        if t_last_active - mid_t >= 7.0:
            continue

        pre_y = [yc_adj[i] for i in range(start_c) if not is_rt[i]]
        if len(pre_y) < 6:
            pre_y = yc_adj[:start_c]
        base_y = median(pre_y)
        s_pre = max(mad_scale(pre_y, base_y), 0.04)

        tail_y = yc_adj[start_c:]
        min_tail = min(tail_y)
        med_tail = median(tail_y)

        elev_lo = base_y + max(0.24, 3.0 * s_pre)
        elev_med = base_y + max(0.32, 3.8 * s_pre)
        if min_tail <= elev_lo or med_tail <= elev_med:
            continue

        if yc_adj[start_c - 1] > base_y + max(0.20, 2.5 * s_pre):
            continue

        # Exclusion 1: restart transient right at the tail
        if after_pause[start_c] or is_rt[start_c]:
            if tail_y[-1] < tail_y[0] - 0.06 or (k >= 3 and tail_y[0] == max(tail_y) and tail_y[-1] < tail_y[0]):
                continue
            if ta[first_elev_a] - ta[last_pre_a] > 2.5 and tail_y[-1] <= tail_y[0] + 0.03:
                continue

        # Exclusion 2: return to an earlier high operating regime
        pre_t_nr = [tc[i] for i in range(start_c) if not is_rt[i]]
        pre_y_nr = [yc_adj[i] for i in range(start_c) if not is_rt[i]]
        reg_thr = base_y + 0.65 * (med_tail - base_y)
        earlier_eps = count_visits(pre_t_nr, pre_y_nr, reg_thr, min_pts=2, min_gap_days=2.0)
        if len(earlier_eps) >= 2:
            continue
        if any(cnt >= 4 and (t1 - t0) >= 3.0 for t0, t1, cnt, _ in earlier_eps):
            continue

        return start_c
    return None


def refine_step_onset(tc, yc, is_rt, ta, t_coarse, ramp_dur, mu_pre, mu_post):
    pts = [(t, y) for t, y, rt in zip(tc, yc, is_rt) if not rt]
    if len(pts) < 12:
        pts = list(zip(tc, yc))
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    m = len(ts)
    span_tot = max(1.0, ts[-1] - ts[0])
    ws = []
    for i in range(m):
        dl = (ts[i] - ts[i - 1]) if i > 0 else (ts[1] - ts[0])
        dr = (ts[i + 1] - ts[i]) if i + 1 < m else (ts[-1] - ts[-2])
        ws.append(min(max(3.0, span_tot / 60.0), max(0.05, 0.5 * (dl + dr))))

    win = max(12.0, min(35.0, 0.05 * span_tot))
    h_d = max(0.08, 0.25 * abs(mu_post - mu_pre))
    lo_i = max(1, bisect_left(ts, t_coarse - win))
    hi_i = min(m - 1, bisect_right(ts, t_coarse + win))
    eval_lo = max(0, bisect_left(ts, t_coarse - 3.0 * win))
    eval_hi = min(m, bisect_right(ts, t_coarse + 3.0 * win))
    if eval_hi - eval_lo > 180:
        step = (eval_hi - eval_lo) / 180.0
        eval_idxs = [eval_lo + int(i * step) for i in range(180)]
    else:
        eval_idxs = list(range(eval_lo, eval_hi))

    cand_idxs = list(range(lo_i, hi_i + 1))
    if len(cand_idxs) > 70:
        st = len(cand_idxs) / 70.0
        cand_idxs = [cand_idxs[int(i * st)] for i in range(70)]

    r_opts = [0.0, 2.5, 6.0, 11.0, 17.0] if ramp_dur > 0.5 else [0.0, 3.0, 8.0, 14.0]

    best_loss = float("inf")
    best_t = t_coarse
    for ci in cand_idxs:
        t0 = 0.5 * (ts[ci - 1] + ts[ci])
        if not valid_onset_time(ta, t0):
            continue
        post_span = ta[-1] - t0
        for r in r_opts:
            if r > 0.42 * post_span:
                continue
            loss = (0.20 * h_d) if r > 0.0 else 0.0
            for ei in eval_idxs:
                te = ts[ei]
                if te <= t0:
                    pred = mu_pre
                elif r <= 1e-6 or te >= t0 + r:
                    pred = mu_post
                else:
                    pred = mu_pre + (mu_post - mu_pre) * ((te - t0) / r)
                loss += ws[ei] * huber(ys[ei] - pred, h_d)
            if loss < best_loss:
                best_loss = loss
                best_t = t0
    return best_t


def weighted_median(xs, ws):
    pairs = sorted(zip(xs, ws))
    tot = sum(w for _, w in pairs)
    if tot <= 0.0:
        return median(xs)
    half = 0.5 * tot
    acc = 0.0
    for x, w in pairs:
        acc += w
        if acc >= half:
            return x
    return pairs[-1][0]


def _fit_log1p_1p_huber(fs, dys, ws, h_d, c_init):
    c = max(0.05, min(500.0, c_init))
    m = len(fs)
    for it in range(5):
        num = 0.0
        den = 1e-12
        for i in range(m):
            cf = c * fs[i]
            if cf <= -0.95:
                continue
            r = dys[i] - math.log1p(cf)
            hw = 1.0 if (it == 0 or abs(r) <= h_d) else (h_d / abs(r))
            w = hw if ws is None else ws[i] * hw
            j = fs[i] / (1.0 + cf)
            num += w * j * r
            den += w * j * j
        step = num / den
        c = max(0.02, min(1000.0, c + step))
        if abs(step) < 1e-3 * (1.0 + c):
            break
    return c


def _fit_log1p_2p_huber(f1s, f2s, dys, ws, h_d, c0, min_r1=0.24):
    m = len(f1s)
    a = max(0.05, 0.35 * c0)
    b = max(0.05, 0.65 * c0)
    for it in range(6):
        s11 = s12 = s22 = r1 = r2 = 0.0
        for i in range(m):
            arg = a * f1s[i] + b * f2s[i]
            if arg <= -0.95:
                continue
            res = dys[i] - math.log1p(arg)
            hw = 1.0 if (it == 0 or abs(res) <= h_d) else (h_d / abs(res))
            w = hw if ws is None else ws[i] * hw
            inv = 1.0 / (1.0 + arg)
            j1 = f1s[i] * inv
            j2 = f2s[i] * inv
            s11 += w * j1 * j1
            s12 += w * j1 * j2
            s22 += w * j2 * j2
            r1 += w * j1 * res
            r2 += w * j2 * res
        s11 += 1e-6
        s22 += 1e-6
        det = s11 * s22 - s12 * s12
        if det <= 1e-12:
            break
        da = (s22 * r1 - s12 * r2) / det
        db = (s11 * r2 - s12 * r1) / det
        lim = 2.0 * (1.0 + a + b)
        mag = abs(da) + abs(db)
        if mag > lim:
            sc = lim / mag
            da *= sc
            db *= sc
        a = max(0.0, min(500.0, a + da))
        b = max(0.0, min(500.0, b + db))
        tot = a + b
        if min_r1 > 0.0 and tot > 0.0 and a < min_r1 * tot:
            a = min_r1 * tot
            b = (1.0 - min_r1) * tot
        if mag < 1e-3 * (1.0 + a + b):
            break
    return a, b


def _fit_lin_2p_huber(f1s, f2s, dys, ws, h_d):
    m = len(dys)
    a, b = 0.1, 0.1
    for it in range(3):
        s11 = s12 = s22 = r1 = r2 = 0.0
        for i in range(m):
            hw = 1.0
            if it > 0:
                res = dys[i] - (a * f1s[i] + b * f2s[i])
                if abs(res) > h_d:
                    hw = h_d / abs(res)
            w = hw if ws is None else ws[i] * hw
            x1 = f1s[i]
            x2 = f2s[i]
            s11 += w * x1 * x1
            s12 += w * x1 * x2
            s22 += w * x2 * x2
            r1 += w * x1 * dys[i]
            r2 += w * x2 * dys[i]
        det = s11 * s22 - s12 * s12
        if det > 1e-12:
            a = (s22 * r1 - s12 * r2) / det
            b = (s11 * r2 - s12 * r1) / det
        else:
            a = max(0.0, r1 / max(s11, 1e-12))
            b = 0.0
    return a, b


def _dual_huber(r, h_d, d_reg):
    if d_reg <= 0.0:
        a = abs(r)
    else:
        r1 = abs(r)
        r2 = abs(r - d_reg)
        a = r1 if r1 <= r2 else r2
    return 0.5 * a * a if a <= h_d else h_d * (a - 0.5 * h_d)


def _est_pre_dual(ys_pre, ws_pre, d_reg):
    if d_reg <= 0.0:
        return median(ys_pre) if ws_pre is None else weighted_median(ys_pre, ws_pre)
    sy = sorted(ys_pre)
    cands = (
        quantile_sorted(sy, 0.25),
        quantile_sorted(sy, 0.5) - 0.5 * d_reg,
        quantile_sorted(sy, 0.15),
    )
    best_mu = cands[0]
    best_cost = float("inf")
    m = len(ys_pre)
    for mu in cands:
        for _ in range(3):
            adj = [y - d_reg if abs(y - (mu + d_reg)) < abs(y - mu) else y for y in ys_pre]
            mu = median(adj) if ws_pre is None else weighted_median(adj, ws_pre)
        cost = 0.0
        for i in range(m):
            w = 1.0 if ws_pre is None else ws_pre[i]
            a1 = abs(ys_pre[i] - mu)
            a2 = abs(ys_pre[i] - mu - d_reg)
            cost += w * (a1 if a1 <= a2 else a2)
        if cost < best_cost:
            best_cost = cost
            best_mu = mu
    return best_mu


def detect_2regime_delta(ts, ys, trend_vals):
    """Detect recurring 2-level operating regime from trend residuals; return (is_2reg, delta, s_clean)."""
    m = len(ts)
    if m < 25:
        return False, 0.0, 0.0
    if m > 600:
        st = (m - 1) / 599.0
        idxs = [int(round(i * st)) for i in range(600)]
        ts = [ts[i] for i in idxs]
        res = [ys[i] - trend_vals[i] for i in idxs]
        m = 600
    else:
        res = [y - f for y, f in zip(ys, trend_vals)]

    sr = sorted(res)
    pref = [0.0] * (m + 1)
    pref2 = [0.0] * (m + 1)
    for i, x in enumerate(sr):
        pref[i + 1] = pref[i] + x
        pref2[i + 1] = pref2[i] + x * x
    min_sz = max(5, int(0.12 * m))
    best_sse = float("inf")
    best_split = None
    for k in range(min_sz, m - min_sz + 1):
        s1 = pref[k]
        s2 = pref[m] - s1
        sse = (pref2[k] - s1 * s1 / k) + ((pref2[m] - pref2[k]) - s2 * s2 / (m - k))
        if sse < best_sse:
            best_sse = sse
            best_split = k
    if best_split is None:
        return False, 0.0, 0.0

    m_lo = quantile_sorted(sr[:best_split], 0.5)
    m_hi = quantile_sorted(sr[best_split:], 0.5)
    delta = m_hi - m_lo
    if delta < 0.18:
        return False, 0.0, 0.0

    s_all = max(mad_scale(res), 0.02)
    within = [abs(x - m_lo) for x in sr[:best_split]] + [abs(x - m_hi) for x in sr[best_split:]]
    s_in = max(1.4826 * median(within), 0.015)
    mid = 0.5 * (m_lo + m_hi)
    mid_frac = (bisect_right(sr, mid + 0.15 * delta) - bisect_left(sr, mid - 0.15 * delta)) / m
    if delta / s_in < 2.50 or s_in > 0.55 * s_all or mid_frac > 0.15:
        return False, 0.0, 0.0

    # Verify temporal persistence & recurrence via 2-state Viterbi DP
    h_r = max(0.06, 1.8 * s_in)
    base_sw = 0.35 * huber(delta, h_r)
    dp0 = [0.0] * m
    dp1 = [0.0] * m
    bt0 = [0] * m
    bt1 = [0] * m
    dp0[0] = huber(res[0] - m_lo, h_r)
    dp1[0] = huber(res[0] - m_hi, h_r)
    for i in range(1, m):
        dt = ts[i] - ts[i - 1]
        sw = base_sw * (0.5 if dt > 3.0 else (1.4 if dt < 0.5 else 1.0))
        e0 = huber(res[i] - m_lo, h_r)
        e1 = huber(res[i] - m_hi, h_r)
        if dp0[i - 1] <= dp1[i - 1] + sw:
            dp0[i] = dp0[i - 1] + e0
            bt0[i] = 0
        else:
            dp0[i] = dp1[i - 1] + sw + e0
            bt0[i] = 1
        if dp1[i - 1] <= dp0[i - 1] + sw:
            dp1[i] = dp1[i - 1] + e1
            bt1[i] = 1
        else:
            dp1[i] = dp0[i - 1] + sw + e1
            bt1[i] = 0

    z = [0] * m
    z[-1] = 0 if dp0[-1] <= dp1[-1] else 1
    for i in range(m - 2, -1, -1):
        z[i] = bt0[i + 1] if z[i + 1] == 0 else bt1[i + 1]

    n_sw = sum(1 for i in range(1, m) if z[i] != z[i - 1])
    if n_sw < 2 or m / (n_sw + 1) < 2.2:
        return False, 0.0, 0.0
    half = m // 2
    if min(
        sum(1 for v in z[:half] if v == 0),
        sum(1 for v in z[:half] if v == 1),
        sum(1 for v in z[half:] if v == 0),
        sum(1 for v in z[half:] if v == 1),
    ) < 2:
        return False, 0.0, 0.0

    r0 = [res[i] for i in range(m) if z[i] == 0]
    r1 = [res[i] for i in range(m) if z[i] == 1]
    if len(r0) < 4 or len(r1) < 4:
        return False, 0.0, 0.0
    m0_v = median(r0)
    m1_v = median(r1)
    delta_v = m1_v - m0_v
    cleaned_res = [res[i] - (m1_v if z[i] == 1 else m0_v) for i in range(m)]
    s_clean = max(mad_scale(cleaned_res), 0.015)
    if delta_v < 0.18 or s_clean > 0.62 * s_all or delta_v / s_clean < 2.5:
        return False, 0.0, 0.0
    return True, delta_v, s_clean


def _eval_hinge_dual(ts_post, ys_post, t0, mu_lo, h_d, sig_ref, ws_post, d_reg=0.0, allow_2p=True, family=None):
    """Evaluate single- or dual-rail sustained_rise hinges (exp, lin, ccv, qamp, stick)."""
    span = ts_post[-1] - t0
    m = len(ts_post)
    if span <= 1e-6 or m < 2:
        return float("inf"), ("exp", 0.0), 0.0
    us = [(t - t0) / span for t in ts_post]
    raw_dys = [y - mu_lo for y in ys_post]
    ws = [1.0] * m if ws_post is None else ws_post
    w_scale = sum(ws) / max(1, m)
    pen_2p = 0.8 * 0.5 * sig_ref * sig_ref * w_scale

    if d_reg > 0.0:
        s_uu = 1e-12
        s_uy = 0.0
        for i in range(m):
            s_uu += ws[i] * us[i] * us[i]
            s_uy += ws[i] * us[i] * (raw_dys[i] - 0.5 * d_reg)
        c_tmp = max(0.1, s_uy / s_uu)
        for _ in range(2):
            dys_est = [
                raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - c_tmp * us[i]) < abs(raw_dys[i] - c_tmp * us[i]) else raw_dys[i]
                for i in range(m)
            ]
            s_uu = 1e-12
            s_uy = 0.0
            for i in range(m):
                s_uu += ws[i] * us[i] * us[i]
                s_uy += ws[i] * us[i] * dys_est[i]
            c_tmp = max(0.0, s_uy / s_uu)
        dys = [
            raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - c_tmp * us[i]) < abs(raw_dys[i] - c_tmp * us[i]) else raw_dys[i]
            for i in range(m)
        ]
    else:
        dys = raw_dys

    def score_preds(preds):
        return sum(ws[i] * _dual_huber(raw_dys[i] - preds[i], h_d, d_reg) for i in range(m))

    best_loss = float("inf")
    best_model = ("exp", 0.0)
    best_gain = 0.0

    # Initial linear-in-log slope (used for exp and c0 init)
    s_uu = 1e-12
    s_uy = 0.0
    for i in range(m):
        s_uu += ws[i] * us[i] * us[i]
        s_uy += ws[i] * us[i] * dys[i]
    c_exp = max(0.0, s_uy / s_uu)
    c0 = math.expm1(min(6.0, max(0.15, c_exp)))

    # 1) exp
    if family is None or family == "exp":
        for _ in range(2):
            cur_dys = raw_dys if d_reg <= 0.0 else [
                raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - c_exp * us[i]) < abs(raw_dys[i] - c_exp * us[i]) else raw_dys[i]
                for i in range(m)
            ]
            s_uu = 1e-12
            s_uy = 0.0
            for i in range(m):
                r = cur_dys[i] - c_exp * us[i]
                w = ws[i] * (1.0 if abs(r) <= h_d else h_d / abs(r))
                s_uu += w * us[i] * us[i]
                s_uy += w * us[i] * cur_dys[i]
            c_exp = max(0.0, s_uy / s_uu)
        if c_exp >= 0.14:
            loss = score_preds([c_exp * u for u in us])
            if loss < best_loss:
                best_loss, best_model, best_gain = loss, ("exp", c_exp), c_exp
        c0 = math.expm1(min(6.0, max(0.15, c_exp)))

    # 2) lin and ccv in amplitude space
    for name in ("lin", "ccv"):
        if family is not None and family != name:
            continue
        fs = us if name == "lin" else [0.55 * (math.sqrt(u) if u > 0.0 else 0.0) + 0.45 * u for u in us]
        c = _fit_log1p_1p_huber(fs, dys, ws, h_d, c0)
        if d_reg > 0.0:
            preds0 = [math.log1p(c * f) for f in fs]
            cur_dys = [
                raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - preds0[i]) < abs(raw_dys[i] - preds0[i]) else raw_dys[i]
                for i in range(m)
            ]
            c = _fit_log1p_1p_huber(fs, cur_dys, ws, h_d, c)
        gain = math.log1p(c)
        if gain >= 0.14:
            loss = score_preds([math.log1p(c * f) for f in fs])
            if loss < best_loss:
                best_loss, best_model, best_gain = loss, (name, c), gain

    if allow_2p:
        # 3) qamp: accelerating amplitude hinge log(1 + a*u + b*u^2.2)
        if family is None or family in ("qamp", "only_2p"):
            f2s = [(u ** 2.2) if u > 0.0 else 0.0 for u in us]
            a, b = _fit_log1p_2p_huber(us, f2s, dys, ws, h_d, c0, min_r1=0.24)
            if d_reg > 0.0:
                preds0 = [math.log1p(a * us[i] + b * f2s[i]) for i in range(m)]
                cur_dys = [
                    raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - preds0[i]) < abs(raw_dys[i] - preds0[i]) else raw_dys[i]
                    for i in range(m)
                ]
                a, b = _fit_log1p_2p_huber(us, f2s, cur_dys, ws, h_d, a + b, min_r1=0.24)
            gain = math.log1p(a + b)
            if gain >= 0.14 and (family == "qamp" or b > 0.04 * (a + b)):
                loss = (0.0 if family == "qamp" else pen_2p) + score_preds([math.log1p(a * us[i] + b * f2s[i]) for i in range(m)])
                if loss < best_loss:
                    best_loss, best_model, best_gain = loss, ("qamp", a, b), gain

        # 4) stick: 2-stage broken stick in log space (equal BIC penalty to qamp)
        if family is None or family in ("stick", "only_2p"):
            uk = 0.48
            p1s = [u if u < uk else uk for u in us]
            p2s = [(u - uk) if u > uk else 0.0 for u in us]
            c1, c2 = _fit_lin_2p_huber(p1s, p2s, dys, ws, h_d)
            if d_reg > 0.0:
                preds0 = [c1 * p1s[i] + c2 * p2s[i] for i in range(m)]
                cur_dys = [
                    raw_dys[i] - d_reg if abs(raw_dys[i] - d_reg - preds0[i]) < abs(raw_dys[i] - preds0[i]) else raw_dys[i]
                    for i in range(m)
                ]
                c1, c2 = _fit_lin_2p_huber(p1s, p2s, cur_dys, ws, h_d)
            tot = c1 * uk + c2 * (1.0 - uk)
            if tot >= 0.16 and c1 >= 0.40 * tot and c2 >= 0.20 * tot:
                loss = (0.0 if family == "stick" else pen_2p) + score_preds([c1 * p1s[i] + c2 * p2s[i] for i in range(m)])
                if loss < best_loss:
                    best_loss, best_model, best_gain = loss, ("stick", uk, c1, c2), tot

    return best_loss, best_model, best_gain


def refine_rise_onset(tc, yc, is_rt, ta, t_coarse, mu_pre, tb=None, yb=None):
    """Three-stage sustained_rise onset estimator:
    1) Conservative 1-param fit -> strict 2-level recurring regime detection.
    2) Global full-family fit (exp/lin/ccv/qamp/stick with fair BIC), using Dual-Rail loss if 2-level regime detected.
    3) Tight fixed-family sub-bin refinement on raw clean readings.
    """
    pts = [(t, y) for t, y, rt in zip(tc, yc, is_rt) if not rt]
    if len(pts) < 12:
        pts = list(zip(tc, yc))
    ts_raw = [p[0] for p in pts]
    ys_raw = [p[1] for p in pts]
    m = len(ts_raw)
    span_tot = max(1.0, ts_raw[-1] - ts_raw[0])

    if tb is None or yb is None or len(tb) < 8:
        bw = max(0.30, span_tot / 160.0)
        tb, yb = [], []
        ct, cy = [ts_raw[0]], [ys_raw[0]]
        t_st = ts_raw[0]
        for t, y in zip(ts_raw[1:], ys_raw[1:]):
            if t - t_st <= bw:
                ct.append(t)
                cy.append(y)
            else:
                tb.append(median(ct))
                yb.append(median(cy))
                ct, cy, t_st = [t], [y], t
        tb.append(median(ct))
        yb.append(median(cy))

    B = len(tb)
    diffs_b = [abs(yb[i] - yb[i - 1]) for i in range(1, B)]
    s_diff = max(median(diffs_b) / (0.6745 * 1.41421356), 0.015)
    mu0 = median(yb)
    mad0 = max(mad_scale(yb, mu0), s_diff, 0.02)
    h_d0 = max(0.06, 1.35 * min(mad0, max(s_diff * 2.5, 0.10)))
    sig0 = min(mad0, max(s_diff, 0.015))

    # Stage 1: conservative 1-param fit (cached for Branch B) -> strict 2-level regime detection
    valid_ks = [k for k in range(2, B - 2) if valid_onset_time(ta, 0.5 * (tb[k - 1] + tb[k]))]
    if not valid_ks:
        return t_coarse

    best0 = None
    s1_cache = {}
    for k in valid_ks:
        t0 = 0.5 * (tb[k - 1] + tb[k])
        mp = median(yb[:k])
        lp = sum(huber(yb[i] - mp, h_d0) for i in range(k))
        lpost, rmod, gain = _eval_hinge_dual(tb[k:], yb[k:], t0, mp, h_d0, sig0, None, 0.0, False)
        s1_cache[k] = (t0, mp, lp, lpost, rmod, gain)
        if gain < 0.14:
            continue
        if best0 is None or lp + lpost < best0[0]:
            best0 = (lp + lpost, t0, mp, rmod)
    if best0 is None:
        return t_coarse

    _, t_0, mp_0, mod_0 = best0
    sp_p = max(1e-6, ts_raw[-1] - t_0)
    if m > 600:
        st_sub = (m - 1) / 599.0
        sub_idxs = [int(round(i * st_sub)) for i in range(600)]
        ts_sub = [ts_raw[i] for i in sub_idxs]
        ys_sub = [ys_raw[i] for i in sub_idxs]
    else:
        ts_sub = ts_raw
        ys_sub = ys_raw
    trend0 = [mp_0 if t <= t_0 else mp_0 + eval_hinge_pred(mod_0, (t - t_0) / sp_p) for t in ts_sub]
    is_reg, d_reg, s_in = detect_2regime_delta(ts_sub, ys_sub, trend0)

    # Branch A: Recurring 2-level operating regime detected -> Dual-Rail optimization
    if is_reg:
        if m <= 180:
            gt, gy = ts_raw, ys_raw
        else:
            st = (m - 1) / 179.0
            idxs = [int(round(i * st)) for i in range(180)]
            gt = [ts_raw[i] for i in idxs]
            gy = [ys_raw[i] for i in idxs]
        h_use = max(0.05, min(0.45 * d_reg, 1.6 * s_in))
        G = len(gt)
        best_g = None
        for k in range(3, G - 3):
            t0 = 0.5 * (gt[k - 1] + gt[k])
            if not valid_onset_time(ta, t0):
                continue
            mu_lo = _est_pre_dual(gy[:k], None, d_reg)
            lp = sum(_dual_huber(gy[i] - mu_lo, h_use, d_reg) for i in range(k))
            lpost, rmod, gain = _eval_hinge_dual(gt[k:], gy[k:], t0, mu_lo, h_use, s_in, None, d_reg, True)
            if gain < 0.14:
                continue
            if best_g is None or lp + lpost < best_g[0]:
                best_g = (lp + lpost, t0, mu_lo, rmod)
        if best_g is None:
            return t_0
        t_c = best_g[1]
        fam = best_g[3][0]
        if m <= 180:
            return t_c

        # Fixed-family sub-bin local refinement for large regime series (m > 180)
        avg_dt = span_tot / max(1, G)
        win = max(5.0, min(16.0, 2.2 * avg_dt))
        lo_i = max(1, bisect_left(ts_raw, t_c - win))
        hi_i = min(m - 1, bisect_right(ts_raw, t_c + win))
        cand_idxs = list(range(lo_i, hi_i + 1))
        if len(cand_idxs) > 55:
            st = len(cand_idxs) / 55.0
            cand_idxs = [cand_idxs[int(i * st)] for i in range(55)]
        ev_t, ev_y, ev_w = [], [], []
        for t, y in zip(gt, gy):
            if t < t_c - win:
                ev_t.append(t)
                ev_y.append(y)
                ev_w.append(1.0)
        in_idxs = list(range(lo_i, hi_i + 1))
        if len(in_idxs) > 60:
            st = len(in_idxs) / 60.0
            in_idxs = [in_idxs[int(i * st)] for i in range(60)]
        in_w = max(0.15, min(1.2, (2.0 * win / max(1, len(in_idxs))) / max(0.25, avg_dt)))
        for idx in in_idxs:
            ev_t.append(ts_raw[idx])
            ev_y.append(ys_raw[idx])
            ev_w.append(in_w)
        for t, y in zip(gt, gy):
            if t > t_c + win:
                ev_t.append(t)
                ev_y.append(y)
                ev_w.append(1.0)
        ne = len(ev_t)
        best_l = float("inf")
        best_t = t_c
        for ci in cand_idxs:
            t0 = 0.5 * (ts_raw[ci - 1] + ts_raw[ci])
            if not valid_onset_time(ta, t0):
                continue
            sp = bisect_left(ev_t, t0)
            if sp < 4 or ne - sp < 4:
                continue
            mu_lo = _est_pre_dual(ev_y[:sp], ev_w[:sp], d_reg)
            lp = sum(ev_w[i] * _dual_huber(ev_y[i] - mu_lo, h_use, d_reg) for i in range(sp))
            lpost, _, gain = _eval_hinge_dual(ev_t[sp:], ev_y[sp:], t0, mu_lo, h_use, s_in, ev_w[sp:], d_reg, True, fam)
            if gain >= 0.14 and lp + lpost < best_l:
                best_l = lp + lpost
                best_t = t0
        return best_t

    # Branch B: Standard series -> Stage 2 global full-family binned search (reusing Stage 1 1-param cache)
    best_g = None
    for k in valid_ks:
        t0, mp, lp, l1, m1, g1 = s1_cache[k]
        best_lpost = l1 if g1 >= 0.14 else float("inf")
        best_rmod = m1
        best_gain = g1 if g1 >= 0.14 else 0.0
        l_q, m_q, g_q = _eval_hinge_dual(tb[k:], yb[k:], t0, mp, h_d0, sig0, None, 0.0, True, "only_2p")
        if g_q >= 0.14 and l_q < best_lpost:
            best_lpost, best_rmod, best_gain = l_q, m_q, g_q
        if best_gain < 0.14:
            continue
        if best_g is None or lp + best_lpost < best_g[0]:
            best_g = (lp + best_lpost, t0, mp, best_rmod)
    if best_g is None:
        return t_0
    _, t_c, _, mod_c = best_g
    fam = mod_c[0]

    # Stage 3: Tight fixed-family sub-bin local refinement on raw clean readings
    avg_bin_dt = span_tot / max(1, B)
    win = max(5.0, min(16.0, 2.2 * avg_bin_dt))
    lo_i = max(1, bisect_left(ts_raw, t_c - win))
    hi_i = min(m - 1, bisect_right(ts_raw, t_c + win))

    ev_t, ev_y, ev_w = [], [], []
    for t, y in zip(tb, yb):
        if t < t_c - win:
            ev_t.append(t)
            ev_y.append(y)
            ev_w.append(1.0)
    in_n = hi_i - lo_i + 1
    if in_n <= 60:
        for idx in range(lo_i, hi_i + 1):
            dl = (ts_raw[idx] - ts_raw[idx - 1]) if idx > 0 else avg_bin_dt
            dr = (ts_raw[idx + 1] - ts_raw[idx]) if idx + 1 < m else avg_bin_dt
            w = max(0.15, min(1.2, 0.5 * (dl + dr) / max(0.25, avg_bin_dt)))
            ev_t.append(ts_raw[idx])
            ev_y.append(ys_raw[idx])
            ev_w.append(w)
    else:
        in_span = max(1e-6, ts_raw[hi_i] - ts_raw[lo_i])
        fbw = in_span / 55.0
        ct, cy = [ts_raw[lo_i]], [ys_raw[lo_i]]
        t_st = ts_raw[lo_i]
        for idx in range(lo_i + 1, hi_i + 1):
            if ts_raw[idx] - t_st <= fbw:
                ct.append(ts_raw[idx])
                cy.append(ys_raw[idx])
            else:
                ev_t.append(median(ct))
                ev_y.append(median(cy))
                ev_w.append(max(0.15, min(1.2, fbw / max(0.25, avg_bin_dt))))
                ct, cy, t_st = [ts_raw[idx]], [ys_raw[idx]], ts_raw[idx]
        ev_t.append(median(ct))
        ev_y.append(median(cy))
        ev_w.append(max(0.15, min(1.2, fbw / max(0.25, avg_bin_dt))))
    for t, y in zip(tb, yb):
        if t > t_c + win:
            ev_t.append(t)
            ev_y.append(y)
            ev_w.append(1.0)

    ne = len(ev_t)
    cand_idxs = list(range(lo_i, hi_i + 1))
    if len(cand_idxs) > 55:
        st = len(cand_idxs) / 55.0
        cand_idxs = [cand_idxs[int(i * st)] for i in range(55)]

    best_loss = float("inf")
    best_t = t_c
    for ci in cand_idxs:
        t0 = 0.5 * (ts_raw[ci - 1] + ts_raw[ci])
        if not valid_onset_time(ta, t0):
            continue
        sp = bisect_left(ev_t, t0)
        if sp < 4 or ne - sp < 4:
            continue
        mp = weighted_median(ev_y[:sp], ev_w[:sp])
        lp = sum(ev_w[i] * huber(ev_y[i] - mp, h_d0) for i in range(sp))
        lpost, _, gain = _eval_hinge_dual(ev_t[sp:], ev_y[sp:], t0, mp, h_d0, sig0, ev_w[sp:], 0.0, True, fam)
        if gain >= 0.14 and lp + lpost < best_loss:
            best_loss = lp + lpost
            best_t = t0
    return best_t


def refine_spike_onset(tc, yc, is_rt, ta, t_coarse, t_peak, mu_pre, mu_elev):
    pts = [(t, y) for t, y, rt in zip(tc, yc, is_rt) if not rt]
    if len(pts) < 12:
        pts = list(zip(tc, yc))
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    m = len(ts)
    peak_i = min(m - 1, bisect_right(ts, t_peak + 0.5))
    lo_i = max(1, bisect_left(ts, t_coarse - 8.0))
    hi_i = max(lo_i, min(peak_i, bisect_right(ts, t_coarse + 6.0)))
    eval_lo = max(0, bisect_left(ts, t_coarse - 25.0))
    eval_hi = min(m, peak_i + 1)

    h_d = max(0.08, 0.25 * (mu_elev - mu_pre))
    cand_idxs = list(range(lo_i, hi_i + 1))
    if len(cand_idxs) > 60:
        st = len(cand_idxs) / 60.0
        cand_idxs = [cand_idxs[int(i * st)] for i in range(60)]

    eval_idxs = list(range(eval_lo, eval_hi))
    if len(eval_idxs) > 150:
        st = len(eval_idxs) / 150.0
        eval_idxs = [eval_idxs[int(i * st)] for i in range(150)]

    best_loss = float("inf")
    best_t = t_coarse
    for ci in cand_idxs:
        t0 = 0.5 * (ts[ci - 1] + ts[ci])
        if not valid_onset_time(ta, t0):
            continue
        post_vals = [ys[ei] for ei in eval_idxs if ts[ei] >= t0]
        if not post_vals:
            continue
        m_hi = median(post_vals)
        loss = 0.0
        for ei in eval_idxs:
            pred = mu_pre if ts[ei] < t0 else m_hi
            loss += huber(ys[ei] - pred, h_d)
        if loss < best_loss:
            best_loss = loss
            best_t = t0
    return best_t


def classify(ts, vs):
    n = len(ts)
    ys = [math.log(v) for v in vs]

    # Stage 1: Inactive floor filtering
    active = detect_active_mask(ts, ys)
    ta = []
    ya = []
    after_pause_a = []
    saw_inact = False
    for i in range(n):
        if active[i]:
            pause = saw_inact or (len(ta) > 0 and ts[i] - ta[-1] > 3.5)
            ta.append(ts[i])
            ya.append(ys[i])
            after_pause_a.append(pause)
            saw_inact = False
        else:
            saw_inact = True

    # Stage 2: Rules A and B (precedence regardless of shape)
    if len(ta) < 15 or (ta[-1] - ta[0]) < 14.0:
        return "insufficient_data", None

    # Stage 3: Glitch removal, cycle removal, restart transients, time-uniform binning
    glitch = remove_glitches(ta, ya)
    tc = []
    yc = []
    orig_idx = []
    after_pause_c = []
    for i in range(len(ta)):
        if not glitch[i]:
            tc.append(ta[i])
            yc.append(ya[i])
            orig_idx.append(i)
            after_pause_c.append(after_pause_a[i])

    if len(tc) < 12:
        return "no_change", None

    yc_adj = remove_cycles(tc, yc)
    is_rt = flag_restart_transients(tc, yc_adj, after_pause_c)
    rule_c_start = detect_rule_c_tail(ta, tc, yc_adj, orig_idx, after_pause_c, is_rt)

    tc_nr = [t for t, rt in zip(tc, is_rt) if not rt]
    yc_nr = [y for y, rt in zip(yc_adj, is_rt) if not rt]

    tb, yb, b_cnt, b_t0, b_t1 = bin_time_nodes(tc, yc_adj, is_rt)
    B = len(tb)

    if B < 10:
        if rule_c_start is not None:
            return "insufficient_data", None
        return "no_change", None

    valid_ks = []
    for k in range(2, B - 2):
        t_split = 0.5 * (tb[k - 1] + tb[k])
        if valid_onset_time(ta, t_split):
            valid_ks.append(k)

    if not valid_ks:
        if rule_c_start is not None:
            return "insufficient_data", None
        return "no_change", None

    diffs_b = [abs(yb[i] - yb[i - 1]) for i in range(1, B)]
    sigma_diff = max(median(diffs_b) / (0.6745 * 1.41421356), 0.02)
    mu0 = median(yb)
    mad0 = max(mad_scale(yb, mu0), sigma_diff, 0.03)
    h_d = max(0.08, 1.35 * min(mad0, max(sigma_diff * 2.5, 0.12)))

    loss0 = sum(huber(y - mu0, h_d) for y in yb)

    pre_meds = {}
    pre_mads = {}
    pre_q90s = {}
    pre_rhos = {}
    for k in valid_ks:
        s_pre_y = sorted(yb[:k])
        ym = quantile_sorted(s_pre_y, 0.5)
        pre_meds[k] = ym
        pre_mads[k] = max(mad_scale(yb[:k], ym), sigma_diff, 0.025)
        pre_q90s[k] = quantile_sorted(s_pre_y, 0.90)
        pre_rhos[k] = estimate_ar1([y - ym for y in yb[:k]])

    pref_cnt = [0] * (B + 1)
    for i in range(B):
        pref_cnt[i + 1] = pref_cnt[i] + b_cnt[i]

    # ---- Model 1: step_stable (abrupt or finite ramp) ----
    best_step = None
    for k in valid_ks:
        t0 = 0.5 * (tb[k - 1] + tb[k])
        mu_pre = pre_meds[k]
        post_y = yb[k:]
        post_span = tb[-1] - t0
        m_all = median(post_y)
        n_post = len(post_y)
        m_late = median(post_y[n_post // 4:]) if n_post >= 8 else m_all
        loss_pre = 0.0
        for i in range(k):
            loss_pre += huber(yb[i] - mu_pre, h_d)

        for r, mp in ((0.0, m_all), (0.0, m_late), (3.5, m_late), (8.0, m_late), (14.0, m_late)):
            if mp - mu_pre < 0.16:
                continue
            if r > 0.0 and r > 0.40 * post_span:
                continue
            loss = loss_pre + (0.45 * h_d if r > 0.0 else 0.0)
            for i in range(k, B):
                ti = tb[i]
                if r <= 1e-6 or ti >= t0 + r:
                    pred = mp
                else:
                    pred = mu_pre + (mp - mu_pre) * ((ti - t0) / r)
                loss += huber(yb[i] - pred, h_d)
            if best_step is None or loss < best_step[0]:
                best_step = (loss, k, r, mu_pre, mp)

    # ---- Model 2: sustained_rise (identifiable amplitude/log monotonic hinge) ----
    best_rise = None
    for k in valid_ks:
        t0 = 0.5 * (tb[k - 1] + tb[k])
        mu_pre = pre_meds[k]
        loss_pre = 0.0
        for i in range(k):
            loss_pre += huber(yb[i] - mu_pre, h_d)
        loss_post, r_model, gain = eval_rise_hinge_loss(tb[k:], yb[k:], t0, mu_pre, h_d)
        if gain < 0.18:
            continue
        loss = loss_pre + loss_post
        if best_rise is None or loss < best_rise[0]:
            best_rise = (loss, k, r_model, gain, mu_pre)

    # ---- Model 3: spike_recovery ----
    best_spike = None
    for k1 in valid_ks:
        mu_pre = pre_meds[k1]
        s_pre = pre_mads[k1]
        q90_pre = pre_q90s[k1]
        elev_min_thr = mu_pre + max(0.22, 2.0 * s_pre)
        if yb[k1] < elev_min_thr and (k1 + 1 >= B or yb[k1 + 1] < elev_min_thr):
            continue

        loss_pre_k1 = 0.0
        for i in range(k1):
            loss_pre_k1 += huber(yb[i] - mu_pre, h_d)

        low_streak = 0
        for k2 in range(k1 + 1, B - 2):
            if yb[k2] < mu_pre + max(0.14, 1.3 * s_pre):
                low_streak += 1
                if low_streak >= 2:
                    break
            else:
                low_streak = 0

            if pref_cnt[B] - pref_cnt[k2 + 1] < 3:
                break
            if (B - 1 - k2) < 2 and (tb[-1] - tb[k2 + 1]) < 1.5:
                break
            if pref_cnt[k2 + 1] - pref_cnt[k1] < 3:
                continue
            if b_t1[k2] - b_t0[k1] < 1.5:
                continue

            sp_y = yb[k1:k2 + 1]
            rec_y = yb[k2 + 1:]
            mu_elev = median(sp_y)
            mu_rec = median(rec_y)
            mu_rec_tail = median(rec_y[len(rec_y) // 2:]) if len(rec_y) >= 6 else mu_rec
            mu_rec_eff = min(mu_rec, mu_rec_tail)
            elev_gain = mu_elev - mu_pre
            above_q90 = mu_elev - q90_pre
            if not (elev_gain >= max(0.28, 2.3 * s_pre) or (above_q90 >= 0.28 and elev_gain >= 0.32)):
                continue
            if sum(1 for y in sp_y if y >= mu_pre + 0.35 * elev_gain) < 0.65 * len(sp_y):
                continue
            rec_frac = (mu_elev - mu_rec_eff) / max(1e-6, elev_gain)
            if rec_frac < 0.56:
                continue
            max_rec_res = min(0.42, max(0.20, 0.40 * elev_gain)) if rec_frac >= 0.65 else min(0.32, max(0.20, 0.40 * elev_gain))
            if (mu_rec_eff - mu_pre) > max_rec_res:
                continue

            # AR(1)-adjusted significance of the spike window using pre-onset noise autocorrelation
            n_sp = k2 - k1 + 1
            rho_p = pre_rhos[k1]
            ar_sp = (1.0 + rho_p) / max(0.20, 1.0 - rho_p)
            se_sp = s_pre * math.sqrt(ar_sp * (1.0 / max(1, k1) + 1.0 / max(1, n_sp)))
            z_sp = elev_gain / max(se_sp, 1e-6)
            sum_z = sum((y - mu_pre) / s_pre for y in sp_y)
            if z_sp < 3.4 or (sum_z < 6.0 and above_q90 < 0.35):
                continue

            loss_sp = loss_pre_k1
            for i in range(k1, k2 + 1):
                loss_sp += huber(yb[i] - mu_elev, h_d)
            for i in range(k2 + 1, B):
                loss_sp += huber(yb[i] - mu_rec, h_d)

            if best_spike is not None and loss_sp >= best_spike[0]:
                continue

            # Guard against recurring operating regimes on clean non-restart points
            reg_thr = mu_pre + 0.58 * elev_gain
            c_lo = bisect_left(tc_nr, b_t0[k1] - 0.1)
            c_hi = bisect_right(tc_nr, b_t1[k2] + 0.1)
            pre_eps = count_visits(tc_nr[:c_lo], yc_nr[:c_lo], reg_thr, min_pts=2, min_gap_days=2.0)
            raw_post_eps = count_visits(tc_nr[c_hi:], yc_nr[c_hi:], reg_thr, min_pts=2, min_gap_days=2.0)
            # Filter out a strictly decaying immediate tail of an asymmetric spike (within 22d & >=0.16 below peak)
            post_eps = [
                ep for ep in raw_post_eps
                if not (ep[0] - tb[k2] <= 22.0 and ep[3] < mu_elev - 0.16 and ep[1] < tc_nr[-1] - 3.0)
            ]
            other_eps = pre_eps + post_eps
            if len(other_eps) >= 2:
                continue
            if any(cnt >= 2 and (et1 - et0) >= 1.5 and emed >= mu_pre + 0.65 * elev_gain for et0, et1, cnt, emed in other_eps):
                continue
            if post_eps and post_eps[-1][1] >= tc_nr[-1] - 2.0 and post_eps[-1][3] >= mu_pre + 0.60 * elev_gain:
                continue

            pk_i = max(range(k1, k2 + 1), key=lambda idx: yb[idx])
            best_spike = (loss_sp, k1, k2, mu_pre, mu_elev, mu_rec, tb[pk_i])

    # ---- Evaluate whether persistent change (step/rise) is significant ----
    persistent_sig = False
    persistent_label = None
    persistent_loss = float("inf")
    persistent_onset = None

    best_pr = None
    if best_step is not None and best_rise is not None:
        best_pr = ("step", best_step) if best_step[0] <= best_rise[0] else ("rise", best_rise)
    elif best_step is not None:
        best_pr = ("step", best_step)
    elif best_rise is not None:
        best_pr = ("rise", best_rise)

    if best_pr is not None:
        kind, info = best_pr
        k = info[1]
        mu_pre = pre_meds[k]
        s_pre = pre_mads[k]
        t0 = 0.5 * (tb[k - 1] + tb[k])
        post_t = tb[k:]
        post_y = yb[k:]
        post_span = tb[-1] - t0

        tail_vals = [y for t, y in zip(post_t, post_y) if t >= t0 + 0.68 * post_span]
        if not tail_vals:
            tail_vals = post_y[-max(3, len(post_y) // 3):]
        mu_tail = median(tail_vals)
        delta_persist = mu_tail - mu_pre

        if kind == "step":
            _, _, r_d, _, mp = info
            res = []
            for i in range(B):
                if i < k:
                    pred = mu_pre
                elif r_d <= 1e-6 or tb[i] >= t0 + r_d:
                    pred = mp
                else:
                    pred = mu_pre + (mp - mu_pre) * ((tb[i] - t0) / r_d)
                res.append(yb[i] - pred)
            loss_m = info[0]
        else:
            _, _, r_model, _, _ = info
            sp_p = max(1e-6, tb[-1] - t0)
            res = []
            for i in range(B):
                if i < k:
                    pred = mu_pre
                else:
                    u = (tb[i] - t0) / sp_p
                    pred = mu_pre + eval_hinge_pred(r_model, u)
                res.append(yb[i] - pred)
            loss_m = info[0]

        sigma_res = max(mad_scale(res), sigma_diff, 0.025)
        # Blend pre-MAD with pooled residual MAD when pre-segment is short (avoids small-sample MAD blowup)
        s_eff = min(s_pre, 1.45 * sigma_res) if k < 12 else s_pre

        rho = estimate_ar1(res)
        ar_factor = (1.0 + rho) / max(0.15, 1.0 - rho)
        n_pre_eff = max(1.0, k / ar_factor)
        n_post_eff = max(1.0, (B - k) / ar_factor)
        se = s_eff * math.sqrt(1.0 / n_pre_eff + 1.0 / n_post_eff)
        z_stat = delta_persist / max(se, 1e-6)
        loss_red = (loss0 - loss_m) / max(loss0, 1e-9)

        # Guard 1: Rule C or unconfirmed end-tail check!
        # Confirmed persistent change MUST already show elevation before the final 5-point / 6-day tail!
        only_end_tail = False
        if rule_c_start is not None:
            t_rc = tc[rule_c_start]
            pre_rc_post = [y for t, y in zip(tc_nr, yc_nr) if t0 <= t < t_rc]
            if len(pre_rc_post) < 3 or quantile_sorted(sorted(pre_rc_post), 0.75) < mu_pre + max(0.14, 1.6 * s_eff):
                only_end_tail = True
        else:
            t_cut_tail = ta[-1] - 6.0
            n_excl = min(5, max(0, len(tc_nr) - 10))
            early_post = [yc_nr[i] for i in range(len(tc_nr) - n_excl) if t0 <= tc_nr[i] < t_cut_tail]
            if len(early_post) < 2 or (len(early_post) >= 2 and quantile_sorted(sorted(early_post), 0.80) < mu_pre + max(0.11, 1.4 * s_eff)):
                only_end_tail = True

        # Guard 2: Recurring operating regime guard
        reg_thr = mu_pre + 0.72 * delta_persist
        pre_eps = count_visits(tb[:k], yb[:k], reg_thr, min_pts=2, min_gap_days=2.0)
        pre_high_frac = sum(1 for y in yb[:k] if y >= reg_thr) / max(1, k)
        pre_q90 = pre_q90s[k]
        post_q85 = quantile_sorted(sorted(post_y), 0.85)
        is_recurring_regime = (len(pre_eps) >= 2 and pre_high_frac >= 0.10 and post_q85 <= pre_q90 + 0.14)

        if (not only_end_tail
                and not is_recurring_regime
                and delta_persist >= 0.19
                and z_stat >= 3.8
                and (delta_persist / s_eff >= 1.55 or (z_stat >= 6.0 and loss_red >= 0.35))
                and loss_red >= 0.20):
            persistent_sig = True
            persistent_loss = loss_m

            k_sr = best_rise[1] if best_rise is not None else k
            t0_sr = 0.5 * (tb[k_sr - 1] + tb[k_sr])
            ps_sr = max(1e-6, tb[-1] - t0_sr)
            p_t = tb[k_sr:]
            p_y = yb[k_sr:]

            t_1 = [y for t, y in zip(p_t, p_y) if t < t0_sr + 0.35 * ps_sr]
            t_2 = [y for t, y in zip(p_t, p_y) if t0_sr + 0.35 * ps_sr <= t < t0_sr + 0.70 * ps_sr]
            t_3 = [y for t, y in zip(p_t, p_y) if t >= t0_sr + 0.70 * ps_sr]
            m1 = median(t_1) if t_1 else p_y[0]
            m2 = median(t_2) if t_2 else median(p_y)
            m3 = median(t_3) if t_3 else p_y[-1]

            late_t = [t for t in p_t if t >= t0_sr + 0.35 * ps_sr]
            late_y = [y for t, y in zip(p_t, p_y) if t >= t0_sr + 0.35 * ps_sr]
            if len(late_t) < 4:
                late_t = p_t[len(p_t) // 3:]
                late_y = p_y[len(p_y) // 3:]
            slope_late = theil_sen_slope(late_t, late_y)
            late_rise = slope_late * max(0.0, late_t[-1] - late_t[0]) if len(late_t) >= 2 else 0.0
            tot_rise = max(0.01, m3 - pre_meds[k_sr])
            sigma_post = max(mad_scale([y - (m2 + slope_late * (t - late_t[len(late_t) // 2]))
                                        for t, y in zip(late_t, late_y)]), sigma_diff, 0.03)

            rise_beats_step = (best_rise is not None and (best_step is None or best_rise[0] < best_step[0] * 0.94))
            rise_crushes_step = (best_rise is not None and (best_step is None or best_rise[0] < best_step[0] * 0.85))
            strong_late_rise = (
                late_rise >= max(0.14, 0.22 * tot_rise)
                and (m3 - m2) >= max(0.05, 0.08 * tot_rise)
                and (m3 - m1) >= max(0.16, 0.32 * tot_rise)
                and late_rise / sigma_post >= 2.2
            )
            mod_late_rise = (
                rise_beats_step
                and late_rise >= max(0.10, 0.16 * tot_rise)
                and (m3 - m2) >= max(0.03, 0.05 * tot_rise)
                and (m3 - m1) >= max(0.12, 0.25 * tot_rise)
            )
            clear_model_rise = (
                rise_crushes_step
                and late_rise >= max(0.06, 0.12 * tot_rise)
                and (m3 - m1) >= max(0.10, 0.20 * tot_rise)
            )

            if strong_late_rise or mod_late_rise or clear_model_rise:
                persistent_label = "sustained_rise"
                k_use = best_rise[1] if best_rise else k
                t_c = 0.5 * (tb[k_use - 1] + tb[k_use])
                persistent_onset = refine_rise_onset(tc, yc_adj, is_rt, ta, t_c, pre_meds[k_use], tb, yb)
            else:
                persistent_label = "step_stable"
                if best_step is not None:
                    _, ks, rs, mp_pre, mp_post = best_step
                    t_c = 0.5 * (tb[ks - 1] + tb[ks])
                    persistent_onset = refine_step_onset(tc, yc_adj, is_rt, ta, t_c, rs, mp_pre, mp_post)
                else:
                    persistent_onset = refine_step_onset(tc, yc_adj, is_rt, ta, t0, 0.0, mu_pre, mu_tail)

    # ---- Compare spike_recovery vs persistent change ----
    if best_spike is not None:
        sp_loss, k1, k2, sp_pre, sp_elev, sp_rec, t_peak = best_spike
        if (not persistent_sig) or (sp_loss < persistent_loss * 1.01):
            t_c = 0.5 * (tb[k1 - 1] + tb[k1])
            onset_sp = refine_spike_onset(tc, yc_adj, is_rt, ta, t_c, t_peak, sp_pre, sp_elev)
            return "spike_recovery", max(ts[0], min(ts[-1], onset_sp))

    if persistent_sig:
        return persistent_label, max(ts[0], min(ts[-1], persistent_onset))

    # ---- Rule C (only when no earlier confirmed change!) ----
    if rule_c_start is not None:
        return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(in_dir.glob("*.in")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ts = d["timestamps"]
        lbl, onset = classify(ts, d["values"])
        if onset is not None:
            if not math.isfinite(onset):
                onset = 0.5 * (ts[0] + ts[-1])
            onset = round(max(float(ts[0]), min(float(ts[-1]), float(onset))), 6)
        out = {"label": lbl, "onset_time": onset}
        (out_dir / f"{p.stem}.out").write_text(
            json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
