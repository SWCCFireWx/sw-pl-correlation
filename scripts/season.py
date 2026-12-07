"""
Summer guide: how the Southwest PL moves through the fire season, and what to watch for each step.

1. Calendar (from the PL history, 2004 onward): PL for every day Mar-Oct of every year, the chance of being
   at PL 2/3/4+ on each date, and typical dates (first day at PL 2/3/4, last day at PL 3+).
2. Warning signs for each step (FEMS years only): for every step up (1->2, 2->3, 3->4, 4->5) and down
   (5->4 ... 2->1), every value (as-is, 7- and 14-day average, 7-day change) is tested as a trigger:
       "value at/above (or at/below) X while sitting at PL k"
   For each threshold:
       caught       = share of past steps that had the trigger on within the WINDOW days before
       right        = share of trigger-on days that were followed by the step within WINDOW days
       warning time = median days from the trigger first coming on to the step
   The threshold with the best balance of caught and right (F1 score) is kept; values are ranked by it.
3. Right now: today's PL and which warning signs for the next step up / down are met.
"""
import datetime as dt
import os

import numpy as np
import pandas as pd

from common import CFG, DATA, LAST_FULL_DAY, dump_json, log

WINDOW = CFG.get("season_guide", {}).get("window_days", 14)
TOP = CFG.get("season_guide", {}).get("triggers_per_step", 5)
SUMMED = ("fire_", "imsr_")
SKIP = ("fems_stations_reporting", "psa_reporting")


def _season_mask(index):
    a = CFG["analysis"]
    md = index.strftime("%m-%d")
    return (md >= a["season_start"]) & (md <= a["season_end"])


def calendar(pl):
    a = CFG["analysis"]
    days = pd.date_range(f"2001-{a['season_start']}", f"2001-{a['season_end']}").strftime("%m-%d").tolist()
    years = sorted(set(pl.index.year))
    grid, table = [], []
    for y in years:
        s = pl[pl.index.year == y]
        row = []
        for md in days:
            try:
                v = s.get(pd.Timestamp(f"{y}-{md}"))
            except ValueError:
                v = None
            row.append(None if v is None or pd.isna(v) else int(v))
        if all(v is None for v in row):
            continue
        grid.append({"year": int(y), "pl": row})
        ss = s[_season_mask(s.index)]
        first = {k: (ss[ss >= k].index.min().strftime("%m-%d") if (ss >= k).any() else None) for k in (2, 3, 4)}
        last3 = ss[ss >= 3].index.max().strftime("%m-%d") if (ss >= 3).any() else None
        table.append({"year": int(y), "peak": int(ss.max()) if len(ss) else None, "first2": first[2], "first3": first[3],
                      "first4": first[4], "last3": last3, "days_ge3": int((ss >= 3).sum()), "complete": bool(len(ss) >= len(days) - 1)})
    # chance of being at/above each PL on each date
    chance = {"days": days}
    for k in (2, 3, 4):
        col = []
        for i, _ in enumerate(days):
            vals = [g["pl"][i] for g in grid if g["pl"][i] is not None]
            col.append(round(100 * np.mean([v >= k for v in vals]), 1) if vals else None)
        chance[f"ge{k}"] = col
    def med_date(key):
        ds = [r[key] for r in table if r[key] and r["complete"]]
        if not ds:
            return None, 0
        doy = sorted(pd.Timestamp(f"2001-{d}").dayofyear for d in ds)
        return (pd.Timestamp("2001-01-01") + pd.Timedelta(days=int(np.median(doy)) - 1)).strftime("%m-%d"), len(ds)
    full = [r for r in table if r["complete"]]
    typical = {k: dict(zip(("date", "years"), med_date(k))) for k in ("first2", "first3", "first4", "last3")}
    typical["n_years"] = len(full)
    typical["reached"] = {k: sum(1 for r in full if r["peak"] and r["peak"] >= k) for k in (2, 3, 4, 5)}
    return {"days": days, "grid": grid}, chance, table, typical


def _transforms(s, name):
    if name.startswith(SUMMED):
        return {"as-is": s, "7-day total": s.rolling(7, min_periods=7).sum(), "14-day total": s.rolling(14, min_periods=14).sum()}
    return {"as-is": s, "7-day average": s.rolling(7, min_periods=4).mean(),
            "14-day average": s.rolling(14, min_periods=7).mean(), "7-day change": s - s.shift(7)}


def triggers(df, labels):
    pl = df["pl"]
    season = np.asarray(_season_mask(df.index))
    plv = pl.to_numpy(dtype=float)
    n = len(df)
    # future max / min of PL over the next WINDOW days
    fut_max = np.full(n, np.nan)
    fut_min = np.full(n, np.nan)
    for j in range(1, WINDOW + 1):
        sh = np.r_[plv[j:], np.full(j, np.nan)]
        fut_max = np.fmax(fut_max, sh)
        fut_min = np.fmin(fut_min, sh)
    prev = np.r_[np.nan, plv[:-1]]
    base = [c for c in df.columns if c != "pl" and c not in SKIP and "__" not in c and df[c].notna().sum() > 300]
    feats = {}
    for c in base:
        for t, s in _transforms(df[c], c).items():
            feats[(c, t)] = s.to_numpy(dtype=float)
    first_data = df[base].dropna(how="all").index.min() if base else None
    steps = [(k, k + 1, "up") for k in (1, 2, 3, 4)] + [(k, k - 1, "down") for k in (5, 4, 3, 2)]
    out = []
    for frm, to, kind in steps:
        if kind == "up":
            ev = np.where(season & (prev == frm) & (plv > frm))[0]
            y = (fut_max > frm).astype(float)
        else:
            ev = np.where(season & (prev == frm) & (plv < frm))[0]
            y = (fut_min < frm).astype(float)
        at = season & (plv == frm) & ~np.isnan(fut_max)
        if first_data is not None:
            ok_time = df.index >= first_data
            ev = ev[ok_time[ev]]
            at = at & ok_time
        rec = {"key": f"{frm}→{to}", "kind": kind, "from": frm, "to": to, "n_events": int(len(ev)),
               "events": [df.index[i].strftime("%Y-%m-%d") for i in ev],
               "all_time_events": int(((season & (prev == frm) & ((plv > frm) if kind == "up" else (plv < frm)))).sum()),
               "base_rate": round(float(y[at].mean()), 3) if at.sum() else None, "days_at_level": int(at.sum()), "triggers": []}
        if len(ev) < 3 or at.sum() < 30:
            out.append(rec)
            continue
        cands = []
        for (c, t), x in feats.items():
            xa = x[at]
            okx = ~np.isnan(xa)
            if okx.sum() < 30 or np.unique(xa[okx]).size < 5:
                continue
            # direction: does a higher value go with the step coming?
            ya = y[at][okx]
            if ya.min() == ya.max():
                continue
            r = np.corrcoef(pd.Series(xa[okx]).rank(), pd.Series(ya).rank())[0, 1]
            if np.isnan(r):
                continue
            sgn = 1.0 if r > 0 else -1.0
            sx = sgn * x
            qs = np.unique(np.nanquantile(sgn * xa[okx], np.linspace(0.05, 0.95, 19)))
            best = None
            for thr in qs:
                sig = at & ~np.isnan(sx) & (sx >= thr)
                if sig.sum() < 5:
                    continue
                right = float(y[sig].mean())
                hits, leads = [], []
                for e in ev:
                    lo = max(0, e - WINDOW)
                    w = np.where(sig[lo:e])[0]
                    hits.append(len(w) > 0)
                    if len(w):
                        leads.append(e - (lo + w[0]))
                caught = float(np.mean(hits))
                f1 = 2 * right * caught / (right + caught) if right + caught else 0
                if best is None or f1 > best["f1"]:
                    best = {"f1": f1, "thr": float(sgn * thr), "right": right, "caught": caught, "hits": hits,
                            "lead": float(np.median(leads)) if leads else None, "sig_days": int(sig.sum())}
            if best and best["caught"] > 0:
                cands.append((c, t, sgn, best))
        cands.sort(key=lambda z: -z[3]["f1"])
        seen = set()
        for c, t, sgn, b in cands:
            if c in seen:
                continue   # one setting per value
            seen.add(c)
            rec["triggers"].append({
                "key": f"{c}|{t}", "var": c, "transform": t, "label": labels.get(c, c),
                "direction": ">=" if sgn > 0 else "<=", "threshold": round(b["thr"], 3),
                "caught": round(b["caught"], 3), "right": round(b["right"], 3), "f1": round(b["f1"], 3),
                "lead_days": None if b["lead"] is None else round(b["lead"], 1), "signal_days": b["sig_days"],
                "hits": [bool(h) for h in b["hits"]]})
            if len(rec["triggers"]) >= TOP:
                break
        out.append(rec)
    return out, feats


# ------------------------------------------------------------------ today vs the past
ANALOG_FEATURES = [  # (column, smoothing) - whichever exist are used
    ("psa_erc_pct_mean", "as-is"), ("psa_bi_pct_mean", "as-is"), ("psa_n_erc_90", "as-is"),
    ("fems_erc", "7-day average"), ("fems_bi", "7-day average"), ("fems_1000_hr_fm", "as-is"),
    ("fems_100_hr_fm", "7-day average"), ("fems_kbdi", "as-is"), ("wx_vpdmax", "7-day average"),
    ("wx_relative_humidity_min", "7-day average"), ("fire_new_starts", "7-day total"),
    ("psa_erc_pct_mean", "7-day change"), ("fems_erc", "7-day change"),
]
N_ANALOGS = 15
DOY_WINDOW = 30


def _series(df, col, t):
    s = df[col]
    if t == "as-is":
        return s
    if t == "7-day average":
        return s.rolling(7, min_periods=4).mean()
    if t == "7-day total":
        return s.rolling(7, min_periods=7).sum()
    if t == "7-day change":
        return s - s.shift(7)
    return s


def _doy_dist(a, b):
    d = abs(a - b)
    return np.minimum(d, 365 - d)


def today_vs_past(df, labels, steps):
    pl = df["pl"]
    X = pd.DataFrame({f"{c}|{t}": _series(df, c, t) for c, t in ANALOG_FEATURES if c in df})
    if X.empty or pl.dropna().empty:
        return None
    have = X.dropna(how="all").index
    if not len(have):
        return None
    today = min(pl.dropna().index.max(), have.max())
    # latest value of each feature within the last 3 days
    cur = {}
    for k in X.columns:
        s = X[k].loc[:today].dropna()
        if len(s) and (today - s.index[-1]).days <= 3:
            cur[k] = float(s.iloc[-1])
    cur_pl = int(pl.loc[:today].dropna().iloc[-1])
    keys = [k for k in cur if X[k].notna().sum() > 200]
    if not keys:
        return None
    Z = (X[keys] - X[keys].mean()) / X[keys].std().replace(0, np.nan)
    zc = (pd.Series(cur)[keys] - X[keys].mean()) / X[keys].std().replace(0, np.nan)
    doy_t = today.dayofyear
    plv = pl.to_numpy(dtype=float)
    idx_of = {d: i for i, d in enumerate(df.index)}
    cand = []
    for d in Z.index:
        if d > today - pd.Timedelta(days=WINDOW + 30):   # need the outcome, and skip this season's recent days
            continue
        if pl.get(d) != cur_pl or _doy_dist(d.dayofyear, doy_t) > DOY_WINDOW:
            continue
        z = Z.loc[d]
        ok = z.notna() & zc.notna()
        if ok.sum() < max(3, len(keys) // 2):
            continue
        cand.append((float(np.sqrt(((z[ok] - zc[ok]) ** 2).mean())), d))
    cand.sort()
    chosen = []
    for dist, d in cand:   # spread the matches out: at least 10 days apart
        if all(abs((d - c).days) >= 10 for _, c in chosen):
            chosen.append((dist, d))
        if len(chosen) >= N_ANALOGS:
            break

    def outcome(i, h):
        fut = plv[i + 1: i + 1 + h]
        fut = fut[~np.isnan(fut)]
        if not len(fut):
            return None, None
        if fut.max() > cur_pl:
            j = int(np.argmax(fut > cur_pl))
            return "up", int(fut.max()), j + 1
        if fut.min() < cur_pl:
            j = int(np.argmax(fut < cur_pl))
            return "down", int(fut.min()), j + 1
        return "same", cur_pl, None
    analogs, counts = [], {7: {"up": 0, "same": 0, "down": 0}, 14: {"up": 0, "same": 0, "down": 0}}
    for dist, d in chosen:
        i = idx_of[d]
        row = {"date": d.strftime("%Y-%m-%d"), "distance": round(dist, 2)}
        for h in (7, 14):
            res = outcome(i, h)
            if res[0]:
                counts[h][res[0]] += 1
            if h == 14:
                row.update(what=res[0], to_pl=res[1], after_days=res[2] if len(res) > 2 else None)
        row["values"] = {k: (None if pd.isna(X.at[d, k]) else round(float(X.at[d, k]), 2)) for k in keys}
        analogs.append(row)
    # normal odds: every past day at this PL within the same time-of-year window
    base = {7: {"up": 0, "same": 0, "down": 0}, 14: {"up": 0, "same": 0, "down": 0}}
    for d, v in pl.items():
        if v != cur_pl or d > today - pd.Timedelta(days=WINDOW) or _doy_dist(d.dayofyear, doy_t) > DOY_WINDOW:
            continue
        i = idx_of.get(d)
        if i is None:
            continue
        for h in (7, 14):
            res = outcome(i, h)
            if res[0]:
                base[h][res[0]] += 1
    # what's moving: percentile for the time of year, 7-day trend, distance to the next-step signs
    moving = []
    for k in keys:
        col, t = k.split("|")
        if t == "7-day change":
            continue
        s = X[k]
        near = s[[(_doy_dist(d.dayofyear, doy_t) <= 15) and d.year < today.year for d in s.index]].dropna()
        pct = float((near < cur[k]).mean() * 100) if len(near) > 20 else None
        wk = X[k].loc[:today].dropna()
        trend = float(cur[k] - wk.loc[:today - pd.Timedelta(days=7)].iloc[-1]) if len(wk.loc[:today - pd.Timedelta(days=7)]) else None
        moving.append({"key": k, "var": col, "transform": t, "label": labels.get(col, col), "now": round(cur[k], 2),
                       "pct_for_date": None if pct is None else round(pct), "change_7d": None if trend is None else round(trend, 2)})
    # signs for the next steps: how far, and days away at the current pace
    signs = []
    for st in steps:
        if st["from"] != cur_pl or not st["triggers"]:
            continue
        for tr in st["triggers"]:
            ser = _series(df, tr["var"], tr["transform"]).loc[:today].dropna()
            if not len(ser) or (today - ser.index[-1]).days > 3:
                continue
            v = float(ser.iloc[-1])
            prev = ser.loc[:today - pd.Timedelta(days=7)]
            pace = (v - float(prev.iloc[-1])) / 7 if len(prev) else None
            met = v >= tr["threshold"] if tr["direction"] == ">=" else v <= tr["threshold"]
            gap = tr["threshold"] - v
            days_away = None
            if not met and pace and np.sign(pace) == np.sign(gap):
                days_away = round(abs(gap / pace))
            signs.append({"step": st["key"], "kind": st["kind"], "key": tr["key"], "var": tr["var"], "transform": tr["transform"],
                          "label": tr["label"], "direction": tr["direction"], "threshold": tr["threshold"], "now": round(v, 2),
                          "met": bool(met), "per_day": None if pace is None else round(pace, 3), "days_away": days_away,
                          "toward": None if pace is None or met else bool(np.sign(pace) == np.sign(gap))})
    n = len(analogs)
    return {"date": today.strftime("%Y-%m-%d"), "pl": cur_pl, "in_season": bool(_season_mask(pd.DatetimeIndex([today]))[0]),
            "n_analogs": n, "counts": counts, "base": base, "analogs": analogs, "features": keys,
            "feature_labels": {k: labels.get(k.split("|")[0], k) for k in keys}, "moving": moving, "signs": signs}


def run(analyze_mod):
    df = analyze_mod.load("SW")
    pl = df["pl"]
    # calendar uses the full PL history (2004 onward), not just the FEMS years
    full_pl = pd.read_csv(os.path.join(DATA, "sw_pl.csv"), parse_dates=["date"]).set_index("date")["pl"]
    full_pl = full_pl[full_pl.index <= pd.Timestamp(LAST_FULL_DAY)]
    cal, chance, table, typical = calendar(full_pl)
    labels = {c: analyze_mod.friendly(c) for c in df.columns}
    steps, feats = triggers(df, labels)
    # count each kind of step over the whole PL history (2004 onward), not just the FEMS years
    fp = full_pl.to_numpy(dtype=float)
    fprev = np.r_[np.nan, fp[:-1]]
    fseason = np.asarray(_season_mask(full_pl.index))
    for s_ in steps:
        moved = (fp > s_["from"]) if s_["kind"] == "up" else (fp < s_["from"])
        s_["all_time_events"] = int((fseason & (fprev == s_["from"]) & moved).sum())
    # right now
    last = pl.dropna().index.max()
    now = {"date": last.strftime("%Y-%m-%d") if pd.notna(last) else None,
           "pl": int(pl[last]) if pd.notna(last) else None, "values": {}}
    idx = df.index.get_loc(last) if pd.notna(last) else None
    for s in steps:
        for t in s["triggers"]:
            x = feats.get((t["var"], t["transform"]))
            if x is not None and idx is not None:
                # latest value within the last 3 days (FEMS can lag a day)
                for back in range(0, 4):
                    v = x[idx - back] if idx - back >= 0 else np.nan
                    if not np.isnan(v):
                        now["values"][t["key"]] = round(float(v), 3)
                        break
    try:
        today = today_vs_past(df, labels, steps)
    except Exception as e:  # noqa: BLE001
        log(f"Summer guide 'today vs past' failed: {str(e)[:150]}")
        today = None
    res = {"generated": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="minutes") + "Z", "window_days": WINDOW,
           "season": [CFG["analysis"]["season_start"], CFG["analysis"]["season_end"]],
           "calendar": cal, "chance": chance, "years": table, "typical": typical, "steps": steps, "now": now, "today": today,
           "fems_from": df[[c for c in df.columns if c.startswith("fems_")]].dropna(how="all").index.min().strftime("%Y-%m-%d")
           if any(c.startswith("fems_") for c in df.columns) else None}
    dump_json(res, os.path.join(DATA, "season.json"), separators=(",", ":"))
    up = [s for s in steps if s["kind"] == "up" and s["triggers"]]
    if up:
        s = up[0]
        t = s["triggers"][0]
        log(f"Summer guide: {len(steps)} steps analysed; e.g. {s['key']}: {t['var']} ({t['transform']}) {t['direction']} {t['threshold']} "
            f"caught {t['caught']:.0%}, right {t['right']:.0%}")
    return res
