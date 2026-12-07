"""
Runs daily at 3 AM Mountain time from GitHub Actions (and on demand). Each step logs and carries on if it fails; anything
missed is retried next run.

  1. Breakpoints workbook (raw/breakpoints.xlsx) -> PSA key stations + ERC/BI percentile tables
  2. Stations: every RAWS in a current SW PSA (AZ/NM, minus excluded areas) + the workbook's key stations
  3. FEMS: recent days for all stations, then backfill of history (observations only)
  4. Fire starts (WFIGS/IRWIN) and acreage growth (NICC IMSR reports)
  5. Today's Southwest PL from SWCC
  6. Builds Southwest-wide and per-PSA daily tables, map files, the 7-day PL forecast (SW + each PSA)
     from observed data and the archive, and the analysis
"""
import datetime as dt
import json
import os
import re
import sys
import traceback

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import dump_json, CFG, DATA, LAST_FULL_DAY, LOG, RUN_MODE, STORE, TODAY, http, limit, load_progress, log, minutes_used, save_progress  # noqa: E402
import analyze  # noqa: E402
import bestfit  # noqa: E402
import breakpoints  # noqa: E402
import export  # noqa: E402
import fems  # noqa: E402
import fires  # noqa: E402
import forecast  # noqa: E402
import import_pl  # noqa: E402
import imsr  # noqa: E402
import publish  # noqa: E402
import season  # noqa: E402
import stations as stn  # noqa: E402


def step(name, fn, default=None):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        log(f"{name} failed:\n{traceback.format_exc()[-700:]}")
        return default


# ---------------------------------------------------------------- Southwest PL (live)
def scrape_sw_pl():
    for url in CFG["pl_live_sources"]:
        try:
            html = http(url, timeout=60)
        except Exception as e:  # noqa: BLE001
            log(f"PL page {url} failed: {e}")
            continue
        text = re.sub(r"&nbsp;|\s+", " ", re.sub(r"<[^>]+>", " ", html))
        m = re.search(r"Southwest\s+([1-5])\s+(\d{1,2}/\d{1,2}/\d{2,4})", text)
        if m:
            since = None
            for fmt in ("%m/%d/%y", "%m/%d/%Y"):
                try:
                    since = dt.datetime.strptime(m.group(2), fmt).date()
                    break
                except ValueError:
                    pass
            return int(m.group(1)), since, url
        m = re.search(r"Southwest\s*(?:Area)?\s*(?:\(PL\s*)?([1-5])\b", text)
        if m:
            return int(m.group(1)), None, url
    return None, None, None


def pl_from_imsr(days_back=45):
    """Southwest PL from NICC's daily situation reports ("Southwest Area (PL x)"), which the IMSR step
    reads every run (including today's report). The PL holds until the next report, so each report's
    level is carried forward to the day before the next one (or to today)."""
    path = os.path.join(STORE, "imsr", "parsed.csv")
    if not os.path.exists(path):
        return None
    p = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["sw_pl"]).sort_values("date")
    cut = pd.Timestamp(TODAY) - pd.Timedelta(days=days_back)
    p = p[p["date"] >= cut]
    if p.empty:
        return None
    rows = []
    dates = list(p["date"]) + [pd.Timestamp(TODAY) + pd.Timedelta(days=1)]
    for (d, lvl), nxt in zip(zip(p["date"], p["sw_pl"]), dates[1:]):
        for day in pd.date_range(d, min(nxt - pd.Timedelta(days=1), pd.Timestamp(TODAY))):
            rows.append((day, int(lvl)))
    return pd.DataFrame(rows, columns=["date", "pl"])


def update_pl():
    path = os.path.join(STORE, "pl_live.csv")
    live = pd.read_csv(path, parse_dates=["date"]) if os.path.exists(path) else pd.DataFrame(columns=["date", "pl"])
    new = pl_from_imsr()
    src = "NICC situation report"
    if new is None or new.empty:
        level, since, src = scrape_sw_pl()
        if level is None:
            log("Southwest PL: no recent reading (IMSR or SWCC page); will retry")
            return
        new = pd.DataFrame({"date": [pd.Timestamp(TODAY)], "pl": [level]})
    live = pd.concat([live[~live["date"].isin(new["date"])], new]).sort_values("date")
    live.to_csv(path, index=False, date_format="%Y-%m-%d")
    log(f"Southwest PL {int(new['pl'].iloc[-1])} today (from {src}; {len(new)} recent days recorded)")


# ---------------------------------------------------------------- build
BUILT = {}   # pieces of the daily build reused by the export


def build(stations, psa_gj, areas, excl, bp):
    ids_all = [s["station_id"] for s in stations]
    area_ids = [s["station_id"] for s in stations if s.get("in_area")]
    key_ids = [s["station_id"] for s in stations if s.get("key")]
    long = fems.load_long(ids_all)

    parts = []
    if long is not None and len(long):
        fd = fems.area_daily(long, area_ids)
        fd.to_csv(os.path.join(DATA, "fems_daily.csv"), float_format="%.2f")
        parts.append(fd)

    # official PSA ERCy / BI (workbook method)
    psa_off, psa_fc = pd.DataFrame(), None
    if bp and long is not None and len(long):
        erc_col = fems.find_col(long.columns, "erc", "energy_release_component")
        bi_col = fems.find_col(long.columns, "bi", "burning_index")
        if erc_col and bi_col:
            psa_off = breakpoints.psa_daily(long[long["station"].isin(key_ids)], bp, erc_col, bi_col)
            if len(psa_off):
                psa_off.to_csv(os.path.join(DATA, "psa_official.csv"), index=False, float_format="%.2f")
                parts.append(breakpoints.sw_summary(psa_off))
        else:
            log(f"PSA averages: couldn't find ERC/BI columns in FEMS data ({[c for c in long.columns][:10]})")

    fire_df = fires.load(areas, excl)
    BUILT["fires"] = fire_df
    if fire_df is not None:
        fsw = fires.daily(fire_df)
        fsw.to_csv(os.path.join(DATA, "fires_daily.csv"))
        parts.append(fsw)


    im = imsr.daily()
    if im is not None:
        parts.append(im[["imsr_sw_acres_growth"]])
        im.to_csv(os.path.join(DATA, "imsr_daily.csv"), float_format="%.1f")

    idx = pd.date_range(f"{CFG['start_year']}-01-01", pd.Timestamp(LAST_FULL_DAY))
    sw = pd.concat([p.reindex(idx) for p in parts], axis=1) if parts else pd.DataFrame(index=idx)
    sw.index.name = "date"
    sw.to_csv(os.path.join(DATA, "sw_inputs.csv"), float_format="%.3f")

    # per-PSA inputs
    os.makedirs(os.path.join(DATA, "psa"), exist_ok=True)
    os.makedirs(os.path.join(STORE, "psa_inputs"), exist_ok=True)
    psa_tables = {}
    codes = sorted({s.get("psa") for s in stations if s.get("psa")} | set(psa_off["psa"].unique() if len(psa_off) else []))
    for code in codes:
        pp = []
        ids = [s["station_id"] for s in stations if s.get("psa") == code and s.get("in_area")]
        if long is not None and ids:
            pp.append(fems.area_daily(long, ids))
        if len(psa_off):
            o = psa_off[psa_off["psa"] == code].set_index("date")[["erc_avg", "bi_avg", "erc_pct", "bi_pct"]]
            pp.append(o.add_prefix("psa_"))
        if fire_df is not None:
            pp.append(fires.daily(fire_df, code))
        if pp:
            t = pd.concat([p.reindex(idx) for p in pp], axis=1)
            t.index.name = "date"
            t.to_csv(os.path.join(STORE, "psa_inputs", f"{code}_inputs.csv"), float_format="%.3f")
            psa_tables[code] = t

    step("map files", lambda: publish.write_all(stations, psa_gj, long, psa_off, psa_fc, fire_df,
                                                {c: analyze.friendly(c) for c in (long.columns if long is not None else [])}))

    # forecast
    pl = pd.read_csv(os.path.join(DATA, "sw_pl.csv"), parse_dates=["date"]).set_index("date")["pl"]
    step("forecast", lambda: forecast.run(sw, psa_tables, pl))
    return codes


# ---------------------------------------------------------------- history backfill progress
def backfill_report(progress, stations, complete):
    """Where the history backfill stands, by source and year. Saved to the 'data' branch every run
    (so the site can show it between daily runs) and to the site's data folder."""
    done = progress["done"]
    ids = [str(s["station_id"]) for s in stations]
    years = list(range(CFG["start_year"], TODAY.year + 1))
    last_full = TODAY - dt.timedelta(days=1)
    imsr_days = {k[5:] for k in done if k.startswith("imsr/")}
    imsr_unavail = sum(1 for k, v in done.items() if k.startswith("imsr/") and v == "unavailable")
    try:
        imsr_days |= set(pd.read_csv(imsr.PARSED, dtype={"date": str})["date"].str[:10])
    except Exception:  # noqa: BLE001
        pass
    rows, tot = [], {"nfdr": [0, 0], "wx": [0, 0], "fires": [0, 0], "imsr": [0, 0]}
    for y in years:
        r = {"year": y}
        for kind in ("nfdr", "wx"):
            n = sum(1 for sid in ids if done.get(f"{kind}/{sid}/{y}"))
            r[kind] = round(n / len(ids), 3) if ids else 0
            tot[kind][0] += n
            tot[kind][1] += len(ids)
        r["fires"] = 1 if done.get(f"fires/{y}") else 0
        tot["fires"][0] += r["fires"]
        tot["fires"][1] += 1
        span = (min(dt.date(y, 12, 31), last_full) - dt.date(y, 1, 1)).days + 1
        n = sum(1 for d in imsr_days if d[:4] == str(y))
        r["imsr"] = round(min(n, span) / span, 3) if span > 0 else 1
        tot["imsr"][0] += min(n, span)
        tot["imsr"][1] += max(span, 0)
        rows.append(r)
    pct = {k: round(100 * a / b, 1) if b else 0 for k, (a, b) in tot.items()}
    overall = round(sum(pct.values()) / len(pct), 1)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="minutes") + "Z"
    hist_path = os.path.join(STORE, "backfill_history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    hist = (hist + [{"utc": now, "mode": RUN_MODE, "overall": overall, **pct}])[-500:]
    json.dump(hist, open(hist_path, "w"), indent=0)
    # pace: percentage points gained per hour over the last day of runs
    eta_hours = None
    recent = [h for h in hist if h["utc"] >= (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours=24)).isoformat(timespec="minutes")]
    if not complete and len(recent) >= 2:
        t0 = dt.datetime.fromisoformat(recent[0]["utc"].rstrip("Z"))
        t1 = dt.datetime.fromisoformat(recent[-1]["utc"].rstrip("Z"))
        gain, hours = recent[-1]["overall"] - recent[0]["overall"], (t1 - t0).total_seconds() / 3600
        if gain > 0 and hours > 0:
            eta_hours = round((100 - overall) / (gain / hours), 1)
    rep = {"updated_utc": now, "run_mode": RUN_MODE, "run_minutes": round(minutes_used(), 1), "complete": complete,
           "start_year": CFG["start_year"], "stations": len(ids), "overall_pct": overall, "pct": pct,
           "eta_hours": eta_hours, "imsr_unavailable_days": imsr_unavail, "years": rows, "history": hist[-200:],
           "limits": CFG.get("run_limits", {}).get(RUN_MODE, {})}
    dump_json(rep, os.path.join(STORE, "backfill.json"), indent=0)
    dump_json(rep, os.path.join(DATA, "backfill.json"), indent=0)
    names = {"nfdr": "FEMS NFDRS", "wx": "FEMS weather", "fires": "Fire starts", "imsr": "IMSR reports"}
    log(f"Backfill: {overall}% overall (" + ", ".join(f"{names[k]} {v}%" for k, v in pct.items()) + ")"
        + (f"; about {eta_hours} h to go at the current pace" if eta_hours else ""))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:   # shows on the run's Summary page in the Actions tab
        with open(summary, "a") as f:
            f.write(f"### History backfill: {'complete' if complete else f'{overall}% loaded'}\n\n"
                    f"Run mode: **{RUN_MODE}**, {minutes_used():.0f} min\n\n| Source | Loaded |\n|---|---|\n"
                    + "".join(f"| {names[k]} | {v}% |\n" for k, v in pct.items())
                    + (f"\nAbout {eta_hours} hours to go at the current pace.\n" if eta_hours else ""))


def main():
    progress = load_progress()
    bp = step("breakpoints", breakpoints.load)
    if bp:
        dump_json({k: v for k, v in bp.items() if k != "modified"}, os.path.join(DATA, "breakpoints.json"), indent=0)
        log(f"Breakpoints: {len(bp['stations'])} key stations in {len({s['psa'] for s in bp['stations']})} PSAs ({bp['erc_label']})")
    res = step("stations", lambda: stn.get(progress, bp), ([], None, []))
    stations, areas, excl = res
    psa_gj = json.load(open(os.path.join(STORE, "sw_psas.geojson"))) if os.path.exists(os.path.join(STORE, "sw_psas.geojson")) else None
    save_progress(progress)

    log(f"Run mode: {RUN_MODE}")
    done_fems = step("FEMS", lambda: fems.update(progress, stations)); save_progress(progress)  # noqa: E702
    done_fires = step("fires", lambda: fires.update(progress)); save_progress(progress)  # noqa: E702
    done_imsr = step("IMSR", lambda: imsr.update(progress, limit("imsr_minutes") or CFG["imsr"]["max_minutes_per_run"],
                                                 limit("imsr_days") or CFG["imsr"]["max_days_per_run"])); save_progress(progress)  # noqa: E702
    complete = bool(stations) and bool(done_fems) and bool(done_fires) and bool(done_imsr)
    progress["notes"]["backfill_complete"] = complete
    log(f"History backfill: {'complete' if complete else 'still filling'} "
        f"(FEMS {'done' if done_fems else 'more to go'}, fires {'done' if done_fires else 'more to go'}, "
        f"IMSR {'done' if done_imsr else 'more to go'}); {minutes_used():.1f} min so far")
    save_progress(progress)
    step("backfill report", lambda: backfill_report(progress, stations, complete))
    if RUN_MODE == "catchup":
        hist_path = os.path.join(STORE, "run_log.json")
        hist = (json.load(open(hist_path)) if os.path.exists(hist_path) else []) + LOG
        json.dump(hist[-400:], open(hist_path, "w"), indent=0)
        return   # history only; the 3 AM run rebuilds the site with everything gathered
    step("PL", update_pl)
    import_pl.main()

    codes = step("build", lambda: build(stations, psa_gj, areas, excl, bp), [])

    ids = [s["station_id"] for s in stations]
    need = len(ids) * (TODAY.year - CFG["start_year"] + 1) * 2
    have = sum(1 for k in progress["done"] if k.count("/") == 2 and k.split("/")[1] in set(ids))
    hist_path = os.path.join(STORE, "run_log.json")
    hist = (json.load(open(hist_path)) if os.path.exists(hist_path) else []) + LOG
    json.dump(hist[-400:], open(hist_path, "w"), indent=0)
    imsr_days = sum(1 for k in progress["done"] if k.startswith("imsr/"))
    total_days = (TODAY - dt.date(CFG["start_year"], 1, 1)).days
    dump_json({
        "updated_utc": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="minutes") + "Z",
        "stations": [{k: s.get(k) for k in ("station_id", "station_name", "state", "psa", "key", "in_area", "latitude", "longitude")} for s in stations],
        "fems_backfill_pct": round(100 * have / need, 1) if need else 0,
        "imsr_backfill_pct": round(100 * imsr_days / total_days, 1) if total_days else 0,
        "fire_years_done": sorted(k for k in progress["done"] if k.startswith("fires/")),
        "psas": codes or [],
        "run_minutes": round(minutes_used(), 1),
        "log": hist[-80:],
    }, os.path.join(DATA, "status.json"), indent=0)
    analyze.main(codes or [], progress)
    save_progress(progress)
    step("best fit", lambda: bestfit.run(codes or [], progress, analyze))
    step("summer guide", lambda: season.run(analyze))
    step("export", lambda: export.run(stations, BUILT.get("fires")))
    progress["notes"]["last_daily_run"] = TODAY.isoformat()
    save_progress(progress)


if __name__ == "__main__":
    sys.exit(main())
