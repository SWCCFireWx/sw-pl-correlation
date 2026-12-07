"""Full-history download: everything the site uses, back to the start year, in one zip.

Built on the daily run only (not the hourly catch-up runs). Files inside the zip:
  southwest_daily.csv   one row per day: SW PL + every Southwest-wide value
  psa_daily.csv         one row per PSA per day: that PSA's values
  stations_daily.csv    one row per station per day: every FEMS NFDRS and weather value
  fires.csv             one row per wildfire start (date, PSA, acres, cause, location)
  stations.csv          station list (ID, name, state, PSA, key station, location)
  README.txt            what each column means, sources and date coverage
A smaller zip with only southwest_daily.csv is written too, for a quick download.
"""
import datetime as dt
import glob
import io
import os
import zipfile

import pandas as pd

from common import CFG, DATA, LAST_FULL_DAY, STORE, dump_json, log
import analyze
import fems

OUT = os.path.join(DATA, "export")
FULL = "sw_pl_full_dataset.zip"
SMALL = "sw_pl_southwest_daily.zip"
GROUPS = [   # (label, column prefix) - "all sources present" needs one value from each
    ("Southwest PL", "pl"), ("FEMS station values", "fems_"), ("FEMS weather", "wx_"),
    ("PSA ERC/BI percentiles (workbook method)", "psa_"), ("Fire starts", "fire_"), ("IMSR daily acres", "imsr_"),
]


def _label(code):
    if code in ("date", "pl", "pl_source", "all_sources_present", "psa", "psa_name", "station_id", "station_name"):
        return code
    try:
        return analyze.friendly(code)
    except Exception:  # noqa: BLE001
        return code


def _csv(df):
    b = io.StringIO()
    df.to_csv(b, index=False, float_format="%.3f", date_format="%Y-%m-%d")
    return b.getvalue().encode()


def run(stations, fire_df=None):
    os.makedirs(OUT, exist_ok=True)
    start, end = pd.Timestamp(f"{CFG['start_year']}-01-01"), pd.Timestamp(LAST_FULL_DAY)
    labels = {}

    # ---- Southwest, one row per day
    sw = pd.read_csv(os.path.join(DATA, "sw_inputs.csv"), parse_dates=["date"])
    pl = pd.read_csv(os.path.join(DATA, "sw_pl.csv"), parse_dates=["date"]).rename(columns={"source": "pl_source"})
    sw = pd.DataFrame({"date": pd.date_range(start, end)}).merge(pl, on="date", how="left").merge(sw, on="date", how="left")
    present = {}
    for name, pre in GROUPS:
        cols = [c for c in sw.columns if (c == pre if pre == "pl" else c.startswith(pre)) and not c.endswith("__pct_extreme")]
        if cols:
            present[name] = sw[cols].notna().any(axis=1)
    allp = pd.concat(present, axis=1).all(axis=1) if present else pd.Series(False, index=sw.index)
    sw.insert(3, "all_sources_present", allp.map({True: "yes", False: "no"}))
    first_all = sw.loc[allp, "date"].min() if allp.any() else None
    coverage = {name: {"first": sw.loc[m, "date"].min().strftime("%Y-%m-%d") if m.any() else None,
                       "last": sw.loc[m, "date"].max().strftime("%Y-%m-%d") if m.any() else None,
                       "days": int(m.sum())} for name, m in present.items()}
    labels.update({c: _label(c) for c in sw.columns})
    sw_csv = _csv(sw)

    # ---- per PSA
    names = {s.get("psa"): s.get("psa_name") for s in stations if s.get("psa")}
    frames = []
    for f in sorted(glob.glob(os.path.join(STORE, "psa_inputs", "*_inputs.csv"))):
        code = os.path.basename(f).split("_inputs")[0]
        d = pd.read_csv(f, parse_dates=["date"])
        d = d[(d["date"] >= start) & (d["date"] <= end)]
        d.insert(1, "psa", code)
        d.insert(2, "psa_name", names.get(code) or "")
        frames.append(d)
    psa = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    labels.update({c: _label(c) for c in psa.columns})

    # ---- per station
    meta = pd.DataFrame([{"station_id": str(s["station_id"]), "station_name": s.get("station_name"), "state": s.get("state"),
                          "psa": s.get("psa"), "key_station": "yes" if s.get("key") else "no",
                          "in_sw_psas": "yes" if s.get("in_area") else "no",
                          "latitude": s.get("latitude"), "longitude": s.get("longitude")} for s in stations])
    long = fems.load_long([s["station_id"] for s in stations])
    st = pd.DataFrame()
    if long is not None and len(long):
        long = long.rename(columns={"station": "station_id"})
        long["station_id"] = long["station_id"].astype(str)
        st = meta[["station_id", "station_name", "psa"]].merge(long, on="station_id", how="right")
        st = st.sort_values(["date", "station_id"])
        st = st[["date"] + [c for c in st.columns if c != "date"]]
        labels.update({c: _label(c) for c in st.columns})

    # ---- individual fires
    fz = pd.DataFrame()
    if fire_df is not None and len(fire_df):
        keep = [c for c in ("date", "psa", "IncidentName", "acres", "FireCause", "lightning", "human", "lat", "lon",
                            "UniqueFireIdentifier", "POOState") if c in fire_df.columns]
        fz = fire_df[keep].copy()
        fz = fz[(fz["date"] >= start) & (fz["date"] <= end)].sort_values("date")

    # ---- README
    today = dt.date.today().isoformat()
    lines = [
        "Southwest PL correlation project: full dataset",
        f"Built {today}. Days {start:%Y-%m-%d} to {end:%Y-%m-%d} (complete days only, through yesterday).",
        (f"Every source has data from {first_all:%Y-%m-%d} on (column all_sources_present = yes)."
         if first_all is not None else "Not every source has data yet; see the coverage below."),
        "",
        "FILES",
        "  southwest_daily.csv  one row per day: SW PL and every Southwest-wide value",
        "  psa_daily.csv        one row per PSA per day",
        "  stations_daily.csv   one row per RAWS station per day (FEMS NFDRS fuel model Y, plus daily weather)",
        "  fires.csv            one row per wildfire start in the SW PSAs (Grand Canyon NP left out)",
        "  stations.csv         station list",
        "",
        "COVERAGE (first day, last day, days with data)",
    ] + [f"  {k}: {v['first']} to {v['last']}, {v['days']} days" for k, v in coverage.items()] + [
        "",
        "NOTES",
        "  Southwest and PSA FEMS values are the median across stations in the area that day.",
        "  '% of stations in their highest 10%' columns count stations at or past their own 90th percentile.",
        "  PSA ERC/BI percentiles follow the breakpoints workbook (raw/breakpoints.xlsx).",
        "  pl_source: sheet = PL_Levels.xlsx, leap_fill = Feb 29 filled from the days around it, imsr/live = read from reports.",
        "  Blank cells mean no data for that day.",
        "",
        "COLUMNS (column name = description)",
    ] + [f"  {c} = {lab}" for c, lab in labels.items() if c != lab]
    readme = "\n".join(lines).encode()

    def write(name, parts):
        tmp = os.path.join(OUT, name + ".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for fn, data in parts:
                z.writestr(fn, data)
        os.replace(tmp, os.path.join(OUT, name))
        return os.path.getsize(os.path.join(OUT, name))

    parts = [("README.txt", readme), ("southwest_daily.csv", sw_csv)]
    small = write(SMALL, parts)
    if len(psa):
        parts.append(("psa_daily.csv", _csv(psa)))
    if len(st):
        parts.append(("stations_daily.csv", _csv(st)))
    if len(fz):
        parts.append(("fires.csv", _csv(fz)))
    parts.append(("stations.csv", _csv(meta)))
    full = write(FULL, parts)
    man = {"built": today, "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}",
           "all_sources_from": first_all.strftime("%Y-%m-%d") if first_all is not None else None,
           "coverage": coverage,
           "files": {"full": {"name": FULL, "bytes": full, "rows": {"southwest_daily": len(sw), "psa_daily": len(psa),
                                                                   "stations_daily": len(st), "fires": len(fz), "stations": len(meta)}},
                     "small": {"name": SMALL, "bytes": small, "rows": {"southwest_daily": len(sw)}}}}
    dump_json(man, os.path.join(OUT, "export.json"), indent=0)
    log(f"Export: full dataset {full / 1e6:.1f} MB ({len(st):,} station-days), Southwest daily {small / 1e6:.2f} MB"
        + (f"; all sources from {first_all:%Y-%m-%d}" if first_all is not None else ""))
