"""Bordu glacier surface mass balance model and its input data.

Python version of the MATLAB model (calc_massbal.m with the settings of massbal_2627.m):
a surface energy balance on 3-hourly steps for seven elevation bands, driven by
temperature and precipitation at Tian Shan station and top-of-atmosphere insolation.
Balance years ("seasons") run from 1 October to 30 September; day 1 = 1 October.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATION = "Tian Shan (WMO 36982, 3659 m a.s.l.)"
STEPS_PER_DAY = 8

# --- model parameters (calc_massbal.m)
C0 = -217.0           # calibrated against the measured balances (W m-2)
C1 = 24.0             # W m-2 K-1
TAU = 0.626           # atmospheric transmissivity
ALB_SNOW, ALB_ICE, DSTAR = 0.75, 0.25, 0.003
LAPSE = -0.006        # K m-1
H_STATION = 3659.0    # m
PREC_GRAD, PREC_GRAD_TOP = 0.6, 4400.0   # mm m-1 up to 4400 m, constant above
LM, RHOW, DT = 334000.0, 1000.0, 3 * 3600.0
PREC_TOTAL_RUNNING = 370.0  # mm: annual total used for the gradient while a season runs
SNOW_LINE_MIN = 0.005       # m w.e. of snow for a band to count as snow covered

# --- per season, as in massbal_2627.m / load_insoldata.m / calc_massbal.m
# insolation series, initial snow (0.03 m w.e. on 1 October; "high" = only above 4100 m)
# and whether that initial snow is removed from the reported snow depth afterwards
SEASONS = {
    "2015-2016": ("1516", "all", True),  "2016-2017": ("1617", None, False),
    "2017-2018": ("1718", "high", True), "2018-2019": ("1819", "all", True),
    "2019-2020": ("1920", None, False),  "2020-2021": ("2021", None, False),
    "2021-2022": ("1718", None, False),  "2022-2023": ("1718", None, False),
    "2023-2024": ("1516", "all", True),  "2024-2025": ("1617", "all", True),
    "2025-2026": ("1718", "all", False), "2026-2027": ("1718", "all", False),
}
# seasons before 2015-2016 come from rp5 (added 2026-12-04); 2007-2008 misses 19 days in May
# and 26 days in July 2008 (temperature interpolated, no precipitation) and is left out
UNCERTAIN = {"2007-2008": "19 days in May and 26 days in July 2008 without observations"}
FIXED_PREC_TOTAL = {"2026-2027": PREC_TOTAL_RUNNING}


def season_of(t: dt.datetime | dt.date) -> str:
    y = t.year if t.month >= 10 else t.year - 1
    return f"{y}-{y + 1}"


def season_start(name: str) -> dt.date:
    return dt.date(int(name[:4]), 10, 1)


def season_days(name: str) -> int:
    return (season_start(name).replace(year=int(name[5:])) - season_start(name)).days


def short(name: str) -> str:
    return f"{name[2:4]}/{name[7:9]}"


def settings(name: str):
    """Insolation column, initial snow and correction; new seasons follow 2025-2026."""
    if name in SEASONS:
        return SEASONS[name]
    return ("1516" if season_days(name) == 366 else "1718", "all", False)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def calc_massbal(elev, temp, prec, insol, prec_total, init_snow, correct):
    """Cumulative mass balance and snow depth (m w.e.) at the start of every step (n+1 values)."""
    n = len(temp)
    t = temp + LAPSE * (elev - H_STATION)
    if prec_total is None:
        prec_total = np.nansum(prec)
    ratio = (prec_total + PREC_GRAD * (min(elev, PREC_GRAD_TOP) - H_STATION)) / 1000 / prec_total
    p = prec * ratio
    acc = np.where(t < 0.5, p, np.where(t < 2.5, p * (2.5 - t) / 2, 0.0))
    mb, ds = np.zeros(n + 1), np.zeros(n + 1)
    ds[0] = init_snow
    m, d = 0.0, init_snow
    k = -DT / (LM * RHOW)
    for i in range(n):
        albedo = ALB_SNOW + (ALB_ICE - ALB_SNOW) * math.exp(-d / DSTAR)
        psi = (1 - albedo) * TAU * insol[i] + C1 * t[i] + C0
        abl = psi * k if psi > 0 else 0.0
        d = max(d + acc[i] + abl, 0.0)
        m = m + acc[i] + abl
        mb[i + 1], ds[i + 1] = m, d
    if correct:
        ds = np.maximum(ds - init_snow, 0.0)
    return mb, ds


def load_inputs():
    met = pd.read_csv(DATA / "meteo_3h.csv", parse_dates=["time"])
    met["season"] = [season_of(t) for t in met["time"]]
    insol = pd.read_csv(DATA / "insolation.csv", index_col="step", dtype={"step": int})
    insol.columns = insol.columns.astype(str)
    area = pd.read_csv(DATA / "area.csv", index_col="season")
    measured = pd.read_csv(DATA / "measured.csv", index_col="season")
    return met, insol, area, measured


def run():
    """Runs every season; returns the tables used by the website."""
    met, insol, area, measured = load_inputs()
    elev = [int(e) for e in area.columns]
    glacier, bands, snow, annual, meteo = [], [], [], [], []
    seasons = [x for x in sorted(met["season"].unique()) if x not in UNCERTAIN]
    for name in seasons:
        m = met[met["season"] == name]
        temp, prec = m["temp"].to_numpy(float), m["precip"].to_numpy(float)
        n = len(temp)
        complete = n >= season_days(name) * STEPS_PER_DAY
        col, init, correct = settings(name)
        prec_total = FIXED_PREC_TOTAL.get(name, None if complete else PREC_TOTAL_RUNNING)
        a = (area.loc[name] if name in area.index
             else area.iloc[0] if name < area.index[0] else area.iloc[-1])
        q = insol[col].to_numpy(float)
        mbs, dss = [], []
        for e in elev:
            init_snow = 0.03 if init == "all" or (init == "high" and e > 4100) else 0.0
            mb, ds = calc_massbal(e, temp, prec, q, prec_total, init_snow, correct)
            mbs.append(mb)
            dss.append(ds)
        mbs, dss = np.array(mbs), np.array(dss)
        w = a.to_numpy(float)
        days = n // STEPS_PER_DAY
        idx = STEPS_PER_DAY * np.arange(1, days + 1)        # state at the end of each day
        dates = [season_start(name) + dt.timedelta(days=d) for d in range(days)]
        gw = w @ mbs / w.sum()
        glacier.append(pd.DataFrame({"season": name, "date": dates, "day": np.arange(1, days + 1),
                                     "smb": gw[idx]}))
        bands.append(pd.DataFrame({"season": name, "date": dates, "day": np.arange(1, days + 1),
                                   **{f"smb_{e}": mbs[i, idx] for i, e in enumerate(elev)},
                                   **{f"snow_{e}": dss[i, idx] for i, e in enumerate(elev)}}))
        snow.append(pd.DataFrame({"season": name, "date": dates, "day": np.arange(1, days + 1),
                                  "snowline": [snow_line(elev, dss[:, j]) for j in idx]}))
        t = temp[: days * STEPS_PER_DAY].reshape(days, STEPS_PER_DAY)
        p = prec[: days * STEPS_PER_DAY].reshape(days, STEPS_PER_DAY)
        meteo.append(pd.DataFrame({"season": name, "date": dates, "day": np.arange(1, days + 1),
                                   "tmin": np.nanmin(t, 1), "tmax": np.nanmax(t, 1),
                                   "tmean": np.nanmean(t, 1), "precip": np.nansum(p, 1)}))
        if complete:
            end = mbs[:, n - 1]          # as the MATLAB model: balance before the last step
            for i, e in enumerate(elev):
                annual.append({"season": name, "band": str(e), "area_km2": w[i], "modelled": end[i],
                               "measured": measured.loc[name, str(e)] if name in measured.index else np.nan})
            annual.append({"season": name, "band": "glacier", "area_km2": w.sum(),
                           "modelled": w @ end / w.sum(),
                           "measured": measured.loc[name, "glacier"] if name in measured.index else np.nan})
    last = met["time"].iloc[-1]
    info = {"season": seasons[-1], "c0": C0, "last_observation": last.isoformat(timespec="minutes")}
    cat = lambda x: pd.concat(x, ignore_index=True)  # noqa: E731
    return {"glacier": cat(glacier), "bands": cat(bands), "snowline": cat(snow),
            "annual": pd.DataFrame(annual), "meteo": cat(meteo), "info": info}


def snow_line(elev, depth) -> float:
    """Lowest elevation above which every band has snow, interpolated between bands.
    Clipped to the lowest and highest band."""
    cov = depth > SNOW_LINE_MIN
    if cov.all():
        return float(elev[0])
    if not cov[-1]:
        return float(elev[-1])
    i = int(np.where(~cov)[0][-1])              # highest band without snow
    e0, e1, d0, d1 = elev[i], elev[i + 1], depth[i], depth[i + 1]
    f = (SNOW_LINE_MIN - d0) / (d1 - d0) if d1 != d0 else 1.0
    return float(e0 + min(max(f, 0.0), 1.0) * (e1 - e0))


ROUND = {"smb": 4, "snowline": 0, "measured": 3, "modelled": 4, "area_km2": 3,
         "tmin": 1, "tmax": 1, "tmean": 2, "precip": 1}


def to_csv(df: pd.DataFrame, path: Path):
    df = df.copy()
    for c in df.columns:
        if c in ROUND or c.startswith(("smb_", "snow_")):
            df[c] = df[c].round(ROUND.get(c, 4))
    df.to_csv(path, index=False, lineterminator="\n")
