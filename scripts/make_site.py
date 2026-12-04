#!/usr/bin/env python3
"""Builds the figures and the web page from data/.

    python scripts/make_site.py --out _site
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bordu as b  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# Blue = this season (categorical slot 1), orange = modelled next to measured (slot 2),
# red = temperature; earlier seasons in grey; text always in neutral ink.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  blue="#257de0", orange="#f47230", red="#ec4647", band1="#f0f0f0", band2="#dedede",
                  past="#d4d4d4", prev="#666666",
                  years=["#f9c9a5", "#f47230", "#b8400c", "#5e1f05"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 blue="#338ced", orange="#e76624", red="#eb6263", band1="#2b2b2b", band2="#3a3a3a",
                 past="#3f3f3f", prev="#9c9c9c",
                 years=["#5a2a12", "#a8481a", "#e76624", "#ffc49c"]),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------

def num(x, dec=2, sign=False, unit=""):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:+.{dec}f}" if sign else f"{x:.{dec}f}"
    if s.lstrip("+-−").strip("0.") == "":       # no "+0.00" or "−0.0"
        s = s.lstrip("+-")
    return s.replace("-", "−") + unit


def mwe(x, dec=2):
    return num(x, dec, sign=True, unit=" m w.e.")


def date_en(d: dt.date, year=True) -> str:
    return f"{d.day} {MONTHS[d.month - 1]}" + (f" {d.year}" if year else "")


def ordinal(n: int) -> str:
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def style_axes(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=t["ink2"], length=0, labelsize=9)
    ax.grid(True, which="major", color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(t["ink"])
    ax.xaxis.label.set_color(t["ink2"])
    ax.yaxis.label.set_color(t["ink2"])


def season_axis(ax, t):
    """x = day of the balance year (0 = 1 October); month boundaries as grid lines."""
    starts = [0]
    for m in SEASON_MONTHS:
        y = 2001 if m >= 10 else 2002
        nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
        starts.append((nxt - dt.date(2001, 10, 1)).days)
    ax.set_xticks(starts)
    ax.set_xticklabels([])
    ax.set_xticks([(a + c) / 2 for a, c in zip(starts[:-1], starts[1:])], minor=True)
    ax.set_xticklabels([MONTHS[m - 1] for m in SEASON_MONTHS], minor=True)
    ax.tick_params(axis="x", which="both", length=0, colors=t["ink2"])
    ax.set_xlim(0, 365)


def legend(ax, t, handles, **kw):
    leg = ax.legend(handles=handles, loc=kw.pop("loc", "upper left"), fontsize=8.5,
                    handlelength=1.6, borderaxespad=0.2, **kw)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    return leg


def end_label(ax, t, x, y, text, color, dy=0.0, dx=7, ha="left"):
    ax.plot([x], [y], "o", ms=5, color=color, mec=t["surface"], mew=1.5, zorder=5, clip_on=False)
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha=ha,
                fontsize=8.5, color=t["ink"], annotation_clip=False)


def header(fig, t, title, sub):
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.08 / h, title, ha="left", va="top", fontsize=12.5, weight="bold", color=t["ink"])
    fig.text(0.012, 1 - 0.36 / h, sub, ha="left", va="top", fontsize=9, color=t["ink2"])


def plot_top(fig, extra=0.0):
    return 1 - (0.68 + extra) / fig.get_figheight()


def save(fig, out: Path, name: str, theme: str, t):
    fig.savefig(out / f"{name}-{theme}.png", dpi=200, facecolor=t["surface"])
    plt.close(fig)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class Context:
    def __init__(self, d: dict):
        self.info = d["info"]
        self.glacier = d["glacier"]
        self.bands = d.get("bands")
        self.annual = d["annual"]
        self.meteo = d["meteo"]
        self.snow = d["snowline"].pivot(index="day", columns="season", values="snowline")
        self.season = self.info["season"]
        seasons = sorted(self.glacier["season"].unique())
        self.past = [s for s in seasons if s != self.season]
        self.prev = self.past[-1]
        self.ref = f"{b.short(self.past[0])} – {b.short(self.past[-1])}"
        self.wide = self.glacier.pivot(index="day", columns="season", values="smb")
        self.cur = self.wide[self.season].dropna()
        self.day = int(self.cur.index.max()) if len(self.cur) else 0
        self.through = (b.season_start(self.season) + dt.timedelta(days=self.day - 1)) if self.day else None
        self.elev = ([int(c[4:]) for c in self.bands.columns if c.startswith("smb_")]
                     if self.bands is not None else [])

    def past_at(self, day: int) -> pd.Series:
        return self.wide.loc[day, self.past] if day in self.wide.index else pd.Series(dtype=float)

    def profile(self, season: str, day: int) -> pd.Series | None:
        if self.bands is None:
            return None
        r = self.bands[(self.bands["season"] == season) & (self.bands["day"] == day)]
        return None if r.empty else pd.Series(r.iloc[0][[f"smb_{e}" for e in self.elev]].values,
                                              index=self.elev, dtype=float)

    def met(self, season: str) -> pd.DataFrame:
        return self.meteo[self.meteo["season"] == season].set_index("day")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def year_colors(n: int, t) -> list:
    """Ordinal ramp for earlier balance years: older = closer to the surface, recent = stronger."""
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("years", t["years"])
    return [ramp(k / max(n - 1, 1)) for k in range(n)]


def spread(ys, gap):
    """Label positions at least `gap` apart, as close as possible to the line ends."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for _ in range(50):
        moved = False
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < gap:
                mid = (pos[k] + pos[k - 1]) / 2
                pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


def fig_cumulative(c: Context, t):
    fig = plt.figure(figsize=(10, 6.4))
    ax = fig.add_axes([0.065, 0.07, 0.80, plot_top(fig) - 0.07])
    style_axes(ax, t)
    w = c.wide.reindex(range(0, 366))
    w.loc[0] = 0.0                                    # every season starts at 0 on 1 October
    past = w[c.past]
    mu, sd = past.mean(axis=1), past.std(axis=1, ddof=1)
    x = w.index.values
    cols = year_colors(len(c.past), t)
    ax.fill_between(x, mu - sd, mu + sd, color=t["band1"], lw=0)
    ax.axhline(0, color=t["axis"], lw=0.8)
    for s, col in zip(c.past, cols):
        ax.plot(x, w[s], color=col, lw=1.1)
    ax.plot(x, mu, color=t["ink"], lw=1.8, ls=(0, (4, 2)))
    cur = w[c.season].loc[: c.day]
    ax.plot(cur.index, cur, color=t["blue"], lw=2.6)
    if c.day:
        end_label(ax, t, c.day, cur.iloc[-1], num(cur.iloc[-1], 3, sign=True), t["blue"])

    lo = min(past.min().min(), (mu - sd).min())
    hi = max(past.max().max(), (mu + sd).max(), cur.max() if len(cur) else 0)
    ax.set_ylim(np.floor(lo * 2) / 2 - 0.1, np.ceil(hi * 4) / 4 + 0.05)
    # direct labels for every year at the right edge, pushed apart where lines end close together
    ends = [w[s].dropna().iloc[-1] for s in c.past] + [mu.loc[365]]
    names = [f"{b.short(s)}{'*' if s in b.UNCERTAIN else ''}  {num(v, 2, sign=True)}" for s, v in zip(c.past, ends)] + \
            [f"mean  {num(mu.loc[365], 2, sign=True)}"]
    colors = cols + [t["ink"]]
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * 0.145 / (ax.get_position().height * fig.get_figheight())
    for v, ly, name, col in zip(ends, spread(ends, gap), names, colors):
        ax.plot([365], [v], "o", ms=4.5, color=col, mec=t["surface"], mew=1.2, zorder=5, clip_on=False)
        ax.annotate(name, (365, v), xytext=(381, ly), textcoords="data", va="center", fontsize=8,
                    color=t["ink"] if name.startswith("mean") else t["ink2"], annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=3, shrinkB=0))
    season_axis(ax, t)
    ax.yaxis.set_major_formatter(lambda v, _: num(v, 1, sign=v != 0))
    ax.set_ylabel("m w.e.")
    legend(ax, t, [
        Line2D([], [], color=t["blue"], lw=2.6, label=f"{c.season} (to {date_en(c.through, False)})"
               if c.through else c.season),
        Line2D([], [], color=cols[0], lw=1.6, label=f"{c.past[0]} (oldest)"),
        Line2D([], [], color=cols[-1], lw=1.6, label=f"{c.past[-1]} (most recent)"),
        Line2D([], [], color=t["ink"], lw=1.8, ls=(0, (4, 2)), label=f"Mean {c.ref}"),
        Patch(color=t["band1"], label="± 1 standard deviation"),
    ], loc="lower left", ncol=2)
    header(fig, t, f"Cumulative glacier-wide mass balance, {c.season}",
           "Modelled surface mass balance since 1 October for every balance year since 2006 (measured from 2015); "
           "older years faint, recent years strong")
    return fig


def fig_profile(c: Context, t):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.11, top=plot_top(fig, 0.30), wspace=0.08)
    for ax in (ax1, ax2):
        style_axes(ax, t)
        ax.grid(True, axis="x", color=t["grid"], linewidth=0.6)
        ax.axvline(0, color=t["axis"], lw=0.8)
    ring = dict(marker="o", ms=6, mec=t["surface"], mew=1.2)

    # left: this season so far, with all earlier seasons on the same day
    cur = c.profile(c.season, c.day)
    past = pd.DataFrame({s: c.profile(s, c.day) for s in c.past}) if cur is not None else None
    if cur is not None:
        y = cur.index.values
        ax1.fill_betweenx(y, past.min(axis=1), past.max(axis=1), color=t["band1"], lw=0)
        ax1.plot(past.mean(axis=1), y, color=t["ink"], lw=1.4, ls=(0, (4, 2)))
        ax1.plot(cur.values, y, color=t["blue"], lw=2.2, **ring)
        lim = max(abs(past.values).max(), abs(cur.values).max()) * 1.15
        if past.values.min() >= 0 and cur.values.min() >= 0:
            ax1.set_xlim(-lim * 0.05, lim)
        legend(ax1, t, [Line2D([], [], color=t["blue"], lw=2.2, **ring, label=c.season),
                        Line2D([], [], color=t["ink"], lw=1.4, ls=(0, (4, 2)), label=f"Mean {c.ref}"),
                        Patch(color=t["band1"], label="Lowest – highest")], loc="upper left")
    ax1.set_title(f"So far: 1 Oct – {date_en(c.through, False)}" if c.through else "So far", pad=10)
    ax1.set_ylabel("Elevation (m a.s.l.)")
    ax1.set_xlabel("m w.e.")

    # right: complete balance years, measured
    a = c.annual[c.annual["band"] != "glacier"].copy()
    a["elev"] = a["band"].astype(int)
    m = a.pivot(index="elev", columns="season", values="measured").dropna(axis=1)
    y = m.index.values
    for s in m.columns[:-1]:
        ax2.plot(m[s], y, color=t["past"], lw=0.9)
    ax2.plot(m[m.columns[-1]], y, color=t["prev"], lw=1.4, **ring)
    ax2.plot(m.mean(axis=1), y, color=t["ink"], lw=1.4, ls=(0, (4, 2)))
    ax2.set_title("Complete balance years, measured", pad=10)
    ax2.set_xlabel("m w.e.")
    legend(ax2, t, [Line2D([], [], color=t["prev"], lw=1.4, **ring, label=m.columns[-1]),
                    Line2D([], [], color=t["past"], lw=1.2, label=f"{m.columns[0]} – {m.columns[-2]}"),
                    Line2D([], [], color=t["ink"], lw=1.4, ls=(0, (4, 2)), label=f"Mean {c.ref}")],
           loc="upper left")
    for ax in (ax1, ax2):
        dec = 2 if ax is ax1 else 1
        ax.xaxis.set_major_formatter(lambda v, _, dec=dec: num(v, dec, sign=v != 0))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax1.set_ylim(y.min() - 60, y.max() + 60)
    header(fig, t, "Mass balance by elevation",
           "Seven elevation bands; left modelled for this season, right the measured annual balance")
    return fig


def fig_annual(c: Context, t):
    ga = c.annual[c.annual["band"] == "glacier"].set_index("season")
    g = ga.dropna(subset=["measured"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=0.065, right=0.95, bottom=0.10, top=plot_top(fig, 0.30), wspace=0.18)
    for ax in (ax1, ax2):
        style_axes(ax, t)
        ax.axhline(0, color=t["axis"], lw=0.8)
    x = np.arange(len(ga))
    wd = 0.38
    n_old = int(ga["measured"].isna().sum())
    if n_old:                                       # years before the measurements
        ax1.axvspan(-0.6, n_old - 0.5, color=t["band1"], lw=0, zorder=0)
        ax1.annotate("no measurements", (n_old / 2 - 0.55, 0), xytext=(0, 6), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8, color=t["ink2"])
    for off, col, key in ((-wd / 2 - 0.02, t["blue"], "measured"), (wd / 2 + 0.02, t["orange"], "modelled")):
        ax1.bar(x + off, ga[key].fillna(0), width=wd, color=col, lw=0)
    for k, s_ in enumerate(ga.index):
        if s_ in b.UNCERTAIN:
            ax1.annotate("*", (k + wd / 2, ga.loc[s_, "modelled"]), xytext=(0, -9), textcoords="offset points",
                         ha="center", fontsize=10, color=t["ink"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([b.short(s) for s in ga.index], fontsize=7, rotation=90)
    ax1.set_xlim(-0.6, len(ga) - 0.4)
    ax1.set_title("Each balance year", pad=10)
    legend(ax1, t, [Patch(color=t["blue"], label="Measured"), Patch(color=t["orange"], label="Modelled")],
           loc="lower left", ncol=2)

    # modelled from the first year; a left-out year (2007-2008) is a gap that adds nothing.
    # Measured starts where the measurements start, at the modelled value of that moment.
    cum, xs, ys, start_meas = 0.0, [], [], None
    for s_, r in ga.iterrows():
        y0, y1 = int(s_[:4]), int(s_[5:])
        if xs and xs[-1] != y0:
            xs.append(np.nan); ys.append(np.nan)
        if start_meas is None and not np.isnan(r.measured):
            start_meas = (y0, cum)
        xs += [y0, y1]; ys += [cum, cum + r.modelled]
        cum += r.modelled
    ax2.plot(xs, ys, color=t["orange"], lw=2.2)
    xm = [start_meas[0]] + [int(s_[5:]) for s_ in g.index]
    cm = start_meas[1] + np.concatenate([[0], g["measured"].cumsum()])
    ax2.plot(xm, cm, color=t["blue"], lw=2.2)
    ax2.axvline(start_meas[0], color=t["axis"], lw=0.8, ls=":")
    end_label(ax2, t, xm[-1], cm[-1], num(cm[-1], 1, sign=True), t["blue"], dy=6 if cm[-1] > cum else -6)
    end_label(ax2, t, xs[-1], cum, num(cum, 1, sign=True), t["orange"], dy=-6 if cm[-1] > cum else 6)
    first = int(ga.index[0][:4])
    ax2.set_xticks(range(first, xs[-1] + 1, 4))
    ax2.tick_params(axis="x", labelsize=8)
    ax2.set_xlim(first - 0.3, xs[-1] + 0.3)
    gaps = [x for x in b.UNCERTAIN if first < int(x[:4]) < xs[-1]]
    ax2.set_title(f"Cumulative since 1 Oct {first}", pad=10)
    if gaps:
        ax2.annotate(f"{', '.join(b.short(x) for x in gaps)} left out", (0.98, 0.98), xycoords="axes fraction",
                     ha="right", va="top", fontsize=8, color=t["ink2"])
    legend(ax2, t, [Line2D([], [], color=t["blue"], lw=2.2, label="Measured"),
                    Line2D([], [], color=t["orange"], lw=2.2, label="Modelled")], loc="lower left")
    for ax in (ax1, ax2):
        ax.yaxis.set_major_formatter(lambda v, _: num(v, 1, sign=v != 0))
    ax1.set_ylabel("m w.e.")
    header(fig, t, "Glacier-wide mass balance per balance year",
           "Measured against modelled, for every complete balance year (1 October – 30 September)")
    return fig


def by_day(c: Context, col: str) -> pd.DataFrame:
    return pd.DataFrame({x: c.met(x)[col] for x in c.past}).reindex(range(1, 366))


def fig_temperature(c: Context, t):
    fig = plt.figure(figsize=(10, 4.6))
    ax = fig.add_axes([0.05, 0.08, 0.89, plot_top(fig) - 0.08])
    style_axes(ax, t)
    tn, tx = by_day(c, "tmin"), by_day(c, "tmax")
    sm = lambda v: v.rolling(7, center=True, min_periods=1).mean()  # noqa: E731
    x = tn.index.values
    ax.fill_between(x, tn.min(axis=1), tx.max(axis=1), color=t["band1"], lw=0)
    ax.fill_between(x, sm(tn.mean(axis=1)), sm(tx.mean(axis=1)), color=t["band2"], lw=0)
    ax.axhline(0, color=t["axis"], lw=0.8)
    now = c.met(c.season)
    if len(now):
        ax.plot(now.index, now["tmax"], color=t["red"], lw=1.3)
        ax.plot(now.index, now["tmin"], color=t["blue"], lw=1.3)
        d = now.index[-1]
        hi, lo = now["tmax"].iloc[-1], now["tmin"].iloc[-1]
        gap = 7 if hi - lo < 4 else 0
        end_label(ax, t, d, hi, num(hi, 1, unit="°"), t["red"], dy=gap)
        end_label(ax, t, d, lo, num(lo, 1, unit="°"), t["blue"], dy=-gap)
    season_axis(ax, t)
    ax.set_ylim(np.floor(tn.min().min() / 5) * 5 - 2, np.ceil(tx.max().max() / 5) * 5 + 2)
    ax.yaxis.set_major_formatter(lambda v, _: num(v, 0, unit="°"))
    legend(ax, t, [Line2D([], [], color=t["red"], lw=1.6, label=f"Daily maximum {c.season}"),
                   Line2D([], [], color=t["blue"], lw=1.6, label=f"Daily minimum {c.season}"),
                   Patch(color=t["band2"], label=f"Mean minimum – maximum {c.ref}"),
                   Patch(color=t["band1"], label=f"Lowest – highest {c.ref}")], loc="lower center", ncol=2)
    header(fig, t, f"Temperature at Tian Shan station, {c.season}",
           f"{b.STATION}; lowest and highest of the eight 3-hourly observations per day")
    return fig


def fig_precipitation(c: Context, t):
    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_axes([0.06, 0.09, 0.86, plot_top(fig) - 0.09])
    style_axes(ax, t)
    pc = by_day(c, "precip").cumsum()
    pc.loc[0] = 0
    pc = pc.sort_index()
    mu = pc.mean(axis=1)
    ax.fill_between(pc.index, pc.min(axis=1), pc.max(axis=1), color=t["band1"], lw=0)
    ax.plot(pc.index, pc[c.prev], color=t["prev"], lw=1.1)
    ax.plot(pc.index, mu, color=t["ink"], lw=1.4, ls=(0, (4, 2)))
    now = c.met(c.season)
    if len(now):
        p = pd.concat([pd.Series([0.0], index=[0]), now["precip"].cumsum()])
        ax.plot(p.index, p, color=t["blue"], lw=2.2)
        end_label(ax, t, p.index[-1], p.iloc[-1], f"{p.iloc[-1]:.0f} mm", t["blue"])
    end_label(ax, t, 365, mu.loc[365], f"mean {mu.loc[365]:.0f} mm", t["ink"])
    end_label(ax, t, 365, pc[c.prev].loc[365], f"{b.short(c.prev)}: {pc[c.prev].loc[365]:.0f} mm", t["prev"])
    season_axis(ax, t)
    ax.set_ylim(0, np.ceil(pc.max().max() / 100) * 100)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.set_ylabel("mm")
    legend(ax, t, [Line2D([], [], color=t["blue"], lw=2.2, label=c.season),
                   Line2D([], [], color=t["prev"], lw=1.1, label=c.prev),
                   Line2D([], [], color=t["ink"], lw=1.4, ls=(0, (4, 2)), label=f"Mean {c.ref}"),
                   Patch(color=t["band1"], label=f"Driest – wettest {c.ref}")], loc="upper left")
    header(fig, t, f"Cumulative precipitation at Tian Shan station, {c.season}",
           "Sum since 1 October of the 12-hourly precipitation reports (RRR)")
    return fig


def fig_snowline(c: Context, t):
    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_axes([0.07, 0.09, 0.86, plot_top(fig) - 0.09])
    style_axes(ax, t)
    sn = c.snow.reindex(range(1, 366))
    past = sn[c.past]
    x = sn.index.values
    ax.fill_between(x, past.min(axis=1), past.max(axis=1), color=t["band1"], lw=0)
    ax.plot(x, past.mean(axis=1), color=t["ink"], lw=1.4, ls=(0, (4, 2)))
    ax.plot(x, sn[c.prev], color=t["prev"], lw=1.1)
    cur = sn[c.season].dropna()
    if len(cur):
        ax.plot(cur.index, cur, color=t["blue"], lw=2.2)
        end_label(ax, t, cur.index[-1], cur.iloc[-1], f"{cur.iloc[-1]:.0f} m", t["blue"])
    season_axis(ax, t)
    lo, hi = min(c.elev), max(c.elev)
    ax.set_ylim(lo - 40, hi + 40)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.set_ylabel("m a.s.l.")
    legend(ax, t, [Line2D([], [], color=t["blue"], lw=2.2, label=c.season),
                   Line2D([], [], color=t["prev"], lw=1.1, label=c.prev),
                   Line2D([], [], color=t["ink"], lw=1.4, ls=(0, (4, 2)), label=f"Mean {c.ref}"),
                   Patch(color=t["band1"], label=f"Lowest – highest {c.ref}")], loc="upper left", ncol=2)
    header(fig, t, f"Modelled snow line, {c.season}",
           f"Lowest elevation above which all bands keep snow; {lo} m = snow down to the lowest band, "
           f"{hi} m = snow-free up to the highest band")
    return fig


# --------------------------------------------------------------------------
# Web page
# --------------------------------------------------------------------------

def tile(label, value, sub=""):
    sub_html = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
    return (f'<div class="tile"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>{sub_html}</div>')


VERSION = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M")  # new image URLs after every build


def figure(name, alt, caption):
    return f"""
    <figure class="card">
      <picture>
        <source srcset="{name}-dark.png?v={VERSION}" media="(prefers-color-scheme: dark)">
        <img src="{name}-light.png?v={VERSION}" alt="{html.escape(alt)}" loading="lazy">
      </picture>
      <figcaption>{html.escape(caption)}</figcaption>
    </figure>"""


def table(head, rows):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    res = b.run()
    c = Context(res)
    for theme, t in THEMES.items():
        save(fig_cumulative(c, t), out, "cumulative", theme, t)
        save(fig_profile(c, t), out, "profile", theme, t)
        save(fig_annual(c, t), out, "annual", theme, t)
        save(fig_snowline(c, t), out, "snowline", theme, t)
        save(fig_temperature(c, t), out, "temperature", theme, t)
        save(fig_precipitation(c, t), out, "precipitation", theme, t)
    (out / "data").mkdir(exist_ok=True)
    for k in ("glacier", "bands", "snowline", "annual", "meteo"):
        b.to_csv(res[k], out / "data" / f"{k}.csv")
    info = {**c.info, "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")}
    (out / "data" / "info.json").write_text(json.dumps(info, indent=2))
    g = c.annual[c.annual["band"] == "glacier"].set_index("season").dropna(subset=["measured"])
    last_meas = g.index[-1]
    now = c.met(c.season)
    k = c.day
    tiles_now, band_rows = [], []
    if k:
        cur = c.cur.loc[k]
        past = c.past_at(k)
        rank = int((past > cur).sum()) + 1
        p_now = now["precip"].sum()
        p_past = pd.Series({s: c.met(s)["precip"].loc[:k].sum() for s in c.past})
        t_now = now["tmean"].mean()
        t_past = pd.Series({s: c.met(s)["tmean"].loc[:k].mean() for s in c.past})
        tiles_now = [
            tile("Glacier-wide balance", mwe(cur, 3), f"modelled, 1 Oct – {date_en(c.through, False)}"),
            tile("Mean on this date", mwe(past.mean(), 3), f"{c.ref}"),
            tile("Rank", f"{ordinal(rank)} of {len(past) + 1}", "highest balance on this date first"),
            tile("Precipitation", f"{p_now:.0f} mm", f"mean on this date {p_past.mean():.0f} mm"),
            tile("Mean temperature", num(t_now, 1, unit=" °C"),
                 f"{num(t_now - t_past.mean(), 1, sign=True)} °C against the mean"),
        ]
        sl, sl_mean = c.snow.loc[k, c.season], c.snow.loc[k, c.past].mean()
        lo = min(c.elev)
        tiles_now.insert(3, tile("Snow line", f"≤ {lo} m" if sl <= lo else f"{sl:.0f} m",
                                 ("whole glacier snow covered" if sl <= lo else "modelled")
                                 + f"; mean {sl_mean:.0f} m"))
        prof, area = c.profile(c.season, k), None
        if prof is not None:
            pp = pd.DataFrame({s: c.profile(s, k) for s in c.past})
            for e in reversed(c.elev):
                band_rows.append([f"{e} m", num(prof[e], 3, sign=True), num(pp.loc[e].mean(), 3, sign=True),
                                  num(prof[e] - pp.loc[e].mean(), 3, sign=True)])
    last_obs = dt.datetime.fromisoformat(info["last_observation"]) if info.get("last_observation") else None

    cum_m, cum_mod = g["measured"].sum(), g["modelled"].sum()
    tiles_prev = [
        tile(f"Measured {last_meas}", mwe(g.loc[last_meas, "measured"]), "glacier-wide"),
        tile(f"Modelled {last_meas}", mwe(g.loc[last_meas, "modelled"]), "glacier-wide"),
        tile("Mean measured", mwe(g["measured"].mean()), f"{c.ref}, per year"),
        tile(f"Since {g.index[0][:4]}", mwe(cum_m, 1), f"measured; modelled {num(cum_mod, 1, sign=True)}"),
    ]
    ga = c.annual[c.annual["band"] == "glacier"].set_index("season")
    year_rows = [[s + (" *" if s in b.UNCERTAIN else ""), num(r.measured, 2, sign=True), num(r.modelled, 2, sign=True)]
                 for s, r in ga.iloc[::-1].iterrows()]

    repo = os.environ.get("GITHUB_REPOSITORY")
    src = f' · <a href="https://github.com/{html.escape(repo)}">source</a>' if repo else ""
    updated = info["updated"]
    obs_txt = f"last observation {date_en(last_obs.date())} {last_obs:%H:%M} (local time)" if last_obs else ""
    through_txt = date_en(c.through) if c.through else "–"
    s_short = b.short(c.season)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bordu glacier mass balance</title>
<meta name="description" content="Modelled surface mass balance of Bordu glacier (Kyrgyz Tien Shan) for {c.season}, updated daily.">
<style>
  :root {{
    color-scheme: light dark;
    --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666;
    --hairline: rgba(11,11,11,0.10); --grid: #e7e7e7;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c;
             --hairline: rgba(255,255,255,0.10); --grid: #303030; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--page); color: var(--ink);
          font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
  main {{ max-width: 1040px; margin: 0 auto; padding: 32px 20px 48px; }}
  header h1 {{ font-size: 28px; line-height: 1.2; margin: 0 0 4px; }}
  header p {{ margin: 0; color: var(--ink2); }}
  h2 {{ font-size: 18px; margin: 36px 0 12px; }}
  .tiles {{ display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }}
  .tile, .card {{ background: var(--surface); border: 1px solid var(--hairline); border-radius: 12px; }}
  .tile {{ padding: 14px 16px; }}
  .tile .label {{ color: var(--ink2); font-size: 14px; }}
  .tile .value {{ font-size: 24px; font-weight: 600; line-height: 1.3; white-space: nowrap; }}
  .tile .sub {{ color: var(--ink2); font-size: 13px; }}
  .card {{ margin: 0 0 16px; padding: 12px; overflow: hidden; }}
  .card img {{ display: block; width: 100%; height: auto; }}
  figcaption {{ color: var(--ink2); font-size: 14px; padding: 8px 4px 0; }}
  .tables {{ display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
             align-items: start; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface);
           border: 1px solid var(--hairline); border-radius: 12px; overflow: hidden; }}
  th, td {{ padding: 8px 12px; text-align: right; font-variant-numeric: tabular-nums;
            border-bottom: 1px solid var(--grid); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--ink2); font-weight: 600; font-size: 14px; }}
  tr:last-child td {{ border-bottom: 0; }}
  .note {{ color: var(--ink2); font-size: 14px; max-width: 760px; }}
  footer {{ margin-top: 36px; color: var(--ink2); font-size: 14px; }}
  a {{ color: inherit; }}
</style>
</head>
<body>
<main>
  <header>
    <h1>Bordu glacier mass balance</h1>
    <p>Kyrgyz Tien Shan, 41.81° N 78.17° E · balance year {c.season} · modelled through {through_txt} · updated daily</p>
  </header>

  <h2>{c.season} so far</h2>
  <div class="tiles">{''.join(tiles_now) or '<p class="note">No complete day in this balance year yet.</p>'}</div>

  <h2>Figures</h2>
  {figure("cumulative", f"Cumulative glacier-wide mass balance {c.season} against every balance year since 2015.",
          f"Blue: {c.season}. Earlier balance years in orange, from faint (oldest) to strong (most recent), labelled at the right. "
          f"Dashed line and band: mean and ± 1 standard deviation over {c.ref}.")}
  {figure("profile", "Mass balance per elevation band: this season so far and measured complete years.",
          f"Left: modelled balance per band from 1 October to {date_en(c.through, False) if c.through else 'now'}, "
          f"with the mean and range of {c.ref} on the same day. Right: measured annual balance per band.")}
  {figure("annual", "Measured and modelled glacier-wide mass balance per balance year, and cumulative.",
          "Blue: measured; orange: modelled with the same model and calibration as this season.")}
  {figure("snowline", f"Modelled snow line on Bordu glacier during {c.season}.",
          f"Blue: {c.season}. Dark grey: {c.prev}. Dashed line and band: mean and range of {c.ref}.")}
  {figure("temperature", f"Daily minimum and maximum temperature at Tian Shan station during {c.season}.",
          f"Red and blue: daily maximum and minimum. Dark grey band: mean minimum to maximum; "
          f"light grey band: lowest to highest in {c.ref}.")}
  {figure("precipitation", f"Cumulative precipitation at Tian Shan station during {c.season}.",
          f"Blue: {c.season}. Dark grey: {c.prev}. Dashed line and band: mean and driest to wettest in {c.ref}.")}

  <h2>Tables</h2>
  <div class="tables">
    {table(["Band", s_short + " so far", "Mean " + c.ref, "Difference"], band_rows) if band_rows else ""}
    {table(["Balance year", "Measured (m w.e.)", "Modelled (m w.e.)"], year_rows)}
  </div>

  <h2>Complete balance years</h2>
  <div class="tiles">{''.join(tiles_prev)}</div>

  <h2>About</h2>
  <p class="note">The surface mass balance is computed with a surface energy balance model on
  3-hourly time steps for seven elevation bands (3950–4600 m a.s.l.), driven by temperature and
  precipitation from {html.escape(b.STATION)} and by top-of-atmosphere insolation. The model was
  calibrated against the measured annual balances (c<sub>0</sub> = {num(info['c0'], 0)} W m<sup>−2</sup>);
  glacier-wide values are area-weighted over the bands. The balance year runs from 1 October to
  30 September, and years are compared on the same day of the balance year. Weather data come
  from rp5.ru and are added every morning; values for the running season are provisional.
  Measurements exist from 2015-2016; earlier years (from 2006-2007) are modelled only, with the band
  areas of 2015-2016. 2007-2008 is left out: {html.escape(b.UNCERTAIN.get("2007-2008", ""))}.
  The snow line is the lowest elevation above which every band still has at least
  {b.SNOW_LINE_MIN * 1000:.0f} mm w.e. of snow.</p>

  <footer>
    {html.escape(obs_txt)} · weather data rp5.ru ·
    data: <a href="data/glacier.csv">glacier</a>, <a href="data/bands.csv">bands</a>,
    <a href="data/snowline.csv">snow line</a>, <a href="data/annual.csv">annual</a>,
    <a href="data/meteo.csv">weather</a> (CSV){src}
    {('· updated ' + html.escape(updated.replace('T', ' ').replace('+00:00', ' UTC'))) if updated else ''}
  </footer>
</main>
</body>
</html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Site built in {out} (through {through_txt})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=b.ROOT / "_site")
    build(ap.parse_args().out)
