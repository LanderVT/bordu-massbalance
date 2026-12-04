#!/usr/bin/env python3
"""Adds new 3-hourly Tian Shan observations (WMO 36982) from rp5.ru to data/meteo_3h.csv.

    python scripts/update_meteo.py [--csv file.csv] [--dry-run]

Rules (as for meteodata.xlsx):
  * T -> temp, RRR -> precip; local station time.
  * RRR empty or "Trace of precipitation" -> 0.
  * RRR is a 12 h sum, reported at 09:00 and 21:00 and sometimes repeated at 12:00 / 00:00;
    a value equal to the one of the 3 h block before is that repeat and becomes 0.
  * A 3 h block without data: T linearly interpolated, RRR 0.
  * RRR above 50 mm (in 12 h) is an error code in the station's reports and becomes 0.
Only times after the last row already in the file are added; existing rows never change.
"""
import argparse
import csv
import gzip
import http.cookiejar
import io
import re
import sys
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "meteo_3h.csv"
WMO_ID = "36982"
ARCHIVE_PAGE = "https://rp5.ru/Weather_archive_in_Tian_Shan"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
STEP = timedelta(hours=3)


# ----------------------------------------------------------------------------- download
def download_rp5(d1, d2):
    """Return the text of rp5's synop CSV export for d1..d2 (dates)."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [("User-Agent", UA)]
    opener.open(ARCHIVE_PAGE, timeout=60).read()  # session cookie
    form = {
        "wmo_id": WMO_ID,
        "a_date1": d1.strftime("%d.%m.%Y"),
        "a_date2": d2.strftime("%d.%m.%Y"),
        "f_ed3": "12", "f_ed4": "12", "f_ed5": "02",
        "f_pe": "1",      # all days
        "f_pe1": "2",     # UTF-8
        "lng_id": "1",    # English
        "type": "csv",
    }
    req = urllib.request.Request(
        "https://rp5.ru/responses/reFileSynop.php",
        data=urllib.parse.urlencode(form).encode(),
        headers={"X-Requested-With": "XMLHttpRequest", "Referer": ARCHIVE_PAGE,
                 "Origin": "https://rp5.ru"},
    )
    resp = opener.open(req, timeout=60).read().decode("utf-8", "replace")
    m = re.search(r"https?://[^\s'\"<>]+\.csv\.gz", resp)
    if not m:
        sys.exit("rp5 did not return a download link. Response was:\n" + resp[:1000] +
                 "\nDownload the CSV by hand from " + ARCHIVE_PAGE + " and use --csv.")
    raw = opener.open(m.group(0), timeout=120).read()
    return gzip.decompress(raw).decode("utf-8")


def parse_rp5_csv(text):
    """dict datetime -> (T str, RRR str) from the rp5 CSV text."""
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=";") if r and not r[0].startswith("#")]
    hdr = [h.strip() for h in rows[0]]
    iT, iR = hdr.index("T"), hdr.index("RRR")
    out = {}
    for r in rows[1:]:
        if len(r) <= max(iT, iR):
            continue
        out[datetime.strptime(r[0].strip(), "%d.%m.%Y %H:%M")] = (r[iT].strip(), r[iR].strip())
    return out


# ----------------------------------------------------------------------------- processing
def to_num(s):
    try:
        return float(s)
    except ValueError:
        return None


def build_series(obs):
    """3-hourly series {datetime: (T, RRR, note)} from the first to the last valid T."""
    valid_t = sorted(k for k, (t, _) in obs.items() if to_num(t) is not None)
    if not valid_t:
        sys.exit("No temperature data in the rp5 data.")
    start, end = min(obs), valid_t[-1]
    series, warnings = {}, []
    t = start
    while t <= end:
        T_s, R_s = obs.get(t, ("", ""))
        T = to_num(T_s)
        note = "" if t in obs else "no data"
        # precipitation
        R = to_num(R_s)
        if R is None:
            R = 0.0  # empty, "Trace of precipitation", or missing block
        elif t - STEP in obs and obs[t - STEP][1] == R_s:
            note = (note + "; " if note else "") + f"RRR {R_s} = repeat of {(t - STEP):%H:%M} -> 0"
            R = 0.0
        elif t.hour not in (9, 21):
            warnings.append(f"{t:%d.%m.%Y %H:%M}: RRR {R_s} at off-hour, kept (previous block: "
                            f"{obs.get(t - STEP, ('', 'missing'))[1] or 'empty'}) - check by hand")
        series[t] = [T, R, note]
        t += STEP
    # interpolate missing temperatures
    keys = sorted(series)
    known = [k for k in keys if series[k][0] is not None]
    for k in keys:
        if series[k][0] is None:
            before = [x for x in known if x < k]
            after = [x for x in known if x > k]
            if before and after:
                a, b = before[-1], after[0]
                f = (k - a) / (b - a)
                series[k][0] = series[a][0] + f * (series[b][0] - series[a][0])
            else:
                series[k][0] = series[(before or after)[-1 if before else 0]][0]
            series[k][2] = (series[k][2] + "; " if series[k][2] else "") + "T interpolated"
    for k in keys:
        series[k][0] = round(series[k][0], 1)
    return series, warnings


RRR_MAX = 50.0   # mm per 12 h; larger values are error codes (e.g. 986, 950, 599 in 2007-2013)


def clean(obs):
    return {k: (T, "" if (to_num(R) or 0) > RRR_MAX else R) for k, (T, R) in obs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", help="rp5 CSV downloaded by hand instead of downloading")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    lines = DATA.read_text().splitlines()
    last = datetime.strptime(lines[-1].split(",")[0], "%Y-%m-%d %H:%M")
    nxt = last + STEP
    y0 = nxt.year if nxt.month >= 10 else nxt.year - 1          # balance year of the next row
    d1, d2 = date(y0, 10, 1), min(date(y0 + 1, 9, 30), date.today())
    if args.csv:
        text = open(args.csv, encoding="utf-8").read()
    else:
        print(f"Downloading rp5 data {d1:%d.%m.%Y} - {d2:%d.%m.%Y} (WMO {WMO_ID}) ...")
        text = download_rp5(d1, d2)
    obs = {k: v for k, v in parse_rp5_csv(text).items()
           if datetime(y0, 10, 1) <= k < datetime(y0 + 1, 10, 1)}
    if not obs:
        print("rp5 returned no observations for this balance year.")
        return
    print(f"rp5: {len(obs)} observations, {min(obs):%d.%m.%Y %H:%M} - {max(obs):%d.%m.%Y %H:%M}")
    series, warnings = build_series(clean(obs))
    new = [(t, v) for t, v in sorted(series.items()) if t > last]
    if new and new[0][0] != nxt:
        sys.exit(f"Gap: the file ends at {last}, rp5 data start at {new[0][0]}.")
    for t, (T, R, note) in new:
        print(f"  {t:%d.%m.%Y %H:%M}  T={T:>5}  RRR={R:>4}{'   [' + note + ']' if note else ''}")
    for w in warnings:
        print("WARNING:", w)
    if not new:
        print("Nothing new on rp5.")
        return
    print(f"{len(new)} new rows, precipitation {sum(v[1] for _, v in new):.1f} mm")
    if not args.dry_run:
        with DATA.open("a") as f:
            for t, (T, R, _) in new:
                f.write(f"{t:%Y-%m-%d %H:%M},{T:g},{R:g}\n")


if __name__ == "__main__":
    main()
