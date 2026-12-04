# Bordu glacier mass balance

Daily updated surface mass balance of Bordu glacier (Kyrgyz Tien Shan, 41.81° N 78.17° E),
modelled with weather observations from Tian Shan station and published with GitHub Pages.

## How it works

Every 3 hours [`.github/workflows/daily.yml`](.github/workflows/daily.yml):

1. `scripts/update_meteo.py` downloads the latest 3-hourly observations of Tian Shan station
   (WMO 36982) from rp5.ru and appends them to [`data/meteo_3h.csv`](data/meteo_3h.csv).
2. `scripts/make_site.py` runs the model (`scripts/bordu.py`) for every balance year and builds
   the figures, the page and the result files (`data/*.csv` on the site).

The model is a Python version of the MATLAB model `calc_massbal.m` with the settings of
`massbal_2627.m`: a surface energy balance on 3-hourly steps for seven elevation bands
(3950–4600 m), with c0 = −217 W m⁻². It reproduces the MATLAB results to within 10⁻⁵ m w.e.

## Data

| file | content |
|---|---|
| `data/meteo_3h.csv` | 3-hourly temperature (°C) and precipitation (mm), local station time, since 1 Oct 2006 (2007-08 is left out of the model: two summer gaps of 19 and 26 days) |
| `data/insolation.csv` | 3-hourly top-of-atmosphere insolation (W m⁻²) per reference year |
| `data/area.csv` | area (km²) of each elevation band per balance year; new years use the last row |
| `data/measured.csv` | measured annual mass balance (m w.e.) per band and glacier-wide |

Rules for the rp5 data: RRR above 50 mm per 12 h is an error code and becomes 0, empty RRR and "trace" count as 0, a repeated 12-hourly RRR at
00:00/12:00 is set to 0, and a missing 3-hour block gets interpolated temperature and RRR 0.

## Maintenance

- **New measurements**: add a row for the balance year to `data/measured.csv`
  (and `data/area.csv` if the band areas changed), e.g. by editing the file on GitHub.
- **New balance year**: starts automatically on 1 October.
- The workflow can also be started by hand: *Actions* → *Daily update* → *Run workflow*.

## Run locally

```bash
pip install -r requirements.txt
python scripts/update_meteo.py          # new observations
python scripts/make_site.py --out _site # model + figures + site in _site/
```
