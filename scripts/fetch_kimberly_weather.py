"""Fetch real Kimberly, Idaho weather from USBR AgriMet -> AquaCrop climate file.

Station TWFI ("Twin Falls (Kimberly), Idaho", USBR AgriMet Pacific Northwest region) is the weather
station co-located with the USDA-ARS Northwest Irrigation & Water Quality Research Laboratory at
Kimberly — the site the Kimberly-Penman reference-ET equation (Wright 1982) was derived at. This is
the study site's real observed weather, replacing AquaCrop's bundled `champion_climate.txt`
(Champion, Nebraska) demo series.

PERIOD OF RECORD (probed 2026-07-16): temperature/precip begin ~1990, but observed reference ET
(ETOS) only begins **2003**. We therefore take 2003-2025 (23 seasons) rather than synthesising ET
for the earlier years — every value in the output is measured.

WHY ETOS, NOT ETRS: AquaCrop's ReferenceET is *grass*-reference ET0 (FAO-56). AgriMet publishes both
ETOS (short/grass reference, ASCE Penman-Monteith) and ETRS (alfalfa reference, Kimberly-Penman).
ETRS runs ~15-25% higher and would systematically over-estimate crop water demand, so ETOS is the
correct series here.

UNITS: AgriMet PN serves degF and inches; AquaCrop wants degC and mm. Converted here.

OUTPUT FORMAT is dictated by aquacrop.utils.prepare_weather: whitespace-separated, exactly 7 columns
    Day Month Year MinTemp(C) MaxTemp(C) Precipitation(mm) ReferenceET(mm)

Usage:
    uv run python scripts/fetch_kimberly_weather.py
    uv run python scripts/fetch_kimberly_weather.py --start 2003 --end 2025 --out data/weather/...
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd

AGRIMET_URL = (
    "https://www.usbr.gov/pn-bin/daily.pl?station={station}"
    "&year={y0}&month=1&day=1&year={y1}&month=12&day=31"
    "&pcode=MN&pcode=MX&pcode=PP&pcode=ETOS"
)
F_TO_C = lambda f: (f - 32.0) * 5.0 / 9.0   # noqa: E731
IN_TO_MM = 25.4


def fetch_raw(station: str, y0: int, y1: int, timeout: int = 300) -> str:
    url = AGRIMET_URL.format(station=station, y0=y0, y1=y1)
    print(f"GET {url}")
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def parse(raw: str) -> pd.DataFrame:
    """Pull the BEGIN DATA/END DATA block out of AgriMet's HTML wrapper."""
    if "BEGIN DATA" not in raw or "END DATA" not in raw:
        raise RuntimeError("AgriMet response missing BEGIN/END DATA block")
    body = raw.split("BEGIN DATA", 1)[1].split("END DATA", 1)[0]
    df = pd.read_csv(io.StringIO(body.strip()))
    df.columns = [c.strip() for c in df.columns]
    ren = {c: c.split()[-1] for c in df.columns if c != "DATE"}
    df = df.rename(columns={"DATE": "Date", **ren})
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    for c in ("MN", "MX", "PP", "ETOS"):
        # "NO RECORD" and friends -> NaN
        df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
    return df.sort_values("Date").reset_index(drop=True)


def qc(df: pd.DataFrame) -> pd.DataFrame:
    """Quality-control the raw series. Every repair is reported, never silent."""
    n = len(df)
    full = pd.date_range(df.Date.min(), df.Date.max(), freq="D")
    gaps = len(full) - df.Date.nunique()
    print(f"  rows={n}  {df.Date.min().date()} -> {df.Date.max().date()}  calendar gaps={gaps}")
    if gaps:
        df = df.set_index("Date").reindex(full).rename_axis("Date").reset_index()
        print(f"  reindexed onto a complete calendar (+{gaps} rows)")

    neg_pp = int((df.PP < 0).sum())
    if neg_pp:
        print(f"  clamping {neg_pp} negative precip readings (sensor noise) to 0.0")
        df.loc[df.PP < 0, "PP"] = 0.0

    for c in ("MN", "MX", "PP", "ETOS"):
        miss = int(df[c].isna().sum())
        if miss:
            print(f"  {c}: interpolating {miss} missing value(s) ({100*miss/len(df):.3f}%)")
            df[c] = df[c].interpolate(limit_direction="both")

    bad = int((df.MN > df.MX).sum())
    if bad:
        raise RuntimeError(f"{bad} rows with MinTemp > MaxTemp — refusing to write")
    if df[["MN", "MX", "PP", "ETOS"]].isna().any().any():
        raise RuntimeError("NaNs survived QC — refusing to write")
    return df


def to_aquacrop(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Day": df.Date.dt.day,
        "Month": df.Date.dt.month,
        "Year": df.Date.dt.year,
        "MinTemp": F_TO_C(df.MN).round(2),
        "MaxTemp": F_TO_C(df.MX).round(2),
        "Precipitation": (df.PP * IN_TO_MM).round(2),
        "ReferenceET": (df.ETOS * IN_TO_MM).round(2),
    })
    # AquaCrop clips ET0 at 0.1 internally; do it here so the file matches what the model sees
    out["ReferenceET"] = out["ReferenceET"].clip(lower=0.1)
    return out


def write_fixed_width(df: pd.DataFrame, path: Path) -> None:
    """Write the whitespace-separated 7-column layout prepare_weather expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ["Day", "Month", "Year", "Tmin(C)", "Tmax(C)", "Prcp(mm)", "Et0(mm)"]
    with open(path, "w") as f:
        f.write("".join(f"{h:<15s}" for h in hdr).rstrip() + "\n")
        for r in df.itertuples(index=False):
            f.write("".join(f"{v:<15}" for v in
                            [r.Day, r.Month, r.Year, r.MinTemp, r.MaxTemp,
                             r.Precipitation, r.ReferenceET]).rstrip() + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--station", default="twfi")
    ap.add_argument("--start", type=int, default=2003, help="first year with observed ETOS")
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--out", default="data/weather/kimberly_twfi_2003_2025.txt")
    args = ap.parse_args()

    raw = fetch_raw(args.station, args.start, args.end)
    df = parse(raw)
    print("QC:")
    df = qc(df)
    out = to_aquacrop(df)
    path = Path(args.out)
    write_fixed_width(out, path)
    print(f"\nwrote {path}  ({len(out)} days, {out.Year.min()}-{out.Year.max()})")

    # round-trip through AquaCrop's own reader as the acceptance check
    from aquacrop.utils import prepare_weather
    w = prepare_weather(str(path))
    print(f"prepare_weather() round-trip OK: {len(w)} rows, cols={list(w.columns)}")
    print(w.describe().round(2).to_string())


if __name__ == "__main__":
    main()
