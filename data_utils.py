from pathlib import Path
import pandas as pd
import yfinance as yf

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def load_or_download_data(ticker="^NSEI", start="2015-01-01"):
    """Download daily OHLCV data from Yahoo Finance, with a local CSV fallback."""
    cache = DATA_DIR / "nifty50_daily.csv"
    try:
        raw = yf.download(
            ticker, start=start, interval="1d", auto_adjust=False,
            progress=False, multi_level_index=False
        )
        if raw is None or raw.empty:
            raise RuntimeError("Yahoo Finance returned no rows.")
        raw = raw.reset_index()
        # yfinance may return a MultiIndex column layout depending on version.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        raw.columns = [str(c).title() for c in raw.columns]
        date_col = "Date" if "Date" in raw.columns else raw.columns[0]
        keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        raw = raw[keep].rename(columns={date_col: "Date"})
        raw["Date"] = pd.to_datetime(raw["Date"]).dt.tz_localize(None)
        raw = raw.dropna(subset=["Close"]).sort_values("Date").drop_duplicates("Date")
        raw.to_csv(cache, index=False)
        return raw
    except Exception as exc:
        if cache.exists():
            local = pd.read_csv(cache, parse_dates=["Date"])
            if not local.empty:
                return local
        raise RuntimeError(
            f"Unable to download {ticker}. Check internet access and ticker symbol. Details: {exc}"
        ) from exc

def prepare_weekly_series(daily):
    """Use the last available close in each calendar week."""
    df = daily.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    if "Close" not in df.columns:
        raise ValueError("Dataset must contain a Close column.")
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().sort_index()
    weekly = close.resample("W-FRI").last().dropna()
    weekly.name = "Close"
    if len(weekly) < 100:
        raise ValueError("Not enough weekly observations. Choose an earlier start date.")
    return weekly
