import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

NY_TZ = "America/New_York"


@dataclass
class BacktestConfig:
    symbol: str = "SPY"
    interval: str = "5m"
    lookback_years: int = 2
    stop_loss_pct: float = 0.004
    commission_pct_per_side: float = 0.0001  # 1 bps per side
    slippage_pct_per_side: float = 0.0001    # 1 bps per side


def fetch_intraday_history(symbol: str, interval: str = "5m", lookback_years: int = 2) -> pd.DataFrame:
    """Download historical intraday data in rolling chunks because Yahoo limits intraday lookback per request."""
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.DateOffset(years=lookback_years)
    chunk = pd.Timedelta(days=59)

    frames: List[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + chunk, end)
        data = yf.download(
            symbol,
            start=cursor.tz_convert(None),
            end=chunk_end.tz_convert(None),
            interval=interval,
            auto_adjust=False,
            progress=False,
            prepost=False,
            threads=False,
        )
        if not data.empty:
            # yfinance can return multi-index columns depending on version/options.
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            frames.append(data)
        cursor = chunk_end

    if not frames:
        raise ValueError("No data downloaded. Check symbol/internet connectivity.")

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(NY_TZ)

    # Keep regular trading session only (09:30-16:00 New York time) and weekdays.
    df = df[df.index.dayofweek < 5]
    df = df.between_time("09:30", "16:00")

    # Clean OHLCV and drop any malformed rows.
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[cols].copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    df = df[df["Volume"] > 0]

    return df


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    day = df.index.date
    pv_cum = (tp * df["Volume"]).groupby(day).cumsum()
    vol_cum = df["Volume"].groupby(day).cumsum()
    return pv_cum / vol_cum


def compute_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return mid, upper, lower


def _in_entry_window(ts: pd.Timestamp) -> bool:
    minutes = ts.hour * 60 + ts.minute
    return (10 * 60 + 30 <= minutes < 13 * 60 + 30) or (14 * 60 <= minutes < 15 * 60)


def _apply_side_cost(price: float, direction: str, is_entry: bool, slippage_pct: float) -> float:
    if direction == "long":
        return price * (1 + slippage_pct) if is_entry else price * (1 - slippage_pct)
    return price * (1 - slippage_pct) if is_entry else price * (1 + slippage_pct)


def run_backtest(
    df: pd.DataFrame,
    stop_loss_pct: float = 0.004,
    commission_pct_per_side: float = 0.0001,
    slippage_pct_per_side: float = 0.0001,
) -> pd.DataFrame:
    trades: List[Dict] = []
    position: Optional[Dict] = None

    idx = df.index
    for i in range(len(df)):
        ts = idx[i]
        row = df.iloc[i]

        is_eod = i == len(df) - 1 or idx[i + 1].date() != ts.date()

        if position is not None:
            direction = position["direction"]
            stop = position["stop_price"]
            exit_price = None
            reason = None

            if direction == "long":
                # Conservative order: if stop and TP both touched in same bar, assume stop first.
                if row["Low"] <= stop:
                    exit_price = stop
                    reason = "stop"
                elif row["High"] >= row["VWAP"]:
                    exit_price = row["VWAP"]
                    reason = "vwap"
            else:
                if row["High"] >= stop:
                    exit_price = stop
                    reason = "stop"
                elif row["Low"] <= row["VWAP"]:
                    exit_price = row["VWAP"]
                    reason = "vwap"

            if is_eod and exit_price is None:
                exit_price = row["Close"]
                reason = "eod"

            if exit_price is not None:
                entry_price = position["entry_price"]
                exit_exec = _apply_side_cost(exit_price, direction, is_entry=False, slippage_pct=slippage_pct_per_side)
                gross = (exit_exec / entry_price - 1.0) if direction == "long" else (entry_price / exit_exec - 1.0)
                net = gross - 2 * commission_pct_per_side

                trades.append(
                    {
                        "entry_time": position["entry_time"],
                        "exit_time": ts,
                        "direction": direction,
                        "entry_price": entry_price,
                        "exit_price": exit_exec,
                        "return_pct": net * 100,
                        "exit_reason": reason,
                    }
                )
                position = None

        if position is not None:
            continue

        if not _in_entry_window(ts):
            continue

        long_signal = bool((row["Close"] < row["VWAP"]) and (row["Low"] <= row["BB_Lower"]) and (row["RSI2"] < 10))
        short_signal = bool((row["Close"] > row["VWAP"]) and (row["High"] >= row["BB_Upper"]) and (row["RSI2"] > 90))

        if long_signal:
            entry_exec = _apply_side_cost(row["Close"], "long", is_entry=True, slippage_pct=slippage_pct_per_side)
            position = {
                "direction": "long",
                "entry_time": ts,
                "entry_price": entry_exec,
                "stop_price": entry_exec * (1 - stop_loss_pct),
            }
        elif short_signal:
            entry_exec = _apply_side_cost(row["Close"], "short", is_entry=True, slippage_pct=slippage_pct_per_side)
            position = {
                "direction": "short",
                "entry_time": ts,
                "entry_price": entry_exec,
                "stop_price": entry_exec * (1 + stop_loss_pct),
            }

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df = trades_df[["entry_time", "exit_time", "direction", "entry_price", "exit_price", "return_pct", "exit_reason"]]
    return trades_df


def compute_metrics(trades_df: pd.DataFrame, data_index: pd.DatetimeIndex) -> Dict[str, float]:
    if trades_df.empty:
        return {
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "average_trade_pct": 0.0,
            "number_of_trades": 0,
        }

    r = trades_df["return_pct"] / 100.0
    equity = (1 + r).cumprod()
    total_return = equity.iloc[-1] - 1

    years = max((data_index[-1] - data_index[0]).days / 365.25, 1 / 365.25)
    annualized = (1 + total_return) ** (1 / years) - 1

    trades_per_year = len(trades_df) / years
    sharpe = 0.0
    if r.std(ddof=0) > 0:
        sharpe = (r.mean() / r.std(ddof=0)) * np.sqrt(trades_per_year)

    running_max = equity.cummax()
    dd = equity / running_max - 1
    max_dd = dd.min()

    wins = r[r > 0]
    losses = r[r < 0]
    win_rate = (len(wins) / len(r)) if len(r) else 0.0
    profit_factor = (wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 0 else np.inf

    return {
        "total_return_pct": total_return * 100,
        "annualized_return_pct": annualized * 100,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd * 100,
        "win_rate_pct": win_rate * 100,
        "profit_factor": profit_factor,
        "average_trade_pct": r.mean() * 100,
        "number_of_trades": int(len(trades_df)),
    }


def plot_results(trades_df: pd.DataFrame) -> None:
    if trades_df.empty:
        print("No trades generated; skipping plots.")
        return

    r = trades_df["return_pct"] / 100.0
    equity = (1 + r).cumprod()
    drawdown = equity / equity.cummax() - 1

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    axes[0].plot(trades_df["exit_time"], equity, color="blue")
    axes[0].set_title("Equity Curve")
    axes[0].set_ylabel("Equity (Growth of $1)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(trades_df["exit_time"], drawdown * 100, color="red")
    axes[1].set_title("Drawdown Curve")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.3)

    axes[2].hist(trades_df["return_pct"], bins=30, color="purple", alpha=0.8)
    axes[2].set_title("Histogram of Trade Returns")
    axes[2].set_xlabel("Return per Trade (%)")
    axes[2].set_ylabel("Count")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def main() -> None:
    cfg = BacktestConfig()

    print("Downloading data...")
    df = fetch_intraday_history(cfg.symbol, cfg.interval, cfg.lookback_years)

    print("Computing indicators...")
    df["VWAP"] = compute_vwap(df)
    _, df["BB_Upper"], df["BB_Lower"] = compute_bollinger(df["Close"], window=20, num_std=2)
    df["RSI2"] = compute_rsi(df["Close"], period=2)
    df = df.dropna()

    print("Running backtest...")
    trades_df = run_backtest(
        df,
        stop_loss_pct=cfg.stop_loss_pct,
        commission_pct_per_side=cfg.commission_pct_per_side,
        slippage_pct_per_side=cfg.slippage_pct_per_side,
    )

    metrics = compute_metrics(trades_df, df.index)

    print("\n=== SPY VWAP Mean-Reversion Backtest Report ===")
    print(f"Total Return:      {metrics['total_return_pct']:.2f}%")
    print(f"Annualized Return: {metrics['annualized_return_pct']:.2f}%")
    print(f"Sharpe Ratio:      {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown:      {metrics['max_drawdown_pct']:.2f}%")
    print(f"Win Rate:          {metrics['win_rate_pct']:.2f}%")
    print(f"Profit Factor:     {metrics['profit_factor']:.2f}")
    print(f"Average Trade:     {metrics['average_trade_pct']:.3f}%")
    print(f"Number of Trades:  {metrics['number_of_trades']}")

    print("\nTrades DataFrame (head):")
    if trades_df.empty:
        print("No trades generated.")
    else:
        print(trades_df[["entry_time", "exit_time", "direction", "entry_price", "exit_price", "return_pct"]].head(10))

    plot_results(trades_df)


if __name__ == "__main__":
    main()
