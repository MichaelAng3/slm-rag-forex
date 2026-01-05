from __future__ import annotations

import pandas as pd
from typing import Dict, Any, List, Optional

def _to_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    # Accept 0/1, "0"/"1", "true"/"false", etc.
    return s.astype(str).str.strip().str.lower().isin(["1", "true", "t", "yes", "y"])

def generate_event_documents_from_csv(
    csv_path: str,
    *,
    window: str = "5min",
    time_col: str = "timestamp",
    symbol_col: str = "symbol",
    spread_col: Optional[str] = "spread",
    slippage_col: Optional[str] = "slippage",
    latency_col: Optional[str] = "latency_ms",
    reject_col: Optional[str] = "rejected",
    lp_col: Optional[str] = "lp",
    venue_col: Optional[str] = "venue",
    extra_group_cols: Optional[List[str]] = None,
    source_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Turns raw execution/monitoring rows into windowed “event documents” for RAG.

    Output is a list of dicts:
      { "text": <summary>, "metadata": {...} }

    Minimal required columns:
      - time_col: timestamp (parseable)
      - symbol_col: instrument/symbol

    Recommended columns:
      - spread_col: current spread at (or near) order time
      - slippage_col: realized slippage
      - latency_col: latency in ms
      - reject_col: 0/1 or boolean
      - lp_col, venue_col: for routing/LP-specific investigation
    """
    df = pd.read_csv(csv_path)

    if time_col not in df.columns:
        raise ValueError(f"Missing required column '{time_col}' in {csv_path}")
    if symbol_col not in df.columns:
        raise ValueError(f"Missing required column '{symbol_col}' in {csv_path}")

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col])
    df = df.sort_values(time_col)

    # Normalise optional columns
    if reject_col and reject_col in df.columns:
        df["_rejected_bool"] = _to_bool_series(df[reject_col])
    else:
        df["_rejected_bool"] = False

    group_cols = [symbol_col]
    if lp_col and lp_col in df.columns:
        group_cols.append(lp_col)
    if venue_col and venue_col in df.columns:
        group_cols.append(venue_col)
    if extra_group_cols:
        for c in extra_group_cols:
            if c in df.columns and c not in group_cols:
                group_cols.append(c)

    df = df.set_index(time_col)

    docs: List[Dict[str, Any]] = []
    src = source_name or csv_path

    # groupby symbol(+lp/venue) then resample windows
    grouped = df.groupby(group_cols, dropna=False)
    for key, g in grouped:
        # key can be scalar or tuple depending on group cols
        if not isinstance(key, tuple):
            key = (key,)

        key_map = dict(zip(group_cols, key))

        # resample by window
        for start_ts, w in g.resample(window):
            if w.empty:
                continue

            end_ts = start_ts + pd.Timedelta(window)
            n = int(len(w))

            def q(series: pd.Series, quant: float) -> Optional[float]:
                if series is None or series.empty:
                    return None
                return float(series.quantile(quant))

            spread_p50 = spread_p95 = None
            slip_p50 = slip_p95 = None
            lat_p95 = None

            if spread_col and spread_col in w.columns:
                spread_p50 = q(w[spread_col].dropna(), 0.50)
                spread_p95 = q(w[spread_col].dropna(), 0.95)

            if slippage_col and slippage_col in w.columns:
                slip_p50 = q(w[slippage_col].dropna(), 0.50)
                slip_p95 = q(w[slippage_col].dropna(), 0.95)

            if latency_col and latency_col in w.columns:
                lat_p95 = q(w[latency_col].dropna(), 0.95)

            reject_rate = float(w["_rejected_bool"].mean()) if n > 0 else 0.0

            # Build a compact but information-dense “event doc”
            lines = [
                "Execution Event Window",
                f"Window (UTC): {start_ts.isoformat()} to {end_ts.isoformat()}",
                f"Symbol: {key_map.get(symbol_col)}",
            ]
            if lp_col and lp_col in key_map:
                lines.append(f"LP: {key_map.get(lp_col)}")
            if venue_col and venue_col in key_map:
                lines.append(f"Venue: {key_map.get(venue_col)}")
            lines.append(f"Rows: {n}")
            if spread_p50 is not None or spread_p95 is not None:
                lines.append(f"Spread p50/p95: {spread_p50} / {spread_p95}")
            if slip_p50 is not None or slip_p95 is not None:
                lines.append(f"Slippage p50/p95: {slip_p50} / {slip_p95}")
            if lat_p95 is not None:
                lines.append(f"Latency p95 (ms): {lat_p95}")
            lines.append(f"Reject rate: {reject_rate:.4f}")

            text = "\n".join(lines)

            metadata = {
                "doc_type": "event_window",
                "source": src,
                "symbol": key_map.get(symbol_col),
                "time_start": start_ts.isoformat(),
                "time_end": end_ts.isoformat(),
                "lp": key_map.get(lp_col) if lp_col and lp_col in key_map else None,
                "venue": key_map.get(venue_col) if venue_col and venue_col in key_map else None,
            }
            docs.append({"text": text, "metadata": metadata})

    return docs
