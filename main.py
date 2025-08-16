import argparse
import csv
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pandas as pd
from datetime import datetime
from pathlib import Path
import re


@dataclass
class TimeBase:
    start_time: float
    time_increment: float


def parse_timebase_from_header(file_path: str) -> Optional[TimeBase]:
    """Parse t0 and tInc from the first CSV row of a Rigol export.

    Header example:
    "CH1V,CH2V,CH3V,t0 = -1.595700e-02, tInc = 3.200000e-09,"
    """
    try:
        with open(file_path, "r", newline="") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
            if not first_row:
                return None
            row_str = ",".join(first_row)
            tokens = [t.strip() for t in row_str.split(",")]
            t0_val: Optional[float] = None
            tinc_val: Optional[float] = None
            for tok in tokens:
                if "t0" in tok and "=" in tok:
                    try:
                        t0_val = float(tok.split("=")[-1].strip())
                    except ValueError:
                        pass
                if ("tInc" in tok or "dt" in tok) and "=" in tok:
                    try:
                        tinc_val = float(tok.split("=")[-1].strip())
                    except ValueError:
                        pass
            if t0_val is not None and tinc_val is not None:
                return TimeBase(t0_val, tinc_val)
            return None
    except FileNotFoundError:
        return None


def add_time_column(df: pd.DataFrame, start_time: float, time_increment: float, *, name: str = "time") -> pd.DataFrame:
    n = len(df)
    out = df.copy()
    out[name] = start_time + pd.RangeIndex(start=0, stop=n, step=1) * time_increment
    return out


def to_logic_columns(
    df: pd.DataFrame,
    *,
    analog_columns: Sequence[str],
    threshold: float = 1.8,
    low_is_one: bool = True,
    prefix: str = "ch",
    time_col: Optional[str] = "time",
) -> pd.DataFrame:
    missing = [c for c in analog_columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing analog columns in input CSV: {missing}")
    comp = (df[list(analog_columns)] <= threshold).astype(int)
    if not low_is_one:
        comp = 1 - comp
    logic_cols = {f"{prefix}{i+1}": comp.iloc[:, i] for i in range(comp.shape[1])}
    out_df = pd.DataFrame(logic_cols)
    if time_col and time_col in df.columns:
        return pd.concat([df[[time_col]], out_df], axis=1)
    return out_df


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Transform Rigol DHO CSV: add time column and/or generate logic channels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-i", "--input", default="data.csv", help="Path to input CSV")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to output CSV. If omitted, output is written next to input as YYYYMMDD_FS.csv",
    )
    p.add_argument(
        "-c",
        "--columns",
        nargs="+",
        default=None,
        help="Analog column names to transform (order defines ch1,ch2,...). If omitted, auto-detect CHnV columns.",
    )
    p.add_argument("-t", "--threshold", type=float, default=1.5, help="Logic threshold (volts)")
    eg = p.add_mutually_exclusive_group()
    eg.add_argument("--low-is-1", dest="low_is_one", action="store_true", help="Low (<=thr)=1, High=0")
    eg.add_argument("--high-is-1", dest="low_is_one", action="store_false", help="High (>thr)=1, Low=0")
    p.set_defaults(low_is_one=True)
    p.add_argument("--time-col-name", default="time", help="Name of generated time column")
    p.add_argument("--start-time", type=float, help="Override t0")
    p.add_argument("--time-inc", type=float, help="Override tInc")
    p.add_argument(
        "--mode",
        choices=["logic", "both", "time"],
        default="logic",
        help="logic: time+logic; both: time+analog+logic; time: time+analog",
    )
    p.add_argument("--no-time", action="store_true", help="Do not generate a time column")
    p.add_argument("--logic-prefix", default="ch", help="Prefix for logic columns (e.g., ch -> ch1)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        df = pd.read_csv(args.input)
    except FileNotFoundError:
        parser.error(f"Input file not found: {args.input}")
        return 2

    include_time = not args.no_time

    # Time base (needed for Fs reporting, and for time column if enabled)
    t0: Optional[float] = args.start_time
    tinc: Optional[float] = args.time_inc
    if t0 is None or tinc is None:
        tb = parse_timebase_from_header(args.input)
        if tb is not None:
            if t0 is None:
                t0 = tb.start_time
            if tinc is None:
                tinc = tb.time_increment

    if include_time and (t0 is None or tinc is None):
        parser.error("Missing time base. Provide --start-time and --time-inc or ensure header has t0 and tInc.")
        return 2

    # Sampling frequency reporting
    fs_hz: Optional[float] = None
    if tinc is not None and tinc > 0:
        fs_hz = 1.0 / tinc
        fs_int = int(round(fs_hz))
        if abs(fs_hz - fs_int) / max(fs_hz, 1.0) < 1e-9:
            print(f"Sampling frequency: {fs_int} Hz (tInc={tinc:g}s)")
        else:
            print(f"Sampling frequency: {fs_hz:.6f} Hz (tInc={tinc:g}s)")
        now = datetime.now()
        print(f"Timestamp: {now.strftime('%Y-%m-%d %H:%M:%S')}")

    # Output path default next to input
    output_path: Optional[str] = args.output
    if output_path is None:
        input_dir = Path(args.input).resolve().parent
        if fs_hz is not None:
            now = datetime.now()
            # Include hour and minute in filename: YYYYMMDD_HHMM_FS.csv
            stamp = now.strftime('%Y%m%d_%H%M')
            output_path = str(input_dir / f"{stamp}_{int(round(fs_hz))}.csv")
        else:
            output_path = str(input_dir / "output.csv")

    # Determine analog columns
    if args.columns is None:
        ch_pattern = re.compile(r"^CH(\d+)V$")
        detected: List[Tuple[int, str]] = []
        for col in df.columns:
            m = ch_pattern.match(str(col))
            if m:
                detected.append((int(m.group(1)), col))
        detected.sort(key=lambda x: x[0])
        analog_columns = [name for _, name in detected]
        if not analog_columns:
            parser.error("No CHnV analog columns detected and --columns was not provided.")
            return 2
    else:
        analog_columns = list(args.columns)

    # Build output frame
    out_df = df.copy()
    if include_time and t0 is not None and tinc is not None:
        out_df = add_time_column(out_df, t0, tinc, name=args.time_col_name)

    if args.mode == "time":
        cols: List[str] = []
        if include_time:
            cols.append(args.time_col_name)
        cols.extend([c for c in analog_columns if c in out_df.columns])
        missing = [c for c in analog_columns if c not in out_df.columns]
        if missing:
            parser.error(f"Missing analog columns for --mode time: {missing}")
            return 2
        final_df = out_df[cols]
    else:
        logic_df = to_logic_columns(
            out_df,
            analog_columns=analog_columns,
            threshold=args.threshold,
            low_is_one=args.low_is_one,
            prefix=args.logic_prefix,
            time_col=args.time_col_name if include_time else None,
        )
        if args.mode == "both":
            cols: List[str] = []
            if include_time:
                cols.append(args.time_col_name)
            cols.extend(analog_columns)
            missing = [c for c in analog_columns if c not in out_df.columns]
            if missing:
                parser.error(f"Missing analog columns for --mode both: {missing}")
                return 2
            base = out_df[cols]
            if include_time and args.time_col_name in logic_df.columns:
                logic_no_time = logic_df.drop(columns=[args.time_col_name])
            else:
                logic_no_time = logic_df
            final_df = pd.concat([base, logic_no_time], axis=1)
        else:
            final_df = logic_df

    final_df.to_csv(output_path, index=False)
    print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())