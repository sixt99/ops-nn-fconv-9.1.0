#!/usr/bin/env python3
"""Profile every Fconv benchmark case and collect msprof operator statistics."""

import argparse
import csv
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_fconv_benchmark import read_cases, shape_argument


DEFAULT_EXE = "/root/ops-nn-fconv/build/./test_aclnn_fconv"

OUTPUT_COLUMNS = (
    "Device_id",
    "Model ID",
    "Task ID",
    "Stream ID",
    "Op Name",
    "OP Type",
    "OP State",
    "Task Type",
    "Task Start Time(us)",
    "Task Duration(us)",
    "Task Wait Time(us)",
    "Block Dim",
    "Mix Block Dim",
    "HF32 Eligible",
    "Input Shapes",
    "Input Data Types",
    "Input Formats",
    "Output Shapes",
    "Output Data Types",
    "Output Formats",
    "Context ID",
    "aicore_time(us)",
    "aic_total_cycles",
    "aic_mac_time(us)",
    "aic_mac_ratio",
    "aic_scalar_time(us)",
    "aic_scalar_ratio",
    "aic_mte1_time(us)",
    "aic_mte1_ratio",
    "aic_mte2_time(us)",
    "aic_mte2_ratio",
    "aic_fixpipe_time(us)",
    "aic_fixpipe_ratio",
    "aic_icache_miss_rate",
    "aiv_time(us)",
    "aiv_total_cycles",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
    "aiv_icache_miss_rate",
    "cube_utilization(%)",
)

# CANN releases have used both "aicore" and "aic" for this field. Header
# normalization handles spacing, underscores, capitalization, and punctuation.
HEADER_ALIASES = {
    "Device_id": ("deviceid",),
    "aicore_time(us)": ("aicoretimeus", "aictimeus"),
}


def normalized_header(header: str) -> str:
    return re.sub(r"[^a-z0-9]", "", header.casefold())


def normalized_row(row: dict[str, str | None]) -> dict[str, str]:
    return {
        normalized_header(header): (value or "").strip()
        for header, value in row.items()
        if header is not None
    }


def field_value(row: dict[str, str], column: str) -> str:
    aliases = HEADER_ALIASES.get(column, (normalized_header(column),))
    for alias in aliases:
        value = row.get(alias, "")
        if value:
            return value
    return ""


def read_csv_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as csv_file:
            rows.extend(normalized_row(row) for row in csv.DictReader(csv_file))
    return rows


def report_files(profile_dir: Path, report_name: str) -> list[Path]:
    normalized_name = normalized_header(report_name)
    return sorted(
        path
        for path in profile_dir.rglob("*.csv")
        if normalized_header(path.stem).startswith(normalized_name)
    )


def filter_operator_rows(
    rows: list[dict[str, str]], operator_pattern: re.Pattern[str]
) -> list[dict[str, str]]:
    if not operator_pattern.pattern:
        return rows

    rows_with_names = [
        row for row in rows if field_value(row, "Op Name") or field_value(row, "OP Type")
    ]
    if not rows_with_names:
        return rows

    return [
        row
        for row in rows_with_names
        if operator_pattern.search(
            f"{field_value(row, 'Op Name')} {field_value(row, 'OP Type')}"
        )
    ]


def parse_profile(profile_dir: Path, operator_pattern: re.Pattern[str]) -> list[dict[str, str]]:
    summary_paths = report_files(profile_dir, "op_summary")
    if not summary_paths:
        raise FileNotFoundError(f"op_summary_*.csv not found below {profile_dir}")

    summary_rows = filter_operator_rows(read_csv_rows(summary_paths), operator_pattern)
    if not summary_rows:
        raise ValueError(
            f"no operator in {profile_dir} matched {operator_pattern.pattern!r}"
        )
    return [
        {column: field_value(row, column) for column in OUTPUT_COLUMNS}
        for row in summary_rows
    ]


def write_rows(output: Path, rows: list[dict[str, str]], overwrite: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    write_header = overwrite or not output.exists() or output.stat().st_size == 0
    with output.open(mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def warn_for_missing_columns(rows: list[dict[str, str]], context: str) -> None:
    missing = [column for column in OUTPUT_COLUMNS if not any(row[column] for row in rows)]
    if missing:
        print(
            f"warning: {context}: profiler did not provide: {', '.join(missing)}",
            file=sys.stderr,
        )


def main() -> int:
    benchmark_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default=DEFAULT_EXE, help="test_aclnn_fconv executable")
    parser.add_argument("--msprof", default="msprof", help="msprof executable")
    parser.add_argument(
        "--msprof-arg",
        action="append",
        default=[],
        help="extra msprof option placed before the application; may be repeated",
    )
    parser.add_argument(
        "--shapes", type=Path, default=benchmark_dir / "shapes.txt", help="shape-list file"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=benchmark_dir / "results_fconv_msprof.csv",
        help="merged output CSV",
    )
    parser.add_argument(
        "--profile-root",
        type=Path,
        default=benchmark_dir / "profiles_fconv",
        help="directory under which raw per-case PROF reports are retained",
    )
    parser.add_argument(
        "--op-filter",
        default="fconv",
        help="case-insensitive regex matched against profiler Op Name and OP Type",
    )
    parser.add_argument(
        "--device",
        help="set ASCEND_RT_VISIBLE_DEVICES for the profiled process",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the output CSV instead of appending",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop at the first profiler or report-parsing failure",
    )
    parser.add_argument(
        "--parse-only",
        type=Path,
        metavar="PROFILE_DIR",
        help="parse existing PROF reports without running benchmark cases",
    )
    args = parser.parse_args()

    try:
        operator_pattern = re.compile(args.op_filter, re.IGNORECASE)
    except re.error as error:
        print(f"error: invalid --op-filter: {error}", file=sys.stderr)
        return 2

    if args.parse_only is not None:
        try:
            rows = parse_profile(args.parse_only, operator_pattern)
            warn_for_missing_columns(rows, str(args.parse_only))
            write_rows(args.output, rows, args.overwrite)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"Wrote {len(rows)} profiled task(s) to {args.output}")
        return 0

    msprof = shutil.which(args.msprof)
    if msprof is None:
        print(f"error: msprof executable not found: {args.msprof}", file=sys.stderr)
        return 1

    executable = Path(args.exe).expanduser().resolve()
    if not executable.is_file():
        print(f"error: test executable not found: {executable}", file=sys.stderr)
        return 1

    try:
        cases = read_cases(args.shapes)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not cases:
        print(f"error: no benchmark cases found in {args.shapes}", file=sys.stderr)
        return 1

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_root = args.profile_root.expanduser().resolve() / timestamp
    run_root.mkdir(parents=True)
    all_rows = []
    failures = 0
    skipped_cases: list[tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...], str]] = []
    overwrite_next_write = args.overwrite

    environment = None
    if args.device is not None:
        import os

        environment = os.environ.copy()
        environment["ASCEND_RT_VISIBLE_DEVICES"] = args.device

    for case_number, (inputs, weights, output) in enumerate(cases, start=1):
        case_dir = run_root / f"case_{case_number:04d}"
        case_dir.mkdir()
        command = [
            msprof,
            f"--output={case_dir}",
            "--task-time=l1",
            "--ai-core=on",
            "--aic-mode=task-based",
            "--aic-metrics=PipeUtilization",
            *args.msprof_arg,
            str(executable),
            shape_argument(inputs),
            shape_argument(weights),
            shape_argument(output),
        ]
        print(f"[{case_number}/{len(cases)}] {shlex.join(command)}", flush=True)

        try:
            completed = subprocess.run(
                command,
                cwd=case_dir,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            (case_dir / "msprof.log").write_text(
                completed.stdout, encoding="utf-8", errors="replace"
            )
            print(
                completed.stdout,
                end="" if completed.stdout.endswith("\n") else "\n",
            )
            if completed.returncode != 0:
                raise RuntimeError(f"msprof exited with code {completed.returncode}")

            rows = parse_profile(case_dir, operator_pattern)
            warn_for_missing_columns(rows, f"case {case_number}")
            all_rows.extend(rows)
            write_rows(args.output, rows, overwrite_next_write)
            overwrite_next_write = False
        except (OSError, RuntimeError, ValueError) as error:
            failures += 1
            skipped_cases.append((case_number, inputs, weights, output, str(error)))
            print(f"error: case {case_number}: {error}", file=sys.stderr)
            if args.fail_fast:
                print(f"Raw profiler output retained in {run_root}", file=sys.stderr)
                return 1

    if skipped_cases:
        skipped_path = run_root / "skipped_cases.csv"
        with skipped_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(("case", "input", "weight", "output", "error"))
            for case_number, inputs, weights, output, error in skipped_cases:
                writer.writerow(
                    (
                        case_number,
                        shape_argument(inputs),
                        shape_argument(weights),
                        shape_argument(output),
                        error,
                    )
                )
        print(
            f"Skipped {len(skipped_cases)} case(s); details: {skipped_path}",
            file=sys.stderr,
        )

    print(
        f"Wrote {len(all_rows)} profiled task(s) to {args.output}; "
        f"raw reports: {run_root}"
    )
    return 1 if failures and args.fail_fast else 0


if __name__ == "__main__":
    raise SystemExit(main())
