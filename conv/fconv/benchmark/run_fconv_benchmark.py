#!/usr/bin/env python3
"""Run test_aclnn_fconv for shapes from shapes.txt or an msprof CSV."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_EXE = "/root/ops-nn-fconv/build/./test_aclnn_fconv"
SHAPE_LINE = re.compile(
    r"^\s*\(([^()]*)\)\s+\(([^()]*)\)\s*->\s*\(([^()]*)\)\s*$"
)
TFLOPS_LINE = re.compile(r"TFLOPs per sec\.:\s*([+\-0-9.eE]+)")
FAILED_LINE = re.compile(r"Correctness check FAILED \((\d+) mismatches")


def parse_shape(text: str, line_number: int) -> tuple[int, ...]:
    try:
        shape = tuple(int(value.strip()) for value in text.split(","))
    except ValueError as error:
        raise ValueError(f"line {line_number}: invalid shape ({text})") from error
    if len(shape) != 5 or any(value <= 0 for value in shape):
        raise ValueError(
            f"line {line_number}: expected five positive dimensions, got ({text})"
        )
    return shape


def read_shape_cases(path: Path) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    cases = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = SHAPE_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {line_number}: invalid case: {raw_line}")
        inputs, weights, output = (
            parse_shape(match.group(index), line_number) for index in range(1, 4)
        )
        expected_output = (
            inputs[0],
            weights[0],
            inputs[2] - weights[2] + 1,
            inputs[3] - weights[3] + 1,
            inputs[4] - weights[4] + 1,
        )
        if inputs[1] != weights[1] or output != expected_output:
            raise ValueError(
                f"line {line_number}: shapes are inconsistent: {raw_line}"
            )
        cases.append((inputs, weights, output))
    return cases


def csv_shape(text: str) -> tuple[int, ...]:
    return tuple(int(value) for value in text.strip('"').split(","))


def read_profiler_cases(
    path: Path,
) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    cases = []
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            operator = f"{row.get('Op Name', '')} {row.get('OP Type', '')}".lower()
            if "fconv" not in operator and "conv3d" not in operator:
                continue

            input_shapes = row["Input Shapes"].strip('"').split(";")
            output_shape = csv_shape(row["Output Shapes"])
            input_shape = csv_shape(input_shapes[0])
            weight_shape = csv_shape(input_shapes[1])

            if len(input_shape) == 5:  # Fconv: ND input and ND weight
                case = (input_shape, weight_shape, output_shape)
            elif len(input_shape) == 6:  # Native Conv3D: NDC1HWC0/FRACTAL_Z_3D
                n, depth, c1, height, width, c0 = input_shape
                out_n, out_depth, out_c1, out_height, out_width, out_c0 = output_shape
                channels = c1 * c0
                out_channels = out_c1 * out_c0
                kernel_volume = weight_shape[0] // c1
                kernel = round(kernel_volume ** (1 / 3))
                if kernel**3 != kernel_volume:
                    raise ValueError(
                        f"cannot decode non-cubic Conv3D weight shape {weight_shape}"
                    )
                output_shape = (
                    out_n,
                    out_channels,
                    out_depth,
                    out_height,
                    out_width,
                )
                weight_shape = (out_channels, channels, kernel, kernel, kernel)
                # Materialize any native padding because Fconv itself is valid-only.
                input_shape = (
                    n,
                    channels,
                    out_depth + kernel - 1,
                    out_height + kernel - 1,
                    out_width + kernel - 1,
                )
                case = (input_shape, weight_shape, output_shape)
            else:
                raise ValueError(f"unsupported convolution input shape {input_shape}")
            if case not in seen:
                seen.add(case)
                cases.append(case)
    return cases


def read_cases(path: Path) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    return read_profiler_cases(path) if path.suffix.lower() == ".csv" else read_shape_cases(path)


def shape_argument(shape: tuple[int, ...]) -> str:
    return ",".join(map(str, shape))


def parse_result(output: str, return_code: int) -> tuple[str, str]:
    tflops_match = TFLOPS_LINE.search(output)
    tflops = tflops_match.group(1) if tflops_match else ""

    if "Correctness check PASSED" in output:
        error = "0"
    else:
        failed_match = FAILED_LINE.search(output)
        if failed_match:
            error = failed_match.group(1)
        elif return_code != 0:
            error = f"process exited with code {return_code}"
        else:
            error = "correctness result not found"
    return error, tflops


def main() -> int:
    benchmark_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default=DEFAULT_EXE, help="test_aclnn_fconv executable")
    parser.add_argument(
        "--shapes",
        type=Path,
        default=benchmark_dir / "shapes.txt",
        help="shapes.txt or an msprof op_summary CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=benchmark_dir / "results_fconv.csv",
        help="output CSV file",
    )
    args = parser.parse_args()

    try:
        cases = read_cases(args.shapes)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if not cases:
        print(f"error: no benchmark cases found in {args.shapes}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_has_data = args.output.exists() and args.output.stat().st_size > 0
    with args.output.open("a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if not output_has_data:
            writer.writerow(["exe", "Input Shapes", "Output Shapes", "error", "tflops"])

        for case_number, (inputs, weights, output) in enumerate(cases, start=1):
            input_arg = shape_argument(inputs)
            weight_arg = shape_argument(weights)
            output_arg = shape_argument(output)
            command = [args.exe, input_arg, weight_arg, output_arg]
            print(f"[{case_number}/{len(cases)}] {' '.join(command)}", flush=True)

            try:
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
                error, tflops = parse_result(completed.stdout, completed.returncode)
            except OSError as run_error:
                print(f"error: {run_error}", file=sys.stderr)
                error, tflops = str(run_error), ""

            writer.writerow(
                [args.exe, f"{input_arg};{weight_arg}", output_arg, error, tflops]
            )
            csv_file.flush()

    print(f"Appended {len(cases)} results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
