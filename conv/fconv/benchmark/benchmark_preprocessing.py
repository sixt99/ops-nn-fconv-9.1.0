#!/usr/bin/env python3
"""Compare Fconv preprocessing paths in one installed build, using ACL events.

Each sample is a fresh process (avoids environment-sensitive tiling-cache reuse).
Raw logs, individual timings, and medians are kept beside the output CSV.
"""
import argparse
import csv
from dataclasses import dataclass
import itertools
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess

from run_fconv_benchmark import read_shape_cases

DEFAULT_CASES = [
    ((1, 1024, 3, 34, 34), (1024, 1024, 3, 3, 3), (1, 1024, 1, 32, 32)),
    ((1, 1024, 3, 66, 66), (512, 1024, 3, 3, 3), (1, 512, 1, 64, 64)),
]
TIME = re.compile(r'^Fconv (?:preprocessing )?time:\s*([\d.eE+-]+) ms\s*$', re.M)
CONFIG = re.compile(r'Fconv preprocessing config: mode=(\d+) input_tile=(\d+) weight_tile=(\d+)')
FAILURE = re.compile(r'Correctness check FAILED \((\d+) mismatches')


@dataclass(frozen=True)
class Variant:
    algorithm: str
    pack_tile: int = 0
    weight_tile: int = 0

    @property
    def name(self):
        return f'{self.algorithm}-p{self.pack_tile or "auto"}-w{self.weight_tile or "auto"}'


def variants(dtype, stage, sweep):
    algorithms = ['baseline'] if dtype == 'fp32' or stage == 'input' else ['baseline', 'gather', 'gather-table']
    result = [Variant(a) for a in algorithms]
    if sweep and stage in ('weights', 'both', 'full'):
        result += [Variant(a, weight_tile=t) for a, t in itertools.product(algorithms, [128, 256, 512])]
    if sweep and stage in ('input', 'both', 'full'):
        result += [Variant(a, pack_tile=t) for a, t in itertools.product(algorithms, [256, 512, 1024])]
    return result


def parse_sample(result, stage):
    matches = TIME.findall(result.stdout)
    config = CONFIG.search(result.stdout)
    if len(matches) != 1 or config is None:
        raise RuntimeError('Missing timing/config; rebuild and install the operator AND example from this branch.')
    expected_exit = stage == 'full' and result.returncode == 32 and FAILURE.search(result.stdout)
    if result.returncode != 0 and not expected_exit:
        raise RuntimeError(f'Benchmark exited {result.returncode}; inspect the sample log.')
    ms = float(matches[0])
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f'Invalid ACL event duration: {ms}')
    return ms * 1000, tuple(map(int, config.groups()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=Path('build/test_aclnn_fconv'))
    parser.add_argument('--dtypes', nargs='+', choices=['bf16', 'fp16', 'fp32'], default=['bf16', 'fp32'])
    parser.add_argument('--stages', nargs='+', choices=['input', 'weights', 'both', 'full'],
                        default=['input', 'weights', 'both', 'full'])
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--shapes-file', type=Path, help='Existing benchmark shapes.txt format')
    parser.add_argument('--sweep', action='store_true', help='Also try smaller input/weight tiles')
    parser.add_argument('--output', type=Path, default=Path('preprocessing.csv'))
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    executable = args.exe.resolve()
    if not executable.is_file():
        parser.error(f'Executable does not exist: {executable}')
    cases = read_shape_cases(args.shapes_file) if args.shapes_file else DEFAULT_CASES
    if not cases:
        parser.error('No shapes found')
    if any(w[2:] != (3, 3, 3) for _, w, _ in cases):
        parser.error('This comparison requires 3x3x3 filters for both gather candidates.')
    log_dir = args.output.with_suffix('.logs')
    log_dir.mkdir(parents=True, exist_ok=False)
    raw_path = args.output.with_suffix('.samples.csv')
    fields = ['case', 'dtype', 'stage', 'variant', 'sample', 'time_us', 'mode',
              'input_tile', 'weight_tile', 'mismatches', 'return_code', 'log']
    env_base = os.environ.copy()
    for key in ['FCONV_BENCH_PREPROCESS', 'FCONV_WEIGHT_TRANSPOSE',
                'FCONV_PACK_SPATIAL_TILE', 'FCONV_TRANSPOSE_CHANNEL_TILE']:
        env_base.pop(key, None)
    env_base['FCONV_PREPROCESS_REPORT'] = '1'
    tasks = []
    for ci, case in enumerate(cases):
        for dtype, stage in itertools.product(args.dtypes, args.stages):
            for variant in variants(dtype, stage, args.sweep):
                tasks += [(ci, case, dtype, stage, variant, sample) for sample in range(args.samples)]
    # Alternate/interleave the implementations instead of timing all baselines
    # before all candidates. Fixed seed keeps execution order reproducible.
    random.Random(42).shuffle(tasks)
    records = []
    with raw_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for ci, case, dtype, stage, variant, sample in tasks:
            label = f'case{ci}-{dtype}-{stage}-{variant.name}-{sample}'
            log_path = log_dir / f'{label}.txt'
            env = dict(env_base, FCONV_WEIGHT_TRANSPOSE=variant.algorithm)
            if variant.pack_tile:
                env['FCONV_PACK_SPATIAL_TILE'] = str(variant.pack_tile)
            if variant.weight_tile:
                env['FCONV_TRANSPOSE_CHANNEL_TILE'] = str(variant.weight_tile)
            command = [str(executable), *[','.join(map(str, shape)) for shape in case], dtype, '--no-bias']
            if stage != 'full':
                command.append(f'--preprocess-only={stage}')
            try:
                result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired as error:
                log_path.write_text(f'Timeout after {args.timeout}s\n{error.stdout!r}\n{error.stderr!r}')
                raise RuntimeError(f'{label} timed out; log: {log_path}') from error
            log_path.write_text(f'Command: {command!r}\nVariant: {variant!r}\n'
                                f'Return code: {result.returncode}\n{result.stdout}\nSTDERR:\n{result.stderr}')
            try:
                us, (mode, pack_tile, weight_tile) = parse_sample(result, stage)
            except RuntimeError as error:
                raise RuntimeError(f'{error} Log: {log_path}') from error
            expected_mode = {'baseline': 0, 'gather': 1, 'gather-table': 2}[variant.algorithm]
            if mode != expected_mode:
                raise RuntimeError(f'Wrong installed implementation: wanted mode {expected_mode}, got {mode}; {log_path}')
            failure = FAILURE.search(result.stdout)
            record = dict(case=ci, dtype=dtype, stage=stage, variant=variant.name, sample=sample,
                          time_us=us, mode=mode, input_tile=pack_tile, weight_tile=weight_tile,
                          mismatches=int(failure[1]) if failure else '', return_code=result.returncode, log=str(log_path))
            records.append(record)
            writer.writerow(record)
            stream.flush()
            print(f'{len(records)}/{len(tasks)} {label}: {us:.2f} us '
                  f'(effective tiles: input={pack_tile}, weights={weight_tile})', flush=True)
    summary = []
    for ci, dtype, stage in itertools.product(range(len(cases)), args.dtypes, args.stages):
        rows = [r for r in records if (r['case'], r['dtype'], r['stage']) == (ci, dtype, stage)]
        baseline = statistics.median(r['time_us'] for r in rows if r['variant'] == Variant('baseline').name)
        for name in sorted({r['variant'] for r in rows}):
            group = [r for r in rows if r['variant'] == name]
            median = statistics.median(r['time_us'] for r in group)
            element_bytes = 4 if dtype == 'fp32' else 2
            input_elements = math.prod(cases[ci][0])
            weight_elements = math.prod(cases[ci][1])
            elements = {'input': input_elements, 'weights': weight_elements,
                        'both': input_elements + weight_elements}.get(stage)
            logical_gbps = 2 * elements * element_bytes / (median * 1000) if elements else ''
            summary.append(dict(case=ci, shape=' '.join(','.join(map(str, s)) for s in cases[ci]),
                                dtype=dtype, stage=stage, variant=name, median_us=median,
                                min_us=min(r['time_us'] for r in group), max_us=max(r['time_us'] for r in group),
                                speedup=baseline/median, logical_rw_GBps=logical_gbps, input_tile=group[0]['input_tile'],
                                weight_tile=group[0]['weight_tile']))
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Saved medians: {args.output}; samples: {raw_path}; raw logs: {log_dir}')
    for row in summary:
        print(f"case{row['case']} {row['dtype']:4s} {row['stage']:7s} {row['variant']:30s} "
              f"{row['median_us']:9.2f} us  {row['speedup']:.3f}x baseline")


if __name__ == '__main__':
    main()
