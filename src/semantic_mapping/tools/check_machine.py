#!/usr/bin/env python3
"""Check that a computer has everything the thesis code needs, and time G-VOM on it.

Run from src/semantic_mapping after sourcing ROS 2 and the workspace:
    python3 tools/check_machine.py [--out machine_check.json] [--skip-benchmark]

Each line is OK, MISSING or WARN. The benchmark times the G-VOM mapper on a
synthetic 32-beam scan (flat ground and boxes) with the default G-VOM grid,
on the CPU and, if PyTorch can run on it, the GPU. Synthetic times are only an
estimate; the real rate comes from timing.jsonl of a bag run (docs/GVOM_ROS2.md).
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

HOME = Path.home()
WEIGHTS = HOME/'semantic_map_ws/models/goose/ppliteseg_class_512.pth'
WEIGHTS_SHA256 = '6dd412c0c99115e359896c4cab43a8e6bce9e09b843e7fa885fe597b0a6121cd'
TARTAN_BAG = HOME/'thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2'

results = []


def report(name, status, detail=''):
    results.append(dict(check=name, status=status, detail=str(detail)))
    print(f'{status:8s} {name:32s} {detail}', flush=True)


def check_import(module, name=None):
    try:
        m = importlib.import_module(module)
        report(name or module, 'OK', getattr(m, '__version__', ''))
        return m
    except Exception as e:  # noqa: BLE001 - any import failure is reported, not raised
        report(name or module, 'MISSING', f'{type(e).__name__}: {e}')
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_system():
    report('python', 'OK', sys.version.split()[0] + ' at ' + sys.executable)
    report('platform', 'OK', platform.platform())
    wsl = 'microsoft' in platform.release().lower()
    report('wsl2', 'OK', 'yes' if wsl else 'no (native Linux)')
    report('cpu threads', 'OK', os.cpu_count())
    try:
        mem = dict(line.split(':', 1) for line in open('/proc/meminfo'))
        gb = int(mem['MemTotal'].split()[0])/1024**2
        report('memory', 'OK' if gb >= 15 else 'WARN', f'{gb:.1f} GB' + ('' if gb >= 15 else
               ' (under 16 GB; on WSL2 raise memory= in %UserProfile%\\.wslconfig)'))
    except OSError:
        pass


def check_ros():
    distro = os.environ.get('ROS_DISTRO')
    report('ROS_DISTRO', 'OK' if distro in ('humble', 'jazzy') else 'MISSING',
           distro or 'not set: source /opt/ros/<humble or jazzy>/setup.bash')
    for module in ('rclpy', 'tf2_ros', 'cv_bridge', 'sensor_msgs_py', 'message_filters', 'rosbag2_py'):
        check_import(module)
    try:
        from ament_index_python.packages import get_package_prefix
        report('semantic_mapping package', 'OK', get_package_prefix('semantic_mapping'))
    except Exception as e:  # noqa: BLE001
        report('semantic_mapping package', 'MISSING', f'{e}: build and source the workspace')
    prefixes = os.environ.get('CMAKE_PREFIX_PATH', '') + ':' + os.environ.get('AMENT_PREFIX_PATH', '')
    ohm = [p for p in prefixes.split(':') if p.rstrip('/').endswith('/ohm')]
    report('ohm (built)', 'OK' if ohm else 'MISSING', ohm[0] if ohm else 'build the workspace with src/ohm')


def check_python():
    for module in ('numpy', 'scipy', 'cv2', 'yaml', 'matplotlib', 'pytest'):
        check_import(module)
    np = sys.modules.get('numpy')
    if np is not None and int(np.__version__.split('.')[0]) >= 2:
        report('numpy < 2', 'WARN', 'ROS 2 Humble and Jazzy (cv_bridge) are built for numpy 1.x: pip install "numpy<2"')


def check_torch():
    torch = check_import('torch')
    if torch is None:
        return None
    report('torch threads', 'OK', torch.get_num_threads())
    if not torch.cuda.is_available():
        report('CUDA in PyTorch', 'WARN', f'not available (torch built for CUDA {torch.version.cuda})')
        return torch
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory/1024**3
    arch = f'sm_{cap[0]}{cap[1]}'
    supported = arch in torch.cuda.get_arch_list()
    report('GPU', 'OK', f'{name}, {mem:.1f} GB, {arch}')
    report('GPU arch in this PyTorch', 'OK' if supported else 'MISSING',
           ('yes' if supported else 'no') + ' (built for ' + ' '.join(torch.cuda.get_arch_list()) + ')')
    try:  # a real kernel: is_available() can be True although kernels fail (GTX 1050 case)
        a = torch.randn(512, 512, device='cuda')
        float((a @ a).sum())
        report('GPU kernel test', 'OK', 'matmul ran on the GPU')
        torch.gpu_usable = True
    except Exception as e:  # noqa: BLE001
        report('GPU kernel test', 'MISSING', f'{type(e).__name__}: {str(e).splitlines()[0]}')
    return torch


def check_files():
    if WEIGHTS.exists():
        ok = sha256(WEIGHTS) == WEIGHTS_SHA256
        report('GOOSE weights', 'OK' if ok else 'MISSING', str(WEIGHTS) + ('' if ok else ' (sha256 differs)'))
    else:
        report('GOOSE weights', 'MISSING', f'{WEIGHTS} (see docs/NEW_LAPTOP_SETUP.md)')
    db3 = sorted(TARTAN_BAG.glob('*.db3'))
    if (TARTAN_BAG/'metadata.yaml').exists() and db3:
        size = sum(p.stat().st_size for p in db3)/1024**2
        report('TartanDrive bag', 'OK', f'{TARTAN_BAG} ({size:.0f} MB)')
    else:
        report('TartanDrive bag', 'MISSING', str(TARTAN_BAG))


def synthetic_scan(np, rng, beams=32, az_step=0.2, height=1.9, max_range=40.):
    """A 32-beam scan (about 33 000 points) of flat ground with 30 boxes, in the world frame."""
    elev = np.radians(np.linspace(-25, 15, beams))
    az = np.radians(np.arange(-180, 180, az_step))
    e, a = np.meshgrid(elev, az)
    d = np.stack([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    with np.errstate(divide='ignore'):
        t = np.where(d[:, 2] < 0, height/-d[:, 2], np.inf)
    centres = rng.uniform(-25, 25, (30, 2))
    for cx, cy in centres:  # 1 m wide, 1.5 m tall boxes: nearest x/y slab hit, coarse but cheap
        lo, hi = np.array([cx-.5, cy-.5, -height]), np.array([cx+.5, cy+.5, 1.5-height])
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = lo/d, hi/d
        tin = np.nanmax(np.minimum(t1, t2), 1)
        tout = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tout >= tin) & (tin > 0)
        t = np.where(hit & (tin < t), tin, t)
    keep = t < max_range
    pts = d[keep]*t[keep, None] + rng.normal(0, .02, (keep.sum(), 3))
    sensor = np.array([0., 0., height])
    return pts + sensor, sensor


def benchmark(torch, repeats):
    import numpy as np
    from semantic_mapping.gvom import Gvom, GvomSettings
    rng = np.random.default_rng(0)
    points, sensor = synthetic_scan(np, rng)
    devices = ['cpu']
    if getattr(torch, 'gpu_usable', False):
        devices.append('cuda')
    out = {}
    for device in devices:
        torch.set_num_threads(4)
        try:
            gvom = Gvom(GvomSettings(ground_to_lidar_height=1.9), device=device)
            if str(gvom.device) != device:
                report(f'G-VOM on {device}', 'MISSING', f'fell back to {gvom.device}')
                continue
            scan_ms, map_ms = [], []
            for i in range(repeats + 1):     # the first round warms up (CUDA start-up, caches)
                shift = np.array([0.5*i, 0., 0.])
                t0 = time.perf_counter()
                gvom.process_pointcloud(points + shift, sensor + shift)
                if device == 'cuda':
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                gvom.combine_maps()
                if device == 'cuda':
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if i:
                    scan_ms.append(1000*(t1-t0))
                    map_ms.append(1000*(t2-t1))
            s, m = statistics.median(scan_ms), statistics.median(map_ms)
            out[device] = dict(points=len(points), scan_ms=s, map_ms=m, repeats=repeats)
            report(f'G-VOM on {device}', 'OK',
                   f'{len(points)} synthetic points: scan {s:.0f} ms, map {m:.0f} ms (median of {repeats})')
        except Exception as e:  # noqa: BLE001
            report(f'G-VOM on {device}', 'MISSING', f'{type(e).__name__}: {str(e).splitlines()[0]}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='also write the results as JSON')
    parser.add_argument('--skip-benchmark', action='store_true')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # semantic_mapping/ without installing
    check_system()
    check_ros()
    check_python()
    torch = check_torch()
    check_files()
    bench = {}
    if torch is not None and not args.skip_benchmark:
        bench = benchmark(torch, args.repeats)
    missing = [r['check'] for r in results if r['status'] == 'MISSING']
    print('\nAll checks passed.' if not missing else '\nMissing: ' + ', '.join(missing))
    if args.out:
        args.out.write_text(json.dumps(dict(checks=results, benchmark=bench), indent=2))
        print(f'Wrote {args.out}')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
