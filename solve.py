#!/usr/bin/env python3
"""Local horizontal NumCalc trial. Input geometry uses metres, X front, Y left, Z up."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
MESH2HRTF = ROOT
NUMCALC = ROOT / 'NumCalc'

C, RHO, VELOCITY = 343.0, 1.1839, 0.1
AZ = np.arange(-180, 180, 2)
GRID_START = 300000
GRID_NAME = "MeloX_Horizontal"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with vertices, faces, ears [L, R]")
    parser.add_argument("workdir", type=Path, help="new project directory beneath bem")
    parser.add_argument("--fmin", type=int, default=100)
    parser.add_argument("--fmax", type=int, default=1800)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--radius", type=float, default=2.0, help="evaluation radius in m")
    parser.add_argument("--patch-triangles", type=int, default=1, help="faces per active ear")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    if args.fmin <= 0 or args.fmax < args.fmin or args.step <= 0 or (args.fmax-args.fmin) % args.step:
        parser.error("require positive, uniformly stepped frequencies including both endpoints")
    if args.patch_triangles < 1 or not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("patch size and radius must be positive")
    args.workdir = args.workdir.resolve()
    if ROOT not in args.workdir.parents or args.workdir.exists():
        parser.error("use a new workdir beneath bem")
    return args


def load_geometry(filename, radius):
    with np.load(filename, allow_pickle=False) as src:
        v = src["vertices"].astype(np.float64)
        f = src["faces"]
        ears = src["ears"].astype(np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all():
        raise ValueError("vertices must be a finite (N, 3) array")
    if (f.ndim != 2 or f.shape[1] != 3 or len(f) < 4 or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v) or len(np.unique(f)) != len(v)):
        raise ValueError("expected 0-indexed integer triangles covering all vertices")
    f = f.astype(np.int64)
    if max(len(v), len(f)) > GRID_START or np.linalg.norm(v, axis=1).max() >= radius:
        raise ValueError("mesh too large for trial or extends beyond evaluation radius")
    if ears.shape != (2, 3) or not np.isfinite(ears).all() or not ears[0, 1] > 0 > ears[1, 1]:
        raise ValueError("expected finite (2, 3) ears in [L, R] order with +Y left")
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2
    if np.any(areas <= 1e-14) or np.sum(tri[:, 0] * cross) <= 0:
        raise ValueError("degenerate triangles or inward winding")
    # A closed, consistently oriented surface has each directed edge once and
    # the opposing directed edge precisely once as well.
    other = np.roll(f, -1, axis=1)
    edges = np.sort((f * len(v) + other).ravel())
    if np.any(np.diff(edges) == 0) or not np.array_equal(
            edges, np.sort((other * len(v) + f).ravel())):
        raise ValueError("expected closed triangles with consistent outward winding")
    lengths = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
    return v, f, ears, tri.mean(axis=1), areas, float(lengths.max())


def select_patches(centres, ears, count):
    patches = []
    for ear in ears:
        # Tie-break in X and Z so a mirror-symmetric mesh has mirrored patches.
        d = np.linalg.norm(centres - ear, axis=1)
        order = np.lexsort((centres[:, 2], centres[:, 0], np.round(d, 12)))
        patches.append(order[:count])
    if len(np.unique(patches)) != 2*count:
        raise ValueError("overlapping patches, check landmarks and patch size")
    return np.array(patches)


def write_surface(path, vertices, faces, *, grid=False):
    path.mkdir(parents=True)
    offset = GRID_START if grid else 0
    props = "2 0 1" if grid else "0 0 0"
    with (path / "Nodes.txt").open("w") as out:
        print(len(vertices), file=out)
        for i, (x, y, z) in enumerate(vertices):
            print(f"{i+offset} {x:.17g} {y:.17g} {z:.17g}", file=out)
    with (path / "Elements.txt").open("w") as out:
        print(len(faces), file=out)
        for i, (a, b, c) in enumerate(faces+offset):
            print(i+offset, a, b, c, props, file=out)


def prepare(args, freq):
    work = args.workdir
    v, f, ears, centres, areas, max_edge = load_geometry(args.input, args.radius)
    cuts = select_patches(centres, ears, args.patch_triangles)
    # Make the two source ranges contiguous without changing face winding.
    skin = np.setdiff1d(np.arange(len(f)), cuts.ravel())
    order = np.concatenate((skin, cuts.ravel()))
    work.mkdir(parents=True, mode=0o700)
    write_surface(work / "ObjectMeshes/Reference", v, f[order])
    theta = np.deg2rad(AZ)
    points = args.radius * np.column_stack((np.cos(theta), -np.sin(theta), np.zeros_like(theta)))
    # As with Mesh2HRTF's untriangulated grid, each node appears exactly once.
    grid = np.arange(len(AZ)).reshape(3, -1).T
    write_surface(work / "EvaluationGrids" / GRID_NAME, points, grid, grid=True)
    version = '1.3.0'
    curve = "\n".join(f"{i*1e-6:.6f} {hz:.12g} 0.0" for i, hz in enumerate(freq, 1))
    for i in range(2):
        sd = work / "NumCalc" / f"source_{i+1}"
        sd.mkdir(parents=True)
        start = len(skin) + i * args.patch_triangles
        end = start + args.patch_triangles - 1
        (sd / "NC.inp").write_text(f"""Mesh2HRTF {version}
MeloX horizontal trial
0 0 0 0 7 0
1 {len(freq)} 0.000001 0.0 1 0 0
0 {len(freq)+1}
0.000000 0.0 0.0
{curve}
2 {len(f)+len(grid)} {len(v)+len(AZ)} 0 0 2 1 4 0
0 0 0 0.0 0 0 0
0 0 0 0
{C} {RHO} 1.0 0.0 0.0 0.0 0.0
NODES
../../ObjectMeshes/Reference/Nodes.txt
../../EvaluationGrids/{GRID_NAME}/Nodes.txt
ELEMENTS
../../ObjectMeshes/Reference/Elements.txt
../../EvaluationGrids/{GRID_NAME}/Elements.txt
BOUNDARY
ELEM {start} TO {end} VELO {VELOCITY} -1 0.0 -1
RETU
POST PROCESS
END
""")
    patch_areas = areas[cuts].sum(axis=1)
    offset = (centres[cuts] * areas[cuts, None]).sum(axis=1) / patch_areas[:, None]
    meta = dict(mesh2hrtf_version=version, frequencies_hz=freq.tolist(),
                azimuth_deg=AZ.tolist(), radius_m=args.radius, speed_of_sound_mps=C,
                density_kg_m3=RHO, velocity_mps=VELOCITY, ears=["L", "R"],
                source_patch_triangles=cuts.tolist(), source_patch_area_m2=patch_areas.tolist(),
                source_offset_mm=(1e3*np.linalg.norm(offset-ears, axis=1)).tolist(),
                max_edge_m=max_edge, six_elements_per_wavelength_hz=C/(6*max_edge),
                hrtf="conj(pEvalGrid/p0), NumPy sign, positive azimuth right")
    (work / "run.json").write_text(json.dumps(meta, indent=2)+"\n")
    if freq[-1] > meta["six_elements_per_wavelength_hz"]:
        print("Warning: upper frequencies exceed six elements per wavelength at the longest edge.",
              flush=True)
    return patch_areas


def run_source(sd, freq, estimate):
    log = sd / "NumCalc.stdout"
    cmd = [str(NUMCALC)] + (["-estimate_ram"] if estimate else [])
    start = time.monotonic()
    with log.open("w") as out:
        status = subprocess.run(cmd, cwd=sd, stdout=out, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    if status.returncode:
        raise RuntimeError(f"NumCalc failed ({status.returncode}), see {log}")
    report = (sd / "NC.out").read_text()
    steps = re.findall(r"Step (\d+), Frequency = (\S+) Hz", report)
    if (len(steps) != len(freq) or any(int(s[0]) != i for i, s in enumerate(steps, 1))
            or not np.allclose([float(s[1]) for s in steps], freq)):
        raise RuntimeError(f"incorrect solver frequency sequence, see {sd}/NC.out")
    result = {"elapsed_s": round(elapsed, 3), "warnings": report.lower().count("warning")}
    if estimate:
        data = np.loadtxt(sd / "Memory.txt", ndmin=2)
        if data.shape != (len(freq), 3) or not np.allclose(data[:, 1], freq):
            raise RuntimeError("invalid memory estimate")
        result["estimated_peak_gb"] = float(data[:, 2].max())
        return result
    residual = np.array([float(r) for r in re.findall(r"relative error = (\S+)", report)])
    if (len(residual) != len(freq) or not np.isfinite(residual).all()
            or residual.max() > 1e-7 or "Maximum number of iterations" in report):
        raise RuntimeError(f"check solver convergence in {sd}/NC.out")
    result["max_relative_residual"] = float(residual.max())
    return result


def read_eval(sd, count):
    pressure = np.empty((count, len(AZ)), dtype=np.complex128)
    for i in range(count):
        path = sd / "be.out" / f"be.{i+1}" / "pEvalGrid"
        rows = np.loadtxt(path, skiprows=3)
        if rows.shape != (len(AZ), 3) or not np.isfinite(rows).all():
            raise ValueError(f"missing or invalid pressure values in {path}")
        rows = rows[np.argsort(rows[:, 0])]
        if not np.array_equal(rows[:, 0], GRID_START + np.arange(len(AZ))):
            raise ValueError(f"unexpected grid node IDs in {path}")
        pressure[i] = rows[:, 1] + 1j*rows[:, 2]
    return pressure


def reference(pressure, freq, area, radius):
    # Mesh2HRTF reference_hrtfs.py followed by the conjugation in compute_hrirs.py.
    omega = 2*np.pi*freq[:, None, None]
    p0 = -1j*RHO*omega*VELOCITY*area[None, :, None]*np.exp(1j*omega*radius/C)/(4*np.pi*radius)
    return np.conj(pressure/p0)


def main():
    os.umask(0o077)
    args = parse_args()
    freq = np.arange(args.fmin, args.fmax + 1, args.step, dtype=np.float64)
    work = args.workdir
    areas = prepare(args, freq)
    if args.prepare_only:
        return
    timing = []
    for i in (1, 2):
        sd = work / "NumCalc" / f"source_{i}"
        result = run_source(sd, freq, args.estimate_only)
        timing.append(result)
        summary = dict(sources=timing, total_seconds=sum(s["elapsed_s"] for s in timing),
                       child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        (work / "timing.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(f"source {i}: {result}", flush=True)
    if not args.estimate_only:
        p = np.stack([read_eval(work / "NumCalc" / f"source_{i}", len(freq)) for i in (1, 2)], axis=1)
        h = reference(p, freq, areas, args.radius)
        if not np.isfinite(h).all() or not np.all(np.abs(h) > 0):
            raise ValueError("invalid referenced pressure")
        np.savez_compressed(work / "hrtf.npz", frequencies_hz=freq, azimuth_deg=AZ,
                            radius_m=args.radius, hrtf=h, ear_order=["L", "R"],
                            convention="numpy_fft_delay_negative_phase_right_positive_azimuth")
        print(f"wrote {work / 'hrtf.npz'}", flush=True)


if __name__ == "__main__":
    main()
