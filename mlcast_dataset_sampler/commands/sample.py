"""Importance sampling of valid datacubes.

This module performs importance sampling on pre-filtered datacubes,
selecting samples based on rain rate intensity to balance the training dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import TYPE_CHECKING

import dask
import numpy as np
import pandas as pd
import zarr
from dask.callbacks import Callback
from loguru import logger
from tqdm import tqdm

if TYPE_CHECKING:
    from numpy.typing import NDArray


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add sample-specific arguments to the parser."""
    parser.add_argument(
        "zarr_path",
        type=str,
        help="Path to the Zarr dataset.",
    )
    parser.add_argument(
        "csv_path",
        type=str,
        help="Path to the CSV with valid datacube coordinates (from filter-nan).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output CSV file path. If not specified, auto-generated from parameters.",
    )
    parser.add_argument(
        "--q-min",
        type=float,
        default=1e-4,
        help="Minimum selection probability (default: 1e-4).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Denominator in the exponential transform (default: 1.0).",
    )
    parser.add_argument(
        "--mean-weight",
        type=float,
        default=0.1,
        help="Factor weighting the mean rescaled rain rate (default: 0.1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16000,
        help="CSV chunk size (rows per delayed task). Smaller = more progress bar updates (default: 16000).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="Number of sampling trials per datacube (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None).",
    )
    parser.add_argument(
        "--data-var",
        type=str,
        default="RR",
        help="Name of the data variable in the Zarr dataset (default: RR).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it exists.",
    )


def _parse_csv_filename(csv_path: str) -> dict:
    """Parse parameters from CSV filename.

    Expected format: valid_datacubes_YYYY-MM-DD-YYYY-MM-DD_DtxWxH_stepTxstepXxstepY_maxNan.csv
    """
    basename = os.path.basename(csv_path)
    name_arr = basename.split("_")

    dates = name_arr[2]
    date_parts = dates.split("-")
    start_date = "-".join(date_parts[0:3])
    end_date = "-".join(date_parts[3:6])

    Dt, w, h = name_arr[3].split("x")
    step_T, step_X, step_Y = name_arr[4].split("x")
    max_nan = name_arr[5].replace(".csv", "")

    return {
        "start_date": start_date,
        "end_date": end_date,
        "Dt": int(Dt),
        "w": int(w),
        "h": int(h),
        "step_T": int(step_T),
        "step_X": int(step_X),
        "step_Y": int(step_Y),
        "max_nan": int(max_nan),
    }


def _acceptance_probability(data: NDArray, q_min: float, mean_weight: float) -> float:
    """Calculate acceptance probability based on data mean."""
    return min(1.0, q_min + mean_weight * np.nanmean(data))


def _process_datacube(
    coord: tuple[int, int, int],
    data: zarr.Array,
    n_samples: int,
    seed: int | None,
    scale: float,
    q_min: float,
    mean_weight: float,
    Dt: int,
    w: int,
    h: int,
) -> list[tuple[int, int, int]]:
    """Process a single datacube for importance sampling.

    Args:
        coord: Tuple of (it, ix, iy) coordinates.
        data: Zarr rain rate array.
        n_samples: Number of sampling trials.
        seed: Random seed (None for non-deterministic).
        scale: Scale factor for exponential transform.
        q_min: Minimum acceptance probability.
        mean_weight: Weight for mean contribution to probability.
        Dt: Time depth.
        w: Width.
        h: Height.

    Returns:
        List of accepted (it, ix, iy) tuples.
    """
    try:
        it, ix, iy = coord
        time_slice = slice(it, it + Dt)
        x_slice = slice(ix, ix + w)
        y_slice = slice(iy, iy + h)

        # Load data from Zarr
        chunk = data[time_slice, x_slice, y_slice]
        # Transform: rescale rain rate
        transformed = 1 - np.exp(-chunk / scale)

        # Calculate acceptance probability
        q = _acceptance_probability(transformed, q_min, mean_weight)

        # Generate random numbers
        rng = np.random.default_rng(seed)
        random_numbers = rng.random(n_samples)
        accepted_count = int(np.sum(random_numbers <= q))

        # Return accepted hits
        return [(it, ix, iy)] * accepted_count

    except Exception as e:
        logger.warning(f"Error processing datacube ({it}, {ix}, {iy}): {e}")
        return []


def _process_chunk(
    chunk_values: NDArray,
    data: zarr.Array,
    n_samples: int,
    seed: int | None,
    scale: float,
    q_min: float,
    mean_weight: float,
    Dt: int,
    w: int,
    h: int,
) -> list[tuple[int, int, int]]:
    """Process a batch of coordinates and return all accepted hits."""
    hits = []
    for coord in chunk_values:
        hits.extend(
            _process_datacube(
                coord, data, n_samples, seed, scale, q_min, mean_weight, Dt, w, h,
            )
        )
    return hits


def run(args: argparse.Namespace) -> int:
    """Execute the sample command."""
    start_time = time.time()

    # Parse parameters from CSV filename
    try:
        params = _parse_csv_filename(args.csv_path)
    except Exception as e:
        logger.error(f"Could not parse CSV filename: {e}")
        logger.error("Expected format: valid_datacubes_YYYY-MM-DD-YYYY-MM-DD_DtxWxH_stepTxstepXxstepY_maxNan.csv")
        return 1

    Dt = params["Dt"]
    w = params["w"]
    h = params["h"]

    logger.info(f"Parsed from CSV: Dt={Dt}, w={w}, h={h}")
    logger.info(f"Date range: {params['start_date']} to {params['end_date']}")

    # Load dataset
    logger.info(f"Opening Zarr dataset: {args.zarr_path}")
    try:
        zg = zarr.open(args.zarr_path, mode="r")
        data = zg[args.data_var]
        logger.info(f"Dataset shape: {data.shape}")
    except Exception as e:
        logger.error(f"Error loading Zarr dataset: {e}")
        return 1

    # Output file
    if args.output:
        output_file = args.output
    else:
        output_file = f"sampled_datacubes_{params['start_date']}-{params['end_date']}_{Dt}x{w}x{h}_{params['step_T']}x{params['step_X']}x{params['step_Y']}_{params['max_nan']}.csv"

    if os.path.exists(output_file) and not args.overwrite:
        logger.error(f"File {output_file} already exists. Use --overwrite to replace.")
        return 1

    logger.info(f"Output file: {output_file}")

    # Save metadata
    metadata = {
        "csv_input": args.csv_path,
        "zarr_path": args.zarr_path,
        "output_file": output_file,
        "start_date": params["start_date"],
        "end_date": params["end_date"],
        "Dt": Dt,
        "w": w,
        "h": h,
        "step_T": params["step_T"],
        "step_X": params["step_X"],
        "step_Y": params["step_Y"],
        "max_nan": params["max_nan"],
        "n_samples": args.n_samples,
        "workers": args.workers,
        "q_min": args.q_min,
        "mean_weight": args.mean_weight,
        "scale": args.scale,
        "seed": args.seed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    metadata_filename = output_file.replace(".csv", "_metadata.json")
    with open(metadata_filename, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved run metadata to {metadata_filename}")

    # Stream CSV in chunks, one delayed task per chunk
    chunksize = args.chunksize
    chunk_sizes: dict[str, int] = {}
    delayed_tasks = []
    for chunk in pd.read_csv(
        args.csv_path,
        usecols=["t", "x", "y"],
        dtype={"t": "int32", "x": "int32", "y": "int32"},
        engine="c",
        chunksize=chunksize,
    ):
        task = dask.delayed(_process_chunk)(
            chunk.values,
            data=data,
            n_samples=args.n_samples,
            seed=args.seed,
            scale=args.scale,
            q_min=args.q_min,
            mean_weight=args.mean_weight,
            Dt=Dt,
            w=w,
            h=h,
        )
        chunk_sizes[task.key] = len(chunk)
        delayed_tasks.append(task)

    total_datacubes = sum(chunk_sizes.values())
    logger.info("Processing {} chunks ({} datacubes) with Dask ({} workers)", len(delayed_tasks), total_datacubes, args.workers)

    pbar = tqdm(total=total_datacubes, desc="Processing datacubes", unit="cube")

    class _DatacubeProgress(Callback):
        def posttask(self, key, result, dsk):
            size = chunk_sizes.get(key)
            if size is not None:
                pbar.update(size)

    with _DatacubeProgress():
        chunk_results = dask.compute(
            *delayed_tasks,
            scheduler="processes",
            num_workers=args.workers,
        )
    pbar.close()

    # Flatten and write
    with open(output_file, "w") as f:
        f.write("t,x,y\n")
        n_accepted = 0
        for chunk_hits in chunk_results:
            for t, x, y in chunk_hits:
                f.write(f"{t},{x},{y}\n")
                n_accepted += 1

    elapsed = time.time() - start_time
    logger.success(
        "Sampling completed in {:.1f}s — accepted {} datacubes",
        elapsed, n_accepted,
    )
    return 0
