#!/usr/bin/env python3
"""Сохраняет строки HIGGS в CSV, читая только нужные диапазоны HDF5."""

import argparse
import asyncio
from pathlib import Path

import aiohttp
import fsspec
import h5py
import numpy as np

URL = "https://mlphysics.ics.uci.edu/data/higgs/HIGGS.h5"
FEATURES = 28
CHUNK_BYTES = 8 * 1024 * 1024


def get_layout():
    with fsspec.open(URL, "rb", block_size=1024 * 1024) as remote:
        with h5py.File(remote, "r") as dataset:
            total_rows = dataset["features"].shape[0]
            feature_offset = dataset["features"].id.get_offset()
            target_offset = dataset["targets"].id.get_offset()
    return total_rows, feature_offset, target_offset


async def fetch_range(session, semaphore, start, size):
    end = start + size - 1
    async with semaphore:
        for attempt in range(3):
            try:
                async with session.get(URL, headers={"Range": f"bytes={start}-{end}"}) as response:
                    if response.status != 206:
                        raise RuntimeError(f"сервер вернул HTTP {response.status} для диапазона")
                    block = await response.read()
                    if len(block) != size:
                        raise RuntimeError(f"получено {len(block)} байт вместо {size}")
                    return start, block
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError):
                if attempt == 2:
                    raise
                await asyncio.sleep(attempt + 1)


async def read_arrays(rows, feature_offset, target_offset):
    feature_bytes = rows * FEATURES * 4
    target_bytes = rows * 4
    ranges = []
    for base, total in ((feature_offset, feature_bytes), (target_offset, target_bytes)):
        for offset in range(0, total, CHUNK_BYTES):
            size = min(CHUNK_BYTES, total - offset)
            ranges.append((base + offset, size))

    timeout = aiohttp.ClientTimeout(total=600, connect=60, sock_read=300)
    connector = aiohttp.TCPConnector(limit=8)
    semaphore = asyncio.Semaphore(8)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [fetch_range(session, semaphore, start, size) for start, size in ranges]
        blocks = await asyncio.gather(*tasks)

    blocks.sort(key=lambda item: item[0])
    feature_data = b"".join(block for start, block in blocks if start < target_offset)
    target_data = b"".join(block for start, block in blocks if start >= target_offset)
    features = np.frombuffer(feature_data, dtype="<f4").reshape(rows, FEATURES)
    targets = np.frombuffer(target_data, dtype="<f4")
    return features, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, default=Path("data/higgs_1m.csv"))
    parser.add_argument("--chunk-rows", type=int, default=25_000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")

    total_rows, feature_offset, target_offset = get_layout()
    if not 0 < args.rows <= total_rows:
        raise ValueError(f"число строк должно быть от 1 до {total_rows}")

    features, targets = asyncio.run(read_arrays(args.rows, feature_offset, target_offset))
    labels_count = [int(np.count_nonzero(targets == 0)), int(np.count_nonzero(targets == 1))]
    with temporary.open("w", encoding="ascii", newline="") as output:
        for start in range(0, args.rows, args.chunk_rows):
            stop = min(start + args.chunk_rows, args.rows)
            block = np.empty((stop - start, FEATURES + 1), dtype=np.float32)
            block[:, 0] = targets[start:stop]
            block[:, 1:] = features[start:stop]
            np.savetxt(output, block, delimiter=",", fmt="%.9g")
            print(f"saved {stop}/{args.rows} rows", flush=True)
    temporary.replace(args.output)
    print(f"output={args.output}")
    print(f"class_0={labels_count[0]}")
    print(f"class_1={labels_count[1]}")
    print(f"bytes={args.output.stat().st_size}")


if __name__ == "__main__":
    main()
