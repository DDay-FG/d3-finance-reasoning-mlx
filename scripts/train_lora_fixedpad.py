#!/usr/bin/env python3
"""Run mlx_lm.lora with fixed max_seq_length padding for training batches.

This is a targeted probe for Metal resource-count accumulation from many
compiled dynamic sequence shapes. It preserves mlx-lm's training logic and only
changes the batch array width from dynamic padded length to max_seq_length.
"""

from __future__ import annotations

import sys

import numpy as np


def batch_length_for(lengths: list[int], max_seq_length: int) -> int:
    return max_seq_length


def truncated_lengths(lengths: list[int], max_seq_length: int) -> list[int]:
    return [min(length, max_seq_length) for length in lengths]


def fixed_iterate_batches(
    dataset,
    batch_size,
    max_seq_length,
    loop=False,
    seed=None,
    comm_group=None,
):
    import mlx.core as mx
    from mlx_lm.tuner.datasets import CacheDataset

    if isinstance(dataset, CacheDataset):
        len_fn = lambda idx: dataset.itemlen(idx)
    else:
        len_fn = lambda idx: len(dataset[idx][0])
    idx = sorted(range(len(dataset)), key=len_fn)
    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset must have at least batch_size={batch_size}"
            f" examples but only has {len(dataset)}."
        )

    if comm_group is not None:
        offset = comm_group.rank()
        step = comm_group.size()
    else:
        offset = 0
        step = 1
    if batch_size % step != 0:
        raise ValueError("The batch size must be divisible by the number of workers")

    batch_idx = [
        idx[i + offset : i + offset + batch_size : step]
        for i in range(0, len(idx) - batch_size + 1, batch_size)
    ]
    if seed:
        np.random.seed(seed)

    while True:
        indices = np.random.permutation(len(batch_idx))
        for i in indices:
            batch = [dataset[j] for j in batch_idx[i]]
            if len(batch[0]) == 2:
                batch, offsets = zip(*batch)
            else:
                offsets = [0] * len(batch)

            lengths = [len(x) for x in batch]
            if max(lengths) > max_seq_length:
                print(
                    f"[WARNING] Some sequences are longer than {max_seq_length} tokens. "
                    f"The longest sentence {max(lengths)} will be truncated to {max_seq_length}. "
                    "Consider pre-splitting your data to save memory."
                )

            batch_arr = np.zeros((batch_size // step, batch_length_for(lengths, max_seq_length)), np.int32)
            lengths = truncated_lengths(lengths, max_seq_length)
            for j in range(batch_size // step):
                batch_arr[j, : lengths[j]] = batch[j][: lengths[j]]

            yield mx.array(batch_arr), mx.array(list(zip(offsets, lengths)))

        if not loop:
            break


def fixed_train(*args, **kwargs):
    from mlx_lm.tuner import trainer

    kwargs["iterate_batches"] = fixed_iterate_batches
    return trainer.train(*args, **kwargs)


def main() -> int:
    import mlx_lm.lora as lora

    lora.train = fixed_train
    return lora.main()


if __name__ == "__main__":
    raise SystemExit(main())
