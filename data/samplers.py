"""
Semi-Supervised Batch Samplers for Medical Image Segmentation.
Includes:
- TwoStreamBatchSampler: Balanced interleaving of labeled and unlabeled data streams.
"""

from typing import List, Iterator, Tuple, Optional
import itertools
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data.sampler import Sampler


def iterate_once(iterable: List[int]) -> np.ndarray:
    """Random permutation of indices once."""
    return np.random.permutation(iterable)


def iterate_eternally(indices: List[int]) -> Iterator[int]:
    """Infinite reshuffling iterator over indices."""
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n: int):
    """Collect data into fixed-length chunks or blocks of size n."""
    args = [iter(iterable)] * n
    return zip(*args)


class TwoStreamBatchSampler(Sampler):
    """
    Iterate two sets of indices (Primary = Labeled, Secondary = Unlabeled).
    By default, an 'epoch' is one full iteration through the primary indices.
    When `batches_per_epoch` is set (> base epoch length), both streams cycle
    with fresh reshuffles so PyTorch DataLoader workers can prefetch continuously
    even in low-label regimes (e.g. 8 labeled cases).
    """
    def __init__(
        self,
        primary_indices: List[int],
        secondary_indices: List[int],
        batch_size: int,
        secondary_batch_size: int,
        batches_per_epoch: Optional[int] = None,
    ):
        self.primary_indices = list(primary_indices)
        self.secondary_indices = list(secondary_indices)
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size
        self.batches_per_epoch = int(batches_per_epoch) if (batches_per_epoch is not None and int(batches_per_epoch) > 0) else None

        assert len(self.primary_indices) >= self.primary_batch_size > 0, (
            f"Primary indices count ({len(self.primary_indices)}) must be >= "
            f"primary batch size ({self.primary_batch_size}) > 0"
        )
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0, (
            f"Secondary indices count ({len(self.secondary_indices)}) must be >= "
            f"secondary batch size ({self.secondary_batch_size}) > 0"
        )

    def __iter__(self) -> Iterator[List[int]]:
        base_len = len(self.primary_indices) // self.primary_batch_size
        secondary_iter = iterate_eternally(self.secondary_indices)
        if self.batches_per_epoch is not None and self.batches_per_epoch > base_len:
            primary_iter = iterate_eternally(self.primary_indices)
            batches = (
                list(primary_batch + secondary_batch)
                for (primary_batch, secondary_batch)
                in zip(
                    grouper(primary_iter, self.primary_batch_size),
                    grouper(secondary_iter, self.secondary_batch_size)
                )
            )
            return itertools.islice(batches, self.batches_per_epoch)

        primary_iter = iterate_once(self.primary_indices)
        return (
            list(primary_batch + secondary_batch)
            for (primary_batch, secondary_batch)
            in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size)
            )
        )

    def __len__(self) -> int:
        base_len = len(self.primary_indices) // self.primary_batch_size
        if self.batches_per_epoch is not None and self.batches_per_epoch > base_len:
            return self.batches_per_epoch
        return base_len


class DistributedTwoStreamBatchSampler(Sampler):
    """
    Distributed version of TwoStreamBatchSampler for DDP training.
    Partitions primary and secondary indices evenly across ranks.
    Batch sizes are LOCAL to each rank; the trainer resolves global sizes.
    Ensures each GPU worker processes an independent subset of the dataset.
    Supports `batches_per_epoch` to prevent 1-batch epochs from disabling DataLoader prefetching.
    """
    def __init__(
        self,
        primary_indices: List[int],
        secondary_indices: List[int],
        batch_size: int,
        secondary_batch_size: int,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        seed: int = 1337,
        batches_per_epoch: Optional[int] = None,
    ):
        if num_replicas is None or rank is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
                rank = dist.get_rank()
            else:
                num_replicas = 1
                rank = 0

        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.seed = seed

        # Subsample indices for this rank
        self.primary_indices = list(primary_indices)
        self.secondary_indices = list(secondary_indices)
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size
        self.batches_per_epoch = int(batches_per_epoch) if (batches_per_epoch is not None and int(batches_per_epoch) > 0) else None

        assert self.primary_batch_size > 0, "Primary batch size must be > 0"
        assert self.secondary_batch_size > 0, "Secondary batch size must be > 0"

    def set_epoch(self, epoch: int):
        """Set epoch for deterministic reshuffling across iterations."""
        self.epoch = epoch

    def _get_rank_indices(self, indices: List[int], shuffle: bool = True, cycle: int = 0) -> List[int]:
        if shuffle:
            g = np.random.RandomState((self.seed + self.epoch * 10007 + cycle * 97) % (2**32))
            shuffled = g.permutation(indices).tolist()
        else:
            shuffled = list(indices)
        # Partition among replicas
        # Drop the global remainder so every rank yields the same batch count.
        usable = len(shuffled) // self.num_replicas * self.num_replicas
        return shuffled[self.rank:usable:self.num_replicas]

    def _base_len(self) -> int:
        num_primary = len(self.primary_indices) // self.num_replicas
        return max(1, num_primary // self.primary_batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        base_len = self._base_len()
        if self.batches_per_epoch is not None and self.batches_per_epoch > base_len:
            def _cycled_batches() -> Iterator[List[int]]:
                cycle = 0
                emitted = 0
                while emitted < self.batches_per_epoch:
                    rank_primary = self._get_rank_indices(self.primary_indices, shuffle=True, cycle=cycle)
                    rank_secondary = self._get_rank_indices(self.secondary_indices, shuffle=True, cycle=cycle)
                    if len(rank_primary) < self.primary_batch_size:
                        rank_primary = self.primary_indices[:self.primary_batch_size]
                    if len(rank_secondary) < self.secondary_batch_size:
                        rank_secondary = self.secondary_indices[:self.secondary_batch_size]
                    primary_iter = iterate_once(rank_primary)
                    secondary_iter = iterate_eternally(rank_secondary)
                    for primary_batch, secondary_batch in zip(
                        grouper(primary_iter, self.primary_batch_size),
                        grouper(secondary_iter, self.secondary_batch_size),
                    ):
                        yield list(primary_batch + secondary_batch)
                        emitted += 1
                        if emitted >= self.batches_per_epoch:
                            return
                    cycle += 1

            return _cycled_batches()

        rank_primary = self._get_rank_indices(self.primary_indices, shuffle=True)
        rank_secondary = self._get_rank_indices(self.secondary_indices, shuffle=True)

        # Fallback if partition size is smaller than batch size
        if len(rank_primary) < self.primary_batch_size:
            rank_primary = self.primary_indices[:self.primary_batch_size]
        if len(rank_secondary) < self.secondary_batch_size:
            rank_secondary = self.secondary_indices[:self.secondary_batch_size]

        primary_iter = iterate_once(rank_primary)
        secondary_iter = iterate_eternally(rank_secondary)

        return (
            list(primary_batch + secondary_batch)
            for (primary_batch, secondary_batch)
            in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size)
            )
        )

    def __len__(self) -> int:
        base_len = self._base_len()
        if self.batches_per_epoch is not None and self.batches_per_epoch > base_len:
            return self.batches_per_epoch
        return base_len

