"""Domain-balanced full-coverage video sampling.

Every parent recording of every domain (source) is visited once per domain
round; the domains share each global batch equally. A parent with several
episodes (sibling clips) rotates through them on later visits. `draw(position)`
is O(1), so a resumed run continues exactly without replaying history.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import torch

from ocula.utils import seeded


def _permutation(count: int, seed: int) -> list[int]:
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()


@dataclass(frozen=True)
class SampleDraw:
    """One draw: the clip, its parent and domain, and how often the clip was drawn before."""

    video: tuple
    parent: str
    domain: str
    episode_visit: int  # zero-based count for this sibling episode


class DomainBalancedSampler:
    """Equal domain exposure using all parents.

    Each domain has its own seeded parent permutation and coverage round. Domain
    slots are balanced and shuffled within each global batch, so rank-strided DDP
    does not permanently bind a rank to one source. Within a domain the exposure
    order is preserved, including across batch boundaries; every parent appears
    once per domain round. Siblings rotate independently on successive visits.

    The global position identifies a draw. Rebuilding from the same entries, seed
    and batch size resumes at any position without replay. A batch never repeats a
    parent; undersized domains fail explicitly. Parent order is fixed across rounds,
    which keeps exact coverage and stateless resume simple; domain slot order
    changes each batch.
    """

    def __init__(self, entries: list[dict], seed: int, batch_size: int) -> None:
        siblings, owner = defaultdict(list), {}
        for entry in entries:
            owner[entry["parent"]] = entry["source"]
            siblings[entry["parent"]].append(tuple(entry["video"]))
        self.seed, self.batch_size = seed, batch_size
        self.siblings = {
            parent: tuple(sorted(videos, key=lambda v: (seeded(seed, parent, v), v)))
            for parent, videos in siblings.items()
        }
        self.domains = tuple(sorted(set(owner.values()), key=lambda d: (seeded(seed, d), d)))
        self.queues = {}
        quota = (batch_size + len(self.domains) - 1) // len(self.domains)
        for domain in self.domains:
            parents = sorted(p for p in siblings if owner[p] == domain)
            if len(parents) < quota:
                raise ValueError(
                    f"domain {domain!r} has {len(parents)} parents but a balanced batch may "
                    f"need {quota}; reduce batch_size or change the explicitly selected domains"
                )
            self.queues[domain] = tuple(
                parents[i] for i in _permutation(len(parents), seeded(seed, domain, "full-pool"))
            )
        # Only this instance owns the bounded cache; no history is checkpointed.
        self._batch = lru_cache(maxsize=16)(self._make_batch)

    def _make_batch(self, batch: int) -> tuple[tuple[str, int], ...]:
        start, count = batch * self.batch_size, len(self.domains)
        labels = [self.domains[(start + offset) % count] for offset in range(self.batch_size)]
        labels = [labels[i] for i in _permutation(len(labels), seeded(self.seed, batch, "domains"))]
        whole, remainder = divmod(start, count)
        next_exposure = {
            domain: whole + (index < remainder) for index, domain in enumerate(self.domains)
        }
        rows = []
        for domain in labels:
            rows.append((domain, next_exposure[domain]))
            next_exposure[domain] += 1
        return tuple(rows)

    def draw(self, position: int) -> SampleDraw:
        """The clip at a global position, with its visit counts."""
        batch, offset = divmod(position, self.batch_size)
        domain, exposure = self._batch(batch)[offset]
        visit, parent_index = divmod(exposure, len(self.queues[domain]))
        parent = self.queues[domain][parent_index]
        siblings = self.siblings[parent]
        sibling = (visit + seeded(self.seed, parent, "sibling-offset")) % len(siblings)
        return SampleDraw(siblings[sibling], parent, domain, visit // len(siblings))
