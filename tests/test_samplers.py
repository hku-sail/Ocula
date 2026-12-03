"""Domain-balanced full-coverage sampling."""

from collections import Counter, defaultdict

import pytest

from ocula.data.samplers import DomainBalancedSampler


def entries(sizes=(3, 11), siblings=1):
    return [
        dict(source=f"d{d}", parent=f"d{d}:p{p}", video=[f"d{d}", f"p{p}s{s}"])
        for d, size in enumerate(sizes)
        for p in range(size)
        for s in range(siblings)
    ]


def test_unequal_domains_keep_all_parents_and_cover_each_own_round():
    rows = entries()
    sampler = DomainBalancedSampler(rows, seed=47, batch_size=4)
    by_domain = defaultdict(list)
    for position in range(88):
        draw = sampler.draw(position)
        by_domain[draw.domain].append(draw.parent)
    assert len(sampler.siblings) == 14  # no truncation of the 11-parent source to 3
    for d, size in enumerate((3, 11)):
        sequence = by_domain[f"d{d}"]
        for start in range(0, len(sequence) - size + 1, size):
            assert len(set(sequence[start : start + size])) == size
    for start in range(0, 88, 4):
        batch = [sampler.draw(p) for p in range(start, start + 4)]
        assert Counter(d.domain for d in batch) == {"d0": 2, "d1": 2}
        assert len({d.parent for d in batch}) == 4
    # Domain labels are mixed across rank-strided positions, not permanently bound to a rank.
    assert {sampler.draw(p).domain for p in range(0, 88, 2)} == {"d0", "d1"}
    assert {sampler.draw(p).domain for p in range(1, 88, 2)} == {"d0", "d1"}


def test_nondivisible_batches_keep_fair_quotas():
    sampler = DomainBalancedSampler(entries((4, 7, 10), 2), 2, 5)
    for start in range(0, 150, 5):
        batch = [sampler.draw(p) for p in range(start, start + 5)]
        counts = Counter(d.domain for d in batch)
        assert max(counts.values()) - min(counts.values()) <= 1
        assert len({d.parent for d in batch}) == 5


def test_sibling_visits_resume_without_history_or_input_order():
    rows = entries((4, 13), 3)
    sampler = DomainBalancedSampler(rows, 47, 6)
    reference = [sampler.draw(p) for p in range(600)]
    fresh = DomainBalancedSampler(list(reversed(rows)), 47, 6)
    # Random access, reverse reads and a large resume position need no saved cursor.
    for p in (599, 301, 7, 300, 9, 598):
        assert fresh.draw(p) == reference[p]
    assert fresh.draw(10**8 + 3) == sampler.draw(10**8 + 3)
    episode_visits = Counter()
    siblings = defaultdict(set)
    for draw in reference:
        assert draw.episode_visit == episode_visits[draw.video]
        episode_visits[draw.video] += 1
        siblings[draw.parent].add(draw.video)
    assert all(len(videos) == 3 for videos in siblings.values())
    assert Counter(d.parent for d in reference) == Counter(
        fresh.draw(local * 3 + rank).parent for rank in range(3) for local in range(200)
    )


def test_undersized_domain_fails_instead_of_repeating_a_parent_in_a_batch():
    with pytest.raises(ValueError, match="reduce batch_size"):
        DomainBalancedSampler(entries((1, 12)), 0, 4)
