"""Tests for deterministic seed management."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_sequential_seeds_checkpoint_0():
    """First checkpoint gets seeds starting at base_seed."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds = compute_seeds(base_seed=100000, count=10, checkpoint_index=0)
    assert seeds == list(range(100000, 100010))


def test_sequential_seeds_checkpoint_1():
    """Second checkpoint gets seeds offset by 100_000."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds = compute_seeds(base_seed=100000, count=10, checkpoint_index=1)
    assert seeds == list(range(200000, 200010))


def test_seed_ranges_do_not_overlap():
    """Seed ranges for different checkpoints must not overlap."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds_0 = set(compute_seeds(base_seed=100000, count=10, checkpoint_index=0))
    seeds_1 = set(compute_seeds(base_seed=100000, count=10, checkpoint_index=1))
    assert seeds_0.isdisjoint(seeds_1), "Seed ranges overlap between checkpoints"


def test_seeds_deterministic():
    """Same inputs always produce same seeds."""
    from vfactory.generation.seed_manager import compute_seeds

    a = compute_seeds(base_seed=42, count=5, checkpoint_index=0)
    b = compute_seeds(base_seed=42, count=5, checkpoint_index=0)
    assert a == b


def test_seeds_count_zero():
    """count=0 returns empty list without crashing."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds = compute_seeds(base_seed=100000, count=0, checkpoint_index=0)
    assert seeds == []


def test_seeds_count_one():
    """count=1 returns a single-element list."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds = compute_seeds(base_seed=100000, count=1, checkpoint_index=0)
    assert seeds == [100000]


def test_unknown_seed_mode_falls_back():
    """Unknown seed_mode falls back to sequential without crashing."""
    from vfactory.generation.seed_manager import compute_seeds

    seeds = compute_seeds(base_seed=100000, count=3, checkpoint_index=0, seed_mode="random")
    assert seeds == [100000, 100001, 100002]
