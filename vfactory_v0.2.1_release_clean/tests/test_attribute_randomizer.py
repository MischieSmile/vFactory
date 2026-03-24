"""Tests for attribute randomization system."""

from __future__ import annotations

import pytest

from vfactory.generation.attribute_randomizer import (
    AttributeRandomizer,
    render_attribute_phrase,
)


@pytest.fixture
def sample_pools():
    """Sample attribute pools for testing."""
    return {
        "attribute_pools": {
            "gender_presentation": {
                "pick": 1,
                "values": [
                    {"value": "woman", "weight": 1.0},
                    {"value": "man", "weight": 1.0},
                    {"value": "androgynous person", "weight": 0.3},
                ],
            },
            "age_band": {
                "pick": 1,
                "values": [
                    {"value": "young adult", "weight": 1.0},
                    {"value": "adult", "weight": 1.0},
                    {"value": "teenager", "weight": 0.5},
                ],
            },
            "eye_color": {
                "pick": 1,
                "values": [
                    {"value": "brown eyes", "weight": 1.0},
                    {"value": "blue eyes", "weight": 0.8},
                    {"value": "green eyes", "weight": 0.6},
                ],
            },
            "hair_color": {
                "pick": 1,
                "values": [
                    {"value": "black hair", "weight": 1.0},
                    {"value": "brown hair", "weight": 1.0},
                    {"value": "blonde hair", "weight": 0.8},
                ],
            },
            "hair_length": {
                "pick": 1,
                "values": [
                    {"value": "short hair", "weight": 1.0},
                    {"value": "long hair", "weight": 1.0},
                    {"value": "bald", "weight": 0.3},
                ],
            },
            "freckles": {
                "pick": "0_or_1",
                "values": [
                    {"value": "light freckles", "weight": 0.4},
                    {"value": "freckles", "weight": 0.3},
                ],
            },
        },
        "compatibility": {
            "hair_length": {
                "bald": {
                    "excludes": {
                        "hair_color": "all",
                    }
                }
            }
        },
    }


def test_deterministic_selection(sample_pools):
    """Test that same seed produces same attributes."""
    randomizer = AttributeRandomizer(sample_pools)
    
    seed = 12345
    attrs1 = randomizer.select_attributes(seed)
    attrs2 = randomizer.select_attributes(seed)
    
    assert attrs1 == attrs2, "Same seed should produce identical attributes"


def test_different_seeds_produce_different_results(sample_pools):
    """Test that different seeds usually produce different attributes."""
    randomizer = AttributeRandomizer(sample_pools)
    
    attrs1 = randomizer.select_attributes(12345)
    attrs2 = randomizer.select_attributes(67890)
    
    # Not guaranteed to be different, but very likely
    # At least check that both produced valid results
    assert len(attrs1) > 0
    assert len(attrs2) > 0


def test_locked_attributes(sample_pools):
    """Test that locked attributes override pool sampling."""
    randomizer = AttributeRandomizer(sample_pools)
    
    locked = {
        "gender_presentation": "woman",
        "age_band": "adult",
    }
    
    attrs = randomizer.select_attributes(
        seed=12345,
        locked_attributes=locked,
    )
    
    assert attrs["gender_presentation"] == "woman"
    assert attrs["age_band"] == "adult"


def test_locked_null_values_are_ignored(sample_pools):
    """Test that null locked values allow randomization."""
    randomizer = AttributeRandomizer(sample_pools)
    
    locked = {
        "gender_presentation": None,
        "age_band": "adult",
    }
    
    attrs = randomizer.select_attributes(
        seed=12345,
        locked_attributes=locked,
    )
    
    # gender_presentation should be randomized (not None)
    assert "gender_presentation" in attrs
    assert attrs["gender_presentation"] is not None
    # age_band should be locked
    assert attrs["age_band"] == "adult"


def test_enabled_groups(sample_pools):
    """Test that only enabled groups are included."""
    randomizer = AttributeRandomizer(sample_pools)
    
    enabled = ["gender_presentation", "eye_color"]
    
    attrs = randomizer.select_attributes(
        seed=12345,
        enabled_groups=enabled,
    )
    
    # Should only have enabled groups
    for key in attrs.keys():
        assert key in enabled, f"{key} should not be in results"


def test_weighted_choice(sample_pools):
    """Test that weighted pool logic works deterministically."""
    randomizer = AttributeRandomizer(sample_pools)
    
    # Run multiple times with different seeds
    results = []
    for seed in range(100):
        attrs = randomizer.select_attributes(seed, enabled_groups=["eye_color"])
        if "eye_color" in attrs:
            results.append(attrs["eye_color"])
    
    # Should have selected some values
    assert len(results) > 0
    # All results should be valid eye colors
    valid_colors = {"brown eyes", "blue eyes", "green eyes"}
    for color in results:
        assert color in valid_colors


def test_optional_attributes_0_or_1(sample_pools):
    """Test that 0_or_1 pick mode sometimes skips attributes."""
    randomizer = AttributeRandomizer(sample_pools)
    
    # Run multiple times to see if freckles is sometimes absent
    has_freckles_count = 0
    no_freckles_count = 0
    
    for seed in range(100):
        attrs = randomizer.select_attributes(seed, enabled_groups=["freckles"])
        if "freckles" in attrs:
            has_freckles_count += 1
        else:
            no_freckles_count += 1
    
    # Should have both cases (with and without freckles)
    assert has_freckles_count > 0, "Should sometimes include freckles"
    assert no_freckles_count > 0, "Should sometimes exclude freckles"


def test_compatibility_rules(sample_pools):
    """Test that compatibility rules prevent conflicting combinations."""
    randomizer = AttributeRandomizer(sample_pools)
    
    # Force bald selection
    locked = {"hair_length": "bald"}
    
    attrs = randomizer.select_attributes(
        seed=12345,
        locked_attributes=locked,
    )
    
    # Should be bald
    assert attrs["hair_length"] == "bald"
    # Should NOT have hair_color (excluded by compatibility rule)
    assert "hair_color" not in attrs


def test_render_attribute_phrase_basic():
    """Test basic attribute phrase rendering."""
    attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "eye_color": "brown eyes",
    }
    
    phrase = render_attribute_phrase(attrs)
    
    assert "young adult" in phrase
    assert "woman" in phrase
    assert "brown eyes" in phrase


def test_render_attribute_phrase_hair_grouping():
    """Test that hair attributes are grouped naturally."""
    attrs = {
        "hair_length": "long hair",
        "hair_color": "dark brown hair",
        "hair_texture": "wavy hair",
    }
    
    phrase = render_attribute_phrase(attrs)
    
    # Should combine hair attributes
    assert "hair" in phrase
    # Should not have "hair" repeated excessively
    # The phrase should be compact like "long dark brown wavy hair"
    assert phrase.count("hair") <= 2  # At most 2 occurrences


def test_render_attribute_phrase_empty():
    """Test rendering with no attributes."""
    phrase = render_attribute_phrase({})
    assert phrase == ""


def test_render_attribute_phrase_order():
    """Test that attributes are rendered in a natural order."""
    attrs = {
        "freckles": "light freckles",
        "gender_presentation": "man",
        "eye_color": "blue eyes",
        "age_band": "adult",
    }
    
    phrase = render_attribute_phrase(attrs)
    
    # Age and gender should come before freckles
    age_pos = phrase.find("adult")
    freckles_pos = phrase.find("freckles")
    
    assert age_pos < freckles_pos, "Age should come before freckles"


def test_full_integration_flow(sample_pools):
    """Test full flow: select attributes and render phrase."""
    randomizer = AttributeRandomizer(sample_pools)
    
    seed = 42
    attrs = randomizer.select_attributes(seed)
    phrase = render_attribute_phrase(attrs)
    
    # Should produce a non-empty phrase
    assert len(phrase) > 0
    # Should be readable (contains commas for separation)
    assert "," in phrase or len(attrs) == 1
    # Should not have awkward formatting
    assert "  " not in phrase  # No double spaces
    assert phrase == phrase.strip()  # No leading/trailing whitespace


def test_multiple_runs_consistency(sample_pools):
    """Test that multiple runs with same config are consistent."""
    randomizer = AttributeRandomizer(sample_pools)
    
    enabled = ["gender_presentation", "age_band", "eye_color"]
    locked = {"age_band": "young adult"}
    
    results = []
    for _ in range(5):
        attrs = randomizer.select_attributes(
            seed=99999,
            enabled_groups=enabled,
            locked_attributes=locked,
        )
        results.append(attrs)
    
    # All results should be identical
    for result in results[1:]:
        assert result == results[0]
