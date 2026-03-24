"""Tests for CLIP-safe prompt budgeting system."""

from __future__ import annotations

import pytest

from vfactory.generation.prompt_budget import PromptBudget, split_identity_attributes


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __call__(self, text: str, **kwargs):
        """Tokenize text - simple word-based approximation."""
        # Simulate CLIP tokenization: ~1.3 tokens per word
        words = text.split()
        token_count = int(len(words) * 1.3)
        return {"input_ids": list(range(token_count))}


@pytest.fixture
def mock_tokenizer():
    """Provide mock tokenizer."""
    return MockTokenizer()


@pytest.fixture
def budgeter(mock_tokenizer):
    """Provide configured PromptBudget instance."""
    return PromptBudget(
        tokenizer=mock_tokenizer,
        positive_max_tokens=50,
        negative_max_tokens=50,
        drop_checkpoint_suffix_first=True,
        drop_optional_traits_next=True,
        log_budget_decisions=False,
    )


def test_token_counting_with_tokenizer(mock_tokenizer):
    """Test token counting uses tokenizer when available."""
    budgeter = PromptBudget(tokenizer=mock_tokenizer)
    
    text = "ultra realistic portrait photo of a person"
    count = budgeter.count_tokens(text)
    
    # Should use tokenizer (8 words * 1.3 = ~10 tokens)
    assert count > 0
    assert count < 15


def test_token_counting_fallback():
    """Test token counting fallback when no tokenizer."""
    budgeter = PromptBudget(tokenizer=None)
    
    text = "ultra realistic portrait photo of a person"
    count = budgeter.count_tokens(text)
    
    # Should use fallback estimation
    assert count > 0


def test_split_identity_attributes():
    """Test splitting attributes into core and optional buckets."""
    all_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
        "skin_tone": "olive skin",
        "eye_color": "green eyes",
        "freckles": "light freckles",
        "beauty_mark": "beauty mark",
        "jawline": "defined jawline",
    }
    
    core, optional = split_identity_attributes(all_attrs)
    
    # Core should have gender, age, ancestry, skin, eye
    assert "gender_presentation" in core
    assert "age_band" in core
    assert "ancestry" in core
    assert "skin_tone" in core
    assert "eye_color" in core
    
    # Optional should have freckles, beauty_mark, jawline
    assert "freckles" in optional
    assert "beauty_mark" in optional
    assert "jawline" in optional


def test_budget_positive_prompt_under_limit(budgeter):
    """Test that prompts under budget are not modified."""
    base = "portrait photo"
    core_attrs = {"gender_presentation": "woman"}
    optional_attrs = {}
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should not modify prompt
    assert "portrait photo" in result
    assert "woman" in result
    assert len(metadata.get("dropped_layers", [])) == 0


def test_budget_positive_prompt_drops_character_extra_first(budgeter):
    """Test that character_extra is dropped first when over budget."""
    base = "ultra realistic close-up portrait photo of a single person face centered"
    core_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
    }
    optional_attrs = {"freckles": "light freckles"}
    character_extra = "extra descriptive text that makes prompt too long"
    checkpoint_suffix = "DSLR photo sharp focus natural skin"
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra=character_extra,
        checkpoint_suffix=checkpoint_suffix,
    )
    
    # Should drop character_extra
    assert "extra descriptive text" not in result
    assert "woman" in result  # Core attrs preserved
    assert "character_extra" in metadata.get("dropped_layers", [])


def test_budget_positive_prompt_uses_compact_suffix(budgeter):
    """Test that compact checkpoint suffix is used when needed."""
    base = "ultra realistic close-up portrait photo of a single person face centered neutral expression"
    core_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
        "skin_tone": "olive skin",
    }
    optional_attrs = {"freckles": "light freckles"}
    checkpoint_suffix = "DSLR photo eighty five mm lens sharp focus natural skin pores catchlight in eyes"
    checkpoint_suffix_compact = "raw portrait photo"
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra="",
        checkpoint_suffix=checkpoint_suffix,
        checkpoint_suffix_compact=checkpoint_suffix_compact,
    )
    
    # Should use compact suffix
    assert metadata.get("used_compact_checkpoint_suffix") is True
    assert "raw portrait photo" in result
    assert "eighty five mm lens" not in result


def test_budget_positive_prompt_drops_checkpoint_suffix(budgeter):
    """Test that checkpoint suffix is dropped before core identity."""
    base = "ultra realistic close-up portrait photo of a single person face centered neutral expression"
    core_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
        "skin_tone": "olive skin",
        "eye_color": "green eyes",
    }
    optional_attrs = {}
    checkpoint_suffix = "DSLR photo sharp focus natural skin pores"
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra="",
        checkpoint_suffix=checkpoint_suffix,
    )
    
    # Should drop checkpoint suffix
    assert "DSLR photo" not in result
    assert "woman" in result  # Core identity preserved
    assert "checkpoint_suffix" in metadata.get("dropped_layers", [])


def test_budget_positive_prompt_drops_optional_attrs(budgeter):
    """Test that optional attributes are dropped before core attributes."""
    base = "ultra realistic close-up portrait photo of a single person face centered neutral expression"
    core_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
        "skin_tone": "olive skin",
    }
    optional_attrs = {
        "freckles": "light freckles",
        "beauty_mark": "beauty mark",
        "jawline": "defined jawline",
    }
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should drop optional attributes
    assert "freckles" not in result
    assert "beauty_mark" not in result
    assert "woman" in result  # Core preserved
    assert len(metadata.get("dropped_optional_attributes", [])) > 0


def test_budget_positive_prompt_preserves_core_identity(budgeter):
    """Test that core identity attributes are preserved as long as possible."""
    base = "portrait photo"
    core_attrs = {
        "gender_presentation": "woman",
        "age_band": "young adult",
        "ancestry": "middle eastern",
    }
    optional_attrs = {"freckles": "freckles"}
    
    result, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Core identity should be present
    assert "woman" in result
    assert "young adult" in result
    assert "middle eastern" in result


def test_budget_negative_prompt_under_limit(budgeter):
    """Test that negative prompts under budget are not modified."""
    base_negative = "blurry deformed face cartoon"
    
    result, metadata = budgeter.budget_negative_prompt(
        base_negative=base_negative,
        character_negative_extra="",
        checkpoint_negative_suffix="",
    )
    
    # Should not modify
    assert "blurry" in result
    assert "deformed face" in result
    assert len(metadata.get("dropped_negative_layers", [])) == 0


def test_budget_negative_prompt_drops_character_extra_first(budgeter):
    """Test that character negative extra is dropped first."""
    base_negative = "blurry deformed face distorted features broken face cartoon anime cgi painting"
    character_extra = "extra negative terms that are less important"
    checkpoint_suffix = "overprocessed plastic doll"
    
    result, metadata = budgeter.budget_negative_prompt(
        base_negative=base_negative,
        character_negative_extra=character_extra,
        checkpoint_negative_suffix=checkpoint_suffix,
    )
    
    # Should drop character extra
    assert "extra negative terms" not in result
    assert "blurry" in result  # Core protections preserved


def test_budget_negative_prompt_drops_checkpoint_suffix(budgeter):
    """Test that checkpoint negative suffix is dropped when needed."""
    base_negative = "blurry out of focus deformed face distorted features broken face cartoon anime cgi painting"
    checkpoint_suffix = "overprocessed HDR oversaturated plastic doll"
    
    result, metadata = budgeter.budget_negative_prompt(
        base_negative=base_negative,
        character_negative_extra="",
        checkpoint_negative_suffix=checkpoint_suffix,
    )
    
    # Should drop checkpoint suffix
    assert "overprocessed" not in result or "checkpoint_negative_suffix" in metadata.get("dropped_negative_layers", [])
    assert "blurry" in result  # Core protections preserved


def test_prompt_formatting_no_duplicated_commas(budgeter):
    """Test that prompt joining doesn't create duplicated commas."""
    base = "portrait photo"
    core_attrs = {"gender_presentation": "woman"}
    
    result, _ = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional={},
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should not have double commas
    assert ",," not in result
    # Should not have trailing comma
    assert not result.endswith(",")


def test_prompt_formatting_no_empty_fragments(budgeter):
    """Test that empty strings don't create awkward formatting."""
    base = "portrait photo"
    
    result, _ = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core={},
        identity_attrs_optional={},
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should be clean
    assert result == "portrait photo"
    assert ",," not in result


def test_determinism_same_inputs_same_outputs(budgeter):
    """Test that same inputs produce same outputs."""
    base = "portrait photo"
    core_attrs = {"gender_presentation": "woman", "age_band": "young adult"}
    
    result1, meta1 = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional={},
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    result2, meta2 = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional={},
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should be identical
    assert result1 == result2
    assert meta1 == meta2


def test_metadata_includes_token_counts(budgeter):
    """Test that metadata includes before/after token counts."""
    base = "ultra realistic portrait photo of a person with detailed features"
    core_attrs = {"gender_presentation": "woman"}
    
    _, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional={},
        character_description="",
        character_extra="",
        checkpoint_suffix="",
    )
    
    # Should have token counts
    assert "positive_token_count_before" in metadata
    assert "positive_token_count_after" in metadata
    assert metadata["positive_token_count_before"] >= 0
    assert metadata["positive_token_count_after"] >= 0


def test_metadata_tracks_dropped_layers(budgeter):
    """Test that metadata tracks which layers were dropped."""
    base = "ultra realistic close-up portrait photo of a single person face centered"
    core_attrs = {"gender_presentation": "woman", "age_band": "young adult"}
    optional_attrs = {"freckles": "freckles"}
    character_extra = "extra text"
    checkpoint_suffix = "DSLR photo sharp focus"
    
    _, metadata = budgeter.budget_positive_prompt(
        base_prompt=base,
        identity_attrs_core=core_attrs,
        identity_attrs_optional=optional_attrs,
        character_description="",
        character_extra=character_extra,
        checkpoint_suffix=checkpoint_suffix,
    )
    
    # Should track dropped layers
    assert "dropped_layers" in metadata
    assert isinstance(metadata["dropped_layers"], list)
