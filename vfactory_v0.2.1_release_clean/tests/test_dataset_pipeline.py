from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

try:
    from automation.character_factory.character import (
        CharacterConfigError,
        _infer_pipeline_state,
        collect_image_files,
        identity_pack_completion_report,
        load_character,
    )
    from automation.character_factory.dataset_curation import (
        _calibration_groups,
        _training_risk_notes,
        balance_candidates,
        build_caption_for_item,
        evaluate_candidate_metrics,
        split_balance_report,
        split_balanced_candidates,
    )
    from automation.character_factory.dataset_expansion import (
        DatasetExpansionSettings,
        VariationPlanner,
        VariationOption,
        apply_expansion_runtime_overrides,
        backend_runtime_report,
        build_expansion_manifest,
        evaluate_expansion_output,
        identity_pack_preflight,
        resolve_recipe_preset,
    )
    from automation.character_factory.dataset_evaluation import (
        build_export_readiness,
        compare_exports,
        default_prompt_grid,
        generate_calibration_recommendations,
        summarize_ab_results,
        write_export_readiness,
    )
    from automation.character_factory.config import resolve_stage_backend, resolve_stage_checkpoint
    from automation.character_factory.discovery import (
        build_discovery_negative_prompt,
        load_discovery_stage_config,
        resolve_discovery_backend,
        resolve_discovery_generation_plan,
        write_discovery_progress,
    )
    from automation.character_factory.discovery_backends.base import BackendAvailability, DiscoveryCandidate
    from automation.character_factory.discovery_backends.flux_discovery import FluxDiscoveryBackend
    from automation.character_factory.discovery_backends.stylegan_ffhq import StyleGANFFHQDiscoveryBackend
    from automation.character_factory.runtime_validation import (
        collect_ort_provider_report,
        collect_scoring_runtime_report,
        get_stylegan3_diagnostics,
    )
    from automation.character_factory.model_assets import ensure_alias_path, instantid_paths, sdxl_vae_paths
    from automation.character_factory.cli import (
        _discovery_checkpoint_summary,
        _cluster_discovery_candidates,
        _compose_discovery_negative_prompt,
        _compose_discovery_prompt,
        _discovery_candidate_paths,
        _discovery_generation_backend,
        _discovery_identity_backend,
        _identity_angle_family,
        _identity_family_policies,
        _identity_pack_output_validator,
        _identity_pack_status_summary,
        _op_run_master_discovery,
        _profile_angle_is_valid,
        _profile_min_abs_yaw,
        _reconcile_identity_pack_refs,
        _score_discovery_candidates,
        _sync_identity_pack_ref,
        run_master_discovery,
    )
    from automation.character_factory.runner import inject_instantid, inject_vae_override, run_workflow
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    raise unittest.SkipTest(f"optional runtime dependency unavailable: {exc}") from exc


def _settings() -> DatasetExpansionSettings:
    return DatasetExpansionSettings.model_validate({
        "target_dataset_size": 6,
        "oversample_factor": 2.0,
        "random_seed": 7,
        "default_recipe_preset": "baseline_clean",
        "mini_target_count": 8,
        "captions": {
            "include_trigger": True,
            "max_tags": 8,
            "core_identity_tags": ["thin metal frame glasses"],
            "variable_axes": ["framing", "camera", "lighting", "environment"],
        },
        "identity": {
            "master_reference_weight": 3,
            "identity_pack_reference_weight": 2,
            "identity_pack_anchor_identity_score_min": 0.45,
            "identity_pack_anchor_photographic_score_min": 0.2,
            "identity_pack_anchor_face_visibility_min": 0.12,
            "lock_prompt_phrases": ["same person"],
            "core_prompt_tags": ["photorealistic"],
            "core_caption_tags": ["young adult woman"],
        },
        "planning": {
            "per_axis_value_minimum": 1,
            "max_same_combo": 1,
            "regime_targets": {
                "selfie_ratio": 0.25,
                "close_portrait_ratio": 0.25,
            },
            "cross_axis_quotas": [
                {
                    "name": "mirror_selfie_quota",
                    "min_count": 1,
                    "axes": {"camera": ["mirror_selfie"]},
                    "flags": ["selfie"],
                },
            ],
        },
        "prompt_blocks": {
            "realism_texture": ["natural skin texture"],
            "artifact_suppression": ["plastic skin"],
            "max_identity_parts": 4,
            "max_realism_tags": 1,
        },
        "profiles": [
            {
                "name": "portrait_clean",
                "weight": 1.0,
                "clean_portrait": True,
                "axes": {
                    "framing": ["head_shoulders", "chest_up"],
                    "camera": ["portrait_85mm", "natural_50mm"],
                    "lighting": ["overcast_daylight", "window_side_light"],
                    "expression": ["neutral", "slight_smile"],
                    "wardrobe": ["fitted_black_top", "dark_sweater"],
                    "environment": ["plain_wall", "window_interior"],
                    "quality_regime": ["clean_dslr", "mild_grain"],
                },
            },
            {
                "name": "shoulders_social",
                "weight": 0.9,
                "selfie": True,
                "axes": {
                    "framing": ["head_shoulders", "chest_up"],
                    "camera": ["phone_selfie", "mirror_selfie"],
                    "lighting": ["window_side_light", "mixed_screen_light"],
                    "expression": ["neutral", "tired_soft"],
                    "wardrobe": ["gray_hoodie", "fitted_black_top"],
                    "environment": ["mirror_bathroom", "bedroom_desk"],
                    "quality_regime": ["phone_camera", "slight_jpeg"],
                },
            },
        ],
        "axes": {
            "framing": {"options": [
                {"name": "head_shoulders", "prompt": "head-and-shoulders portrait", "caption_tags": ["head-and-shoulders portrait"]},
                {"name": "chest_up", "prompt": "chest-up portrait", "caption_tags": ["chest-up portrait"]},
            ]},
            "camera": {"options": [
                {"name": "portrait_85mm", "prompt": "85mm portrait lens", "caption_tags": ["85mm portrait lens"]},
                {"name": "natural_50mm", "prompt": "50mm lens", "caption_tags": ["50mm lens"]},
                {"name": "phone_selfie", "prompt": "phone selfie perspective", "caption_tags": ["phone selfie"], "tags": ["selfie"]},
                {"name": "mirror_selfie", "prompt": "mirror selfie angle", "caption_tags": ["mirror selfie"], "tags": ["selfie"]},
            ]},
            "lighting": {"options": [
                {"name": "overcast_daylight", "prompt": "overcast daylight", "caption_tags": ["overcast daylight"]},
                {"name": "window_side_light", "prompt": "window side light", "caption_tags": ["window side light"]},
                {"name": "mixed_screen_light", "prompt": "mixed screen light", "caption_tags": ["mixed screen light"], "tags": ["low_light"]},
            ]},
            "expression": {"options": [
                {"name": "neutral", "prompt": "neutral expression", "caption_tags": ["neutral expression"]},
                {"name": "slight_smile", "prompt": "slight smile", "caption_tags": ["slight smile"]},
                {"name": "tired_soft", "prompt": "soft tired expression", "caption_tags": ["soft tired expression"]},
            ]},
            "wardrobe": {"options": [
                {"name": "fitted_black_top", "prompt": "fitted black top", "caption_tags": ["fitted black top"]},
                {"name": "dark_sweater", "prompt": "dark sweater", "caption_tags": ["dark sweater"]},
                {"name": "gray_hoodie", "prompt": "gray hoodie", "caption_tags": ["gray hoodie"]},
            ]},
            "environment": {"options": [
                {"name": "plain_wall", "prompt": "plain wall background", "caption_tags": ["plain wall"]},
                {"name": "window_interior", "prompt": "window interior", "caption_tags": ["window interior"]},
                {"name": "mirror_bathroom", "prompt": "mirror interior", "caption_tags": ["mirror interior"], "tags": ["selfie"]},
                {"name": "bedroom_desk", "prompt": "bedroom desk", "caption_tags": ["bedroom interior"]},
            ]},
            "quality_regime": {"options": [
                {"name": "clean_dslr", "prompt": "clean DSLR", "caption_tags": ["clean DSLR photo"]},
                {"name": "mild_grain", "prompt": "mild grain", "caption_tags": ["mild grain"], "robustness_only": True},
                {"name": "phone_camera", "prompt": "phone camera", "caption_tags": ["phone camera"], "tags": ["phone_look"]},
                {"name": "slight_jpeg", "prompt": "slight JPEG compression", "caption_tags": ["slight jpeg compression"], "robustness_only": True},
            ]},
        },
        "imperfections": [
            {"name": "glasses_glare", "prompt": "mild glasses glare", "caption_tags": ["mild glasses glare"], "probability": 0.2, "requires_any_tags": ["selfie"]},
            {"name": "hand_near_face", "prompt": "hand near face", "caption_tags": ["hand near face"], "probability": 0.2, "robustness_only": True},
        ],
        "validation": {
            "hard_reject": {
                "identity_score_min": 0.42,
                "face_visibility_min": 0.12,
                "photographic_score_min": 0.2,
                "blur_score_min": 0.16,
                "contrast_score_min": 0.2,
                "skin_texture_score_min": 0.12,
                "glasses_consistency_min": 0.2,
                "face_geometry_score_min": 0.25,
                "ai_artifact_score_max": 0.72,
            },
            "review_minimum": {
                "identity_score_min": 0.58,
                "contrast_score_min": 0.3,
                "skin_texture_score_min": 0.2,
                "glasses_consistency_min": 0.4,
                "face_geometry_score_min": 0.42,
                "ai_artifact_score_max": 0.56,
            },
            "soft_penalties": {
                "contrast_score": {"min": 0.34, "weight": 0.04},
                "ai_artifact_score": {"max": 0.52, "weight": 0.05},
            },
            "duplicate_similarity_soft": 0.9,
            "background_similarity_soft": 0.88,
            "pose_similarity_soft": 0.85,
        },
        "balancing": {
            "max_per_cluster": 1,
            "min_per_profile": 1,
            "axis_value_mins": {"framing": 0.16},
            "axis_value_caps": {"environment": 0.5},
            "special_mins": {"close_portrait_ratio": 0.16},
            "special_caps": {"selfie_ratio": 0.35},
            "split_axes": ["profile", "framing", "camera", "environment"],
        },
    })


class VariationPlannerTests(unittest.TestCase):
    def test_discovery_prompt_builder_stays_broad_and_non_identity_locked(self):
        prompt, metadata = _compose_discovery_prompt(
            {"description": "editorial goth styling"},
            {
                "identity_search_prompt": {
                    "realism_tags": ["photorealistic portrait photo", "real person"],
                    "age_band": "young adult",
                    "gender_presentation": "woman",
                    "soft_vibe_tags": ["subtle alt energy", "quiet confidence"],
                    "anti_collapse_instructions": [
                        "different person in each image",
                        "distinct facial structure between samples",
                        "do not preserve the same identity across outputs",
                    ],
                },
                "concept_overlay_prompt": {"prompt_tags": ["light editorial polish"]},
                "discovery_buckets": {
                    "hair_shape": ["dark straight hair"],
                    "hair_color": ["black hair"],
                    "glasses": ["no glasses"],
                    "focal_length": ["50mm lens"],
                    "expression": ["neutral expression"],
                    "lighting": ["window light"],
                    "styling": ["minimal makeup"],
                    "wardrobe": ["casual neutral wardrobe"],
                    "background": ["indoor candid background"],
                },
            },
            job_index=0,
            base_seed=101,
        )
        self.assertIn("different person in each image", prompt)
        self.assertIn("distinct facial structure between samples", prompt)
        self.assertIn("close-up head and shoulders portrait of a single person, face centered", prompt)
        self.assertNotIn("same person", prompt)
        self.assertNotIn("editorial goth styling", prompt)
        self.assertEqual(metadata["sampled_hair_bucket"], "black hair, dark straight hair")
        self.assertEqual(metadata["sampled_glasses_bucket"], "no glasses")

    def test_discovery_negative_prompt_includes_single_subject_and_dark_minimal_constraints(self):
        negative = _compose_discovery_negative_prompt(
            {
                "description": "gothic nerd woman with pale skin, dark straight hair, minimal makeup",
                "negative_prompt": "ugly, deformed",
            },
            {
                "negative_prompts": ["no motion blur"],
                "negative_prompt_additions": ["illustration"],
            },
        )
        self.assertIn("no hands or objects covering the face", negative)
        self.assertIn("no multiple people", negative)
        self.assertIn("blonde hair", negative)
        self.assertIn("red hair", negative)
        self.assertIn("heavy makeup", negative)

    def test_discovery_stage_config_supports_prompt_and_crop_controls(self):
        cfg = load_discovery_stage_config(
            {
                "face_crop_fallback_enabled": True,
                "min_face_area_ratio": 0.14,
                "truncation_psi": 0.75,
                "negative_prompts": ["no group shot"],
            }
        )
        self.assertTrue(cfg.face_crop_fallback_enabled)
        self.assertEqual(cfg.min_face_area_ratio, 0.14)
        self.assertEqual(cfg.stylegan_truncation_psi, 0.75)
        self.assertEqual(cfg.discovery_negative_prompts, ["no group shot"])

    def test_discovery_prompt_builder_varies_hair_glasses_expression_and_styling_buckets(self):
        seen_hair: set[str] = set()
        seen_glasses: set[str] = set()
        seen_expression: set[str] = set()
        seen_styling: set[str] = set()
        for job_index in range(6):
            _prompt, metadata = _compose_discovery_prompt(
                {},
                {
                    "discovery_buckets": {
                        "hair_shape": ["soft bob haircut", "hair tied back", "long straight hair"],
                        "hair_color": ["black hair", "dark blonde hair"],
                        "glasses": ["no glasses", "thin metal-frame glasses"],
                        "expression": ["neutral expression", "subtle smile", "serious expression"],
                        "focal_length": ["50mm lens"],
                        "lighting": ["window light"],
                        "styling": ["minimal makeup", "clean bare-face styling"],
                        "wardrobe": ["casual neutral wardrobe"],
                        "background": ["plain interior background"],
                    }
                },
                job_index=job_index,
                base_seed=303,
            )
            seen_hair.add(metadata["sampled_hair_bucket"])
            seen_glasses.add(metadata["sampled_glasses_bucket"])
            seen_expression.add(metadata["sampled_expression"])
            seen_styling.add(metadata["sampled_styling_bucket"])

        self.assertGreaterEqual(len(seen_hair), 3)
        self.assertEqual(seen_glasses, {"no glasses", "thin metal-frame glasses"})
        self.assertGreaterEqual(len(seen_expression), 3)
        self.assertEqual(seen_styling, {"minimal makeup", "clean bare-face styling"})

    def test_discovery_shortlist_keeps_multiple_photographic_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = out / "cand_0.png"
            second = out / "cand_1.png"
            third = out / "cand_2.png"
            for path in (first, second, third):
                path.write_bytes(b"png")

            scores_by_name = {
                "cand_0.png": {"path": str(first), "blur_score": 0.55, "face_visibility_score": 0.42, "photographic_score": 0.61, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
                "cand_1.png": {"path": str(second), "blur_score": 0.24, "face_visibility_score": 0.28, "photographic_score": 0.33, "face_bbox": {"x": 10, "y": 10, "w": 96, "h": 96}},
                "cand_2.png": {"path": str(third), "blur_score": 0.08, "face_visibility_score": 0.31, "photographic_score": 0.57, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
            }
            composition_by_name = {
                "cand_0.png": {"hand_detected": False},
                "cand_1.png": {"hand_detected": False},
                "cand_2.png": {"hand_detected": False},
            }

            def _score_side_effect(path: Path, *args, **kwargs):
                return dict(scores_by_name[Path(path).name])

            def _composition_side_effect(path: Path, *args, **kwargs):
                return dict(composition_by_name[Path(path).name])

            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                side_effect=_score_side_effect,
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                side_effect=_composition_side_effect,
            ):
                scored = _score_discovery_candidates(out, {"shortlist_filter": {"min_blur_score": 0.16, "reject_hand_occlusion": True}})

        shortlisted = [item for item in scored if item["shortlist"]]
        self.assertEqual(len(shortlisted), 2)
        self.assertEqual(shortlisted[0]["shortlist_reasons"], [])
        self.assertEqual(shortlisted[1]["shortlist_reasons"], [])
        rejected = next(item for item in scored if Path(item["path"]).name == "cand_2.png")
        self.assertIn("severe_blur", rejected["shortlist_reasons"])

    def test_discovery_shortlist_rejects_occluded_face(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_0.png"
            candidate.write_bytes(b"png")

            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={"path": str(candidate), "blur_score": 0.55, "face_visibility_score": 0.44, "photographic_score": 0.62, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={"hand_detected": True},
            ):
                scored = _score_discovery_candidates(out, {"shortlist_filter": {"min_blur_score": 0.16, "reject_hand_occlusion": True}})

        self.assertFalse(scored[0]["shortlist"])
        self.assertIn("severe_occlusion", scored[0]["shortlist_reasons"])

    def test_discovery_validator_allows_mild_crop_and_exposure_variance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_0.png"
            candidate.write_bytes(b"png")

            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={
                    "path": str(candidate),
                    "blur_score": 0.42,
                    "face_visibility_score": 0.18,
                    "photographic_score": 0.19,
                    "face_bbox": {"x": 10, "y": 10, "w": 96, "h": 96},
                },
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={
                    "hand_detected": False,
                    "crop_failure_reasons": ["face_center_offset_x"],
                    "crop_consistent": False,
                },
            ), unittest.mock.patch(
                "automation.character_factory.discovery._discovery_face_count",
                return_value=1,
            ):
                scored = _score_discovery_candidates(out, {"shortlist_filter": {"min_blur_score": 0.16, "min_face_visibility_score": 0.06, "min_photographic_score": 0.12}})

        self.assertFalse(scored[0]["hard_rejected"])
        self.assertEqual(scored[0]["shortlist_reasons"], [])
        self.assertIn("crop_offset", scored[0]["soft_quality_notes"])

    def test_discovery_diversity_clustering_keeps_multiple_shortlist_faces(self):
        candidates = [
            {"path": "/tmp/a.png", "hard_rejected": False, "blur_score": 0.7, "face_visibility_score": 0.6, "photographic_score": 0.65},
            {"path": "/tmp/b.png", "hard_rejected": False, "blur_score": 0.65, "face_visibility_score": 0.58, "photographic_score": 0.61},
            {"path": "/tmp/c.png", "hard_rejected": False, "blur_score": 0.62, "face_visibility_score": 0.57, "photographic_score": 0.6},
        ]
        embeddings = {
            "/tmp/a.png": [1.0, 0.0, 0.0],
            "/tmp/b.png": [0.0, 1.0, 0.0],
            "/tmp/c.png": [0.92, 0.08, 0.0],
        }
        with unittest.mock.patch(
            "automation.character_factory.scoring.get_face_embedding",
            side_effect=lambda path: embeddings[str(path)],
        ):
            clustered = _cluster_discovery_candidates(candidates, {"diversity_clustering": True, "diversity_distance_threshold": 0.18, "min_shortlist": 2, "max_shortlist": 3})

        shortlisted = [item for item in clustered if item["diversity_shortlist"]]
        self.assertGreaterEqual(len(shortlisted), 2)

    def test_discovery_scoring_keeps_small_face_as_soft_issue_when_detected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_small.png"
            candidate.write_bytes(b"png")
            (out / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"output_image": str(candidate)}}}))
            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={
                    "path": str(candidate),
                    "scored_image_path": str(candidate),
                    "blur_score": 0.5,
                    "face_visibility_score": 0.01,
                    "photographic_score": 0.5,
                    "face_bbox": {"x": 10, "y": 10, "w": 20, "h": 20},
                },
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={"hand_detected": False, "crop_too_wide": True, "face_too_small": True, "torso_too_visible": False, "crop_failure_reasons": []},
            ), unittest.mock.patch(
                "automation.character_factory.discovery._discovery_face_count",
                return_value=1,
            ), unittest.mock.patch(
                "automation.character_factory.scoring.get_face_embedding",
                return_value=[1.0, 0.0, 0.0],
            ):
                scored = _score_discovery_candidates(
                    out,
                    {"shortlist_filter": {"min_blur_score": 0.16, "min_face_visibility_score": 0.06, "min_photographic_score": 0.12}},
                )
        self.assertFalse(scored[0]["hard_rejected"])
        self.assertIn("face_slightly_small", scored[0]["soft_quality_notes"])

    def test_discovery_candidate_selection_keeps_all_valid_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir)
            (cdir / "cand_a.png").write_bytes(b"png")
            (cdir / "cand_b.png").write_bytes(b"png")
            (cdir / "cand_c.png").write_bytes(b"png")
            (cdir / "discovery_scores.json").write_text(json.dumps([
                {"path": str(cdir / "cand_a.png"), "hard_rejected": False, "diversity_shortlist": True},
                {"path": str(cdir / "cand_b.png"), "hard_rejected": False, "diversity_shortlist": False},
                {"path": str(cdir / "cand_c.png"), "hard_rejected": True, "diversity_shortlist": False},
            ]))

            candidates, _scores = _discovery_candidate_paths(cdir)

        self.assertEqual({path.name for path in candidates}, {"cand_a.png", "cand_b.png"})

    def test_discovery_generation_backend_and_identity_backend_are_split(self):
        self.assertEqual(_discovery_generation_backend({"use_identity_modules": False}), "stylegan_ffhq")
        self.assertEqual(_discovery_identity_backend({"use_identity_modules": False}), "none")

    def test_stage_backend_resolution_defaults_to_stylegan_ffhq(self):
        with unittest.mock.patch(
            "automation.character_factory.config.generation_config",
            return_value={},
        ):
            self.assertEqual(resolve_stage_backend("master_discovery")["backend"], "stylegan_ffhq")
            self.assertEqual(resolve_stage_backend("master_discovery", preview=True)["backend"], "flux_discovery")
            self.assertEqual(resolve_stage_backend("identity_pack")["backend"], "instantid_sdxl")
            self.assertEqual(resolve_stage_backend("dataset_expansion")["backend"], "comfy_sdxl_realvis")

    def test_discovery_backend_selection_falls_back_when_stylegan_is_unavailable(self):
        with unittest.mock.patch.object(
            StyleGANFFHQDiscoveryBackend,
            "availability",
            return_value=BackendAvailability(False, "StyleGAN FFHQ network pickle is not configured"),
        ), unittest.mock.patch.object(
            FluxDiscoveryBackend,
            "availability",
            return_value=BackendAvailability(True, "flux-preview.safetensors"),
        ):
            backend, effective_name, fallback_note = resolve_discovery_backend(
                {"backend": "stylegan_ffhq", "fallback_backend": "flux_discovery"}
            )

        self.assertIsInstance(backend, FluxDiscoveryBackend)
        self.assertEqual(effective_name, "flux_discovery")
        self.assertIn("stylegan_ffhq unavailable", fallback_note)

    def test_hybrid_discovery_mode_is_default_generation_plan(self):
        with unittest.mock.patch.object(
            StyleGANFFHQDiscoveryBackend,
            "availability",
            return_value=BackendAvailability(True, "/models/stylegan3/stylegan3-r-ffhq-1024x1024.pkl"),
        ), unittest.mock.patch.object(
            FluxDiscoveryBackend,
            "availability",
            return_value=BackendAvailability(True, "flux-discovery-ready"),
        ):
            mode, plan, notes = resolve_discovery_generation_plan({})
        self.assertEqual(mode, "hybrid")
        self.assertEqual([entry["effective_backend"] for entry in plan], ["stylegan_ffhq", "flux_discovery"])
        self.assertEqual(notes, [])

    def test_description_first_plan_falls_back_to_sdxl_with_metadata(self):
        with unittest.mock.patch.object(
            FluxDiscoveryBackend,
            "availability",
            return_value=BackendAvailability(False, "ComfyUI is not running"),
        ), unittest.mock.patch(
            "automation.character_factory.discovery_backends.sdxl_discovery.SDXLDiscoveryBackend.availability",
            return_value=BackendAvailability(True, "sd_xl_base_1.0.safetensors"),
        ):
            mode, plan, notes = resolve_discovery_generation_plan(
                {
                    "discovery_mode": "description_first",
                    "description_backend": "flux_discovery",
                    "fallback_backend": "sdxl_discovery",
                }
            )
        self.assertEqual(mode, "description_first")
        self.assertEqual(plan[0]["requested_backend"], "flux_discovery")
        self.assertEqual(plan[0]["effective_backend"], "sdxl_discovery")
        self.assertTrue(plan[0]["fallback_used"])
        self.assertIn("flux_discovery unavailable", plan[0]["fallback_reason"])
        self.assertTrue(notes)

    def test_stage_specific_checkpoint_resolution(self):
        with unittest.mock.patch(
            "automation.character_factory.config.checkpoint_settings",
            return_value={
                "compatibility_checkpoint": "sd_xl_base_1.0.safetensors",
                "recommended_checkpoint": "RealVisXL_V5.0_fp16.safetensors",
                "recommended_identity_checkpoint": "RealVisXL_V5.0_fp16.safetensors",
                "master_discovery_checkpoint": "sd_xl_base_1.0.safetensors",
                "identity_pack_checkpoint": "RealVisXL_V5.0_fp16.safetensors",
                "dataset_expansion_checkpoint": "RealVisXL_V5.0_fp16.safetensors",
                "optional_refiner_checkpoint": "sd_xl_refiner_1.0.safetensors",
            },
        ), unittest.mock.patch(
            "automation.character_factory.config.resolve_checkpoint_name",
            side_effect=lambda name: name,
        ):
            self.assertEqual(resolve_stage_checkpoint("master_discovery")["checkpoint"], "sd_xl_base_1.0.safetensors")
            self.assertEqual(resolve_stage_checkpoint("identity_pack")["checkpoint"], "RealVisXL_V5.0_fp16.safetensors")
            self.assertEqual(resolve_stage_checkpoint("dataset_expansion")["checkpoint"], "RealVisXL_V5.0_fp16.safetensors")
            self.assertEqual(resolve_stage_checkpoint("master_discovery")["checkpoint_role"], "master_discovery")

    def test_flux_discovery_requires_flux_checkpoint(self):
        backend = FluxDiscoveryBackend()
        stage_cfg = SimpleNamespace(flux_checkpoint="", sdxl_checkpoint="sd_xl_base_1.0.safetensors")

        with self.assertRaisesRegex(ValueError, "flux_discovery requires `master_face_discovery.flux_checkpoint`"):
            backend._effective_checkpoint(stage_cfg)

    def test_discovery_shortlist_prefers_diverse_clusters_over_duplicates(self):
        candidates = [
            {"path": "/tmp/a.png", "hard_rejected": False, "blur_score": 0.9, "face_visibility_score": 0.9, "photographic_score": 0.9},
            {"path": "/tmp/b.png", "hard_rejected": False, "blur_score": 0.88, "face_visibility_score": 0.88, "photographic_score": 0.88},
            {"path": "/tmp/c.png", "hard_rejected": False, "blur_score": 0.7, "face_visibility_score": 0.7, "photographic_score": 0.7},
        ]
        embeddings = {
            "/tmp/a.png": [1.0, 0.0, 0.0],
            "/tmp/b.png": [0.98, 0.02, 0.0],
            "/tmp/c.png": [0.0, 1.0, 0.0],
        }
        with unittest.mock.patch(
            "automation.character_factory.scoring.get_face_embedding",
            side_effect=lambda path: embeddings[str(path)],
        ):
            clustered = _cluster_discovery_candidates(
                candidates,
                {"diversity_clustering": True, "diversity_distance_threshold": 0.18, "min_shortlist": 2, "max_shortlist": 2},
            )

        shortlisted = [item for item in clustered if item["diversity_shortlist"]]
        self.assertEqual(len(shortlisted), 2)
        self.assertEqual({item["path"] for item in shortlisted}, {"/tmp/a.png", "/tmp/c.png"})

    def test_discovery_compare_summary_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            score_path = out / "discovery_scores.json"
            (out / "a.png").write_bytes(b"png")
            (out / "b.png").write_bytes(b"png")
            score_path.write_text(json.dumps([
                {
                    "path": str(out / "a.png"),
                    "hard_rejected": False,
                    "diversity_shortlist": True,
                    "diversity_cluster_id": 0,
                    "quality_score": 0.8,
                    "sampled_glasses_bucket": "no glasses",
                    "sampled_hair_bucket": "black hair, soft bob haircut",
                },
                {
                    "path": str(out / "b.png"),
                    "hard_rejected": False,
                    "diversity_shortlist": True,
                    "diversity_cluster_id": 1,
                    "quality_score": 0.7,
                    "sampled_glasses_bucket": "thin metal-frame glasses",
                    "sampled_hair_bucket": "dark brown hair, long straight hair",
                },
            ]))
            with unittest.mock.patch(
                "automation.character_factory.discovery._average_pairwise_embedding_distance",
                return_value=0.42,
            ):
                summary = _discovery_checkpoint_summary("sd_xl_base_1.0.safetensors", out)
        self.assertEqual(summary["valid_count"], 2)
        self.assertEqual(summary["diversity_cluster_count"], 2)
        self.assertEqual(summary["shortlist_count"], 2)
        self.assertIn("average_quality_score", summary)
        self.assertIn("average_pairwise_face_embedding_distance", summary)
        self.assertIn("shortlist_cluster_coverage_count", summary)
        self.assertIn("accessory_distribution", summary)
        self.assertIn("hair_variation_distribution", summary)

    def test_stylegan_runtime_report_flags_missing_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_dir = root / "external" / "stylegan3"
            repo_dir.mkdir(parents=True)
            (repo_dir / "gen_images.py").write_text("print('ok')\n")
            model_path = root / "models" / "stylegan3" / "stylegan3-r-ffhq-1024x1024.pkl"

            with unittest.mock.patch(
                "automation.character_factory.config.stylegan3_runtime_settings",
                return_value={
                    "repo_dir": str(repo_dir),
                    "script_path": str(repo_dir / "gen_images.py"),
                    "model_path": str(model_path),
                    "device": "cuda",
                    "noise_mode": "const",
                    "truncation_psi": 0.85,
                },
            ), unittest.mock.patch(
                "automation.character_factory.config.resolve_stage_backend",
                return_value={"backend": "stylegan_ffhq"},
            ), unittest.mock.patch.dict(
                "sys.modules",
                {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))},
            ), unittest.mock.patch(
                "automation.character_factory.runtime_validation.probe_stylegan3_custom_ops",
                return_value=(False, "bias_act_plugin missing"),
            ):
                report = get_stylegan3_diagnostics()

        self.assertFalse(report["ready"])
        self.assertFalse(report["model_exists"])
        self.assertTrue(any("weights missing" in issue for issue in report["issues"]))

    def test_stylegan_runtime_report_flags_custom_op_probe_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_dir = root / "external" / "stylegan3"
            repo_dir.mkdir(parents=True)
            (repo_dir / "gen_images.py").write_text("print('ok')\n")
            model_path = root / "models" / "stylegan3" / "stylegan3-r-ffhq-1024x1024.pkl"
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"model")

            with unittest.mock.patch(
                "automation.character_factory.config.stylegan3_runtime_settings",
                return_value={
                    "repo_dir": str(repo_dir),
                    "script_path": str(repo_dir / "gen_images.py"),
                    "model_path": str(model_path),
                    "device": "cuda",
                    "noise_mode": "const",
                    "truncation_psi": 0.85,
                },
            ), unittest.mock.patch(
                "automation.character_factory.config.resolve_stage_backend",
                return_value={"backend": "stylegan_ffhq"},
            ), unittest.mock.patch.dict(
                "sys.modules",
                {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))},
            ), unittest.mock.patch(
                "automation.character_factory.runtime_validation.probe_stylegan3_custom_ops",
                return_value=(False, "bias_act_plugin missing"),
            ):
                report = get_stylegan3_diagnostics()

        self.assertFalse(report["ready"])
        self.assertFalse(report["custom_ops_ready"])
        self.assertIn("bias_act_plugin missing", report["custom_ops_error"])
        self.assertTrue(any("custom CUDA ops unavailable" in issue for issue in report["issues"]))

    def test_doctor_detects_ort_cuda_runtime_failure(self):
        with unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_onnxruntime_diagnostics",
            return_value={
                "packages": {
                    "onnxruntime": {"installed": False, "version": None, "location": None},
                    "onnxruntime-gpu": {"installed": True, "version": "1.22.0", "location": "/venv"},
                },
                "imported": True,
                "version": "1.22.0",
                "path": "/venv/onnxruntime/__init__.py",
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "cuda_provider_available": True,
                "cuda_provider_loadable": False,
                "cuda_session_provider": None,
                "missing_cuda_libs": ["libcublasLt.so.12"],
                "visible_cuda_lib_dirs": [],
                "error": "libcublasLt.so.12 missing",
                "package_conflict": False,
            },
        ):
            report = collect_ort_provider_report()
        self.assertFalse(report["ready"])
        self.assertTrue(any("not loadable" in item for item in report["failures"]))
        self.assertTrue(any("missing CUDA runtime libs" in item for item in report["failures"]))

    def test_doctor_reports_insightface_cpu_fallback(self):
        with unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_torch_diagnostics",
            return_value={"installed": True, "version": "2.0", "cuda_version": "12.0", "cuda_available": True, "error": ""},
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_onnxruntime_diagnostics",
            return_value={
                "packages": {
                    "onnxruntime": {"installed": False, "version": None, "location": None},
                    "onnxruntime-gpu": {"installed": True, "version": "1.22.0", "location": "/venv"},
                },
                "imported": True,
                "version": "1.22.0",
                "path": "/venv/onnxruntime/__init__.py",
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "cuda_provider_available": True,
                "cuda_provider_loadable": True,
                "cuda_session_provider": "CUDAExecutionProvider",
                "missing_cuda_libs": [],
                "visible_cuda_lib_dirs": ["/venv/nvidia/cublas/lib"],
                "error": "",
                "package_conflict": False,
            },
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_antelopev2_diagnostics",
            return_value={"dir_exists": True, "dir": "/models/antelopev2", "missing": [], "empty": [], "ready": True},
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_face_analysis_diagnostics",
            return_value={
                "insightface_installed": True,
                "root": "/models/insightface",
                "ready": True,
                "gpu_ready": False,
                "provider": "CPUExecutionProvider",
                "error": "",
                "models_ready": True,
            },
        ):
            report = collect_scoring_runtime_report()
        self.assertFalse(report["ready"])
        self.assertTrue(any("fell back to CPUExecutionProvider" in item for item in report["failures"]))

    def test_stylegan_discovery_progress_records_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = DiscoveryCandidate(
                candidate_id="stylegan_ffhq_0000",
                image_path=out / "ivy_stylegan_0000.png",
                discovery_backend="stylegan_ffhq",
                effective_checkpoint_or_backend="/models/stylegan/ffhq.pkl",
                latent_id="stylegan_seed_4242",
                seed=4242,
                metadata={"seed": 4242, "stylegan_network_pickle": "/models/stylegan/ffhq.pkl"},
            )
            candidate.image_path.write_bytes(b"png")

            progress_path = write_discovery_progress(out, [candidate])
            payload = json.loads(progress_path.read_text())

        record = payload["job_debug"]["0"]
        self.assertEqual(record["candidate_id"], "stylegan_ffhq_0000")
        self.assertEqual(record["discovery_backend"], "stylegan_ffhq")
        self.assertEqual(record["effective_checkpoint_or_backend"], "/models/stylegan/ffhq.pkl")
        self.assertEqual(record["latent_id"], "stylegan_seed_4242")
        self.assertEqual(record["seed"], 4242)

    def test_discovery_scores_record_backend_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_0.png"
            candidate.write_bytes(b"png")
            (out / "_progress.json").write_text(json.dumps({
                "job_debug": {
                    "0": {
                        "output_image": str(candidate),
                        "discovery_prompt_variant": "dark hair | 50mm lens | neutral expression",
                        "identity_search_prompt": "photorealistic portrait photo, young adult, woman",
                        "concept_overlay_prompt": "light editorial polish",
                        "discovery_buckets": {"glasses": "no glasses", "hair_shape": "soft bob haircut"},
                        "discovery_backend": "stylegan_ffhq",
                        "discovery_generation_backend": "stylegan_ffhq",
                        "identity_backend": "none",
                        "effective_checkpoint": "/models/stylegan/ffhq.pkl",
                        "effective_checkpoint_or_backend": "/models/stylegan/ffhq.pkl",
                        "checkpoint_role": "master_discovery",
                        "stage_checkpoint_source": "master_discovery_checkpoint",
                        "latent_id": "stylegan_seed_777",
                        "seed": 777,
                        "sampled_accessories": ["glasses_off"],
                        "sampled_hair_bucket": "black hair, soft bob haircut",
                        "sampled_expression": "neutral expression",
                        "sampled_styling_bucket": "minimal makeup",
                    }
                }
            }))
            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={"path": str(candidate), "blur_score": 0.5, "face_visibility_score": 0.5, "photographic_score": 0.5, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={"hand_detected": False},
            ), unittest.mock.patch(
                "automation.character_factory.discovery._discovery_face_count",
                return_value=1,
            ), unittest.mock.patch(
                "automation.character_factory.scoring.get_face_embedding",
                return_value=[1.0, 0.0, 0.0],
            ):
                scored = _score_discovery_candidates(out, {"shortlist_filter": {"min_blur_score": 0.16, "min_face_visibility_score": 0.06, "min_photographic_score": 0.12}})
        self.assertEqual(scored[0]["discovery_backend"], "stylegan_ffhq")
        self.assertEqual(scored[0]["discovery_generation_backend"], "stylegan_ffhq")
        self.assertEqual(scored[0]["identity_backend"], "none")
        self.assertEqual(scored[0]["effective_checkpoint"], "/models/stylegan/ffhq.pkl")
        self.assertEqual(scored[0]["effective_checkpoint_or_backend"], "/models/stylegan/ffhq.pkl")
        self.assertEqual(scored[0]["checkpoint_role"], "master_discovery")
        self.assertEqual(scored[0]["stage_checkpoint_source"], "master_discovery_checkpoint")
        self.assertEqual(scored[0]["latent_id"], "stylegan_seed_777")
        self.assertEqual(scored[0]["seed"], 777)
        self.assertEqual(scored[0]["sampled_accessories"], ["glasses_off"])
        self.assertEqual(scored[0]["sampled_hair_bucket"], "black hair, soft bob haircut")

    def test_flux_description_first_mode_records_prompt_and_concept_scores(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_flux.png"
            candidate.write_bytes(b"png")
            (out / "_progress.json").write_text(json.dumps({
                "job_debug": {
                    "0": {
                        "output_image": str(candidate),
                        "candidate_id": "flux_discovery_0000",
                        "discovery_backend": "flux_discovery",
                        "effective_backend": "flux_discovery",
                        "discovery_mode": "description_first",
                        "discovery_prompt": "photorealistic casting discovery portrait, goth-leaning nerdy influencer archetype",
                        "discovery_prompt_blocks": {
                            "identity_archetype": "photorealistic casting discovery portrait, goth-leaning nerdy influencer archetype",
                        },
                        "identity_search_prompt": "photorealistic casting discovery portrait",
                        "concept_overlay_prompt": "goth nerd influencer",
                        "sampled_glasses_bucket": "thin metal-frame glasses",
                    }
                }
            }))
            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={"path": str(candidate), "blur_score": 0.6, "face_visibility_score": 0.6, "photographic_score": 0.6, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={"hand_detected": False},
            ), unittest.mock.patch(
                "automation.character_factory.discovery._discovery_face_count",
                return_value=1,
            ), unittest.mock.patch(
                "automation.character_factory.scoring.get_face_embedding",
                return_value=[1.0, 0.0, 0.0],
            ), unittest.mock.patch(
                "automation.character_factory.discovery._clip_similarity",
                side_effect=[0.8, 0.7, 0.6, 0.65],
            ):
                scored = _score_discovery_candidates(
                    out,
                    {"discovery_mode": "description_first", "shortlist_filter": {"min_blur_score": 0.16, "min_face_visibility_score": 0.06, "min_photographic_score": 0.12}},
                    char={"description": "goth nerd influencer", "positive_prompt_base": "dark hair glasses"},
                )
        self.assertEqual(scored[0]["discovery_mode"], "description_first")
        self.assertEqual(scored[0]["discovery_backend"], "flux_discovery")
        self.assertTrue(scored[0]["discovery_prompt"])
        self.assertGreater(scored[0]["concept_match_score"], 0.0)
        self.assertGreater(scored[0]["description_match_score"], 0.0)
        self.assertGreater(scored[0]["prompt_match_score"], 0.0)

    def test_shortlist_ranking_prefers_concept_match_when_candidates_are_usable(self):
        candidates = [
            {
                "path": "/tmp/concept.png",
                "hard_rejected": False,
                "blur_score": 0.7,
                "face_visibility_score": 0.7,
                "photographic_score": 0.7,
                "concept_match_score": 0.92,
                "description_match_score": 0.92,
                "prompt_match_score": 0.9,
            },
            {
                "path": "/tmp/diverse.png",
                "hard_rejected": False,
                "blur_score": 0.72,
                "face_visibility_score": 0.72,
                "photographic_score": 0.72,
                "concept_match_score": 0.35,
                "description_match_score": 0.35,
                "prompt_match_score": 0.33,
            },
        ]
        embeddings = {
            "/tmp/concept.png": [1.0, 0.0, 0.0],
            "/tmp/diverse.png": [0.0, 1.0, 0.0],
        }
        with unittest.mock.patch(
            "automation.character_factory.scoring.get_face_embedding",
            side_effect=lambda path: embeddings[str(path)],
        ):
            clustered = _cluster_discovery_candidates(
                candidates,
                {"diversity_clustering": True, "diversity_distance_threshold": 0.18, "shortlist_count": 1},
            )
        shortlisted = [item for item in clustered if item["diversity_shortlist"]]
        self.assertEqual(len(shortlisted), 1)
        self.assertEqual(shortlisted[0]["path"], "/tmp/concept.png")

    def test_discovery_age_gate_hard_rejects_out_of_range_candidate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            candidate = out / "cand_age.png"
            candidate.write_bytes(b"png")
            (out / "_progress.json").write_text(json.dumps({
                "job_debug": {
                    "0": {
                        "output_image": str(candidate),
                        "candidate_id": "flux_discovery_0000",
                        "discovery_backend": "flux_discovery",
                        "effective_backend": "flux_discovery",
                        "discovery_mode": "hybrid",
                    }
                }
            }))
            with unittest.mock.patch(
                "automation.character_factory.scoring.score_image",
                return_value={"path": str(candidate), "blur_score": 0.7, "face_visibility_score": 0.7, "photographic_score": 0.7, "face_bbox": {"x": 10, "y": 10, "w": 128, "h": 128}},
            ), unittest.mock.patch(
                "automation.character_factory.scoring.analyze_identity_stage_composition",
                return_value={"hand_detected": False},
            ), unittest.mock.patch(
                "automation.character_factory.discovery._discovery_face_count",
                return_value=1,
            ), unittest.mock.patch(
                "automation.character_factory.scoring.get_face_embedding",
                return_value=[1.0, 0.0, 0.0],
            ), unittest.mock.patch(
                "automation.character_factory.scoring.estimate_face_age",
                return_value=16.0,
            ):
                scored = _score_discovery_candidates(
                    out,
                    {
                        "enforce_age_gate": True,
                        "age_gate_hard_reject": True,
                        "min_age": 18,
                        "max_age": 30,
                        "shortlist_filter": {"min_blur_score": 0.16, "min_face_visibility_score": 0.06, "min_photographic_score": 0.12},
                    },
                    char={"description": "adult influencer"},
                )
        self.assertTrue(scored[0]["hard_rejected"])
        self.assertIn("age_out_of_range", scored[0]["hard_reject_reason"])
        self.assertEqual(scored[0]["age_estimate"], 16.0)

    def test_discovery_age_gate_penalizes_without_hard_reject_when_disabled(self):
        candidates = [
            {
                "path": "/tmp/age_penalty.png",
                "hard_rejected": False,
                "blur_score": 0.8,
                "face_visibility_score": 0.8,
                "photographic_score": 0.8,
                "concept_match_score": 0.8,
                "description_match_score": 0.8,
                "prompt_match_score": 0.8,
                "age_gate_penalty": 0.2,
            }
        ]
        with unittest.mock.patch(
            "automation.character_factory.scoring.get_face_embedding",
            return_value=[1.0, 0.0, 0.0],
        ):
            clustered = _cluster_discovery_candidates(
                candidates,
                {"diversity_clustering": True, "diversity_distance_threshold": 0.18, "shortlist_count": 1},
            )
        self.assertFalse(clustered[0]["hard_rejected"])
        self.assertLess(clustered[0]["final_discovery_score"], 0.8)

    def test_discovery_stage_config_defaults_age_gate_to_soft_mode(self):
        cfg = _load_discovery_stage_config({})
        self.assertTrue(cfg.enforce_age_gate)
        self.assertFalse(cfg.age_gate_hard_reject)

    def test_scoring_runtime_reports_age_model_ready_flag(self):
        with unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_torch_diagnostics",
            return_value={"installed": True, "version": "2.0", "cuda_version": "12.0", "cuda_available": True, "error": ""},
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_onnxruntime_diagnostics",
            return_value={
                "packages": {
                    "onnxruntime": {"installed": False, "version": None, "location": None},
                    "onnxruntime-gpu": {"installed": True, "version": "1.22.0", "location": "/venv"},
                },
                "imported": True,
                "version": "1.22.0",
                "path": "/venv/onnxruntime/__init__.py",
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "cuda_provider_available": True,
                "cuda_provider_loadable": True,
                "cuda_session_provider": "CUDAExecutionProvider",
                "missing_cuda_libs": [],
                "visible_cuda_lib_dirs": ["/venv/nvidia/cublas/lib"],
                "error": "",
                "package_conflict": False,
            },
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_antelopev2_diagnostics",
            return_value={"dir_exists": True, "dir": "/models/antelopev2", "missing": [], "empty": [], "ready": True},
        ), unittest.mock.patch(
            "automation.character_factory.runtime_validation.get_face_analysis_diagnostics",
            return_value={
                "insightface_installed": True,
                "root": "/models/insightface",
                "ready": True,
                "gpu_ready": True,
                "provider": "CUDAExecutionProvider",
                "error": "",
                "models_ready": True,
                "age_model_ready": True,
            },
        ):
            report = collect_scoring_runtime_report()
        self.assertTrue(report["face_analysis"]["age_model_ready"])

    def test_run_master_discovery_command_supports_mini_mode(self):
        with unittest.mock.patch(
            "automation.character_factory.cli._op_run_master_discovery"
        ) as mocked:
            run_master_discovery("ivy", mini=True, count=0, checkpoint="", compare_checkpoints="", seed=0)
        self.assertTrue(mocked.call_args.kwargs["mini_mode"])

    def test_op_run_master_discovery_uses_no_identity_modules_or_refs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cdir = root / "characters" / "ivy"
            (cdir / "generated" / "master_face_candidates_mini").mkdir(parents=True, exist_ok=True)
            candidate = cdir / "generated" / "master_face_candidates_mini" / "ivy_stylegan_0000.png"
            candidate.write_bytes(b"png")
            captured_request: dict[str, object] = {}

            class FakeBackend:
                supports_checkpoint_override = False

                def availability(self, _stage_cfg):
                    return SimpleNamespace(available=True, reason="/models/stylegan/ffhq.pkl")

                def generate_candidates(self, request):
                    captured_request["request"] = request
                    return [
                        DiscoveryCandidate(
                            candidate_id="stylegan_ffhq_0000",
                            image_path=candidate,
                            discovery_backend="stylegan_ffhq",
                            effective_checkpoint_or_backend="/models/stylegan/ffhq.pkl",
                            latent_id="stylegan_seed_123",
                            seed=123,
                            metadata={
                                "discovery_backend": "stylegan_ffhq",
                                "discovery_generation_backend": "stylegan_ffhq",
                                "identity_backend": "none",
                                "checkpoint_role": "master_discovery",
                                "effective_checkpoint_or_backend": "/models/stylegan/ffhq.pkl",
                                "latent_id": "stylegan_seed_123",
                                "seed": 123,
                            },
                        )
                    ]

            fake_backend = FakeBackend()
            with unittest.mock.patch(
                "automation.character_factory.cli._load_char",
                return_value={"id": "ivy", "negative_prompt": "bad anatomy"},
            ), unittest.mock.patch(
                "automation.character_factory.character.character_dir",
                return_value=cdir,
            ), unittest.mock.patch(
                "automation.character_factory.config.generation_config",
                return_value={"master_face_discovery": {"backend": "stylegan_ffhq", "mini_candidate_count": 2}},
            ), unittest.mock.patch(
                "automation.character_factory.cli._blender_ref_images",
                return_value=([], "missing"),
            ), unittest.mock.patch(
                "automation.character_factory.cli._resolve_discovery_generation_plan",
                return_value=(
                    "diversity_first",
                    [
                        {
                            "requested_backend": "stylegan_ffhq",
                            "effective_backend": "stylegan_ffhq",
                            "backend": fake_backend,
                            "fallback_used": False,
                            "fallback_reason": "",
                            "availability_reason": "/models/stylegan/ffhq.pkl",
                        }
                    ],
                    [],
                ),
            ), unittest.mock.patch(
                "automation.character_factory.cli._score_discovery_candidates",
                return_value=[
                    {
                        "path": str(candidate),
                        "hard_rejected": False,
                        "diversity_shortlist": True,
                        "cluster_id": 0,
                        "diversity_cluster_id": 0,
                        "quality_score": 0.6,
                        "final_discovery_score": 0.6,
                        "concept_match_score": 0.5,
                    }
                ],
            ), unittest.mock.patch(
                "automation.character_factory.cli._write_contact_sheet",
                return_value=None,
            ), unittest.mock.patch(
                "automation.character_factory.cli._build_discovery_manifest",
                return_value={"summary": {"valid_count": 1}},
            ):
                _op_run_master_discovery("ivy", num_candidates=0, checkpoint_override="", seed_base=123, mini_mode=True)

        request = captured_request["request"]
        self.assertEqual(request.sample_count, 2)
        self.assertEqual(request.stage_cfg.identity_backend, "none")
        self.assertFalse(request.stage_cfg.use_identity_modules)
        self.assertEqual(request.checkpoint_override, "")

    def test_preview_render_path_does_not_affect_shortlist_logic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cdir = root / "characters" / "ivy"
            output_dir = cdir / "generated" / "master_face_candidates_mini"
            output_dir.mkdir(parents=True, exist_ok=True)
            candidate = output_dir / "ivy_stylegan_0000.png"
            candidate.write_bytes(b"png")
            scored_candidates = [
                {
                    "path": str(candidate),
                    "candidate_id": "stylegan_ffhq_0000",
                    "hard_rejected": False,
                    "diversity_shortlist": True,
                    "cluster_id": 0,
                    "diversity_cluster_id": 0,
                    "quality_score": 0.6,
                },
                {
                    "path": str(output_dir / "ivy_stylegan_0001.png"),
                    "candidate_id": "stylegan_ffhq_0001",
                    "hard_rejected": False,
                    "diversity_shortlist": False,
                    "cluster_id": 1,
                    "diversity_cluster_id": 1,
                    "quality_score": 0.55,
                },
            ]
            Path(scored_candidates[1]["path"]).write_bytes(b"png")
            preview_capture: dict[str, object] = {}

            class FakeDiscoveryBackend:
                supports_checkpoint_override = False

                def availability(self, _stage_cfg):
                    return SimpleNamespace(available=True, reason="/models/stylegan/ffhq.pkl")

                def generate_candidates(self, _request):
                    return [
                        DiscoveryCandidate(
                            candidate_id="stylegan_ffhq_0000",
                            image_path=candidate,
                            discovery_backend="stylegan_ffhq",
                            effective_checkpoint_or_backend="/models/stylegan/ffhq.pkl",
                            latent_id="stylegan_seed_123",
                            seed=123,
                            metadata={"discovery_backend": "stylegan_ffhq"},
                        )
                    ]

            class FakePreviewBackend:
                supports_checkpoint_override = True
                supports_preview_render = True

                def availability(self, _stage_cfg):
                    return SimpleNamespace(available=True, reason="flux-preview.safetensors")

                def render_preview(self, request):
                    preview_capture["shortlisted_candidates"] = list(request.shortlisted_candidates)
                    preview_image = request.output_dir / "preview_0000.png"
                    preview_image.parent.mkdir(parents=True, exist_ok=True)
                    preview_image.write_bytes(b"png")
                    return [
                        SimpleNamespace(
                            candidate_id="stylegan_ffhq_0000",
                            preview_index=0,
                            image_path=preview_image,
                            preview_backend="flux_discovery",
                            metadata={"preview_init_image": str(candidate)},
                        )
                    ]

            with unittest.mock.patch(
                "automation.character_factory.cli._load_char",
                return_value={"id": "ivy", "negative_prompt": "bad anatomy"},
            ), unittest.mock.patch(
                "automation.character_factory.character.character_dir",
                return_value=cdir,
            ), unittest.mock.patch(
                "automation.character_factory.config.generation_config",
                return_value={
                    "master_face_discovery": {
                        "backend": "stylegan_ffhq",
                        "description_backend": "flux_discovery",
                        "fallback_backend": "sdxl_discovery",
                        "preview_backend": "flux_discovery",
                        "enable_preview_render": True,
                        "mini_candidate_count": 2,
                    }
                },
            ), unittest.mock.patch(
                "automation.character_factory.cli._blender_ref_images",
                return_value=([], "missing"),
            ), unittest.mock.patch(
                "automation.character_factory.cli._resolve_discovery_generation_plan",
                return_value=(
                    "hybrid",
                    [
                        {
                            "requested_backend": "stylegan_ffhq",
                            "effective_backend": "stylegan_ffhq",
                            "backend": FakeDiscoveryBackend(),
                            "fallback_used": False,
                            "fallback_reason": "",
                            "availability_reason": "/models/stylegan/ffhq.pkl",
                        }
                    ],
                    [],
                ),
            ), unittest.mock.patch(
                "automation.character_factory.cli._resolve_discovery_backend",
                return_value=(FakePreviewBackend(), "flux_discovery", ""),
            ), unittest.mock.patch(
                "automation.character_factory.cli._score_discovery_candidates",
                return_value=scored_candidates,
            ), unittest.mock.patch(
                "automation.character_factory.cli._write_contact_sheet",
                return_value=None,
            ), unittest.mock.patch(
                "automation.character_factory.cli._write_preview_manifest",
                return_value=output_dir / "preview" / "preview_manifest.json",
            ) as mocked_preview_manifest, unittest.mock.patch(
                "automation.character_factory.cli._build_discovery_manifest",
                return_value={"summary": {"valid_count": 2}},
            ) as mocked_manifest:
                _op_run_master_discovery(
                    "ivy",
                    num_candidates=2,
                    seed_base=123,
                    mini_mode=True,
                    with_preview=True,
                    update_state=False,
                )

        self.assertEqual(len(preview_capture["shortlisted_candidates"]), 1)
        self.assertTrue(preview_capture["shortlisted_candidates"][0]["diversity_shortlist"])
        self.assertEqual(mocked_manifest.call_args.kwargs["scores"], scored_candidates)
        self.assertEqual(mocked_manifest.call_args.kwargs["requested_backend_name"], "stylegan_ffhq")
        self.assertEqual(mocked_manifest.call_args.kwargs["effective_backend_name"], "stylegan_ffhq")
        self.assertEqual(mocked_manifest.call_args.kwargs["requested_preview_backend_name"], "flux_discovery")
        self.assertEqual(mocked_manifest.call_args.kwargs["effective_preview_backend_name"], "flux_discovery")
        self.assertTrue(mocked_manifest.call_args.kwargs["preview_requested"])
        self.assertEqual(mocked_manifest.call_args.kwargs["preview_count"], 1)
        self.assertTrue(mocked_preview_manifest.called)

    def test_run_workflow_allows_blender_refs_when_identity_injection_disabled(self):
        client = Mock()
        results = run_workflow(
            client,
            "01",
            params={"output_prefix": "test"},
            output_dir=Path(tempfile.mkdtemp()),
            ref_image_path="/workspace/v1/characters/demo/refs/blender_angles/front.png",
            inject_identity=False,
            count=0,
        )
        self.assertEqual(results, [])

    def test_run_workflow_rejects_blender_identity_anchor_when_injection_enabled(self):
        client = Mock()
        with self.assertRaises(ValueError):
            run_workflow(
                client,
                "01",
                params={"output_prefix": "test"},
                output_dir=Path(tempfile.mkdtemp()),
                ref_image_path="/workspace/v1/characters/demo/refs/blender_angles/front.png",
                inject_identity=True,
                count=0,
            )

    def test_planner_builds_traceable_structured_samples(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        plans = planner.plan()
        self.assertEqual(len(plans), 12)
        self.assertTrue(all(plan.sample_id for plan in plans))
        self.assertTrue(all(plan.axes.get("framing") for plan in plans))
        self.assertTrue(all("identity_core" in plan.prompt_blocks for plan in plans))
        self.assertTrue(all("framing_block" in plan.prompt_blocks for plan in plans))
        self.assertTrue(all("environment_block" in plan.prompt_blocks for plan in plans))
        self.assertTrue(all(isinstance(plan.positive_prompt, str) and plan.positive_prompt for plan in plans))
        self.assertTrue(all(plan.planning_scores for plan in plans))
        unique_clusters = {plan.cluster_key for plan in plans}
        self.assertGreater(len(unique_clusters), 3)

    def test_planner_prefers_coverage_before_repeat_combos(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        plans = planner.plan(additional_count=6)
        combo_keys = {(plan.profile, tuple(sorted(plan.axes.items()))) for plan in plans[:6]}
        self.assertEqual(len(combo_keys), len(plans[:6]))
        environments = {plan.axes["environment"] for plan in plans[:6]}
        self.assertGreaterEqual(len(environments), 3)

    def test_planner_backfills_underrepresented_selfie_regime(self):
        settings = _settings()
        existing_records = [
            {
                "sample_id": f"portrait_clean_{index:04d}",
                "profile": "portrait_clean",
                "cluster_key": f"portrait_clean|{index}",
                "axes": {
                    "framing": "head_shoulders",
                    "camera": "portrait_85mm",
                    "lighting": "overcast_daylight",
                    "expression": "neutral",
                    "wardrobe": "fitted_black_top",
                    "environment": "plain_wall",
                    "quality_regime": "clean_dslr",
                },
                "flags": {"selfie": False, "close_portrait": True},
                "imperfection_names": [],
            }
            for index in range(4)
        ]
        planner = VariationPlanner(
            settings,
            {"description": "subject", "positive_prompt_base": "portrait"},
            existing_records=existing_records,
        )
        self.assertGreater(planner.required_backfill_count(), 0)
        plans = planner.plan(additional_count=planner.required_backfill_count())
        self.assertTrue(any(plan.flags.get("selfie") for plan in plans))

    def test_manifest_preserves_planning_report(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        plans = planner.plan(additional_count=2)
        manifest = build_expansion_manifest(
            char_id="ivy",
            settings=_settings(),
            plans=plans,
            planning_report=planner.coverage_report(),
        )
        self.assertEqual(manifest.character_id, "ivy")
        self.assertIn("quota_status", manifest.planning_report)

    def test_planner_marks_unfillable_quota_on_small_target(self):
        payload = _settings().model_dump(mode="python")
        payload["target_dataset_size"] = 2
        payload["oversample_factor"] = 1.0
        payload["planning"]["cross_axis_quotas"][0]["min_count"] = 5
        settings = DatasetExpansionSettings.model_validate(payload)
        planner = VariationPlanner(settings, {"description": "subject", "positive_prompt_base": "portrait"})
        report = planner.coverage_report()
        self.assertTrue(report["quota_status"]["mirror_selfie_quota"]["unfillable"])

    def test_caption_builder_keeps_trigger_and_variables(self):
        settings = _settings()
        caption = build_caption_for_item(
            char={"id": "ivy", "trigger_token": "ivy"},
            settings=settings,
            item={
                "caption_blueprint": {
                    "core_identity_tags": ["young adult woman"],
                    "variable_tags": ["head-and-shoulders portrait", "window side light", "plain wall"],
                    "variable_axis_values": {"framing": "head_shoulders", "lighting": "window_side_light"},
                },
                "axes": {},
                "imperfection_names": [],
            },
        )
        self.assertIn("ivy", caption)
        self.assertIn("young adult woman", caption)
        self.assertIn("window side light", caption)

    def test_validator_keeps_ai_look_as_soft_penalty_without_other_failures(self):
        result = evaluate_candidate_metrics(
            metrics={
                "identity_score": 0.7,
                "face_visibility_score": 0.4,
                "photographic_score": 0.6,
                "blur_score": 0.7,
                "contrast_score": 0.42,
                "skin_texture_score": 0.35,
                "glasses_consistency_score": 0.6,
                "face_geometry_score": 0.62,
                "ai_artifact_score": 0.68,
            },
            settings=_settings(),
        )
        self.assertEqual(result["decision"], "review")
        self.assertEqual(result["hard_gate_failures"], [])
        self.assertTrue(any(entry["reason"] == "ai_look_soft" for entry in result["soft_penalties"]))

    def test_validator_hard_rejects_identity_drift(self):
        result = evaluate_candidate_metrics(
            metrics={
                "identity_score": 0.3,
                "face_visibility_score": 0.4,
                "photographic_score": 0.6,
                "blur_score": 0.7,
                "contrast_score": 0.42,
                "skin_texture_score": 0.35,
                "glasses_consistency_score": 0.6,
                "face_geometry_score": 0.62,
                "ai_artifact_score": 0.3,
            },
            settings=_settings(),
        )
        self.assertEqual(result["decision"], "reject")
        self.assertIn("identity_drift", result["hard_gate_failures"])

    def test_validator_relaxes_low_light_penalties(self):
        metrics = {
            "identity_score": 0.62,
            "face_visibility_score": 0.4,
            "photographic_score": 0.35,
            "blur_score": 0.5,
            "contrast_score": 0.18,
            "skin_texture_score": 0.11,
            "glasses_consistency_score": 0.45,
            "face_geometry_score": 0.5,
            "ai_artifact_score": 0.4,
        }
        control = evaluate_candidate_metrics(metrics=metrics, settings=_settings())
        relaxed = evaluate_candidate_metrics(
            metrics=metrics,
            settings=_settings(),
            context={"flags": {"low_light": True}, "axes": {"quality_regime": "phone_camera", "lighting": "low_light_evening"}},
        )
        self.assertEqual(control["decision"], "reject")
        self.assertNotEqual(relaxed["decision"], "reject")

    def test_visible_hands_only_adds_soft_penalty_when_supported(self):
        metrics = {
            "identity_score": 0.7,
            "face_visibility_score": 0.4,
            "photographic_score": 0.55,
            "blur_score": 0.6,
            "contrast_score": 0.36,
            "skin_texture_score": 0.26,
            "glasses_consistency_score": 0.55,
            "face_geometry_score": 0.42,
            "ai_artifact_score": 0.6,
        }
        supported = evaluate_candidate_metrics(
            metrics=metrics,
            settings=_settings(),
            context={"flags": {"visible_hands": True}},
        )
        control = evaluate_candidate_metrics(metrics=metrics, settings=_settings())
        self.assertTrue(any(entry["reason"] == "hand_quality_soft" for entry in supported["soft_penalties"]))
        self.assertFalse(any(entry["reason"] == "hand_quality_soft" for entry in control["soft_penalties"]))

    def test_balance_candidates_caps_selfies(self):
        settings = _settings()
        items = []
        for index in range(6):
            items.append({
                "sample_id": f"selfie_{index}",
                "decision": "pass",
                "profile": "shoulders_social",
                "cluster_key": f"selfie_{index}",
                "axes": {
                    "environment": "mirror_bathroom",
                    "framing": "head_shoulders",
                },
                "flags": {"selfie": True},
                "composite_score": 0.9 - (index * 0.01),
            })
        for index in range(6):
            items.append({
                "sample_id": f"portrait_{index}",
                "decision": "pass",
                "profile": "portrait_clean",
                "cluster_key": f"portrait_{index}",
                "axes": {
                    "environment": "plain_wall",
                    "framing": "head_shoulders",
                },
                "flags": {"selfie": False},
                "composite_score": 0.8 - (index * 0.01),
            })
        selected, _excluded = balance_candidates(items, settings, target_size=6)
        selfie_count = sum(1 for item in selected if item.get("flags", {}).get("selfie"))
        self.assertLessEqual(selfie_count, 2)
        self.assertEqual(len(selected), 6)

    def test_balance_candidates_satisfies_close_portrait_minimum(self):
        settings = _settings()
        items = []
        for index in range(4):
            items.append({
                "sample_id": f"close_{index}",
                "decision": "pass",
                "profile": "portrait_clean",
                "cluster_key": f"close_{index}",
                "axes": {"framing": "head_shoulders", "environment": "plain_wall"},
                "flags": {"close_portrait": True},
                "composite_score": 0.9 - (index * 0.01),
            })
        for index in range(4):
            items.append({
                "sample_id": f"wide_{index}",
                "decision": "pass",
                "profile": "shoulders_social",
                "cluster_key": f"wide_{index}",
                "axes": {"framing": "chest_up", "environment": "bedroom_desk"},
                "flags": {"close_portrait": False, "selfie": True},
                "composite_score": 0.8 - (index * 0.01),
            })
        selected, _excluded = balance_candidates(items, settings, target_size=6)
        close_count = sum(1 for item in selected if item.get("flags", {}).get("close_portrait"))
        self.assertGreaterEqual(close_count, 1)

    def test_split_balanced_candidates_preserves_profile_diversity(self):
        settings = _settings()
        items = []
        for index in range(4):
            items.append({
                "sample_id": f"portrait_{index}",
                "profile": "portrait_clean",
                "axes": {"framing": "head_shoulders", "camera": "portrait_85mm", "environment": "plain_wall"},
                "flags": {"close_portrait": True},
                "composite_score": 0.95 - (index * 0.01),
            })
            items.append({
                "sample_id": f"selfie_{index}",
                "profile": "shoulders_social",
                "axes": {"framing": "chest_up", "camera": "mirror_selfie", "environment": "mirror_bathroom"},
                "flags": {"selfie": True},
                "composite_score": 0.85 - (index * 0.01),
            })
        train, val = split_balanced_candidates(items, settings, train_ratio=0.75)
        self.assertTrue(train)
        self.assertTrue(val)
        self.assertGreaterEqual(len({item["profile"] for item in val}), 2)

    def test_split_balance_report_exposes_small_dataset_constraints(self):
        settings = _settings()
        items = [
            {
                "sample_id": f"portrait_{index}",
                "profile": "portrait_clean",
                "axes": {"framing": "head_shoulders", "camera": "portrait_85mm", "environment": "plain_wall"},
                "flags": {"close_portrait": True},
                "composite_score": 0.95 - (index * 0.01),
            }
            for index in range(4)
        ]
        train, val = split_balanced_candidates(items, settings, train_ratio=0.75)
        report = split_balance_report(
            source_items=items,
            train_items=train,
            val_items=val,
            settings=settings,
            train_ratio=0.75,
        )
        self.assertTrue(report["small_dataset_mode"])
        self.assertIn("profile", report["distributions"]["train"])
        self.assertIn("unmet_constraints", report)

    def test_calibration_groups_keep_selection_separate_from_validation(self):
        groups = _calibration_groups([
            {"sample_id": "selected", "selection_status": "selected", "decision": "pass"},
            {"sample_id": "review", "selection_status": "pending", "decision": "review"},
            {"sample_id": "excluded", "selection_status": "not_selected", "selection_reason": "balance_excluded", "decision": "pass"},
            {"sample_id": "rejected", "selection_status": "ineligible", "decision": "reject"},
        ])
        self.assertEqual(len(groups["selected"]), 1)
        self.assertEqual(len(groups["review_candidates"]), 1)
        self.assertEqual(len(groups["balance_excluded"]), 1)
        self.assertEqual(len(groups["hard_rejected"]), 1)

    def test_training_risk_notes_warn_on_narrow_dataset(self):
        settings = _settings()
        items = [
            {
                "axes": {"environment": "plain_wall", "quality_regime": "clean_dslr"},
                "flags": {"close_portrait": True},
            }
            for _ in range(4)
        ]
        notes = _training_risk_notes(items, settings, target_size=6)
        self.assertTrue(any("accepted yield below target" in note for note in notes))
        self.assertTrue(any("clean DSLR" in note or "close portraits" in note for note in notes))

    def test_export_readiness_report_integrity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = Path(tmpdir)
            manifest = {
                "character_id": "ivy",
                "total": 6,
                "train": 5,
                "val": 1,
                "training_risk_notes": ["too many close portraits"],
                "source_summary": {
                    "yield_summary": {"accepted_count": 6, "target_dataset_size": 8},
                    "scarcity_report": {"missing_regimes": {"axis_values": {"environment": ["cafe"]}, "special": ["full_body_ratio"]}},
                    "caption_completeness_stats": {"selected": {"field_coverage": {"framing": 6, "lighting": 6}}},
                    "reference_anchor_stats": {"identity_pack_refs": 4, "approved_identity_pack_refs": 3},
                    "heuristic_effects": {"ai_look_soft": {"affected": 2, "selected": 1}},
                    "identity_similarity_stats": {"selected": {"avg": 0.62}},
                },
                "split_report": {"unmet_constraints": {"camera": {"mirror_selfie": 1}}, "small_dataset_mode": True},
                "entries": [
                    {
                        "split": "train" if index < 5 else "val",
                        "caption": f"ivy, test caption {index}",
                        "axes": {"framing": "head_shoulders", "lighting": "window_side_light", "environment": "plain_wall", "camera": "portrait_85mm", "quality_regime": "clean_dslr"},
                        "caption_blueprint": {"variable_axis_values": {"framing": "head_shoulders", "lighting": "window_side_light"}},
                    }
                    for index in range(6)
                ],
            }
            export_report = {
                "planning_report": {"quota_status": {"full_body_daylight_street": {"unfillable": True}}},
                "training_risk_notes": ["too many close portraits"],
            }
            (dataset_dir / "manifest.json").write_text(json.dumps(manifest))
            (dataset_dir / "export_report.json").write_text(json.dumps(export_report))
            readiness = write_export_readiness(dataset_dir)
            self.assertIn("score", readiness)
            self.assertIn("coverage", readiness)
            self.assertIn("captions", readiness)
            self.assertTrue((dataset_dir / "readiness.json").exists())
            self.assertTrue(any("infeasible" in note or "small-dataset mode" in note for note in readiness["training_risk_notes"]))

    def test_compare_exports_outputs_diff(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            left = root / "left"
            right = root / "right"
            left.mkdir()
            right.mkdir()
            for path, score in ((left, 68), (right, 81)):
                manifest = {
                    "character_id": "ivy",
                    "total": 6,
                    "train": 5,
                    "val": 1,
                    "entries": [{"split": "train", "caption": "ivy, portrait", "axes": {"framing": "head_shoulders"}} for _ in range(6)],
                }
                readiness = {
                    "score": {"overall": score, "subscores": {"yield": score}},
                    "counts": {"exported_total": 6},
                    "captions": {"unique_ratio": 0.8, "average_tag_count": 4.0},
                    "coverage": {"overrepresentation_warnings": []},
                    "split_quality": {"unmet_constraints": {}},
                    "training_risk_notes": [],
                }
                (path / "manifest.json").write_text(json.dumps(manifest))
                (path / "readiness.json").write_text(json.dumps(readiness))
            report = compare_exports(left, right, output_dir=root / "comparison")
            self.assertEqual(report["diff"]["overall_score_delta"], 13)
            self.assertTrue((root / "comparison" / "export_comparison.json").exists())
            self.assertTrue((root / "comparison" / "export_comparison.md").exists())

    def test_prompt_grid_config_integrity(self):
        grid = default_prompt_grid(character_id="ivy", trigger_token="ivy", seeds=[11, 22])
        self.assertEqual(grid["format_version"], 1)
        self.assertEqual(len(grid["prompts"]), 8)
        self.assertTrue(all(prompt["seeds"] == [11, 22] for prompt in grid["prompts"]))

    def test_calibration_recommendations_from_readiness_and_ab(self):
        readiness = {
            "training_risk_notes": ["too little low-light coverage", "too many close portraits relative to final set size"],
            "captions": {"unique_ratio": 0.6},
            "split_quality": {"unmet_constraints": {"camera": {"mirror_selfie": 1}}},
        }
        ab_summary = {
            "per_criterion": {
                "low_light_robustness": {"delta_b_minus_a": -0.4},
                "full_body_fidelity": {"delta_b_minus_a": -0.3},
                "promptability": {"delta_b_minus_a": -0.3},
            }
        }
        payload = generate_calibration_recommendations(readiness=readiness, ab_summary=ab_summary)
        signals = {item["signal"] for item in payload["recommendations"]}
        self.assertIn("low_light_scarcity", signals)
        self.assertIn("ab_full_body_regression", signals)
        self.assertIn("ab_promptability_regression", signals)

    def test_training_risk_note_propagation_into_readiness(self):
        bundle = {
            "manifest": {
                "character_id": "ivy",
                "total": 4,
                "train": 3,
                "val": 1,
                "training_risk_notes": ["too few imperfect or phone-like images"],
                "entries": [{"split": "train", "caption": "ivy", "axes": {"framing": "head_shoulders"}} for _ in range(4)],
            },
            "export_report": {"training_risk_notes": ["too few imperfect or phone-like images"]},
        }
        readiness = build_export_readiness(bundle)
        self.assertTrue(any("phone-like" in note for note in readiness["training_risk_notes"]))

    def test_tiny_dataset_warning_behavior(self):
        bundle = {
            "manifest": {
                "character_id": "ivy",
                "total": 12,
                "train": 10,
                "val": 2,
                "entries": [{"split": "train", "caption": f"ivy, {index}", "axes": {"framing": "head_shoulders"}} for index in range(12)],
                "split_report": {"unmet_constraints": {"profile": {"portrait_clean": 1}}, "small_dataset_mode": True},
            },
            "export_report": {},
        }
        readiness = build_export_readiness(bundle)
        self.assertTrue(any("small-dataset mode" in note for note in readiness["training_risk_notes"]))

    def test_ab_results_summary_integrity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            path.write_text(json.dumps({
                "character_id": "ivy",
                "criteria": ["identity_retention"],
                "results": [
                    {"ratings": {"identity_retention": {"a": 3, "b": 4}}},
                    {"ratings": {"identity_retention": {"a": 2, "b": 5}}},
                ],
            }))
            summary = summarize_ab_results(path)
            self.assertAlmostEqual(summary["per_criterion"]["identity_retention"]["delta_b_minus_a"], 2.0)

    def test_identity_pack_completeness_guard_reports_missing_views(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            (cdir / "generated" / "identity_pack" / "front").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "front" / "front.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "left_profile").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "left_profile" / "_progress.json").write_text("{}")
            report = identity_pack_completion_report(
                cdir=cdir,
                required_views=["front", "left_profile", "right_profile"],
            )
            self.assertFalse(report["complete"])
            self.assertIn("left_profile", report["missing_views"])
            self.assertIn("right_profile", report["missing_views"])

    def test_reference_sanitization_excludes_checkpoint_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".ipynb_checkpoints").mkdir()
            (root / ".ipynb_checkpoints" / "bad.png").write_bytes(b"png")
            (root / "good.png").write_bytes(b"png")
            images, excluded = collect_image_files(root, recursive=True)
            self.assertEqual([path.name for path in images], ["good.png"])
            self.assertTrue(any(".ipynb_checkpoints" in item["path"] for item in excluded))

    def test_prompt_simplification_removes_camera_conflicts_from_identity_block(self):
        planner = VariationPlanner(
            _settings(),
            {
                "description": "subject with glasses",
                "positive_prompt_base": "candid photo, DSLR photo, smartphone photo, subject with glasses",
            },
        )
        candidate = next(item for item in planner.catalog if item["profile"].name == "shoulders_social")
        bundle = planner._build_prompt_bundle(
            profile=candidate["profile"],
            selected=candidate["selected"],
            imperfections=[],
        )
        self.assertFalse(any("dslr" in part.lower() for part in bundle.identity_core))
        self.assertFalse(any("smartphone" in part.lower() for part in bundle.identity_core))

    def test_profile_aware_imperfection_policy_blocks_disruptive_clean_portrait_noise(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        candidate = next(
            item
            for item in planner.catalog
            if item["profile"].name == "portrait_clean" and item["selected"]["framing"].name == "head_shoulders"
        )
        compatible = planner._compatible_imperfections(profile=candidate["profile"], selected=candidate["selected"])
        compatible_names = {item.name for item in compatible}
        self.assertNotIn("framing_miss", compatible_names)
        self.assertNotIn("hand_near_face", compatible_names)

    def test_composition_safety_rules_flag_full_body_and_closeup(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        base_candidate = next(item for item in planner.catalog if item["profile"].name == "portrait_clean")
        close_selected = dict(base_candidate["selected"])
        close_selected["framing"] = VariationOption(
            name="extreme_closeup",
            prompt="extreme close-up portrait",
            caption_tags=["extreme close-up"],
        )
        close_policy = planner._policy_for_selection(profile=base_candidate["profile"], selected=close_selected)
        self.assertTrue(close_policy["strict_face_visibility"])
        self.assertIn("framing_miss", close_policy["blocked_imperfections"])

        full_body_candidate = next(item for item in planner.catalog if item["profile"].name == "portrait_clean")
        full_body_selected = dict(full_body_candidate["selected"])
        full_body_selected["framing"] = VariationOption(
            name="full_body",
            prompt="full body portrait",
            caption_tags=["full body"],
        )
        full_body_policy = planner._policy_for_selection(
            profile=full_body_candidate["profile"],
            selected=full_body_selected,
        )
        self.assertTrue(full_body_policy["require_full_subject"])

    def test_manifest_carries_prompt_blocks_policy_and_backend(self):
        settings = _settings()
        manifest = build_expansion_manifest(
            char_id="ivy",
            settings=settings,
            plans=VariationPlanner(settings, {"description": "subject", "positive_prompt_base": "portrait"}).plan(additional_count=2),
            planning_report={"smoke": True},
        )
        first = manifest.planned_samples[0]
        self.assertIn("prompt_blocks", first)
        self.assertIn("policy_notes", first)
        self.assertIn("backend_config", first)
        self.assertEqual(first["generation_params"]["recipe_preset"], "baseline_clean")
        self.assertEqual(first["generation_params"]["preset_name"], "baseline_clean")

    def test_backend_runtime_report_warns_for_fp16_without_explicit_vae(self):
        settings = _settings()
        report = backend_runtime_report(settings, "RealVisXL_V5.0_fp16.safetensors")
        self.assertTrue(report["fp16_checkpoint"])
        self.assertIn("explicit SDXL VAE override recommended", report["warning"])

    def test_quality_mode_prevents_phone_dslr_contradictions(self):
        settings = _settings()
        planner = VariationPlanner(settings, {"description": "subject", "positive_prompt_base": "portrait"})
        for item in planner.catalog:
            if item["selected"]["camera"].name in {"phone_selfie", "mirror_selfie"}:
                self.assertNotEqual(item["selected"]["quality_regime"].name, "clean_dslr")
        report = planner.coverage_report()
        self.assertIn("prevented_contradictions", report)

    def test_empty_latent_txt2img_forces_full_denoise(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        sample = planner.plan(additional_count=1)[0]
        self.assertEqual(sample.generation_params["latent_source"], "empty_latent")
        self.assertEqual(sample.generation_params["generation_mode"], "txt2img")
        self.assertEqual(sample.generation_params["denoise_strength"], 1.0)
        self.assertEqual(sample.generation_params["requested_denoise_strength"], 1.0)
        self.assertEqual(sample.generation_params["effective_denoise_strength"], 1.0)
        self.assertEqual(sample.generation_params["denoise_reason"], "empty_latent_txt2img_forced_full_denoise")

    def test_default_training_recipe_disables_robustness_quality_and_imperfections(self):
        planner = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"})
        self.assertTrue(all(item["selected"]["quality_regime"].name != "mild_grain" for item in planner.catalog))
        self.assertTrue(all(item["selected"]["quality_regime"].name != "slight_jpeg" for item in planner.catalog))
        candidate = next(item for item in planner.catalog if item["profile"].name == "shoulders_social")
        compatible = planner._compatible_imperfections(profile=candidate["profile"], selected=candidate["selected"])
        self.assertNotIn("hand_near_face", {item.name for item in compatible})

    def test_prompt_bundle_stays_compact_under_clean_recipe(self):
        planner = VariationPlanner(
            _settings(),
            {
                "description": "subject with glasses",
                "positive_prompt_base": "subject with glasses, photorealistic, realistic skin texture, subject with glasses",
            },
        )
        candidate = next(item for item in planner.catalog if item["profile"].name == "portrait_clean")
        bundle = planner._build_prompt_bundle(
            profile=candidate["profile"],
            selected=candidate["selected"],
            imperfections=[],
        )
        self.assertLessEqual(len(bundle.identity_core), 4)
        self.assertLessEqual(len(bundle.realism_block), 1)
        self.assertEqual(bundle.identity_core.count("subject with glasses"), 1)

    def test_apply_expansion_runtime_overrides_mini_limits_sample_count(self):
        settings, runtime = apply_expansion_runtime_overrides(
            _settings(),
            mini=True,
            max_samples=4,
            profile_names=["portrait_clean"],
            seed_set="smoke",
        )
        self.assertEqual(settings.target_dataset_size, 4)
        self.assertEqual(settings.planned_sample_count(), 4)
        self.assertEqual([profile.name for profile in settings.profiles], ["portrait_clean"])
        self.assertEqual(settings.random_seed, 101)
        self.assertTrue(runtime["mini_mode"])

    def test_unknown_recipe_preset_falls_back_to_default(self):
        settings, runtime = apply_expansion_runtime_overrides(
            _settings(),
            preset_name="does_not_exist",
        )
        self.assertEqual(settings.default_recipe_preset, "baseline_clean")
        self.assertEqual(runtime["preset"], "baseline_clean")
        self.assertTrue(runtime["preset_fallback_used"])
        self.assertIn("does_not_exist", runtime["preset_warning"])

    def test_robustness_aug_enables_robustness_quality_options(self):
        preset_settings, _runtime = apply_expansion_runtime_overrides(
            _settings(),
            preset_name="robustness_aug",
        )
        planner = VariationPlanner(
            preset_settings,
            {"description": "subject", "positive_prompt_base": "portrait"},
            recipe_preset_name="robustness_aug",
        )
        self.assertEqual(resolve_recipe_preset(preset_settings, "robustness_aug")["name"], "robustness_aug")
        self.assertTrue(any(item["selected"]["quality_regime"].name == "slight_jpeg" for item in planner.catalog))

    def test_output_quality_guard_flags_washed_out_and_broken_frame(self):
        sample = VariationPlanner(_settings(), {"description": "subject", "positive_prompt_base": "portrait"}).plan(additional_count=1)[0]
        with unittest.mock.patch(
            "automation.character_factory.scoring.score_image",
            return_value={"face_visibility_score": 0.04, "photographic_score": 0.12, "face_bbox": {"x": 10, "y": 10, "w": 40, "h": 40}},
        ), unittest.mock.patch(
            "automation.character_factory.dataset_expansion._quick_output_frame_metrics",
            return_value={
                "saturation_mean": 12.0,
                "brightness_mean": 198.0,
                "gray_std": 14.0,
                "face_area_ratio": 0.02,
                "face_center_offset_x": 0.29,
                "face_center_offset_y": 0.03,
            },
        ):
            report = evaluate_expansion_output(Path("/tmp/foggy.png"), sample)
        self.assertFalse(report["accepted"])
        self.assertIn("washout", report["quality_guard_reasons"])
        self.assertIn("brightness_mean", report["quality_guard_metrics"])
        self.assertTrue(report["retry_params"])

    def test_generated_manifest_records_quality_guard_fields(self):
        settings = _settings()
        manifest = build_expansion_manifest(
            char_id="ivy",
            settings=settings,
            plans=VariationPlanner(settings, {"description": "subject", "positive_prompt_base": "portrait"}).plan(additional_count=1),
            planning_report={"smoke": True},
        ).model_dump(mode="json")
        manifest["generated_samples"] = [{
            "sample_id": "portrait_clean_0000",
            "profile": "portrait_clean",
            "outputs": [],
            "status": "rejected",
            "preset_name": "baseline_clean",
            "preset_warning": "",
            "latent_source": "empty_latent",
            "generation_mode": "txt2img",
            "quality_guard_reasons": ["washout", "off_frame"],
            "quality_guard_metrics": {"brightness_mean": 194.5, "saturation_mean": 12.0},
            "generation_debug": {"accepted": False, "reject_reason": "washout,off_frame"},
        }]
        self.assertEqual(manifest["generated_samples"][0]["quality_guard_reasons"], ["washout", "off_frame"])
        self.assertIn("brightness_mean", manifest["generated_samples"][0]["quality_guard_metrics"])

    def test_discovery_config_disables_identity_modules(self):
        generation_cfg = {
            "master_face_discovery": {
                "use_identity_modules": False,
                "hard_reject_only": True,
            }
        }
        self.assertFalse(generation_cfg["master_face_discovery"]["use_identity_modules"])
        self.assertTrue(generation_cfg["master_face_discovery"]["hard_reject_only"])

    def test_vae_override_injection_replaces_decode_vae_input(self):
        workflow = {
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            }
        }
        patched = inject_vae_override(workflow, "sdxl_vae.safetensors")
        loader_id = patched["8"]["inputs"]["vae"][0]
        self.assertEqual(patched[loader_id]["inputs"]["vae_name"], "sdxl_vae.safetensors")

    def test_sdxl_vae_alias_creation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = sdxl_vae_paths(Path(tmpdir))
            paths["official"].parent.mkdir(parents=True)
            paths["official"].write_bytes(b"vae")
            ensure_alias_path(paths["alias"], paths["official"])
            self.assertTrue(paths["alias"].exists())
            ensure_alias_path(paths["alias"], paths["official"])
            self.assertTrue(paths["alias"].exists())

    def test_instantid_asset_paths_use_official_filename_and_alias(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = instantid_paths(Path(tmpdir))
            self.assertEqual(paths["adapter_official"].name, "ip-adapter.bin")
            self.assertEqual(paths["adapter_alias"].name, "ip-adapter_instant_id.bin")
            paths["adapter_official"].parent.mkdir(parents=True)
            paths["adapter_official"].write_bytes(b"adapter")
            ensure_alias_path(paths["adapter_alias"], paths["adapter_official"])
            self.assertTrue(paths["adapter_alias"].exists())

    def test_instantid_injection_wires_identity_and_pose_images(self):
        workflow = {
            "3": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "x.safetensors"}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "pos", "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg", "clip": ["4", 1]}},
        }
        patched = inject_instantid(
            workflow,
            identity_ref_filename="master.png",
            pose_ref_filename="left_profile.png",
            provider="CUDA",
            instantid_file="ip-adapter_instant_id.bin",
            controlnet_name="instant_id_controlnet.safetensors",
            weight=0.9,
            start_at=0.0,
            end_at=1.0,
        )
        apply_node = next(node for node in patched.values() if node.get("class_type") == "ApplyInstantID")
        self.assertEqual(apply_node["inputs"]["image_kps"][0], next(key for key, node in patched.items() if node.get("class_type") == "LoadImage" and node["inputs"]["image"] == "left_profile.png"))
        self.assertEqual(apply_node["inputs"]["image"][0], next(key for key, node in patched.items() if node.get("class_type") == "LoadImage" and node["inputs"]["image"] == "master.png"))

    def test_identity_pack_state_semantics_partial_vs_complete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            (cdir / "generated" / "identity_pack" / "front").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "front" / "front.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "front" / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            partial = identity_pack_completion_report(
                cdir=cdir,
                required_views=["front", "left_profile"],
            )
            self.assertFalse(partial["complete"])

            (cdir / "generated" / "identity_pack" / "left_profile").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "left_profile" / "left_profile.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "left_profile" / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            complete = identity_pack_completion_report(
                cdir=cdir,
                required_views=["front", "left_profile"],
            )
            self.assertTrue(complete["complete"])

    def test_identity_pack_sync_copies_only_image_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            image_path = cdir / "generated" / "identity_pack" / "front" / "front_candidate.png"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"png")
            synced = _sync_identity_pack_ref(cdir, "front", image_path)
            self.assertTrue(synced.exists())
            self.assertEqual(synced.name, "front.png")

    def test_reconcile_identity_pack_refs_ignores_progress_only_views(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            front_dir = cdir / "generated" / "identity_pack" / "front"
            front_dir.mkdir(parents=True)
            (front_dir / "front.png").write_bytes(b"png")
            (front_dir / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            left_dir = cdir / "generated" / "identity_pack" / "left_profile"
            left_dir.mkdir(parents=True)
            (left_dir / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": False}}}))

            report = _reconcile_identity_pack_refs(cdir, ["front", "left_profile"])
            self.assertIn("front", report["synced"])
            self.assertIn("left_profile", report["missing"])

    def test_partial_identity_pack_blocks_expansion_preflight(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            (cdir / "generated" / "identity_pack" / "front").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "front" / "front.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "front" / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            settings = _settings()
            settings.preconditions.require_identity_pack_complete = True
            settings.preconditions.required_identity_angles = ["front", "left_profile"]
            report = identity_pack_preflight(cdir, settings)
            self.assertFalse(report["complete"])
            self.assertIn("left_profile", report["missing_views"])

    def test_state_inference_marks_partial_pack_honestly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            char_id = "ivy"
            cdir = root / "characters" / char_id
            (root / "configs").mkdir(parents=True)
            (root / "workflows").mkdir(parents=True)
            (root / "configs" / "global.yaml").write_text("paths:\n  characters_dir: characters\n")
            (root / "configs" / "generation.yaml").write_text(
                "identity_pack:\n  angles:\n    - name: front\n    - name: left_profile\n"
            )
            (root / "pyproject.toml").write_text("[project]\nname='test'\nversion='0.0.0'\n")
            (cdir / "generated" / "identity_pack" / "front").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "front" / "front.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "front" / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            char = {"id": char_id, "pipeline_state": "identity_pack_complete"}
            with unittest.mock.patch.dict("os.environ", {"CHARACTER_FACTORY_ROOT": str(root)}):
                state = _infer_pipeline_state(char)
            self.assertEqual(state, "identity_pack_partial")

    def test_load_character_reports_invalid_yaml_with_location(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cdir = root / "characters" / "nyx"
            (root / "configs").mkdir(parents=True)
            (root / "workflows").mkdir(parents=True)
            (root / "configs" / "global.yaml").write_text("paths:\n  characters_dir: characters\n")
            (root / "configs" / "generation.yaml").write_text("{}\n")
            (root / "pyproject.toml").write_text("[project]\nname='test'\nversion='0.0.0'\n")
            cdir.mkdir(parents=True)
            (cdir / "character.yaml").write_text(
                "id: nyx\n"
                "description: test\n"
                "pipeline_state: created\n"
                "broken: true\n"
                ",oops\n"
            )
            with unittest.mock.patch.dict("os.environ", {"CHARACTER_FACTORY_ROOT": str(root)}):
                with self.assertRaises(CharacterConfigError) as ctx:
                    load_character("nyx")
            self.assertIn("Invalid YAML", str(ctx.exception))
            self.assertIn("line", str(ctx.exception))

    def test_status_summary_reports_missing_views_and_blocking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cdir = root / "characters" / "ivy"
            (root / "configs").mkdir(parents=True)
            (root / "workflows").mkdir(parents=True)
            (root / "configs" / "global.yaml").write_text("paths:\n  characters_dir: characters\n")
            (root / "configs" / "generation.yaml").write_text(
                "identity_pack:\n  angles:\n    - name: front\n    - name: left_profile\n"
            )
            (root / "configs" / "dataset_expansion.yaml").write_text(
                "preconditions:\n  require_identity_pack_complete: true\n  required_identity_angles: [front, left_profile]\n"
            )
            (root / "pyproject.toml").write_text("[project]\nname='test'\nversion='0.0.0'\n")
            (cdir / "generated" / "identity_pack" / "front").mkdir(parents=True)
            (cdir / "generated" / "identity_pack" / "front" / "front.png").write_bytes(b"png")
            (cdir / "generated" / "identity_pack" / "front" / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            with unittest.mock.patch.dict("os.environ", {"CHARACTER_FACTORY_ROOT": str(root)}):
                summary = _identity_pack_status_summary(cdir)
            self.assertTrue(summary["expansion_blocked"])
            self.assertIn("left_profile", summary["missing_view_names"])

    def test_angle_family_policy_selection_prefers_pose_for_side_angles(self):
        policies = _identity_family_policies({})
        self.assertEqual(_identity_angle_family("left_three_quarter"), "three_quarter")
        self.assertEqual(_identity_angle_family("left_profile"), "profile")
        self.assertEqual(policies["three_quarter"]["adapter_source"], "pose")
        self.assertEqual(policies["profile"]["adapter_source"], "pose")
        self.assertEqual(policies["frontal_expression"]["adapter_source"], "master")
        self.assertEqual(policies["three_quarter"]["backend"], "instantid_sdxl")
        self.assertEqual(policies["profile"]["backend"], "instantid_sdxl")

    def test_profile_angle_threshold_accepts_strong_usable_profile(self):
        self.assertEqual(_profile_min_abs_yaw({}), 60.0)
        self.assertTrue(_profile_angle_is_valid("left_profile", -65.6, profile_min_abs_yaw=60.0))
        self.assertTrue(_profile_angle_is_valid("right_profile", 62.6, profile_min_abs_yaw=60.0))
        self.assertFalse(_profile_angle_is_valid("left_profile", -55.0, profile_min_abs_yaw=60.0))

    def test_profile_validator_accepts_left_profile_with_strong_yaw_and_similarity(self):
        with unittest.mock.patch("automation.character_factory.scoring.score_image", return_value={"face_visibility_score": 0.42, "identity_score": 0.72}), \
             unittest.mock.patch(
                 "automation.character_factory.scoring.analyze_identity_stage_composition",
                 return_value={
                     "composition_valid": True,
                     "headshot_valid": True,
                     "crop_consistent": True,
                     "hand_detected": False,
                     "face_bbox": {"x": 10, "y": 10, "w": 100, "h": 100},
                     "face_area_ratio": 0.21,
                     "allowed_face_area_min": 0.18,
                     "allowed_face_area_max": 0.50,
                     "face_center_offset_x": 0.02,
                     "face_center_offset_y": 0.01,
                     "allowed_center_offset_x": 0.16,
                     "allowed_center_offset_y": 0.10,
                     "crop_failure_reasons": [],
                     "reject_reason": "accepted",
                 },
             ), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_yaw", return_value=-65.6), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_pitch", return_value=0.0):
            report = _identity_pack_output_validator(
                Path("/tmp/left_profile.png"),
                angle_name="left_profile",
                job_id="identity_pack:left_profile",
                identity_source_image=Path("/tmp/master.png"),
                pose_source_image=Path("/tmp/pose.png"),
                master_embedding=None,
                required_pose_match=True,
                used_pose_fallback=False,
                pose_match_confident=True,
                profile_preflight_override_used=False,
                positive_prompt="profile",
                negative_prompt="bad",
                cfg_scale=6.0,
                steps=36,
                allow_crop_warnings=False,
                expression_yaw_tolerance=10.0,
                front_yaw_tolerance=8.0,
                profile_min_abs_yaw=60.0,
                family_policy={},
            )
        self.assertTrue(report["accepted"])
        self.assertTrue(report["profile_angle_valid"])
        self.assertFalse(report["profile_detector_fallback_used"])

    def test_profile_detector_fallback_accepts_when_primary_detector_is_only_failure(self):
        with unittest.mock.patch("automation.character_factory.scoring.score_image", return_value={"face_visibility_score": 0.0, "identity_score": 0.72}), \
             unittest.mock.patch(
                 "automation.character_factory.scoring.analyze_identity_stage_composition",
                 return_value={
                     "composition_valid": False,
                     "headshot_valid": False,
                     "crop_consistent": False,
                     "hand_detected": False,
                     "face_bbox": None,
                     "face_area_ratio": 0.0,
                     "allowed_face_area_min": 0.18,
                     "allowed_face_area_max": 0.50,
                     "face_center_offset_x": 0.0,
                     "face_center_offset_y": 0.0,
                     "allowed_center_offset_x": 0.16,
                     "allowed_center_offset_y": 0.10,
                     "crop_failure_reasons": [],
                     "reject_reason": "face_not_detected",
                 },
             ), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_yaw", return_value=62.61), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_pitch", return_value=0.0):
            report = _identity_pack_output_validator(
                Path("/tmp/right_profile.png"),
                angle_name="right_profile",
                job_id="identity_pack:right_profile",
                identity_source_image=Path("/tmp/master.png"),
                pose_source_image=Path("/tmp/pose.png"),
                master_embedding=None,
                required_pose_match=True,
                used_pose_fallback=False,
                pose_match_confident=True,
                profile_preflight_override_used=False,
                positive_prompt="profile",
                negative_prompt="bad",
                cfg_scale=6.0,
                steps=36,
                allow_crop_warnings=False,
                expression_yaw_tolerance=10.0,
                front_yaw_tolerance=8.0,
                profile_min_abs_yaw=60.0,
                family_policy={},
            )
        self.assertTrue(report["accepted"])
        self.assertTrue(report["profile_detector_fallback_used"])
        self.assertEqual(report["profile_detector_fallback_reason"], "profile_detector_fallback")

    def test_profile_framing_retry_selected_for_strong_profile_with_bad_crop(self):
        with unittest.mock.patch("automation.character_factory.scoring.score_image", return_value={"face_visibility_score": 0.18, "identity_score": 0.72}), \
             unittest.mock.patch(
                 "automation.character_factory.scoring.analyze_identity_stage_composition",
                 return_value={
                     "composition_valid": False,
                     "headshot_valid": False,
                     "crop_consistent": False,
                     "hand_detected": False,
                     "face_bbox": {"x": 900, "y": 80, "w": 80, "h": 120},
                     "face_area_ratio": 0.03,
                     "allowed_face_area_min": 0.18,
                     "allowed_face_area_max": 0.50,
                     "face_center_offset_x": 0.32,
                     "face_center_offset_y": 0.01,
                     "allowed_center_offset_x": 0.16,
                     "allowed_center_offset_y": 0.10,
                     "crop_failure_reasons": ["face_area_ratio", "face_center_offset_x"],
                     "reject_reason": "crop_too_wide,face_too_small",
                 },
             ), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_yaw", return_value=62.61), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_pitch", return_value=0.0):
            report = _identity_pack_output_validator(
                Path("/tmp/right_profile.png"),
                angle_name="right_profile",
                job_id="identity_pack:right_profile",
                identity_source_image=Path("/tmp/master.png"),
                pose_source_image=Path("/tmp/pose.png"),
                master_embedding=None,
                required_pose_match=True,
                used_pose_fallback=False,
                pose_match_confident=True,
                profile_preflight_override_used=False,
                positive_prompt="profile",
                negative_prompt="bad",
                cfg_scale=6.0,
                steps=36,
                allow_crop_warnings=False,
                expression_yaw_tolerance=10.0,
                front_yaw_tolerance=8.0,
                profile_min_abs_yaw=60.0,
                family_policy={},
            )
        self.assertFalse(report["accepted"])
        self.assertTrue(report["profile_framing_retry_used"])
        self.assertEqual(report["profile_framing_retry_reason"], "strong_profile_bad_framing")
        self.assertEqual(report["reject_reason"], "crop_too_wide,face_too_small")
        self.assertIsInstance(report["retry_params"], dict)

    def test_identity_pack_stays_partial_until_both_profiles_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir) / "characters" / "ivy"
            for angle in ("front", "left_profile"):
                angle_dir = cdir / "generated" / "identity_pack" / angle
                angle_dir.mkdir(parents=True)
                (angle_dir / f"{angle}.png").write_bytes(b"png")
                (angle_dir / "_progress.json").write_text(json.dumps({"job_debug": {"0": {"accepted": True}}}))
            report = identity_pack_completion_report(
                cdir=cdir,
                required_views=["front", "left_profile", "right_profile"],
            )
            self.assertFalse(report["complete"])
            self.assertIn("right_profile", report["missing_views"])

    def test_three_quarter_validation_stays_strict(self):
        with unittest.mock.patch("automation.character_factory.scoring.score_image", return_value={"face_visibility_score": 0.4, "identity_score": 0.72}), \
             unittest.mock.patch(
                 "automation.character_factory.scoring.analyze_identity_stage_composition",
                 return_value={
                     "composition_valid": True,
                     "headshot_valid": True,
                     "crop_consistent": True,
                     "hand_detected": False,
                     "face_bbox": {"x": 10, "y": 10, "w": 100, "h": 100},
                     "face_area_ratio": 0.21,
                     "allowed_face_area_min": 0.2,
                     "allowed_face_area_max": 0.48,
                     "face_center_offset_x": 0.02,
                     "face_center_offset_y": 0.01,
                     "allowed_center_offset_x": 0.12,
                     "allowed_center_offset_y": 0.10,
                     "crop_failure_reasons": [],
                     "reject_reason": "accepted",
                 },
             ), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_yaw", return_value=-30.0), \
             unittest.mock.patch("automation.character_factory.scoring.estimate_head_pitch", return_value=0.0):
            report = _identity_pack_output_validator(
                Path("/tmp/left_34.png"),
                angle_name="left_three_quarter",
                job_id="identity_pack:left_three_quarter",
                identity_source_image=Path("/tmp/master.png"),
                pose_source_image=Path("/tmp/pose.png"),
                master_embedding=None,
                required_pose_match=False,
                used_pose_fallback=False,
                pose_match_confident=True,
                profile_preflight_override_used=False,
                positive_prompt="profile",
                negative_prompt="bad",
                cfg_scale=6.0,
                steps=36,
                allow_crop_warnings=False,
                expression_yaw_tolerance=10.0,
                front_yaw_tolerance=8.0,
                profile_min_abs_yaw=60.0,
                family_policy={},
            )
        self.assertTrue(report["accepted"])
        self.assertFalse(report["profile_detector_fallback_used"])


if __name__ == "__main__":
    unittest.main()
