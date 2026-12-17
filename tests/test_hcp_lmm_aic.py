"""HCP likelihood comparison accounting, cohort guards, and plotting."""

from __future__ import annotations

import json
import io
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from series_models.hcp_aic import compare_hcp_models, save_hcp_aic_plots, unavailable_hcp_comparisons
from series_models.cohort import cohort_sha256
from series_models.model_spec import get_model_spec


def clinical_cohort() -> pd.DataFrame:
    return pd.DataFrame({
        "person_id": [f"subject_{index // 2}" for index in range(12)],
        "series_num": [1, 2] * 6,
        "cgi_change": np.arange(12) % 4,
        "cgi_start": 3 + np.arange(12) % 5,
        "ef_sf": 400 + np.arange(12) * 20,
        "age": 20 + np.arange(12) * 3,
        "sex": ["F", "F", "M", "M"] * 3,
    })


def fit_status(sex_effect: str, *, null: bool = False, likelihood: float = -18, data=None, **options) -> dict:
    cohort = clinical_cohort().assign(E=np.sin(np.arange(12))) if data is None else data
    spec = get_model_spec(sex_effect, null=null, sex_levels=["F", "M"], model_variant="baseline_dose", data=cohort, **options)
    return {
        **{name: spec[name] for name in (
            "model_id", "fixed_formula", "sex_effect_choice", "sex_effect", "fit_backend", "model_variant",
            "n_parameters", "n_fixed_effects",
            "link_function", "distribution_family", "estimation_convention", "coefficient_scale", "backend_version",
            "include_baseline", "include_ef_interaction", "age_sex_interaction",
        )},
        "formula": spec["fixed_formula"], "fit_method": "ML", "reml": False,
        "n_observations": len(cohort), "n_people": cohort.person_id.nunique(),
        "n_age_values": cohort.age.nunique(), "n_sex_levels": cohort.sex.nunique(),
        "converged": True, "status": "ok", "error": "", "warnings": "",
        "log_likelihood": likelihood, "aic": -2 * likelihood + 2 * spec["n_parameters"],
        "bic": -2 * likelihood + np.log(len(cohort)) * spec["n_parameters"],
        "residual_variance": 1.0, "sex_variance": 0.2 if sex_effect == "random" else None,
        "sex_variance_boundary": False, "any_variance_boundary": False,
        "random_effects_covariance_singular": False, "boundary_tolerance": 1e-8,
        **({"likelihood_valid": True} if spec["link_function"] == "log" else {}),
    }


def candidates(sex_effect: str, **options) -> pd.DataFrame:
    config = {"asf": "anat", "dataset_root": "all_datasets", "model_type_dir": "skin_double",
              "step": "step_2", "threshold": "95", "field_name": "magnE_mean"}
    return pd.DataFrame([
        {**config, "feature_id": "lh.V1", **fit_status(sex_effect, likelihood=-15, **options)},
        {**config, "feature_id": "rh.V1", **fit_status(sex_effect, likelihood=-17, **options)},
    ])


class TestHCPAIC(unittest.TestCase):
    def compare(self, sex_effect="fixed", features=None, null=None, cohort=None, feature_data=None,
                full_spec=None, null_spec=None, cohort_columns=None, cohort_options=None, **options):
        return compare_hcp_models(
            candidates(sex_effect, **options) if features is None else features,
            fit_status(sex_effect, null=True, likelihood=-20, **options) if null is None else null,
            sex_effect=sex_effect, cohort=clinical_cohort() if cohort is None else cohort,
            feature_data=feature_data, full_spec=full_spec, null_spec=null_spec, cohort_columns=cohort_columns,
            cohort_options=cohort_options, **options,
        )

    def test_shared_union_cohort_hash_is_independent_of_mode_formula_terms(self):
        data = clinical_cohort().assign(E=np.sin(np.arange(12)), site=["north", "south"] * 6,
                                        pulse_width_ms=np.linspace(.2, 1., 12))
        shared = {"model_variant": "baseline_dose", "include_baseline": True,
                  "extra_columns": ["site", "pulse_width_ms"]}
        digest = cohort_sha256(data, **shared)
        options = {"formula": "cgi_change ~ E + age", "null_formula": "cgi_change ~ age"}
        features = candidates("random", data=data, **options).assign(cohort_sha256=digest)
        null = {**fit_status("random", null=True, data=data, **options), "cohort_sha256": digest}
        table = self.compare("random", features=features, null=null, cohort=data,
                             feature_data=lambda _: data, cohort_options=shared, **options)
        self.assertTrue(table.cohort_sha256.eq(digest).all())
        self.assertTrue(table.include_baseline.eq(False).all())
        self.assertTrue(table.loc[~table.is_null, "n_fixed_effects"].eq(3).all())
        self.assertTrue(table.loc[table.is_null, "n_fixed_effects"].eq(2).all())
        with self.assertRaisesRegex(ValueError, "cohort_sha256"):
            self.compare("random", features=features, null=null, cohort=data,
                         feature_data=lambda _: data, **options)

    def test_reference_identity_must_match_without_relabeling_legacy_nulls(self):
        features = candidates("fixed").assign(null_reference_id="ref_expected")
        null = {**fit_status("fixed", null=True, likelihood=-20), "null_reference_id": "ref_other"}
        with self.assertRaisesRegex(ValueError, "null_reference_id differ"):
            self.compare(features=features, null=null)
        null["null_reference_id"] = "ref_expected"
        table = self.compare(features=features, null=null)
        self.assertTrue(table.null_reference_id.eq("ref_expected").all())
        features.loc[1, "null_reference_id"] = "ref_other"
        with self.assertRaisesRegex(ValueError, "null_reference_id differ"):
            self.compare(features=features, null=null)
        with self.assertRaisesRegex(ValueError, "null_reference_id differ"):
            self.compare(features=candidates("fixed"), null=null)
        # Existing statuses with no reference IDs retain the original path.
        self.assertEqual(len(self.compare()), 3)

    def test_unavailable_reference_identity_cannot_be_overwritten(self):
        digest = cohort_sha256(clinical_cohort(), model_variant="baseline_dose")
        features = candidates("fixed").assign(cohort_sha256=digest, null_reference_id="ref_expected")
        null = {**fit_status("fixed", null=True), "null_reference_id": "ref_other"}
        with self.assertRaisesRegex(ValueError, "null_reference_id differ"):
            unavailable_hcp_comparisons(features, null, sex_effect="fixed", reason="unavailable",
                                        cohort_digest=digest, n_observations=12)
        null["null_reference_id"] = "ref_expected"
        table = unavailable_hcp_comparisons(features, null, sex_effect="fixed", reason="unavailable",
                                            cohort_digest=digest, n_observations=12)
        self.assertTrue(table.null_reference_id.eq("ref_expected").all())

    def test_parameter_counts_deltas_weights_and_configuration_null_references(self):
        for choice in ("fixed", "random"):
            with self.subTest(sex_effect=choice):
                features = candidates(choice)
                other = features.assign(model_type_dir="skin_single", step="step_0")
                table = self.compare(choice, features=pd.concat([features, other], ignore_index=True))
                self.assertEqual(table.is_null.sum(), 2)
                self.assertTrue(table.loc[table.is_null, "n_parameters"].eq(6).all())
                self.assertTrue(table.loc[~table.is_null, "n_parameters"].eq(8).all())
                for _, group in table.groupby(["model_type_dir", "step"]):
                    self.assertAlmostEqual(group.aic_weight.sum(), 1)
                    rows = group.set_index("feature_id")
                    self.assertEqual(rows.loc["lh.V1", "delta_aic_vs_null"], -6)
                    self.assertEqual(rows.loc["rh.V1", "delta_aic_vs_null"], -2)
                    self.assertEqual(rows.loc["null", "delta_aic_vs_null"], 0)
                    self.assertEqual(rows.loc["lh.V1", "delta_aic"], 0)
                    self.assertEqual(rows.loc["lh.V1", "aic_rank_within_configuration"], 1)
                    self.assertEqual(rows.loc["null", "aic_rank_within_configuration"], 3)

    def test_log_link_requires_matching_null_and_verified_likelihood(self):
        for choice in ("fixed", "random"):
            with self.subTest(sex_effect=choice):
                rows = self.compare(choice, link_function="log")
                self.assertTrue(rows.aic_eligible.all())
                self.assertTrue(rows.link_function.eq("log").all())
                self.assertTrue(rows.coefficient_scale.eq("log_mean_cgi_change").all())
                features = candidates(choice, link_function="log")
                features.loc[0, "likelihood_valid"] = False
                failed = self.compare(choice, features=features, link_function="log").set_index("feature_id").loc["lh.V1"]
                self.assertFalse(failed.aic_eligible)
                self.assertIn("likelihood_invalid", json.loads(failed.ineligible_reasons))
                with self.assertRaisesRegex(ValueError, "model_id|fit_backend|link_function"):
                    self.compare(choice, null=fit_status(choice, null=True), link_function="log")

    def test_log_link_metadata_conflicts_and_omissions_fail(self):
        for column, value in (("link_function", "identity"), ("distribution_family", "gamma"),
                              ("estimation_convention", "posterior"), ("coefficient_scale", "cgi_change")):
            features = candidates("fixed", link_function="log")
            features.loc[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                self.compare(features=features, link_function="log")
        with self.assertRaisesRegex(ValueError, "missing backend_version"):
            self.compare(features=candidates("fixed", link_function="log").drop(columns="backend_version"),
                         link_function="log")

    def test_wald_rejection_preserves_eligible_likelihood_with_caveat(self):
        features = candidates("random")
        features.loc[0, ["status", "error", "warnings"]] = ["failed", "Invalid Hessian", "Hessian warning"]
        features.loc[0, ["sex_variance", "sex_variance_boundary"]] = [0.0, True]
        row = self.compare("random", features=features).set_index("feature_id").loc["lh.V1"]
        self.assertTrue(row.aic_eligible)
        self.assertTrue(row.aic_provisional)
        self.assertEqual(json.loads(row.ineligible_reasons), [])
        self.assertIn("wald_inference_unavailable", json.loads(row.caveats))
        self.assertIn("variance_boundary", json.loads(row.caveats))
        self.assertEqual(row.error, "Invalid Hessian")
        self.assertTrue(np.isfinite(row.aic_weight))

    def test_separate_dataset_configurations_retain_independent_rankings(self):
        features = candidates("fixed").assign(dataset_root="org")
        other = features.assign(dataset_root="spec")
        table = self.compare(features=pd.concat([features, other], ignore_index=True))
        self.assertEqual(set(table.dataset_root), {"org", "spec"})
        for _, group in table.groupby("dataset_root"):
            self.assertEqual(group.is_null.sum(), 1)
            self.assertAlmostEqual(group.aic_weight.sum(), 1)
            self.assertEqual(group.set_index("feature_id").loc["lh.V1", "aic_rank_within_configuration"], 1)

    def test_csv_reloaded_random_metadata_and_design_failures_are_retained(self):
        fixed = candidates("fixed")
        random = candidates("random").drop(columns="fixed_formula")
        # The finalizer reloads statuses and combines both sex modes before
        # selecting the requested mode, leaving fixed-only metadata as NaN.
        combined = pd.read_csv(io.StringIO(pd.concat([fixed, random], ignore_index=True).to_csv(index=False)))
        rows = self.compare("random", features=combined.loc[combined.sex_effect_choice.eq("random")])
        self.assertTrue(rows.aic_eligible.all())
        self.assertTrue(rows.loc[~rows.is_null, "caveats"].map(lambda value: "fit_warnings" not in json.loads(value)).all())
        failures = candidates("fixed")
        failures.loc[0, "converged"] = False
        failures.loc[0, "status"] = "failed"
        failures.loc[0, "error"] = "Rank-deficient fixed-effect design"
        for column in ("log_likelihood", "aic", "bic", "residual_variance", "n_parameters", "n_fixed_effects"):
            failures[column] = failures[column].astype(float)
            failures.loc[0, column] = np.nan
        failures = pd.read_csv(io.StringIO(failures.to_csv(index=False)))
        failed = self.compare(features=failures).set_index("feature_id").loc["lh.V1"]
        self.assertFalse(failed.aic_eligible)
        self.assertIn("not_converged", json.loads(failed.ineligible_reasons))
        self.assertIn("nonfinite_log_likelihood", json.loads(failed.ineligible_reasons))
        self.assertTrue(np.isnan(failed.aic_weight))

    def test_nonconvergence_and_inferior_nested_likelihood_are_retained_but_excluded(self):
        features = candidates("fixed")
        features.loc[0, "converged"] = False
        features.loc[1, ["log_likelihood", "aic", "bic"]] = [
            -21, 42 + 16, 42 + np.log(12) * 8,
        ]
        rows = self.compare(features=features).set_index("feature_id")
        self.assertIn("not_converged", json.loads(rows.loc["lh.V1", "ineligible_reasons"]))
        self.assertIn("log_likelihood_below_nested_null", json.loads(rows.loc["rh.V1", "ineligible_reasons"]))
        self.assertTrue(rows.loc[["lh.V1", "rh.V1"], "aic_weight"].isna().all())
        self.assertEqual(rows.loc["null", "aic_weight"], 1)

    def test_null_ineligible_makes_comparison_unavailable_without_losing_feature_status(self):
        null = fit_status("fixed", null=True, likelihood=-20)
        null["converged"] = False
        rows = self.compare(null=null)
        self.assertTrue(rows.loc[~rows.is_null, "aic_eligible"].all())
        self.assertFalse(rows.aic_comparison_available.any())
        self.assertTrue(rows.aic_weight.isna().all())
        self.assertTrue(rows.delta_aic_vs_null.isna().all())
        self.assertTrue(rows.loc[~rows.is_null, "caveats"].map(lambda value: "null_model_ineligible" in json.loads(value)).all())
        for column in ("log_likelihood", "aic", "bic", "residual_variance", "n_parameters", "n_fixed_effects"):
            null[column] = None
        rows = self.compare(null=null)
        self.assertFalse(rows.aic_comparison_available.any())
        self.assertIn("nonfinite_aic", json.loads(rows.loc[rows.is_null].iloc[0].ineligible_reasons))

    def test_mismatched_sex_mode_ml_parameter_counts_and_cohort_validation(self):
        with self.assertRaisesRegex(ValueError, "model specification"):
            self.compare(features=candidates("random"))
        null = fit_status("fixed", null=True, likelihood=-20)
        null["reml"] = True
        self.assertIn("ml_required", json.loads(self.compare(null=null).loc[lambda frame: frame.is_null].iloc[0].ineligible_reasons))
        features = candidates("fixed")
        features.loc[0, "n_parameters"] = 7
        row = self.compare(features=features).set_index("feature_id").loc["lh.V1"]
        self.assertIn("parameter_count_mismatch", json.loads(row.ineligible_reasons))
        for column in ("cgi_start", "ef_sf"):
            with self.subTest(missing=column), self.assertRaises(ValueError):
                self.compare(cohort=clinical_cohort().drop(columns=column))
        bad = clinical_cohort().astype({"ef_sf": float})
        bad.loc[0, "ef_sf"] = np.inf
        with self.assertRaises(ValueError):
            self.compare(cohort=bad)
        features = candidates("fixed")
        features.loc[0, "n_observations"] = 11
        with self.assertRaisesRegex(ValueError, "cohort"):
            self.compare(features=features)

    def test_plot_smoke_for_valid_and_unavailable_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_hcp_aic_plots(self.compare(), Path(directory) / "valid", sex_effect="fixed")
            self.assertEqual(len(paths), 1)
            self.assertTrue(Path(paths[0]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            null = fit_status("fixed", null=True, likelihood=-20)
            null["converged"] = False
            paths = save_hcp_aic_plots(self.compare(null=null), Path(directory) / "unavailable", sex_effect="fixed")
            self.assertEqual(len(paths), 1)
            self.assertGreater(Path(paths[0]).stat().st_size, 1000)

    def test_formula_controls_determine_counts_and_eligibility_for_all_fixed_choices(self):
        for baseline, ef_interaction, age_sex in product((False, True), repeat=3):
            options = {"include_baseline": baseline, "include_ef_interaction": ef_interaction,
                       "age_sex_interaction": age_sex}
            with self.subTest(**options):
                table = self.compare(**options)
                expected_full = 6 + int(baseline) + int(ef_interaction) + int(age_sex)
                expected_null = 5 + int(baseline) + int(age_sex)
                self.assertTrue(table.loc[~table.is_null, "n_parameters"].eq(expected_full).all())
                self.assertTrue(table.loc[table.is_null, "n_parameters"].eq(expected_null).all())
                self.assertTrue(table.aic_eligible.all())
                for name, expected in options.items():
                    self.assertTrue(table[name].eq(expected).all())
                full_formula = table.loc[~table.is_null, "formula"].iloc[0]
                null_formula = table.loc[table.is_null, "formula"].iloc[0]
                self.assertEqual("cgi_start" in full_formula, baseline)
                self.assertEqual("cgi_start" in null_formula, baseline)
                self.assertEqual("E:ef_sf" in full_formula, ef_interaction)
                self.assertEqual("age:C(sex)" in full_formula, age_sex)
                self.assertEqual("age:C(sex)" in null_formula, age_sex)
                self.assertAlmostEqual(table.aic_weight.sum(), 1)

    def test_random_formula_controls_use_dynamic_parameter_counts(self):
        for baseline, interaction, age_sex in product((False, True), repeat=3):
            options = {"include_baseline": baseline, "include_ef_interaction": interaction,
                       "age_sex_interaction": age_sex}
            with self.subTest(**options):
                table = self.compare("random", **options)
                self.assertTrue(table.loc[~table.is_null, "n_parameters"].eq(6 + int(baseline) + int(interaction) + 2 * int(age_sex)).all())
                self.assertTrue(table.loc[table.is_null, "n_parameters"].eq(5 + int(baseline) + 2 * int(age_sex)).all())
                self.assertTrue(table.aic_eligible.all())

    def test_baseline_off_uses_shared_null_without_requiring_baseline_values(self):
        options = {"include_baseline": False, "include_ef_interaction": False}
        cohort = clinical_cohort().drop(columns="cgi_start")
        digest = cohort_sha256(cohort, model_variant="baseline_dose", include_baseline=False)
        features = candidates("fixed", **options).assign(cohort_sha256=digest)
        second = features.assign(model_type_dir="skin_single", step="step_0")
        null = {**fit_status("fixed", null=True, likelihood=-20, **options), "cohort_sha256": digest}
        table = self.compare(features=pd.concat([features, second], ignore_index=True),
                             null=null, cohort=cohort, **options)
        self.assertEqual(table.is_null.sum(), 2)
        self.assertEqual(table.loc[table.is_null, "aic"].nunique(), 1)
        self.assertTrue(table.cohort_sha256.eq(digest).all())
        self.assertTrue(table.aic_comparison_available.all())

    def test_supplied_cohort_hash_must_match_actual_clinical_values(self):
        cohort = clinical_cohort()
        digest = cohort_sha256(cohort, model_variant="baseline_dose")
        features = candidates("fixed").assign(cohort_sha256=digest)
        null = {**fit_status("fixed", null=True, likelihood=-20), "cohort_sha256": digest}
        self.assertTrue(self.compare(features=features, null=null).cohort_sha256.eq(digest).all())
        changed = cohort.copy()
        changed.loc[0, "cgi_change"] += 1
        other_digest = cohort_sha256(changed, model_variant="baseline_dose")
        for bad_hash in (other_digest, None, ""):
            with self.subTest(location="null", hash=bad_hash), self.assertRaisesRegex(ValueError, "cohort_sha256"):
                self.compare(features=features, null={**null, "cohort_sha256": bad_hash})
            invalid = features.copy()
            invalid.loc[0, "cohort_sha256"] = bad_hash
            with self.subTest(location="feature", hash=bad_hash), self.assertRaisesRegex(ValueError, "cohort_sha256"):
                self.compare(features=invalid, null=null)

    def test_null_rows_preserve_configuration_and_cohort_provenance(self):
        digest = cohort_sha256(clinical_cohort(), model_variant="baseline_dose")
        features = candidates("fixed").assign(
            configuration_id="configuration_0001", cohort_id=digest[:16], cohort_sha256=digest,
            dataset_mode="pooled", source_dataset_roots='["org", "synthsr"]',
            source_dataset_counts='{"org": {"n_series": 6}, "synthsr": {"n_series": 6}}', n_series=12,
        )
        second = features.assign(configuration_id="configuration_0002", model_type_dir="skin_single")
        table = self.compare(features=pd.concat([features, second], ignore_index=True))
        self.assertEqual(set(table.loc[table.is_null, "configuration_id"]), {"configuration_0001", "configuration_0002"})
        for _, group in table.groupby("configuration_id"):
            self.assertEqual(group.is_null.sum(), 1)
            self.assertAlmostEqual(group.aic_weight.sum(), 1)
            for column in ("cohort_id", "cohort_sha256", "dataset_mode", "source_dataset_roots", "source_dataset_counts", "n_series"):
                self.assertEqual(group[column].nunique(dropna=False), 1)

    def test_nondefault_plot_options_match_the_comparison_specification(self):
        options = {"include_baseline": False, "include_ef_interaction": False, "age_sex_interaction": True}
        table = self.compare(**options)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_hcp_aic_plots(table, Path(directory) / "valid", sex_effect="fixed", **options)
            self.assertEqual(len(paths), 1)
            self.assertGreater(Path(paths[0]).stat().st_size, 1000)
            with self.assertRaisesRegex(ValueError, "specification"):
                save_hcp_aic_plots(table, Path(directory) / "mismatched", sex_effect="fixed")

    def test_custom_formulas_compile_exact_feature_specific_patsy_counts(self):
        options = {"formula": "cgi_change ~ 1 + C(E) + ef_sf",
                   "null_formula": "cgi_change ~ 1 + ef_sf"}
        cohort = clinical_cohort()
        data = {
            "lh.V1": cohort.assign(E=[1, 2] * 6),
            "rh.V1": cohort.assign(E=[1, 2, 3] * 4),
        }
        config = candidates("fixed").iloc[0][["asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name"]].to_dict()
        statuses = pd.DataFrame([
            {**config, "feature_id": label, **fit_status("fixed", likelihood=-15, data=frame, **options)}
            for label, frame in data.items()
        ])
        null = fit_status("fixed", null=True, likelihood=-20, data=cohort, **options)
        table = self.compare(features=statuses, null=null, cohort=cohort, feature_data=data.__getitem__, **options)
        rows = table.set_index("feature_id")
        self.assertEqual(rows.loc["lh.V1", "n_parameters"], 4)
        self.assertEqual(rows.loc["rh.V1", "n_parameters"], 5)
        self.assertEqual(rows.loc["null", "n_parameters"], 3)
        self.assertTrue(table.aic_eligible.all())
        self.assertAlmostEqual(table.aic_weight.sum(), 1)
        with self.assertRaisesRegex(ValueError, "feature_data|compiled"):
            self.compare(features=statuses, null=null, cohort=cohort, **options)

    def test_custom_cohort_columns_and_compiled_spec_fallback_are_verified(self):
        options = {"formula": "cgi_change ~ 1 + E + age * C(sex) + C(site)",
                   "null_formula": "cgi_change ~ 1 + age * C(sex) + C(site)"}
        cohort = clinical_cohort().assign(site=["A", "B", "C"] * 4)
        full_data = cohort.assign(E=np.sin(np.arange(len(cohort))))
        full_spec = get_model_spec("fixed", model_variant="baseline_dose", data=full_data, **options)
        null_spec = get_model_spec("fixed", null=True, model_variant="baseline_dose", data=cohort, **options)
        digest = cohort_sha256(cohort, model_variant="baseline_dose", include_baseline=False, extra_columns=["site"])
        config = candidates("fixed").iloc[0][["asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name"]].to_dict()
        features = pd.DataFrame([{**config, "feature_id": "lh.V1", "cohort_sha256": digest,
                                  **fit_status("fixed", likelihood=-15, data=full_data, **options)}])
        null = {**fit_status("fixed", null=True, likelihood=-20, data=cohort, **options), "cohort_sha256": digest}
        table = self.compare(features=features, null=null, cohort=cohort, full_spec=full_spec,
                             null_spec=null_spec, cohort_columns=["site"], **options)
        self.assertTrue(table.aic_eligible.all())
        self.assertTrue(table.cohort_sha256.eq(digest).all())
        self.assertEqual(table.loc[~table.is_null, "n_parameters"].iloc[0], full_spec["n_parameters"])
        incorrect = {**full_spec, "n_parameters": full_spec["n_parameters"] + 1}
        with self.assertRaisesRegex(ValueError, "parameter counts"):
            self.compare(features=features, null=null, cohort=cohort, full_spec=incorrect,
                         cohort_columns=["site"], **options)
        changed = full_data.copy()
        changed.loc[0, "site"] = "D"
        with self.assertRaisesRegex(ValueError, "feature_data.*cohort"):
            self.compare(features=features, null=null, cohort=cohort, cohort_columns=["site"],
                         feature_data=lambda _: changed, **options)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_hcp_aic_plots(table, directory, sex_effect="fixed", **options)
            self.assertEqual(len(paths), 1)

    def test_custom_nonnested_models_can_have_lower_full_likelihood(self):
        options = {"formula": "cgi_change ~ 1 + E + age",
                   "null_formula": "cgi_change ~ 1 + ef_sf + C(sex)"}
        cohort = clinical_cohort()
        data = cohort.assign(E=np.sin(np.arange(len(cohort))))
        config = candidates("fixed").iloc[0][["asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name"]].to_dict()
        features = pd.DataFrame([{**config, "feature_id": "lh.V1",
                                  **fit_status("fixed", likelihood=-20, data=data, **options)}])
        null = fit_status("fixed", null=True, likelihood=-10, data=cohort, **options)
        table = self.compare(features=features, null=null, cohort=cohort, feature_data=lambda _: data, **options)
        row = table.loc[~table.is_null].iloc[0]
        self.assertFalse(row.models_nested)
        self.assertTrue(row.aic_eligible)
        self.assertFalse(row.aic_provisional)
        self.assertGreater(row.delta_aic_vs_null, 0)
        self.assertEqual(json.loads(row.ineligible_reasons), [])

    def test_custom_failed_transform_is_exported_without_stopping_other_models(self):
        options = {"formula": "cgi_change ~ 1 + np.log(E) + age",
                   "null_formula": "cgi_change ~ 1 + age"}
        cohort = clinical_cohort()
        data = {"lh.V1": cohort.assign(E=np.arange(1, 13, dtype=float)),
                "rh.V1": cohort.assign(E=np.arange(12, dtype=float))}
        config = candidates("fixed").iloc[0][["asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name"]].to_dict()
        valid = fit_status("fixed", likelihood=-15, data=data["lh.V1"], **options)
        failed = {**valid, "status": "failed", "converged": False, "error": "Nonfinite formula design",
                  "n_parameters": None, "n_fixed_effects": None,
                  "log_likelihood": None, "aic": None, "bic": None}
        features = pd.DataFrame([{**config, "feature_id": "lh.V1", **valid},
                                 {**config, "feature_id": "rh.V1", **failed}])
        null = fit_status("fixed", null=True, likelihood=-20, data=cohort, **options)
        with np.errstate(divide="ignore"):
            table = self.compare(features=features, null=null, cohort=cohort, feature_data=data.__getitem__, **options)
        rows = table.set_index("feature_id")
        self.assertTrue(rows.loc["lh.V1", "aic_eligible"])
        self.assertFalse(rows.loc["rh.V1", "aic_eligible"])
        self.assertIn("formula_design_unavailable", json.loads(rows.loc["rh.V1", "ineligible_reasons"]))
        self.assertTrue(pd.isna(rows.loc["rh.V1", "n_parameters"]))
        self.assertAlmostEqual(table.aic_weight.sum(), 1)


if __name__ == "__main__":
    unittest.main()
