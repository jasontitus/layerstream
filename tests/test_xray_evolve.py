"""Adversarial unit & integration tests for `layerstream.xray_evolve` (`xray-evolve` overnight MAP-Elites grinder)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from layerstream.xray_evolve import (
    CandidateEvalResult,
    EvolutionaryXRayGrinder,
    PreOptimizationGateConfig,
    assert_local_or_lan_endpoint,
    build_multi_shape_c_evaluator,
    canonicalize_code_fingerprint,
    classify_strategy_family,
    extract_fenced_code,
    split_target_function_span,
    verify_five_pre_optimization_gates,
)


class TestXRayEvolve(unittest.TestCase):
    def test_zero_spend_local_endpoint_guard_and_mapped_ipv6(self) -> None:
        assert_local_or_lan_endpoint("http://127.0.0.1:8000/v1")
        assert_local_or_lan_endpoint("http://localhost:11434/v1")
        assert_local_or_lan_endpoint("http://192.168.71.52:50549/v1")
        assert_local_or_lan_endpoint("http://mac-studio.local:50547/v1")
        for blocked in (
            "https://api.openai.com/v1",
            "https://api.deepinfra.com/v1/openai",
            "http://.local:8000/v1",
            "http://[::ffff:8.8.8.8]:8000/v1",
        ):
            with self.assertRaises((PermissionError, ValueError), msg=blocked):
                assert_local_or_lan_endpoint(blocked)

    def test_five_pre_optimization_gates_and_speculative_zero_ulp(self) -> None:
        sub_amdahl = verify_five_pre_optimization_gates(
            PreOptimizationGateConfig(target_wall_ms=0.046, e2e_wall_ms=176.0, check_upstream_prs=False)
        )
        self.assertFalse(sub_amdahl.passed)
        self.assertTrue(any("Gate 2 failed" in r for r in sub_amdahl.rejection_reasons))

        # Invalid target > e2e must be rejected (never clamped to 100%)
        bad_timing = verify_five_pre_optimization_gates(
            PreOptimizationGateConfig(target_wall_ms=46.0, e2e_wall_ms=0.176, check_upstream_prs=False)
        )
        self.assertFalse(bad_timing.passed)

        dead_path = verify_five_pre_optimization_gates(
            PreOptimizationGateConfig(live_dispatches=0, target_wall_ms=15.0, e2e_wall_ms=100.0, check_upstream_prs=False)
        )
        self.assertFalse(dead_path.passed)

        # allow_nonzero_ulp under speculative/looped decoding must fail Gate 4
        spec_conflict = verify_five_pre_optimization_gates(
            PreOptimizationGateConfig(
                target_wall_ms=18.0,
                e2e_wall_ms=100.0,
                speculative_or_looped_decoding=True,
                allow_nonzero_ulp=True,
                check_upstream_prs=False,
            )
        )
        self.assertFalse(spec_conflict.passed)

        cfg = PreOptimizationGateConfig(
            target_wall_ms=18.0, e2e_wall_ms=100.0, speculative_or_looped_decoding=True, check_upstream_prs=False
        )
        spec_ok = verify_five_pre_optimization_gates(cfg)
        self.assertTrue(spec_ok.passed)
        self.assertTrue(spec_ok.require_zero_ulp)
        self.assertTrue(cfg.require_zero_ulp)

    def test_truncated_think_and_strategy_classifier_and_multifunction_patch(self) -> None:
        # Unclosed <think> truncation must return "" rather than raw prose or half-finished scratch code
        self.assertEqual(extract_fenced_code("<think>\nDrafting...\n```c\nint x;\n```"), "")
        self.assertEqual(extract_fenced_code("<think>ok</think>\n```c\nint ok(void) { return 1; }\n```"), "int ok(void) { return 1; }")

        # Verify trailing `_` prefix tokens match real NEON / Metal intrinsics without __aarch64__
        self.assertEqual(classify_strategy_family("uint8x16_t v = vld1q_u8(p);"), "simd_vector")
        self.assertEqual(classify_strategy_family("simdgroup_float8x8 acc; threadgroup half tile[256];"), "hybrid_additive")

        # Verify brace-balanced multi-function file splitting preserves surrounding code
        multi_src = (
            "#include <stdint.h>\n"
            "static inline uint32_t helper(uint32_t x) { return x + 1u; }\n\n"
            "uint64_t target_fn(const uint8_t *p, size_t n) {\n"
            "    uint64_t s = 0;\n"
            "    for (size_t i = 0; i < n; ++i) { s += helper(p[i]); }\n"
            "    return s;\n"
            "}\n\n"
            "int other_fn(void) { return 42; }\n"
        )
        pre, fn_body, suf = split_target_function_span(multi_src, "target_fn")
        self.assertIn("helper(uint32_t x)", pre)
        self.assertIn("uint64_t target_fn", fn_body)
        self.assertIn("other_fn(void)", suf)

    def test_duplicate_saturation_speculative_zero_ulp_and_shape_regression_reload_guards(self) -> None:
        base_fn = "uint64_t f(const uint8_t *p, size_t n) { return n; }"

        # Synthetic evaluator testing:
        #   1) non-0-ULP candidate rejected when speculative_or_looped_decoding=True
        #   2) shape-regressing candidate (geomean=2.2x, worst_shape=0.40x) NEVER enters archive even after SQLite reload
        #   3) duplicate saturation terminates cleanly instead of spinning for 8 hours!
        def _mock_eval(code: str) -> CandidateEvalResult:
            if "NON_ZERO_ULP" in code:
                return CandidateEvalResult(
                    compile_ok=True, canary_ok=True, zero_ulp_ok=False, budget_ok=True,
                    verified_fast=True, geomean_speedup_x=3.5, worst_shape_speedup_x=3.0,
                    shape_speedups={"s1": 3.0, "s2": 3.5, "s3": 4.0}, max_ulp=1, stage_reached="abba",
                )
            if "SHAPE_REGRESSOR" in code:
                return CandidateEvalResult(
                    compile_ok=True, canary_ok=True, zero_ulp_ok=True, budget_ok=True,
                    verified_fast=False, geomean_speedup_x=2.2, worst_shape_speedup_x=0.40,
                    shape_speedups={"s1": 4.5, "s2": 4.8, "s3": 0.40}, max_ulp=0, stage_reached="abba",
                )
            if "VALID_WIN" in code:
                return CandidateEvalResult(
                    compile_ok=True, canary_ok=True, zero_ulp_ok=True, budget_ok=True,
                    verified_fast=True, geomean_speedup_x=1.75, worst_shape_speedup_x=1.20,
                    shape_speedups={"s1": 1.20, "s2": 1.80, "s3": 2.48}, max_ulp=0, stage_reached="abba",
                )
            return CandidateEvalResult(
                compile_ok=True, canary_ok=True, zero_ulp_ok=True, budget_ok=True,
                verified_fast=True, geomean_speedup_x=1.0, worst_shape_speedup_x=1.0,
                shape_speedups={"s1": 1.0, "s2": 1.0, "s3": 1.0}, max_ulp=0, stage_reached="abba",
            )

        drafts = [
            "```c\nuint64_t f(const uint8_t *p, size_t n) { /* NON_ZERO_ULP */ return n + 0; }\n```",
            "```c\nuint64_t f(const uint8_t *p, size_t n) { /* SHAPE_REGRESSOR */ return (uint64_t)n; }\n```",
            "```c\nuint64_t f(const uint8_t *p, size_t n) { /* VALID_WIN */ size_t x = n; return x; }\n```",
        ]
        idx_box = [0]

        def _proposer(_msgs: list[dict[str, str]], _temp: float) -> str:
            raw = drafts[min(idx_box[0], len(drafts) - 1)]
            idx_box[0] += 1
            return extract_fenced_code(raw)

        gate_cfg = PreOptimizationGateConfig(
            target_wall_ms=20.0,
            e2e_wall_ms=100.0,
            production_shapes_count=3,
            multi_pass_abba_rounds=3,
            speculative_or_looped_decoding=True,
            check_upstream_prs=False,
        )
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "guard_test"
            g1 = EvolutionaryXRayGrinder(
                work_dir=wdir,
                baseline_code=base_fn,
                function_name="f",
                domain="cpu",
                engine_name="sushi",
                model_label="DeepSeek-V4.1-Flash-1214",
                evaluator=_mock_eval,
                proposer=_proposer,
                gate_cfg=gate_cfg,
                num_islands=4,
            )
            # Request max_evals=50 even though only 3 unique proposals exist -> must converge cleanly without hanging!
            rep1 = g1.run(max_evals=50, budget_hours=0.1)
            self.assertTrue(rep1["ok"])
            self.assertEqual(rep1["status"], "converged_duplicate_saturation")
            # Champion MUST be VALID_WIN (1.75x), NOT NON_ZERO_ULP (3.5x) and NOT SHAPE_REGRESSOR (2.2x)!
            self.assertAlmostEqual(rep1["champion_geomean_speedup_x"], 1.75, places=2)

            # Reload from SQLite and confirm SHAPE_REGRESSOR and NON_ZERO_ULP are STILL excluded on resume!
            g2 = EvolutionaryXRayGrinder(
                work_dir=wdir,
                baseline_code=base_fn,
                function_name="f",
                domain="cpu",
                engine_name="sushi",
                model_label="DeepSeek-V4.1-Flash-1214",
                evaluator=_mock_eval,
                proposer=_proposer,
                gate_cfg=gate_cfg,
                num_islands=4,
            )
            self.assertIsNotNone(g2.archive.best_overall)
            self.assertAlmostEqual(g2.archive.best_overall.geomean_speedup_x, 1.75, places=2)
            # All 4 islands must also have the baseline seed populated on reload
            for isl in range(4):
                self.assertGreaterEqual(len(g2.archive.island_elites(isl)), 1)

    def test_live_clang_multifunction_file_and_crash_resumable_evolution(self) -> None:
        full_file_c = r"""#include <stddef.h>
#include <stdint.h>

static inline uint32_t keep_helper_mul5(uint32_t p) {
    return p * 5u;
}

uint64_t weighted_pop_demo(const uint8_t *inp, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = inp[i];
        uint32_t p = 0;
        for (int b = 0; b < 8; ++b) p += (v >> b) & 1u;
        s += (uint64_t)(keep_helper_mul5(p) + (v >> 3));
    }
    return s;
}

int unrelated_footer_api(void) {
    return 77;
}
"""
        f1 = canonicalize_code_fingerprint(full_file_c)
        f2 = canonicalize_code_fingerprint("/* header comment */\n" + full_file_c.replace("    ", " "))
        self.assertEqual(f1, f2)

        proposals = [
            "```c\nuint64_t weighted_pop_demo(const uint8_t *inp, size_t n) { syntax_error_here }\n```",
            r"""```c
uint64_t weighted_pop_demo(const uint8_t *inp, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = inp[i];
        s += (uint64_t)(keep_helper_mul5((uint32_t)__builtin_popcount(v)) + (v >> 3));
    }
    return s;
}
```""",
            r"""```c
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
uint64_t weighted_pop_demo(const uint8_t *inp, size_t n) {
    uint64_t total = 0;
    size_t i = 0;
#if defined(__aarch64__)
    uint32x4_t acc = vdupq_n_u32(0);
    const uint8x8_t c5 = vdup_n_u8(5u);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(inp + i);
        uint8x16_t p = vcntq_u8(v);
        uint8x16_t q = vshrq_n_u8(v, 3);
        acc = vpadalq_u16(acc, vaddw_u8(vmull_u8(vget_low_u8(p), c5), vget_low_u8(q)));
        acc = vpadalq_u16(acc, vaddw_u8(vmull_u8(vget_high_u8(p), c5), vget_high_u8(q)));
    }
    total += (uint64_t)vaddvq_u32(acc);
#endif
    for (; i < n; ++i) {
        uint32_t v = inp[i];
        total += (uint64_t)(keep_helper_mul5((uint32_t)__builtin_popcount(v)) + (v >> 3));
    }
    return total;
}
```""",
        ]
        cursor = [0]

        def _proposer(_msgs: list[dict[str, str]], _temp: float) -> str:
            raw = proposals[min(cursor[0], len(proposals) - 1)]
            cursor[0] += 1
            return extract_fenced_code(raw)

        evaluator = build_multi_shape_c_evaluator(
            baseline_code=full_file_c, function_name="weighted_pop_demo", abi="byte_reduce", abba_rounds=3
        )
        gate_cfg = PreOptimizationGateConfig(
            target_wall_ms=15.0, e2e_wall_ms=100.0, multi_pass_abba_rounds=3, check_upstream_prs=False
        )

        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "hot_module.c"
            src_file.write_text(full_file_c, encoding="utf-8")
            wdir = Path(td) / "evolve_run"

            # Run 2 real candidate evaluations (bad draft + Turn-2 repair!), then resume to run the 3rd (NEON champion)
            g1 = EvolutionaryXRayGrinder(
                work_dir=wdir,
                baseline_code=full_file_c,
                baseline_file_path=src_file,
                function_name="weighted_pop_demo",
                domain="cpu",
                engine_name="sushi",
                model_label="Mistral 5 Nano (95B-A7B)",
                evaluator=evaluator,
                proposer=_proposer,
                gate_cfg=gate_cfg,
                num_islands=4,
                migrate_every=2,
            )
            r1 = g1.run(max_evals=2, budget_hours=0.2)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["evaluations_completed"], 2)
            self.assertGreaterEqual(r1["ring_migrations"], 1)

            g2 = EvolutionaryXRayGrinder(
                work_dir=wdir,
                baseline_code=full_file_c,
                baseline_file_path=src_file,
                function_name="weighted_pop_demo",
                domain="cpu",
                engine_name="sushi",
                model_label="Mistral 5 Nano (95B-A7B)",
                evaluator=evaluator,
                proposer=_proposer,
                gate_cfg=gate_cfg,
                num_islands=4,
                migrate_every=2,
            )
            r2 = g2.run(max_evals=3, budget_hours=0.2)
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["evaluations_completed"], 3)
            self.assertGreater(r2["champion_geomean_speedup_x"], 1.3)

            champ_txt = Path(r2["champion_file"]).read_text(encoding="utf-8")
            # Multi-function file context MUST be preserved intact!
            self.assertIn("keep_helper_mul5", champ_txt)
            self.assertIn("unrelated_footer_api", champ_txt)
            patch_txt = Path(r2["patch_file"]).read_text(encoding="utf-8")
            self.assertIn("--- a/hot_module.c", patch_txt)
            self.assertNotIn("-int unrelated_footer_api", patch_txt)


if __name__ == "__main__":
    unittest.main()
