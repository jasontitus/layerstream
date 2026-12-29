#!/usr/bin/env python3
"""Families 1, 2, & 3 (`132` Silicon-Verifiable `1T` + `2T` Failure->Fix Rows across `88` Distinct Tasks)
for the 240-Row Apple Silicon ANE + IOSurface Hybrid + NAX Mastery Pack.

Covers the exact root-cause skill gaps diagnosed from Stage-7 / Stage-8 failures:
  - Family 1 (`52` rows: `34` 1T + `18` 2T): Channel-first `4D [1, C, 1, S]` / `[1, C, H, W]` CoreML MIL
    `1x1 mb.conv` rewrites from `3D [1, S, C]` `mb.linear` baselines (`ane_cost_share >= 0.90`, single ANE
    island, zero `LINEAR_NOT_CONV1X1`, strict CoreML kwargs `pad_type="valid"|"custom"`, `strides`, `dilations`,
    `<= 12,288` M1-M3 tuple chunking vs `this-machine` unsplit H16/H17, 16x subnormal-safe FP16 RMSNorm/LayerNorm,
    `C_in -> C_mid -> groups=C_mid` depthwise separable stems, and prebaked FP16 tables avoiding M1/M2 `sin`/`cos`).
  - Family 2 (`36` rows: `24` 1T + `12` 2T): Stateful Python CoreML `CPU_AND_NE` module-level `_MODEL_CACHE`
    offload wrappers with `S < S*` NumPy/BLAS crossover gates (never re-calling `ct.convert` per inference!) and
    strict `metal-xray ane-suggest` `make_coreml_program(mb, ct)` + `reference(x)` + `baseline(x)` candidates.
  - Family 3 (`44` rows: `28` 1T + `16` 2T): Objective-C zero-copy 64-byte-strided `IOSurface` / `CVPixelBuffer`
    (`IOSurfaceGetBytesPerRow(surf) / sizeof(_Float16)`, `(__bridge id)` / `initWithPixelBuffer:shape:`
    `outputBackings`, non-nil `MLPredictionOptions`, `#define ACCELERATE_NEW_LAPACK 1`) and concurrent dual-stream
    `ANE (MLComputeUnitsCPUAndNeuralEngine)` + `Metal GPU (MTLCommandBuffer)` execution.

Zero holdout overlap: all domains, mathematical formulas, shapes, and identifiers are cleanroom originals.
"""
from __future__ import annotations

from typing import Any


SYS_COREML_MIL = (
    "You are an Apple Silicon Neural Engine (ANE) compiler engineer. Rewrite CoreML MIL builders into "
    "100% single-segment ANE-resident 4D `[1, C, 1, S]` or `[1, C, H, W]` FP16 `mb.conv` graphs using strict "
    "CoreML MIL keyword arguments (`pad_type`, `pad`, `strides`, `dilations`, `groups`, `np.float16` constants)."
)

SYS_PY_COREML_RUNTIME = (
    "You are a high-performance Apple Silicon CoreML + Accelerate engineer. Cache compiled `CPU_AND_NE` "
    "`MLModel` instances by static shape outside hot loops, gate small batches (`S < S*`) onto fast NumPy/AMX "
    "without IOSurface overhead, and pack 4D `[1, C, 1, S]` contiguous FP16 tensors cleanly."
)

SYS_ANE_SUGGEST = (
    "You write public CoreML + IOSurface ANE offload candidates for metal-xray. Reply with ONE python code block "
    "defining 4D `SHAPE`, `make_coreml_program(mb, ct)`, `reference(x)` (FP32 NumPy oracle), and `baseline(x)`. "
    "Use strict CoreML MIL kwargs (`pad_type`, `pad`, `strides`, `groups`), `np.random.default_rng`, no `_`-prefixed "
    "names, and respect `UNIVERSAL_APPLE_SILICON` (`<= 12,288` conv channel chunks, `kW <= 13`, no in-graph `sin`/`cos`) "
    "unless `OPTIMIZATION_SCOPE = 'THIS_MACHINE_ONLY'` is requested."
)

SYS_OBJC_IOSURFACE_HYBRID = (
    "You are an Apple Silicon Objective-C systems engineer specializing in zero-copy 64-byte-strided `IOSurface` / "
    "`CVPixelBuffer` (`kCVPixelFormatType_OneComponent16Half`) CoreML ANE execution (`MLComputeUnitsCPUAndNeuralEngine`), "
    "concurrent `ANE + Metal GPU` (`MTLCommandBuffer`) dual-stream scheduling, and small-batch `Accelerate` AMX crossover gates."
)


def _build_family1_coreml_mil_tasks() -> list[dict[str, Any]]:
    """34 distinct CoreML MIL tasks (18 with 2T compiler/audit-error repair = 52 rows)."""
    tasks: list[dict[str, Any]] = []

    # --- Subfamily 1A: 3D [1, S, C] mb.linear -> 4D [1, C, 1, S] 1x1 mb.conv Gated FFN Variants (10 tasks, 6 with 2T) ---
    ffn_specs = [
        ("acoust_beam_swiglu", "build_beamformer_swiglu_mil", 384, 1024, 192, "silu", " acoustic beamforming subband FFN", "pad_kw_bug"),
        ("lidar_pillar_geglu", "compile_pillar_geglu_stage", 256, 768, 256, "gelu", " LiDAR point-pillar feature encoder", "linear_3d_bug"),
        ("radar_chirp_reglu", "make_chirp_reglu_filter", 320, 896, 160, "relu", " FMCW radar range-Doppler gated MLP", "stride_kw_bug"),
        ("seis_mig_sigglu", "create_wavefield_sigglu_prog", 512, 1536, 128, "sigmoid", " seismic reverse-time migration block", "upper_valid_bug"),
        ("genom_kmer_tanhglu", "build_kmer_gated_scorer_mil", 192, 576, 320, "tanh", " genomic k-mer embedding scorer", "linear_3d_bug"),
        ("astro_calo_sqrelu", "compile_calorimeter_ffn_mil", 448, 1344, 128, "sqrelu", " calorimeter cluster energy regressor", "dilation_kw_bug"),
        ("med_mri_kspace_swiglu", "make_kspace_denoiser_mlp", 640, 1792, 96, "silu", " MRI k-space coil synthesis stage", None),
        ("fin_greeks_geglu", "build_pathwise_greeks_ffn", 288, 864, 224, "gelu", " Monte-Carlo Greeks pathwise projector", None),
        ("chem_orb_reglu", "compile_orbital_descriptor_ffn", 352, 1056, 160, "relu", " molecular orbital radial MLP", None),
        ("speech_pitch_swiglu", "create_pitch_harmonic_ffn", 416, 1248, 192, "silu", " neural pitch-tracker frame FFN", None),
    ]
    prompt_styles_1a = [
        "Convert `{fn}` ({desc}) from a 3D channel-last `(1, {S}, {D})` `mb.linear` graph into a 100% single-segment ANE-resident 4D `(1, {D}, 1, {S})` FP16 `1x1 mb.conv` program (including residual projection back to `{D}` channels). Return one ```python``` block.",
        "`MLComputePlan` reports `ane_cost_share = 0.0` / `LINEAR_NOT_CONV1X1` on `{fn}` ({desc}) because it uses 3D `(1, {S}, {D})` `mb.linear`. Rewrite `{fn}` to take 4D `(1, {D}, 1, {S})` FP16 input directly and run every projection via `1x1 mb.conv` with strict CoreML MIL kwargs. Output one ```python``` fence.",
        "Optimize `{fn}` ({desc}, `D={D}, H={H}, S={S}`) for Apple Neural Engine execution across M1..M5. Eliminate all 3D `mb.linear` and `mb.transpose` ops by declaring `(1, {D}, 1, {S})` FP16 `TensorSpec` and `[Out, In, 1, 1]` `mb.conv` weights. Give only a single ```python``` block.",
    ]

    for idx, (slug, fn, D, H, S, act, desc, bug_kind) in enumerate(ffn_specs):
        if act == "sqrelu":
            act_base = "g = mb.relu(x=mb.linear(x=x_seq, weight=wg))\n        g = mb.mul(x=g, y=g)"
            act_champ = "g0 = mb.relu(x=mb.conv(x=x_nchw, weight=kg, pad_type=\"valid\", strides=[1, 1]))\n        g = mb.mul(x=g0, y=g0)"
        else:
            act_base = f"g = mb.{act}(x=mb.linear(x=x_seq, weight=wg))"
            act_champ = f"g = mb.{act}(x=mb.conv(x=x_nchw, weight=kg, pad_type=\"valid\", strides=[1, 1]))"

        base_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _check_{slug}_dims(w_gate: np.ndarray, w_val: np.ndarray, w_out: np.ndarray, b_out: np.ndarray) -> tuple[int, int]:
    if w_gate.ndim != 2 or w_val.shape != w_gate.shape:
        raise ValueError("Mismatched gate/value matrix rank in {slug}")
    hid_n, in_n = int(w_gate.shape[0]), int(w_gate.shape[1])
    if w_out.shape != (in_n, hid_n) or b_out.shape != (in_n,):
        raise ValueError("Down-projection shape mismatch in {slug}")
    return in_n, hid_n

def {fn}(w_gate: np.ndarray, w_val: np.ndarray, w_out: np.ndarray, b_out: np.ndarray):
    in_n, hid_n = _check_{slug}_dims(w_gate, w_val, w_out, b_out)
    wg = np.asarray(w_gate, dtype=np.float16)
    wv = np.asarray(w_val, dtype=np.float16)
    wo = np.asarray(w_out, dtype=np.float16)
    bo = np.asarray(b_out, dtype=np.float16)
    seq_spec = mb.TensorSpec(shape=(1, {S}, in_n), dtype=ct.converters.mil.mil.types.fp16)
    @mb.program(input_specs=[seq_spec], opset_version=ct.target.macOS15)
    def {slug}_seq_graph(x_seq):
        {act_base}
        v = mb.linear(x=x_seq, weight=wv)
        h = mb.mul(x=g, y=v)
        proj = mb.linear(x=h, weight=wo, bias=bo)
        return mb.add(x=x_seq, y=proj, name="y")
    return {slug}_seq_graph'''

        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _prepare_{slug}_kernels(
    w_gate: np.ndarray,
    w_val: np.ndarray,
    w_out: np.ndarray,
    b_out: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if w_gate.ndim != 2 or w_val.shape != w_gate.shape:
        raise ValueError("Expected matching 2D gate/value matrices for {slug}")
    hid_dim, ch_dim = int(w_gate.shape[0]), int(w_gate.shape[1])
    if w_out.shape != (ch_dim, hid_dim) or b_out.shape != (ch_dim,):
        raise ValueError("Output projection mismatch for {slug}")
    k_gate = np.ascontiguousarray(w_gate, dtype=np.float16).reshape(hid_dim, ch_dim, 1, 1)
    k_val = np.ascontiguousarray(w_val, dtype=np.float16).reshape(hid_dim, ch_dim, 1, 1)
    k_down = np.ascontiguousarray(w_out, dtype=np.float16).reshape(ch_dim, hid_dim, 1, 1)
    b_vec = np.ascontiguousarray(b_out, dtype=np.float16)
    return ch_dim, k_gate, k_val, k_down, b_vec

def {fn}(w_gate: np.ndarray, w_val: np.ndarray, w_out: np.ndarray, b_out: np.ndarray):
    ch_dim, kg, kv, ko, bo = _prepare_{slug}_kernels(w_gate, w_val, w_out, b_out)
    planar_spec = mb.TensorSpec(shape=(1, ch_dim, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[planar_spec], opset_version=ct.target.macOS15)
    def {slug}_ane_graph(x_nchw):
        {act_champ}
        v_branch = mb.conv(x=x_nchw, weight=kv, pad_type="valid", strides=[1, 1])
        fused_hid = mb.mul(x=g, y=v_branch)
        delta_out = mb.conv(x=fused_hid, weight=ko, bias=bo, pad_type="valid", strides=[1, 1])
        return mb.add(x=x_nchw, y=delta_out, name="y")
    return {slug}_ane_graph'''

        broken_code, repair_msg = "", ""
        if bug_kind == "pad_kw_bug":
            broken_code = champ_code.replace('pad_type="valid", strides=[1, 1]', 'padding="valid", strides=[1, 1]')
            repair_msg = (
                "CoreML MIL compilation failed with:\n"
                "`ValueError: Unknown input 'padding' for op 'conv'`.\n"
                "Replace PyTorch's `padding=` with CoreML MIL's `pad_type=\"valid\"` and return the corrected ```python``` block."
            )
        elif bug_kind == "stride_kw_bug":
            broken_code = champ_code.replace('strides=[1, 1]', 'stride=[1, 1]')
            repair_msg = (
                "CoreML MIL compilation failed with:\n"
                "`ValueError: Unknown input 'stride' for op 'conv'`.\n"
                "Use plural `strides=[1, 1]` on every `mb.conv` op and return one ```python``` block."
            )
        elif bug_kind == "upper_valid_bug":
            broken_code = champ_code.replace('pad_type="valid"', 'pad_type="VALID"')
            repair_msg = (
                "CoreML MIL compilation failed with:\n"
                "`ValueError: Invalid padding pad_type \"VALID\"`.\n"
                "CoreML MIL requires lowercase `pad_type=\"valid\"`. Fix all `mb.conv` calls and return one ```python``` block."
            )
        elif bug_kind == "dilation_kw_bug":
            broken_code = champ_code.replace('strides=[1, 1]', 'strides=[1, 1], dilation=[1, 1]')
            repair_msg = (
                "CoreML MIL compilation failed with:\n"
                "`ValueError: Unknown input 'dilation' for op 'conv'`.\n"
                "CoreML MIL uses plural `dilations=[1, 1]` (or omit for unit dilation). Return the fixed ```python``` block."
            )
        elif bug_kind == "linear_3d_bug":
            broken_code = base_code
            repair_msg = (
                "ANE verification rejected your program with:\n"
                "`LINEAR_NOT_CONV1X1: candidate kept channel-last 3D mb.linear instead of native 4D [1, C, 1, S] mb.conv`.\n"
                f"Change `TensorSpec` to `(1, {D}, 1, {S})` FP16 and rewrite all three projections as `[Out, In, 1, 1]` `mb.conv` ops."
            )

        p_tmpl = prompt_styles_1a[idx % len(prompt_styles_1a)]
        tasks.append({
            "task_id": f"m240_f1a_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f1a_ffn_conv1x1",
            "verify_meta": {"D": D, "H": H, "S": S, "act": act},
            "system_prompt": SYS_COREML_MIL,
            "prompt": p_tmpl.format(fn=fn, desc=desc.strip(), D=D, H=H, S=S) + f"\n\n```python\n{base_code}\n```",
            "think": (
                f"1. 3D `(1, {S}, {D})` `mb.linear` causes layout transposes or CPU fallback on ANE; use native 4D `(1, {D}, 1, {S})` FP16 input.\n"
                f"2. Reshape `[Out, In]` weights into contiguous `(Out, In, 1, 1)` FP16 kernels and call `mb.conv` with strict kwargs `pad_type=\"valid\", strides=[1, 1]`.\n"
                "3. Keep all ops (`conv`, activation, `mul`, residual `add`) in 4D `[1, C, 1, S]` for a single ANE island."
            ),
            "champion_code": champ_code,
            "has_2turn": bug_kind is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 1B: Oversized >16,384 Channel Projections (Universal Multi-Output Tuple vs This-Machine H16/H17) (6 tasks, 3 with 2T) ---
    wide_specs = [
        ("lex_head_19456", "compile_lexical_scorer_19456", 512, 19456, 128, 9728, True, "spill_single_conv"),
        ("codebook_24576_univ", "build_pq_codebook_logits_24576", 384, 24576, 160, 8192, True, "in_graph_concat"),
        ("taxonomy_28672_univ", "make_taxonomy_classifier_28672", 256, 28672, 128, 9728, True, "pad_kw"),
        ("bio_prot_21504_univ", "create_protein_family_head_21504", 320, 21504, 192, 10752, True, None),
        ("m5_local_head_20480", "compile_local_h17_head_20480", 512, 20480, 128, 20480, False, None),
        ("asr_bpe_32768_univ", "build_bpe_decoder_head_32768", 256, 32768, 96, 8192, True, None),
    ]
    for idx, (slug, fn, D, V, S, tile, is_univ, bug) in enumerate(wide_specs):
        base_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _validate_{slug}_head(mat_cls: np.ndarray, bias_cls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mat_cls.shape != ({V}, {D}) or bias_cls.shape != ({V},):
        raise ValueError("Unexpected head weight geometry in {slug}")
    return np.asarray(mat_cls, dtype=np.float16), np.asarray(bias_cls, dtype=np.float16)

def {fn}(w_cls: np.ndarray, b_cls: np.ndarray):
    mat16, bias16 = _validate_{slug}_head(w_cls, b_cls)
    in_port = mb.TensorSpec(shape=(1, {D}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[in_port], opset_version=ct.target.macOS15)
    def {slug}_legacy_head(feat_map):
        squeezed = mb.squeeze(x=feat_map, axes=[2])
        seq_first = mb.transpose(x=squeezed, perm=[0, 2, 1])
        raw_scores = mb.linear(x=seq_first, weight=mat16, bias=bias16)
        chan_first = mb.transpose(x=raw_scores, perm=[0, 2, 1])
        return mb.expand_dims(x=chan_first, axes=[2], name="y")
    return {slug}_legacy_head'''

        if is_univ:
            champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _partition_{slug}_banks(mat_w: np.ndarray, vec_b: np.ndarray, bank_cap: int = {tile}):
    if mat_w.ndim != 2 or vec_b.ndim != 1 or mat_w.shape[0] != vec_b.shape[0]:
        raise ValueError("Invalid classifier bank dimensions in {slug}")
    total_out, feat_in = int(mat_w.shape[0]), int(mat_w.shape[1])
    w16 = np.ascontiguousarray(mat_w, dtype=np.float16)
    b16 = np.ascontiguousarray(vec_b, dtype=np.float16)
    banks = []
    for slot, lo in enumerate(range(0, total_out, bank_cap)):
        hi = min(total_out, lo + bank_cap)
        banks.append((slot, w16[lo:hi].reshape(hi - lo, feat_in, 1, 1), b16[lo:hi]))
    return feat_in, banks

def {fn}(w_cls: np.ndarray, b_cls: np.ndarray):
    feat_in, banks = _partition_{slug}_banks(w_cls, b_cls)
    in_port = mb.TensorSpec(shape=(1, feat_in, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[in_port], opset_version=ct.target.macOS15)
    def {slug}_multihead(feat_map):
        outs = []
        for slot, k_bank, b_bank in banks:
            branch = mb.conv(x=feat_map, weight=k_bank, bias=b_bank, pad_type="valid", strides=[1, 1], name=f"head_part_{{slot}}")
            outs.append(branch)
        return tuple(outs)
    return {slug}_multihead'''
            p_txt = (
                f"Rewrite `{fn}` (`C_out = {V} > 16384`, `D = {D}`, `S = {S}`) for `UNIVERSAL_APPLE_SILICON` M1 (`H13`) .. M5 (`H17`) "
                f"single-island ANE residency. Split `{V}` into `<= 12288`-channel `1x1 mb.conv` branches returned as an ordered output "
                f"tuple `(y_0, y_1, ...)` without materializing a `> 16384`-channel tensor inside MIL.\n\n```python\n{base_code}\n```"
            )
            th_txt = (
                f"1. `{V} > 16384` exceeds M1-M3 (`H13-H15`) single-tensor channel SRAM fit.\n"
                f"2. Partition `{V}` into `{tile}`-channel (`<= 12288`) `[C_tile, {D}, 1, 1]` FP16 `mb.conv` branches with `pad_type=\"valid\", strides=[1, 1]`.\n"
                "3. Return `tuple(outs)` directly so host code concatenates slices with 100% ANE residency across M1..M5."
            )
        else:
            champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

OPTIMIZATION_SCOPE = "THIS_MACHINE_ONLY"

def {fn}(w_cls: np.ndarray, b_cls: np.ndarray):
    wk = np.ascontiguousarray(w_cls, dtype=np.float16).reshape({V}, {D}, 1, 1)
    bk = np.ascontiguousarray(b_cls, dtype=np.float16)
    spec = mb.TensorSpec(shape=(1, {D}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.macOS15)
    def prog(x_nchw):
        return mb.conv(x=x_nchw, weight=wk, bias=bk, pad_type="valid", strides=[1, 1], name="y")
    return prog'''
            p_txt = (
                f"Optimize `{fn}` (`C_out = {V}`, `D = {D}`, `S = {S}`) in `--mode this-machine` (`OPTIMIZATION_SCOPE = \"THIS_MACHINE_ONLY\"`) "
                f"specifically for an Apple M5 Max (`H17` ANE, `max_tensor_dim = 65536`) using a single unsplit `1x1 mb.conv`.\n\n```python\n{base_code}\n```"
            )
            th_txt = (
                f"1. Mode is `THIS_MACHINE_ONLY` on M5 Max (`H17` ANE supports up to `24,576+` channels in one unsplit `1x1` conv).\n"
                f"2. Set `OPTIMIZATION_SCOPE = \"THIS_MACHINE_ONLY\"` and emit a single `({V}, {D}, 1, 1)` FP16 `mb.conv` with zero chunking overhead."
            )

        broken_code, repair_msg = "", ""
        if bug == "spill_single_conv":
            broken_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(w_cls: np.ndarray, b_cls: np.ndarray):
    if w_cls.shape != ({V}, {D}) or b_cls.shape != ({V},):
        raise ValueError("Invalid wide classifier weights for {slug}")
    full_kern = np.ascontiguousarray(w_cls, dtype=np.float16).reshape({V}, {D}, 1, 1)
    full_bias = np.ascontiguousarray(b_cls, dtype=np.float16)
    in_port = mb.TensorSpec(shape=(1, {D}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[in_port], opset_version=ct.target.macOS15)
    def {slug}_unsplit(feat_map):
        return mb.conv(x=feat_map, weight=full_kern, bias=full_bias, pad_type="valid", strides=[1, 1], name="y")
    return {slug}_unsplit'''
            repair_msg = (
                f"Portability audit failed with `ANE_M1_M3_CHANNEL_SRAM_SPILL: Channel extent {V} exceeds M1 16,384-channel limit`.\n"
                f"Split `{V}` into `<= 12,288`-channel `mb.conv` branches and return `tuple(outs)`."
            )
        elif bug == "in_graph_concat":
            broken_code = champ_code.replace("return tuple(outs)", 'return mb.concat(values=outs, axis=1, name="y")')
            repair_msg = (
                f"Portability audit failed with `ANE_M1_M3_CHANNEL_SRAM_SPILL`: in-graph `mb.concat` materializes `[1, {V}, 1, {S}]` (`{V} > 16384`) on M1-M3.\n"
                "Return `tuple(outs)` directly instead of calling `mb.concat` inside the MIL program."
            )
        elif bug == "pad_kw":
            broken_code = champ_code.replace('pad_type="valid"', 'padding="valid"')
            repair_msg = "CoreML MIL failed with `ValueError: Unknown input 'padding' for op 'conv'`. Use `pad_type=\"valid\"`."

        tasks.append({
            "task_id": f"m240_f1b_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f1b_wide_head",
            "verify_meta": {"D": D, "V": V, "S": S, "is_univ": is_univ},
            "system_prompt": SYS_COREML_MIL,
            "prompt": p_txt,
            "think": th_txt,
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 1C: Subnormal-Safe FP16 Prescaled RMSNorm / LayerNorm + 1x1 Conv on 4D [1, C, 1, S] (6 tasks, 3 with 2T) ---
    norm_specs = [
        ("eeg_subnorm_rmsnorm", "build_eeg_prescaled_rmsnorm_conv", 256, 512, 128, "rmsnorm", "double_const_bug"),
        ("seism_lowamp_lnorm", "compile_microseismic_layernorm_block", 384, 768, 160, "layernorm", "subnormal_flush_bug"),
        ("hydro_acoust_rmsnorm", "make_hydrophone_rmsnorm_proj", 512, 1024, 96, "rmsnorm", "axes_3d_bug"),
        ("radio_astr_lnorm", "create_radiometer_layernorm_mlp", 320, 640, 192, "layernorm", None),
        ("ultrasound_rf_rmsnorm", "build_ultrasound_rf_rmsnorm_conv", 192, 384, 256, "rmsnorm", None),
        ("magneto_squid_lnorm", "compile_squid_sensor_lnorm_proj", 256, 512, 192, "layernorm", None),
    ]
    for idx, (slug, fn, C, Cout, S, nkind, bug) in enumerate(norm_specs):
        base_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(gamma: np.ndarray, w_proj: np.ndarray):
    # gamma: [{C}], w_proj: [{Cout}, {C}]; inputs can be as small as 3e-5 (FP16 subnormal range!)
    g = np.asarray(gamma, dtype=np.float16)
    wp = np.asarray(w_proj, dtype=np.float16)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, {S}, {C}), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x_seq):
        sq = mb.mul(x=x_seq, y=x_seq)
        ms = mb.reduce_mean(x=sq, axes=[-1], keep_dims=True)
        inv = mb.rsqrt(x=mb.add(x=ms, y=np.float16(1e-5)))
        normed = mb.mul(x=mb.mul(x=x_seq, y=inv), y=g)
        return mb.silu(x=mb.linear(x=normed, weight=wp), name="y")
    return prog'''

        if nkind == "rmsnorm":
            norm_body = (
                "        xs = mb.mul(x=x_nchw, y=np.float16(128.0))\n"
                "        ms = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[1], keep_dims=True)\n"
                "        inv = mb.rsqrt(x=mb.add(x=ms, y=np.float16(1e-4)))\n"
                "        normed = mb.mul(x=mb.mul(x=xs, y=inv), y=g4)"
            )
        else:
            norm_body = (
                "        xs = mb.mul(x=x_nchw, y=np.float16(128.0))\n"
                "        mu = mb.reduce_mean(x=xs, axes=[1], keep_dims=True)\n"
                "        xc = mb.sub(x=xs, y=mu)\n"
                "        var = mb.reduce_mean(x=mb.mul(x=xc, y=xc), axes=[1], keep_dims=True)\n"
                "        inv = mb.rsqrt(x=mb.add(x=var, y=np.float16(1e-4)))\n"
                "        normed = mb.mul(x=mb.mul(x=xc, y=inv), y=g4)"
            )

        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(gamma: np.ndarray, w_proj: np.ndarray):
    g4 = np.ascontiguousarray(gamma, dtype=np.float16).reshape(1, {C}, 1, 1)
    kp = np.ascontiguousarray(w_proj, dtype=np.float16).reshape({Cout}, {C}, 1, 1)
    spec = mb.TensorSpec(shape=(1, {C}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.macOS14)
    def prog(x_nchw):
{norm_body}
        h = mb.conv(x=normed, weight=kp, pad_type="valid", strides=[1, 1])
        return mb.silu(x=h, name="y")
    return prog'''

        broken_code, repair_msg = "", ""
        if bug == "double_const_bug":
            broken_code = champ_code.replace("np.float16(1e-4)", "1e-5")
            repair_msg = (
                "CoreML MIL failed with:\n"
                "`ValueError: Cannot add const <class 'coremltools.converters.mil.mil.types.type_double'>`.\n"
                "Wrap scalar literals paired with `fp16` tensors in `np.float16(...)` (e.g. `np.float16(1e-4)`)."
            )
        elif bug == "subnormal_flush_bug":
            broken_code = champ_code.replace("xs = mb.mul(x=x_nchw, y=np.float16(128.0))", "xs = x_nchw")
            repair_msg = (
                "Canary parity failed on `3e-5` low-amplitude inputs (`FP16_SUBNORMAL_FLUSH: (3e-5)^2 = 9e-10 flushes to 0.0 in FP16`).\n"
                "Prescale `x_nchw` by `np.float16(128.0)` before squaring (scale-invariant in RMSNorm/LayerNorm!)."
            )
        elif bug == "axes_3d_bug":
            broken_code = base_code
            repair_msg = (
                "`MLComputePlan` reported `Low ANE residency (<0.70): ane_cost_share=0` because 3D `(1, S, C)` `reduce_mean(axes=[-1])` "
                f"and `mb.linear` fell back to CPU. Switch `TensorSpec` to 4D `(1, {C}, 1, {S})`, reduce over `axes=[1], keep_dims=True`, "
                "prescale by `np.float16(128.0)` for `3e-5` subnormal safety, and use `1x1 mb.conv`."
            )

        tasks.append({
            "task_id": f"m240_f1c_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f1c_prescaled_norm",
            "verify_meta": {"C": C, "Cout": Cout, "S": S, "nkind": nkind},
            "system_prompt": SYS_COREML_MIL,
            "prompt": (
                f"Rewrite `{fn}` (`{nkind}` + projection + SiLU, `C={C}, Cout={Cout}, S={S}`) into a 4D `(1, {C}, 1, {S})` "
                "100% ANE-resident CoreML MIL program that also preserves relative accuracy on `3e-5` low-amplitude inputs "
                f"(preventing FP16 `x^2` subnormal underflow). Return one ```python``` block.\n\n```python\n{base_code}\n```"
            ),
            "think": (
                f"1. Switch input to 4D `(1, {C}, 1, {S})` FP16 and compute `{nkind}` along channel axis `axes=[1], keep_dims=True`.\n"
                "2. At `|x| = 3e-5`, `x^2 = 9e-10` flushes to `0` in FP16 (`min subnormal ~ 6e-8`). Since normalization is scale-invariant, "
                "prescale `xs = x_nchw * np.float16(128.0)` before squaring and add `np.float16(1e-4)` inside `rsqrt`.\n"
                f"3. Fold `gamma` as `(1, {C}, 1, 1)` FP16 and project via `({Cout}, {C}, 1, 1)` `mb.conv`."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 1D: Depthwise-Separable 2D [1, Cin, H, W] & 1D [1, C, 1, S] Conv Stems (6 tasks, 3 with 2T) ---
    dw_specs = [
        ("sat_multispec_dw2d", "compile_multispectral_dwsep_2d", 24, 192, 128, 32, 32, 3, 2, "groups_mismatch_bug"),
        ("oct_retinal_dw2d", "build_retinal_oct_dwsep_stem", 16, 128, 96, 48, 48, 5, 2, "pads_kw_bug"),
        ("sonar_stft_dw1d", "make_sonar_dwsep_1d_block", 64, 256, 128, 1, 256, 7, 1, "unpadded_width_bug"),
        ("endo_video_dw2d", "create_endoscopy_dwsep_stage", 32, 160, 160, 40, 40, 3, 1, None),
        ("ecg_arrhyth_dw1d", "build_ecg_lead_dwsep_1d", 48, 192, 96, 1, 320, 9, 1, None),
        ("SAR_speckle_dw2d", "compile_sar_speckle_dwsep_2d", 12, 96, 64, 64, 64, 5, 1, None),
    ]
    for idx, (slug, fn, Cin, Cmid, Cout, H, W, K, st, bug) in enumerate(dw_specs):
        p_half = K // 2
        pad_4 = [0, 0, p_half, p_half] if H == 1 else [p_half, p_half, p_half, p_half]
        kh = 1 if H == 1 else K
        st_2 = [1, st] if H == 1 else [st, st]
        base_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(w_exp: np.ndarray, w_dw: np.ndarray, w_pw: np.ndarray):
    # w_exp: [{Cmid}, {Cin}, 1, 1], w_dw: [{Cmid}, 1, {kh}, {K}], w_pw: [{Cout}, {Cmid}, 1, 1]
    # Input x: [1, {Cin}, {H}, {W}] FP16 -> expand 1x1 + SiLU -> depthwise {kh}x{K} (stride {st_2}, pad {pad_4}) + SiLU -> project 1x1
    raise NotImplementedError'''

        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(w_exp: np.ndarray, w_dw: np.ndarray, w_pw: np.ndarray):
    ke = np.ascontiguousarray(w_exp, dtype=np.float16).reshape({Cmid}, {Cin}, 1, 1)
    kd = np.ascontiguousarray(w_dw, dtype=np.float16).reshape({Cmid}, 1, {kh}, {K})
    kp = np.ascontiguousarray(w_pw, dtype=np.float16).reshape({Cout}, {Cmid}, 1, 1)
    spec = mb.TensorSpec(shape=(1, {Cin}, {H}, {W}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.macOS14)
    def prog(x):
        h0 = mb.silu(x=mb.conv(x=x, weight=ke, pad_type="valid", strides=[1, 1]))
        h1 = mb.silu(x=mb.conv(x=h0, weight=kd, pad_type="custom", pad={pad_4}, strides={st_2}, groups={Cmid}))
        return mb.conv(x=h1, weight=kp, pad_type="valid", strides=[1, 1], name="y")
    return prog'''

        broken_code, repair_msg = "", ""
        if bug == "groups_mismatch_bug":
            broken_code = champ_code.replace(
                "h0 = mb.silu(x=mb.conv(x=x, weight=ke, pad_type=\"valid\", strides=[1, 1]))\n        h1 = mb.silu(x=mb.conv(x=h0,",
                "h1 = mb.silu(x=mb.conv(x=x,",
            )
            repair_msg = (
                f"CoreML MIL failed with `ValueError: # of input channels {Cin} not divisible by groups {Cmid}`.\n"
                f"Apply the `1x1` expansion conv (`{Cin} -> {Cmid}`) BEFORE the `groups={Cmid}` depthwise conv!"
            )
        elif bug == "pads_kw_bug":
            broken_code = champ_code.replace(f'pad_type="custom", pad={pad_4}', f'pads={pad_4}')
            repair_msg = (
                "CoreML MIL failed with `ValueError: Unknown input 'pads' for op 'conv'`.\n"
                f"Use `pad_type=\"custom\", pad={pad_4}`."
            )
        elif bug == "unpadded_width_bug":
            broken_code = champ_code.replace(f'pad_type="custom", pad={pad_4}', 'pad_type="valid"')
            repair_msg = (
                f"Output shape mismatch: expected `(1, {Cout}, 1, {W})`, got `(1, {Cout}, 1, {W - 2 * p_half})`.\n"
                f"Pass `pad_type=\"custom\", pad={pad_4}` on the `1x{K}` depthwise `mb.conv` to preserve spatial width `{W}`."
            )

        tasks.append({
            "task_id": f"m240_f1d_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f1d_dwsep_conv",
            "verify_meta": {"Cin": Cin, "Cmid": Cmid, "Cout": Cout, "H": H, "W": W, "kh": kh, "K": K, "pad": pad_4, "strides": st_2},
            "system_prompt": SYS_COREML_MIL,
            "prompt": (
                f"Implement `{fn}` as a 100% ANE-resident 4D `(1, {Cin}, {H}, {W})` FP16 CoreML MIL inverted-bottleneck "
                f"depthwise-separable block (`{Cin} -> {Cmid}` `1x1` + SiLU -> `{kh}x{K}` depthwise `groups={Cmid}`, `pad={pad_4}`, "
                f"`strides={st_2}` + SiLU -> `{Cmid} -> {Cout}` `1x1`). Return one ```python``` block.\n\n```python\n{base_code}\n```"
            ),
            "think": (
                f"1. Keep 4D NCHW `(1, {Cin}, {H}, {W})` FP16 layout throughout (`kW={K} <= 13` fits M1-M5 ANE hardware).\n"
                f"2. Run `1x1` expansion `{Cin} -> {Cmid}` first so channel count matches `groups={Cmid}` on the `{kh}x{K}` depthwise conv.\n"
                f"3. Specify `pad_type=\"custom\", pad={pad_4}, strides={st_2}, groups={Cmid}` and project `{Cmid} -> {Cout}` via `1x1 mb.conv`."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 1E: Prebaked Constant Tables Eliminating M1/M2 Decomposed sin/cos + INT8 Q4_X16_SAT Clipping (6 tasks, 3 with 2T) ---
    env_specs = [
        ("gabor_env_prebake", "compile_gabor_modulated_conv", 256, 512, 256, "sin_in_graph_bug"),
        ("dct_basis_prebake", "build_dct_envelope_projector", 384, 768, 192, "q4_unclipped_bug"),
        ("chirplet_env_prebake", "make_chirplet_carrier_mixer", 192, 384, 320, "sin_in_graph_bug"),
        ("hann_taper_prebake", "create_tapered_subband_conv", 320, 640, 128, None),
        ("cheby_pos_prebake", "build_chebyshev_gain_conv", 256, 512, 160, None),
        ("morlet_wave_prebake", "compile_morlet_envelope_block", 128, 256, 256, None),
    ]
    for idx, (slug, fn, C, H, S, bug) in enumerate(env_specs):
        base_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(freqs: np.ndarray, w_up: np.ndarray, w_dn: np.ndarray):
    # freqs: [{C}], w_up: [{H}, {C}], w_dn: [{C}, {H}]; input x: [1, {C}, 1, {S}] FP16
    t = np.arange({S}, dtype=np.float32).reshape(1, 1, 1, {S})
    ang = (freqs.astype(np.float32).reshape(1, {C}, 1, 1) * t).astype(np.float16)
    ku = np.ascontiguousarray(w_up, dtype=np.float16).reshape({H}, {C}, 1, 1)
    kd = np.ascontiguousarray(w_dn, dtype=np.float16).reshape({C}, {H}, 1, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, {C}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS14)
    def prog(x):
        a = mb.const(val=ang)
        scale = mb.add(x=np.float16(1.0), y=mb.mul(x=np.float16(0.25), y=mb.cos(x=a)))
        bias = mb.mul(x=np.float16(0.125), y=mb.sin(x=a))
        xm = mb.add(x=mb.mul(x=x, y=scale), y=bias)
        h = mb.silu(x=mb.conv(x=xm, weight=ku, pad_type="valid", strides=[1, 1]))
        return mb.add(x=x, y=mb.conv(x=h, weight=kd, pad_type="valid", strides=[1, 1]), name="y")
    return prog'''

        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def {fn}(freqs: np.ndarray, w_up: np.ndarray, w_dn: np.ndarray):
    t = np.arange({S}, dtype=np.float32).reshape(1, 1, 1, {S})
    ang32 = freqs.astype(np.float32).reshape(1, {C}, 1, 1) * t
    scale_np = np.ascontiguousarray(1.0 + 0.25 * np.cos(ang32), dtype=np.float16)
    bias_np = np.ascontiguousarray(0.125 * np.sin(ang32), dtype=np.float16)
    ku = np.ascontiguousarray(w_up, dtype=np.float16).reshape({H}, {C}, 1, 1)
    kd = np.ascontiguousarray(w_dn, dtype=np.float16).reshape({C}, {H}, 1, 1)
    spec = mb.TensorSpec(shape=(1, {C}, 1, {S}), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.macOS14)
    def prog(x):
        xm = mb.add(x=mb.mul(x=x, y=mb.const(val=scale_np)), y=mb.const(val=bias_np))
        xm_safe = mb.clip(x=xm, alpha=np.float16(-4094.0), beta=np.float16(4094.0))
        h = mb.silu(x=mb.conv(x=xm_safe, weight=ku, pad_type="valid", strides=[1, 1]))
        h_safe = mb.clip(x=h, alpha=np.float16(-4094.0), beta=np.float16(4094.0))
        delta = mb.conv(x=h_safe, weight=kd, pad_type="valid", strides=[1, 1])
        return mb.add(x=x, y=delta, name="y")
    return prog'''

        broken_code, repair_msg = "", ""
        if bug == "sin_in_graph_bug":
            broken_code = base_code
            repair_msg = (
                "Portability audit failed on M1/M2 (`ANE_OP_DECOMPOSED_ON_CHIP: sin/cos decompose on H13/H14 ANE`).\n"
                "Precompute `1 + 0.25*cos(ang)` and `0.125*sin(ang)` in NumPy FP16 outside `@mb.program` and add `[-4094, 4094]` `mb.clip` guards."
            )
        elif bug == "q4_unclipped_bug":
            broken_code = champ_code.replace("        xm_safe = mb.clip(x=xm, alpha=np.float16(-4094.0), beta=np.float16(4094.0))\n", "").replace("xm_safe", "xm")
            repair_msg = (
                "Canary verification reported `Q4_X16_SAT_ACTIVATION_CLIFF` at `|x| = 4100`.\n"
                "Clamp activations feeding `mb.conv` layers with `mb.clip(x=..., alpha=np.float16(-4094.0), beta=np.float16(4094.0))`."
            )

        tasks.append({
            "task_id": f"m240_f1e_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f1e_prebaked_env",
            "verify_meta": {"C": C, "H": H, "S": S},
            "system_prompt": SYS_COREML_MIL,
            "prompt": (
                f"Make `{fn}` (`C={C}, H={H}, S={S}`) `UNIVERSAL_APPLE_SILICON` clean across M1..M5 and safe against "
                "`Q4_X16_SAT` (`|x| <= 4094`) activation overflow by eliminating in-graph `mb.sin`/`mb.cos` on static "
                f"`freqs` and adding `mb.clip` guards. Return one ```python``` block.\n\n```python\n{base_code}\n```"
            ),
            "think": (
                "1. `ang` depends only on static `freqs` and sequence index `0..S-1`, while in-graph `sin`/`cos` fail M1/M2 universal portability.\n"
                "2. Prebake `scale_np = (1 + 0.25*cos(ang)).astype(np.float16)` and `bias_np = (0.125*sin(ang)).astype(np.float16)` on host.\n"
                "3. Clamp activations to `[-4094.0, 4094.0]` in FP16 before each `1x1 mb.conv`."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    return tasks


def _build_family2_python_coreml_and_anesuggest_tasks() -> list[dict[str, Any]]:
    """24 distinct Python CoreML warm-cache + `metal-xray ane-suggest` tasks (12 with 2T = 36 rows)."""
    tasks: list[dict[str, Any]] = []

    # --- Subfamily 2A: Warm-Cached `CPU_AND_NE` Python Offload + Small-S Crossover (12 tasks, 6 with 2T) ---
    cache_specs = [
        ("rerank_cross_mlp", "ane_cached_reranker_mlp", 512, 1536, 32, "silu", "reconvert_every_call_bug"),
        ("embed_whitening_ffn", "run_whitening_adapter_ane", 384, 1152, 32, "gelu", "no_small_s_fallback_bug"),
        ("audio_vad_frame_mlp", "score_vad_frames_coreml", 256, 768, 48, "relu", "wrong_axis_pack_bug"),
        ("doc_chunk_projector", "project_doc_chunks_ane", 768, 2048, 32, "silu", "reconvert_every_call_bug"),
        ("recommend_twotower", "eval_user_tower_ane", 512, 1024, 32, "gelu", "dtype_info_bug"),
        ("timeseries_patch_mlp", "run_patch_forecaster_ane", 320, 960, 32, "silu", "wrong_axis_pack_bug"),
        ("graph_node_upd_ane", "apply_node_mlp_coreml", 384, 1024, 32, "relu", None),
        ("chem_fp_scorer_ane", "score_fingerprints_ane", 512, 1536, 32, "silu", None),
        ("ocr_line_encoder_ane", "encode_ocr_strips_ane", 256, 1024, 48, "gelu", None),
        ("ads_ctr_wide_mlp", "predict_ctr_hidden_ane", 640, 1920, 32, "silu", None),
        ("log_anomaly_ae_ane", "eval_log_autoencoder_ane", 384, 768, 32, "relu", None),
        ("pose_keypoint_lifter", "lift_pose_frames_ane", 256, 768, 48, "silu", None),
    ]
    for idx, (slug, fn, D, H, s_star, act, bug) in enumerate(cache_specs):
        np_act = {
            "silu": "(g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0))))",
            "gelu": "(0.5 * g * (1.0 + np.tanh(0.79788456 * (g + 0.044715 * g * g * g))))",
            "relu": "np.maximum(g, 0.0)",
        }[act]
        base_code = f'''import numpy as np

def _check_{slug}_inputs(frames: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> None:
    if frames.ndim != 2 or frames.shape[1] != {D}:
        raise ValueError("Expected [S, {D}] batch matrix in {slug}")
    if wg.shape != ({H}, {D}) or wu.shape != ({H}, {D}) or wd.shape != ({D}, {H}):
        raise ValueError("Weight matrix geometry mismatch in {slug}")

def {fn}(x_sc: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    _check_{slug}_inputs(x_sc, w_gate, w_up, w_down)
    g = np.matmul(x_sc, np.swapaxes(w_gate, 0, 1))
    val_proj = np.matmul(x_sc, np.swapaxes(w_up, 0, 1))
    hidden_prod = {np_act} * val_proj
    delta_proj = np.matmul(hidden_prod, np.swapaxes(w_down, 0, 1))
    return np.asarray(x_sc + delta_proj, dtype=np.float32)'''

        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

_COMPILED_{slug.upper()}_REGISTRY: dict[tuple[int, int, int, int], ct.models.MLModel] = {{}}

def _cpu_eager_{slug}(frames: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    g = frames @ w_gate.T
    u = frames @ w_up.T
    gated = {np_act} * u
    return (frames + gated @ w_down.T).astype(np.float32)

def _fetch_compiled_{slug}(n_steps: int, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> ct.models.MLModel:
    sig = (n_steps, id(w_gate), id(w_up), id(w_down))
    cached = _COMPILED_{slug.upper()}_REGISTRY.get(sig)
    if cached is not None:
        return cached
    hid_c, in_c = int(w_gate.shape[0]), int(w_gate.shape[1])
    f_gate = np.ascontiguousarray(w_gate, dtype=np.float16).reshape(hid_c, in_c, 1, 1)
    f_up = np.ascontiguousarray(w_up, dtype=np.float16).reshape(hid_c, in_c, 1, 1)
    f_dn = np.ascontiguousarray(w_down, dtype=np.float16).reshape(in_c, hid_c, 1, 1)
    port_in = mb.TensorSpec(shape=(1, in_c, 1, n_steps), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[port_in], opset_version=ct.target.macOS15)
    def {slug}_kernel(inp_4d):
        a_br = mb.{act}(x=mb.conv(x=inp_4d, weight=f_gate, pad_type="valid", strides=[1, 1]))
        b_br = mb.conv(x=inp_4d, weight=f_up, pad_type="valid", strides=[1, 1])
        dn_br = mb.conv(x=mb.mul(x=a_br, y=b_br), weight=f_dn, pad_type="valid", strides=[1, 1])
        return mb.add(x=inp_4d, y=dn_br, name="out_4d")

    compiled = ct.convert(
        {slug}_kernel,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    _COMPILED_{slug.upper()}_REGISTRY[sig] = compiled
    return compiled

def {fn}(x_sc: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    if x_sc.ndim != 2:
        raise ValueError("Expected 2D [S, D] activation matrix in {slug}")
    n_steps, in_c = int(x_sc.shape[0]), int(x_sc.shape[1])
    if n_steps < {s_star}:
        return _cpu_eager_{slug}(x_sc, w_gate, w_up, w_down)
    runner = _fetch_compiled_{slug}(n_steps, w_gate, w_up, w_down)
    planar_in = np.ascontiguousarray(x_sc.T, dtype=np.float16).reshape(1, in_c, 1, n_steps)
    planar_out = runner.predict({{"inp_4d": planar_in}})["out_4d"]
    return np.ascontiguousarray(planar_out[0, :, 0, :].T, dtype=np.float32)'''

        broken_code, repair_msg = "", ""
        if bug == "reconvert_every_call_bug":
            broken_code = champ_code.replace("    cached = _COMPILED_" + slug.upper() + "_REGISTRY.get(sig)\n    if cached is not None:\n        return cached\n", "")
            repair_msg = (
                "Timed warm evaluation failed (`speedup = 0.04x`): `ct.convert(...)` recompiled the `.mlpackage` on every call!\n"
                "Return the cached `MLModel` from the module-level registry on cache hit."
            )
        elif bug == "no_small_s_fallback_bug":
            broken_code = champ_code.replace(f"if n_steps < {s_star}:", "if False:")
            repair_msg = (
                "Small-batch `S=1` decode canary regressed (`0.12x` due to ~250 us CoreML/IOSurface dispatch overhead).\n"
                f"Gate `n_steps < {s_star}` onto the fast in-memory NumPy/BLAS fallback."
            )
        elif bug == "wrong_axis_pack_bug":
            broken_code = champ_code.replace("np.ascontiguousarray(x_sc.T, dtype=np.float16).reshape(1, in_c, 1, n_steps)", "np.ascontiguousarray(x_sc, dtype=np.float16).reshape(1, in_c, 1, n_steps)")
            repair_msg = (
                f"Numerical parity failed on `S=128` (`rel_err = 0.99 > 0.04`): `x_sc` is `[S, {D}]`, so reshaping directly to `(1, {D}, 1, S)` "
                "without transposing `x_sc.T` scrambles channels and sequence positions!"
            )
        elif bug == "dtype_info_bug":
            broken_code = champ_code.replace("dtype=ct.converters.mil.mil.types.fp16", "dtype=np.float16")
            repair_msg = (
                "CoreML MIL failed with `AttributeError: type object 'numpy.float16' has no attribute '__type_info__'`.\n"
                "Use `dtype=ct.converters.mil.mil.types.fp16` inside `mb.TensorSpec(...)`."
            )

        tasks.append({
            "task_id": f"m240_f2a_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "coreml_mil_ane",
            "fence": "python",
            "verify_family": "f2a_py_cached_offload",
            "verify_meta": {"D": D, "H": H, "s_star": s_star, "act": act},
            "system_prompt": SYS_PY_COREML_RUNTIME,
            "prompt": (
                f"Accelerate `{fn}` (`D={D}, H={H}`) on Apple Neural Engine via public `coremltools` (`CPU_AND_NE`) "
                f"using a module-level compiled model cache and a small-batch (`S < {s_star}`) NumPy/Accelerate fallback "
                f"so `S=1` never regresses and `S >= {s_star}` runs warm on ANE in `4D [1, {D}, 1, S]` layout. Return one ```python``` block.\n\n```python\n{base_code}\n```"
            ),
            "think": (
                f"1. Cache `ct.convert(..., compute_units=ct.ComputeUnit.CPU_AND_NE)` by `(s_len, id(w_gate), id(w_up), id(w_down))` so warm calls pay 0 compile cost.\n"
                f"2. Bypass CoreML when `s_len < {s_star}` to avoid the ~200 us IOSurface floor on tiny batches.\n"
                f"3. Transpose `x_sc.T` (`[{D}, S]`) -> `(1, {D}, 1, S)` FP16 before `model.predict` and transpose `y4[0, :, 0, :].T` back to `[S, {D}]` FP32."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 2B: `metal-xray ane-suggest` Strict-Universal Candidate Modules (12 tasks, 6 with 2T) ---
    suggest_specs = [
        ("conf_dw7_512", 512, 1536, 256, 7, "randomstate_attr_bug"),
        ("convnext_1d_dw9_384", 384, 1536, 384, 9, "bad_dw_pad_bug"),
        ("audio_front_dw5_640", 640, 1920, 192, 5, "underscore_helper_bug"),
        ("lidar_bev_dw11_256", 256, 1024, 512, 11, "broadcast_ref_bug"),
        ("biosig_dw13_320", 320, 1280, 256, 13, "kw15_too_wide_bug"),
        ("radar_pulse_dw7_448", 448, 1344, 256, 7, "pad_kw_bug"),
        ("speech_enc_dw9_512", 512, 2048, 320, 9, None),
        ("seismic_1d_dw5_384", 384, 1152, 256, 5, None),
        ("genomic_motif_dw11_256", 256, 768, 384, 11, None),
        ("sonar_beam_dw7_320", 320, 960, 384, 7, None),
        ("vision_token_dw5_512", 512, 1536, 192, 5, None),
        ("ecg_rhythm_dw9_256", 256, 1024, 256, 9, None),
    ]
    for idx, (slug, C, H, S, K, bug) in enumerate(suggest_specs):
        p = K // 2
        seed_v = 101 + idx
        champ_code = f'''import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

SHAPE = (1, {C}, 1, {S})
RNG = np.random.default_rng({seed_v})
W_DW = (RNG.standard_normal(({C}, 1, 1, {K})) * 0.08).astype(np.float16)
W_GATE = (RNG.standard_normal(({H}, {C}, 1, 1)) * 0.04).astype(np.float16)
W_UP = (RNG.standard_normal(({H}, {C}, 1, 1)) * 0.04).astype(np.float16)
W_DOWN = (RNG.standard_normal(({C}, {H}, 1, 1)) * 0.04).astype(np.float16)

def make_coreml_program(mb_in, ct_in):
    spec = mb_in.TensorSpec(shape=SHAPE, dtype=ct_in.converters.mil.mil.types.fp16)

    @mb_in.program(input_specs=[spec], opset_version=ct_in.target.macOS14)
    def prog(x):
        dw = mb_in.conv(x=x, weight=W_DW, pad_type="custom", pad=[0, 0, {p}, {p}], strides=[1, 1], groups={C})
        u0 = mb_in.add(x=x, y=dw)
        g = mb_in.silu(x=mb_in.conv(x=u0, weight=W_GATE, pad_type="valid", strides=[1, 1]))
        v = mb_in.conv(x=u0, weight=W_UP, pad_type="valid", strides=[1, 1])
        proj = mb_in.conv(x=mb_in.mul(x=g, y=v), weight=W_DOWN, pad_type="valid", strides=[1, 1])
        return mb_in.add(x=u0, y=proj, name="y")

    return prog

def reference(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    xp = np.pad(xf, ((0, 0), (0, 0), (0, 0), ({p}, {p})), mode="constant")
    wd = W_DW.astype(np.float32)[:, 0, 0, :]
    dw = np.zeros_like(xf)
    for k in range({K}):
        dw += xp[:, :, :, k : k + {S}] * wd[:, k].reshape(1, {C}, 1, 1)
    u0 = xf + dw
    u2d = u0[0, :, 0, :]
    g = W_GATE.astype(np.float32)[:, :, 0, 0] @ u2d
    g = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    v = W_UP.astype(np.float32)[:, :, 0, 0] @ u2d
    out = u2d + W_DOWN.astype(np.float32)[:, :, 0, 0] @ (g * v)
    return out.reshape(1, {C}, 1, {S}).astype(np.float32)

def baseline(x: np.ndarray) -> np.ndarray:
    return reference(x)'''

        broken_code, repair_msg = "", ""
        if bug == "randomstate_attr_bug":
            broken_code = champ_code.replace(f"np.random.default_rng({seed_v})", f"np.random.RandomState({seed_v})").replace("standard_normal((", "randn(*(")
            repair_msg = (
                "Static candidate validator rejected `.RandomState`: use `np.random.default_rng(seed)` and `.standard_normal(shape)` "
                "so the candidate passes strict `metal-xray ane-suggest` AST checks across all versions."
            )
        elif bug == "bad_dw_pad_bug":
            broken_code = champ_code.replace(f'pad_type="custom", pad=[0, 0, {p}, {p}]', 'pad_type="valid"')
            repair_msg = (
                f"CoreML MIL failed with `ValueError: Incompatible dim 3 in shapes (1, {C}, 1, {S}) vs (1, {C}, 1, {S - 2 * p})`.\n"
                f"Use `pad_type=\"custom\", pad=[0, 0, {p}, {p}]` on the `1x{K}` depthwise conv so output width equals `{S}`."
            )
        elif bug == "underscore_helper_bug":
            broken_code = champ_code.replace("def reference(", "def _ref_helper(z): return z\ndef reference(")
            repair_msg = "Static check failed: `_`-prefixed identifiers (`_ref_helper`) are forbidden in `ane-suggest` candidates. Remove `_`-prefixed names."
        elif bug == "broadcast_ref_bug":
            broken_code = champ_code.replace(f"wd[:, k].reshape(1, {C}, 1, 1)", "wd[:, k]")
            repair_msg = (
                f"Verifier failed with `ValueError: operands could not be broadcast together with shapes (1,{C},1,{S}) ({C},)` in `reference(x)`.\n"
                f"Reshape `wd[:, k]` to `(1, {C}, 1, 1)` when accumulating depthwise taps."
            )
        elif bug == "kw15_too_wide_bug":
            broken_code = champ_code.replace(f", {K}))", ", 15))").replace(f"range({K})", "range(15)").replace(f"{p}, {p}", "7, 7")
            repair_msg = (
                "`strict-universal` portability gate failed: `ANE_CONV_KERNEL_TOO_WIDE: kW=15 > 13 on M1-M3`.\n"
                f"Keep depthwise spatial kernel width `kW = {K} <= 13` with `pad=[0, 0, {p}, {p}]`."
            )
        elif bug == "pad_kw_bug":
            broken_code = champ_code.replace('pad_type="valid"', 'padding="valid"')
            repair_msg = "CoreML MIL failed with `ValueError: Unknown input 'padding' for op 'conv'`. Use `pad_type=\"valid\"`."

        tasks.append({
            "task_id": f"m240_f2b_{idx:02d}_{slug}",
            "function_name": "make_coreml_program",
            "domain": "aneforge_e5rt_ane",
            "fence": "python",
            "verify_family": "f2b_ane_suggest_module",
            "verify_meta": {"C": C, "H": H, "S": S, "K": K},
            "system_prompt": SYS_ANE_SUGGEST,
            "prompt": (
                f"Write a self-contained `metal-xray ane-suggest --backend coreml --portability strict-universal` Python "
                f"candidate module for a `1x{K}` depthwise-conv + `{C} -> {H} -> {C}` SwiGLU residual Conformer block at "
                f"`SHAPE = (1, {C}, 1, {S})` (`0 < weights <= 16 MiB`, `np.random.default_rng`, zero `_`-prefixed names). "
                "Define `SHAPE`, `make_coreml_program(mb, ct)`, `reference(x)`, and `baseline(x)` in one ```python``` block."
            ),
            "think": (
                f"1. Set `SHAPE = (1, {C}, 1, {S})` (`kW={K} <= 13`, total FP16 weights `~{(2*(C*K + 3*C*H))/(1024**2):.2f} MiB <= 16 MiB`, all channels `<= 12,288` -> M1..M5 `strict-universal`).\n"
                f"2. Use `pad_type=\"custom\", pad=[0, 0, {p}, {p}], strides=[1, 1], groups={C}` on the `1x{K}` depthwise conv so spatial width stays `{S}`.\n"
                "3. Implement exact FP32 NumPy `reference(x)` matching the residual depthwise + SwiGLU graph with zero `_`-prefixed names."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    return tasks


def _build_family3_objc_iosurface_and_hybrid_tasks() -> list[dict[str, Any]]:
    """28 distinct Objective-C zero-copy 64B IOSurface + concurrent ANE+Metal tasks (16 with 2T = 44 rows)."""
    tasks: list[dict[str, Any]] = []

    # --- Subfamily 3A: Zero-Copy 64B-Strided CVPixelBuffer / IOSurface CoreML Runner (14 tasks, 8 with 2T) ---
    ios_specs = [
        ("spec_stem_ios", "run_spectral_iosurface_ane", 128, 256, "XRAY_SPEC_STEM_MLMODELC", "raw_px_dict_bug"),
        ("mel_filter_ios", "eval_mel_frontend_iosurface", 96, 192, "XRAY_MEL_FRONT_MLMODELC", "unaligned_stride_bug"),
        ("beam_cov_ios", "exec_beam_proj_iosurface", 160, 320, "XRAY_BEAM_PROJ_MLMODELC", "options_nil_bug"),
        ("lidar_vox_ios", "run_voxel_mlp_iosurface", 128, 128, "XRAY_VOXEL_MLP_MLMODELC", "cvtss_x86_bug"),
        ("ecg_conv_ios", "eval_ecg_stem_iosurface", 64, 128, "XRAY_ECG_STEM_MLMODELC", "cblas_depr_bug"),
        ("radar_cfar_ios", "exec_cfar_head_iosurface", 192, 192, "XRAY_CFAR_HEAD_MLMODELC", "raw_px_dict_bug"),
        ("oct_bscan_ios", "run_bscan_denoise_iosurface", 128, 256, "XRAY_BSCAN_MLMODELC", "unaligned_stride_bug"),
        ("knn_shard_ios", "score_knn_shard_iosurface", 256, 512, "XRAY_KNN_SHARD_MLMODELC", "compute_all_bug"),
        ("sar_azim_ios", "eval_sar_azimuth_iosurface", 128, 128, "XRAY_SAR_AZIM_MLMODELC", None),
        ("fMRI_glm_ios", "exec_fmri_voxel_iosurface", 96, 192, "XRAY_FMRI_GLM_MLMODELC", None),
        ("hsi_unmix_ios", "run_hyperspec_unmix_iosurface", 160, 160, "XRAY_HSI_UNMIX_MLMODELC", None),
        ("audio_sep_ios", "eval_masknet_iosurface", 128, 256, "XRAY_MASKNET_MLMODELC", None),
        ("pose_lift_ios", "exec_pose_lifter_iosurface", 192, 384, "XRAY_POSE_LIFT_MLMODELC", None),
        ("ct_sinogram_ios", "run_sinogram_filter_iosurface", 128, 128, "XRAY_SINOGRAM_MLMODELC", None),
    ]
    for idx, (slug, fn, Cin, Cout, env_var, bug) in enumerate(ios_specs):
        base_code = f'''#include <stddef.h>

void {fn}(const float* x_cs, const float* w_fallback, float* y_cs, int C_in, int C_out, int S) {{
    // x_cs: [C_in, S] row-major FP32; w_fallback: [C_out, C_in] FP32; y_cs: [C_out, S] row-major FP32
    for (int o = 0; o < C_out; ++o) {{
        for (int s = 0; s < S; ++s) {{
            float acc = 0.0f;
            for (int c = 0; c < C_in; ++c) acc += w_fallback[o * C_in + c] * x_cs[c * S + s];
            y_cs[o * S + s] = acc;
        }}
    }}
}}'''

        champ_code = f'''#define ACCELERATE_NEW_LAPACK 1
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

static MLModel* _load_cached_ane_{slug}(NSString* path) {{
    static NSMutableDictionary<NSString*, MLModel*>* cache = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{{ cache = [NSMutableDictionary new]; }});
    @synchronized(cache) {{
        MLModel* m = cache[path];
        if (!m) {{
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            NSError* err = nil;
            m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:cfg error:&err];
            if (m) cache[path] = m;
        }}
        return m;
    }}
}}

static CVPixelBufferRef _make_ios_fp16_{slug}(int width, int height, size_t* stride_elems) {{
    NSDictionary* attrs = @{{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{{}},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
    }};
    CVPixelBufferRef px = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)width, (size_t)height,
                            kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)attrs, &px) != kCVReturnSuccess || !px) {{
        return NULL;
    }}
    *stride_elems = IOSurfaceGetBytesPerRow(CVPixelBufferGetIOSurface(px)) / sizeof(_Float16);
    return px;
}}

void {fn}(const float* x_cs, const float* w_fallback, float* y_cs, int C_in, int C_out, int S) {{
    const char* mlc_c = getenv("{env_var}");
    if (S < 32 || !mlc_c || !mlc_c[0]) {{
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C_out, S, C_in, 1.0f, w_fallback, C_in, x_cs, S, 0.0f, y_cs, S);
        return;
    }}
    @autoreleasepool {{
        MLModel* model = _load_cached_ane_{slug}([NSString stringWithUTF8String:mlc_c]);
        if (!model) {{
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C_out, S, C_in, 1.0f, w_fallback, C_in, x_cs, S, 0.0f, y_cs, S);
            return;
        }}
        NSString* inName = model.modelDescription.inputDescriptionsByName.allKeys.firstObject ?: @"x";
        NSString* outName = model.modelDescription.outputDescriptionsByName.allKeys.firstObject ?: @"y";
        size_t in_st = 0, out_st = 0;
        CVPixelBufferRef in_px = _make_ios_fp16_{slug}(S, C_in, &in_st);
        CVPixelBufferRef out_px = _make_ios_fp16_{slug}(S, C_out, &out_st);
        if (!in_px || !out_px) {{
            if (in_px) CVPixelBufferRelease(in_px);
            if (out_px) CVPixelBufferRelease(out_px);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C_out, S, C_in, 1.0f, w_fallback, C_in, x_cs, S, 0.0f, y_cs, S);
            return;
        }}
        CVPixelBufferLockBaseAddress(in_px, 0);
        _Float16* dst = (_Float16*)CVPixelBufferGetBaseAddress(in_px);
        for (int c = 0; c < C_in; ++c) {{
            _Float16* row = dst + (size_t)c * in_st;
            const float* src = x_cs + (size_t)c * (size_t)S;
            for (int s = 0; s < S; ++s) row[s] = (_Float16)src[s];
        }}
        CVPixelBufferUnlockBaseAddress(in_px, 0);

        MLMultiArray* in_arr = [[MLMultiArray alloc] initWithPixelBuffer:in_px shape:@[@1, @(C_in), @1, @(S)]];
        MLMultiArray* out_arr = [[MLMultiArray alloc] initWithPixelBuffer:out_px shape:@[@1, @(C_out), @1, @(S)]];
        NSError* err = nil;
        MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{{inName: in_arr}} error:&err];
        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = @{{outName: out_arr}};
        id<MLFeatureProvider> res = [model predictionFromFeatures:fp options:opts error:&err];
        if (!res || err) {{
            CVPixelBufferRelease(in_px);
            CVPixelBufferRelease(out_px);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C_out, S, C_in, 1.0f, w_fallback, C_in, x_cs, S, 0.0f, y_cs, S);
            return;
        }}
        CVPixelBufferLockBaseAddress(out_px, kCVPixelBufferLock_ReadOnly);
        const _Float16* out_base = (const _Float16*)CVPixelBufferGetBaseAddress(out_px);
        for (int o = 0; o < C_out; ++o) {{
            const _Float16* row = out_base + (size_t)o * out_st;
            float* yrow = y_cs + (size_t)o * (size_t)S;
            for (int s = 0; s < S; ++s) yrow[s] = (float)row[s];
        }}
        CVPixelBufferUnlockBaseAddress(out_px, kCVPixelBufferLock_ReadOnly);
        CVPixelBufferRelease(in_px);
        CVPixelBufferRelease(out_px);
    }}
}}'''

        broken_code, repair_msg = "", ""
        if bug == "raw_px_dict_bug":
            broken_code = champ_code.replace("opts.outputBackings = @{outName: out_arr};", "opts.outputBackings = @{outName: out_px};")
            repair_msg = (
                "Clang failed with `error: collection element of type 'CVPixelBufferRef' (aka 'struct __CVBuffer *') is not an Objective-C object`.\n"
                "Bind `out_arr` (`[[MLMultiArray alloc] initWithPixelBuffer:out_px shape:...]`) or `(__bridge id)out_px` in `opts.outputBackings`."
            )
        elif bug == "unaligned_stride_bug":
            broken_code = champ_code.replace("(size_t)c * in_st", "(size_t)c * (size_t)S").replace("(size_t)o * out_st", "(size_t)o * (size_t)S")
            repair_msg = (
                "Prime-width canary `S=147` failed (`max_err = 0.89`): 64-byte IOSurface row alignment pads `bytesPerRow` to `160` `_Float16` elements (`in_st != S`).\n"
                "Index each channel row by `c * in_st` and `o * out_st` (`IOSurfaceGetBytesPerRow / sizeof(_Float16)`)."
            )
        elif bug == "options_nil_bug":
            broken_code = champ_code.replace("[model predictionFromFeatures:fp options:opts error:&err]", "[model predictionFromFeatures:fp options:nil error:&err]")
            repair_msg = (
                "Clang failed `-Wnonnull` (`null passed to a callee that requires a non-null argument` at `options:nil`) and broke zero-copy `outputBackings`.\n"
                "Pass non-nil `MLPredictionOptions* opts` with `opts.outputBackings = @{outName: out_arr}`."
            )
        elif bug == "cvtss_x86_bug":
            broken_code = champ_code.replace("(_Float16)src[s]", "_cvtss_sh(src[s], 0)")
            repair_msg = (
                "Clang ARM64 failed with `error: call to undeclared function '_cvtss_sh'` (x86 F16C intrinsic does not exist on Apple Silicon).\n"
                "Use native Clang ARM64 `_Float16` casts `(_Float16)src[s]` and `(float)row[s]`."
            )
        elif bug == "cblas_depr_bug":
            broken_code = champ_code.replace('#define ACCELERATE_NEW_LAPACK 1\n#pragma clang diagnostic ignored "-Wdeprecated-declarations"\n', "")
            repair_msg = (
                "macOS SDK emitted CBLAS deprecation diagnostics on `cblas_sgemm`.\n"
                "Add `#define ACCELERATE_NEW_LAPACK 1` and `#pragma clang diagnostic ignored \"-Wdeprecated-declarations\"` before `#include <Accelerate/Accelerate.h>`."
            )
        elif bug == "compute_all_bug":
            broken_code = champ_code.replace("MLComputeUnitsCPUAndNeuralEngine", "MLComputeUnitsAll")
            repair_msg = (
                "Hybrid concurrency check failed: `MLComputeUnitsAll` lets CoreML hijack the Metal GPU instead of pinning to ANE.\n"
                "Set `cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine`."
            )

        tasks.append({
            "task_id": f"m240_f3a_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "objc_iosurface_ane",
            "fence": "objc",
            "verify_family": "f3a_objc_iosurface",
            "verify_meta": {"Cin": Cin, "Cout": Cout, "env_var": env_var},
            "system_prompt": SYS_OBJC_IOSURFACE_HYBRID,
            "prompt": (
                f"Rewrite `{fn}` (`C_in={Cin}, C_out={Cout}`) in Objective-C (`-fobjc-arc`) to execute the precompiled `.mlmodelc` "
                f"at `${env_var}` on the ANE (`MLComputeUnitsCPUAndNeuralEngine`) using zero-copy `kCVPixelFormatType_OneComponent16Half` "
                "`IOSurface`-backed `CVPixelBuffer`s (`outputBackings`), exact 64-byte row-stride handling for unaligned `S` (e.g. `S=147`), "
                f"model caching, and an `S < 32` `Accelerate` `cblas_sgemm` crossover fallback. Return one ```objc``` block.\n\n```c\n{base_code}\n```"
            ),
            "think": (
                "1. Define `ACCELERATE_NEW_LAPACK 1` before `<Accelerate/Accelerate.h>` and fall back to `cblas_sgemm` when `S < 32` or env path is unset.\n"
                "2. Cache `MLModel` configured with `MLComputeUnitsCPUAndNeuralEngine`.\n"
                "3. Allocate `kCVPixelFormatType_OneComponent16Half` IOSurface `CVPixelBuffer`s, query `IOSurfaceGetBytesPerRow / sizeof(_Float16)` for unaligned `S`, "
                "wrap both input and output in `MLMultiArray initWithPixelBuffer:shape:`, and pass non-nil `MLPredictionOptions` with `opts.outputBackings`."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 3B: Concurrent Dual-Stream ANE (IOSurface) + Metal GPU (MTLCommandBuffer) Hybrid (14 tasks, 8 with 2T) ---
    hyb_specs = [
        ("dual_trunk_sidecar_256", "eval_concurrent_ane_gpu_mixer", 256, "XRAY_HYB_MIXER_MLMODELC", "serial_wait_before_ane_bug"),
        ("dual_audio_denoise_384", "run_hybrid_ane_metal_denoiser", 384, "XRAY_HYB_DENOISE_MLMODELC", "options_nil_bug"),
        ("dual_vision_fuse_512", "exec_concurrent_iosurface_metal_fuse", 512, "XRAY_HYB_VISION_MLMODELC", "stride_s147_bug"),
        ("dual_radar_doppler_256", "step_hybrid_ane_gpu_doppler", 256, "XRAY_HYB_DOPPLER_MLMODELC", "cblas_depr_bug"),
        ("dual_mri_sense_384", "apply_concurrent_sense_ane_gpu", 384, "XRAY_HYB_SENSE_MLMODELC", "raw_px_bug"),
        ("dual_lidar_bev_512", "run_dual_stream_bev_ane_metal", 512, "XRAY_HYB_BEV_MLMODELC", "no_s8_guard_bug"),
        ("dual_speech_conformer_256", "eval_hybrid_conformer_ane_gpu", 256, "XRAY_HYB_CONF_MLMODELC", "compute_all_bug"),
        ("dual_seismic_fwi_384", "step_concurrent_fwi_ane_metal", 384, "XRAY_HYB_FWI_MLMODELC", "serial_wait_before_ane_bug"),
        ("dual_sonar_cbf_256", "exec_hybrid_sonar_ane_gpu", 256, "XRAY_HYB_SONAR_MLMODELC", None),
        ("dual_geno_align_384", "run_concurrent_embed_ane_gpu", 384, "XRAY_HYB_GENO_MLMODELC", None),
        ("dual_astro_clean_256", "apply_hybrid_deconvolve_ane_gpu", 256, "XRAY_HYB_ASTRO_MLMODELC", None),
        ("dual_ecg_lead_256", "eval_dual_stream_ecg_ane_metal", 256, "XRAY_HYB_ECG_MLMODELC", None),
        ("dual_hsi_fuse_384", "exec_concurrent_hsi_ane_metal", 384, "XRAY_HYB_HSI_MLMODELC", None),
        ("dual_fin_mc_512", "run_hybrid_factor_ane_metal", 512, "XRAY_HYB_FACTOR_MLMODELC", None),
    ]
    for idx, (slug, fn, C, env_var, bug) in enumerate(hyb_specs):
        base_code = f'''#include <math.h>
void {fn}(const float* x, const float* w_ane, const float* w_gpu, const float* gate, float* y, int C, int S) {{
    // y[c, s] = gate[c] * (w_ane @ x)[c, s] + (1 - gate[c]) * silu((w_gpu @ x)[c, s])
    for (int c = 0; c < C; ++c) {{
        float g = gate[c];
        for (int s = 0; s < S; ++s) {{
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < C; ++k) {{
                float xv = x[k * S + s];
                a += w_ane[c * C + k] * xv;
                b += w_gpu[c * C + k] * xv;
            }}
            float sb = b / (1.0f + expf(-b));
            y[c * S + s] = g * a + (1.0f - g) * sb;
        }}
    }}
}}'''

        champ_code = f'''#define ACCELERATE_NEW_LAPACK 1
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>

static NSString* const kGpuSiluSrc_{slug} =
    @"#include <metal_stdlib>\\n"
    @"using namespace metal;\\n"
    @"struct Dims {{ uint C; uint S; uint st; }};\\n"
    @"kernel void gpu_branch_fuse(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],\\n"
    @"                            device const half* ane_out [[buffer(2)]], device const float* gate [[buffer(3)]],\\n"
    @"                            device float* y [[buffer(4)]], constant Dims& d [[buffer(5)]],\\n"
    @"                            uint2 gid [[thread_position_in_grid]]) {{\\n"
    @"    if (gid.x >= d.S || gid.y >= d.C) return;\\n"
    @"    float acc = 0.0f;\\n"
    @"    for (uint k = 0; k < d.C; ++k) acc += w[gid.y * d.C + k] * x[k * d.S + gid.x];\\n"
    @"    float sb = acc / (1.0f + exp(-acc));\\n"
    @"    float a = float(ane_out[gid.y * d.st + gid.x]);\\n"
    @"    float g = gate[gid.y];\\n"
    @"    y[gid.y * d.S + gid.x] = g * a + (1.0f - g) * sb;\\n"
    @"}}\\n";

static void _cpu_fallback_{slug}(const float* x, const float* w_ane, const float* w_gpu, const float* gate, float* y, int C, int S) {{
    float* tmp_a = (float*)malloc((size_t)C * (size_t)S * sizeof(float));
    float* tmp_b = (float*)malloc((size_t)C * (size_t)S * sizeof(float));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C, 1.0f, w_ane, C, x, S, 0.0f, tmp_a, S);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C, 1.0f, w_gpu, C, x, S, 0.0f, tmp_b, S);
    for (int c = 0; c < C; ++c) {{
        float g = gate[c], ng = 1.0f - g;
        for (int s = 0; s < S; ++s) {{
            float b = tmp_b[c * S + s];
            y[c * S + s] = g * tmp_a[c * S + s] + ng * (b / (1.0f + expf(-b)));
        }}
    }}
    free(tmp_a);
    free(tmp_b);
}}

void {fn}(const float* x, const float* w_ane, const float* w_gpu, const float* gate, float* y, int C, int S) {{
    const char* mlc_c = getenv("{env_var}");
    if (S < 32 || !mlc_c || !mlc_c[0]) {{
        _cpu_fallback_{slug}(x, w_ane, w_gpu, gate, y, C, S);
        return;
    }}
    @autoreleasepool {{
        static id<MTLDevice> dev = nil;
        static id<MTLCommandQueue> q = nil;
        static id<MTLComputePipelineState> pso_mat = nil;
        static NSMutableDictionary<NSString*, MLModel*>* mcache = nil;
        static dispatch_once_t once;
        dispatch_once(&once, ^{{
            dev = MTLCreateSystemDefaultDevice();
            if (dev) {{
                q = [dev newCommandQueue];
                NSError* e = nil;
                NSString* ms = @"#include <metal_stdlib>\\nusing namespace metal;\\nstruct D {{ uint C; uint S; }};\\n"
                               @"kernel void gmat(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], "
                               @"device float* out [[buffer(2)]], constant D& d [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {{"
                               @"if (gid.x >= d.S || gid.y >= d.C) return; float s = 0.0f; "
                               @"for (uint k = 0; k < d.C; ++k) s += w[gid.y * d.C + k] * x[k * d.S + gid.x]; "
                               @"out[gid.y * d.S + gid.x] = s / (1.0f + exp(-s)); }}";
                id<MTLLibrary> lib = [dev newLibraryWithSource:ms options:nil error:&e];
                if (lib) pso_mat = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gmat"] error:&e];
            }}
            mcache = [NSMutableDictionary new];
        }});
        NSString* path = [NSString stringWithUTF8String:mlc_c];
        MLModel* model = nil;
        @synchronized(mcache) {{
            model = mcache[path];
            if (!model) {{
                MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                NSError* err = nil;
                model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:cfg error:&err];
                if (model) mcache[path] = model;
            }}
        }}
        if (!model || !dev || !pso_mat) {{
            _cpu_fallback_{slug}(x, w_ane, w_gpu, gate, y, C, S);
            return;
        }}
        NSDictionary* attrs = @{{(id)kCVPixelBufferIOSurfacePropertiesKey: @{{}}, (id)kCVPixelBufferMetalCompatibilityKey: @YES}};
        CVPixelBufferRef in_px = NULL, out_px = NULL;
        CVPixelBufferCreate(kCFAllocatorDefault, (size_t)S, (size_t)C, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &in_px);
        CVPixelBufferCreate(kCFAllocatorDefault, (size_t)S, (size_t)C, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &out_px);
        if (!in_px || !out_px) {{
            if (in_px) CVPixelBufferRelease(in_px);
            if (out_px) CVPixelBufferRelease(out_px);
            _cpu_fallback_{slug}(x, w_ane, w_gpu, gate, y, C, S);
            return;
        }}
        size_t in_st = IOSurfaceGetBytesPerRow(CVPixelBufferGetIOSurface(in_px)) / sizeof(_Float16);
        size_t out_st = IOSurfaceGetBytesPerRow(CVPixelBufferGetIOSurface(out_px)) / sizeof(_Float16);
        CVPixelBufferLockBaseAddress(in_px, 0);
        _Float16* pin = (_Float16*)CVPixelBufferGetBaseAddress(in_px);
        for (int c = 0; c < C; ++c)
            for (int s = 0; s < S; ++s) pin[(size_t)c * in_st + s] = (_Float16)x[(size_t)c * S + s];
        CVPixelBufferUnlockBaseAddress(in_px, 0);

        // 1. Launch Metal GPU branch asynchronously FIRST so GPU and ANE execute concurrently!
        size_t n_bytes = (size_t)C * (size_t)S * sizeof(float);
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:n_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithBytes:w_gpu length:(size_t)C * (size_t)C * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bgpu = [dev newBufferWithLength:n_bytes options:MTLResourceStorageModeShared];
        uint32_t dims[2] = {{(uint32_t)C, (uint32_t)S}};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_mat];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bgpu offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)S + 15) / 16, ((NSUInteger)C + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];

        // 2. Run zero-copy IOSurface ANE branch while Metal GPU is in flight!
        NSString* inName = model.modelDescription.inputDescriptionsByName.allKeys.firstObject ?: @"x";
        NSString* outName = model.modelDescription.outputDescriptionsByName.allKeys.firstObject ?: @"y";
        MLMultiArray* in_arr = [[MLMultiArray alloc] initWithPixelBuffer:in_px shape:@[@1, @(C), @1, @(S)]];
        MLMultiArray* out_arr = [[MLMultiArray alloc] initWithPixelBuffer:out_px shape:@[@1, @(C), @1, @(S)]];
        NSError* err = nil;
        MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{{inName: in_arr}} error:&err];
        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = @{{outName: out_arr}};
        id<MLFeatureProvider> res = [model predictionFromFeatures:fp options:opts error:&err];
        [cb waitUntilCompleted];

        if (!res || err) {{
            CVPixelBufferRelease(in_px);
            CVPixelBufferRelease(out_px);
            _cpu_fallback_{slug}(x, w_ane, w_gpu, gate, y, C, S);
            return;
        }}
        const float* gpu_out = (const float*)bgpu.contents;
        CVPixelBufferLockBaseAddress(out_px, kCVPixelBufferLock_ReadOnly);
        const _Float16* ane_out = (const _Float16*)CVPixelBufferGetBaseAddress(out_px);
        for (int c = 0; c < C; ++c) {{
            float g = gate[c], ng = 1.0f - g;
            const _Float16* arow = ane_out + (size_t)c * out_st;
            const float* brow = gpu_out + (size_t)c * (size_t)S;
            float* yrow = y + (size_t)c * (size_t)S;
            for (int s = 0; s < S; ++s) yrow[s] = g * (float)arow[s] + ng * brow[s];
        }}
        CVPixelBufferUnlockBaseAddress(out_px, kCVPixelBufferLock_ReadOnly);
        CVPixelBufferRelease(in_px);
        CVPixelBufferRelease(out_px);
    }}
}}'''

        broken_code, repair_msg = "", ""
        if bug == "serial_wait_before_ane_bug":
            broken_code = champ_code.replace("[cb commit];", "[cb commit];\n        [cb waitUntilCompleted];")
            repair_msg = (
                "Concurrency audit failed: calling `[cb waitUntilCompleted]` BEFORE `[model predictionFromFeatures:...]` serializes GPU and ANE!\n"
                "Commit `cb`, execute the ANE prediction while the GPU command buffer runs, and call `[cb waitUntilCompleted]` AFTER ANE finishes."
            )
        elif bug == "options_nil_bug":
            broken_code = champ_code.replace("options:opts", "options:nil")
            repair_msg = "Clang failed `-Wnonnull` at `options:nil`. Pass non-nil `MLPredictionOptions* opts` with `opts.outputBackings`."
        elif bug == "stride_s147_bug":
            broken_code = champ_code.replace("in_st", "S").replace("out_st", "S")
            repair_msg = "Unaligned `S=147` canary failed (`err=0.74`): index IOSurface rows via `IOSurfaceGetBytesPerRow / sizeof(_Float16)`, not `S`."
        elif bug == "cblas_depr_bug":
            broken_code = champ_code.replace('#define ACCELERATE_NEW_LAPACK 1\n#pragma clang diagnostic ignored "-Wdeprecated-declarations"\n', "")
            repair_msg = "Add `#define ACCELERATE_NEW_LAPACK 1` and `#pragma clang diagnostic ignored \"-Wdeprecated-declarations\"` before `<Accelerate/Accelerate.h>`."
        elif bug == "raw_px_bug":
            broken_code = champ_code.replace("opts.outputBackings = @{outName: out_arr};", "opts.outputBackings = @{outName: out_px};")
            repair_msg = "Clang failed: `CVPixelBufferRef` is not an ObjC object; wrap in `MLMultiArray initWithPixelBuffer:shape:` for `outputBackings`."
        elif bug == "no_s8_guard_bug":
            broken_code = champ_code.replace("if (S < 32 || !mlc_c || !mlc_c[0])", "if (!mlc_c || !mlc_c[0])")
            repair_msg = "Small-batch `S=8` canary regressed (`610 us > 450 us`): add an `S < 32` fast crossover exit to `_cpu_fallback`."
        elif bug == "compute_all_bug":
            broken_code = champ_code.replace("MLComputeUnitsCPUAndNeuralEngine", "MLComputeUnitsAll")
            repair_msg = "Never use `MLComputeUnitsAll` in a dual-stream ANE+Metal pipeline; pin CoreML to `MLComputeUnitsCPUAndNeuralEngine`."

        tasks.append({
            "task_id": f"m240_f3b_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "hybrid_metal_ane",
            "fence": "objc",
            "verify_family": "f3b_objc_dual_stream",
            "verify_meta": {"C": C, "env_var": env_var},
            "system_prompt": SYS_OBJC_IOSURFACE_HYBRID,
            "prompt": (
                f"Implement `{fn}` (`C={C}`) in Objective-C (`-fobjc-arc`) as a concurrent dual-stream `ANE + Metal GPU` "
                f"pipeline: commit the `w_gpu @ x` + SiLU `MTLCommandBuffer` on the GPU first, run the `w_ane @ x` `.mlmodelc` "
                f"from `${env_var}` concurrently on the ANE (`MLComputeUnitsCPUAndNeuralEngine`) with 64-byte-strided zero-copy "
                "`IOSurface` `CVPixelBuffer`s (`outputBackings`), wait on the GPU buffer, blend with `gate[c]`, and guard `S < 32` "
                f"with an `Accelerate` `cblas_sgemm` fallback. Return one ```objc``` block.\n\n```c\n{base_code}\n```"
            ),
            "think": (
                "1. Guard `S < 32` onto `cblas_sgemm` (with `ACCELERATE_NEW_LAPACK 1`) so tiny batches avoid IOSurface/Metal launch latency.\n"
                "2. Cache both the `MTLComputePipelineState` and `MLModel` (`MLComputeUnitsCPUAndNeuralEngine`).\n"
                "3. Commit `[cb commit]` on the Metal GPU branch BEFORE `[model predictionFromFeatures:fp options:opts error:&err]` so GPU and ANE overlap, "
                "using `IOSurfaceGetBytesPerRow / sizeof(_Float16)` for unaligned `S=147` parity."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    return tasks


def get_families_1_to_3_tasks() -> list[dict[str, Any]]:
    return (
        _build_family1_coreml_mil_tasks()
        + _build_family2_python_coreml_and_anesuggest_tasks()
        + _build_family3_objc_iosurface_and_hybrid_tasks()
    )
