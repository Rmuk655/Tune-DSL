"""
Tune DSL — MLIR code generator (v2: genuine generic codegen).

Uses STANDARD MLIR dialects only (func, arith, scf, memref, math, index)
-- there is no custom "Tune dialect". Building a real one means writing
TableGen op definitions and a C++ dialect/conversion-pass library, which
is a multi-day engineering effort on its own, not something to fake.

DESIGN (this is the part that changed from v1): rather than unrolling one
specialized, constant-baked loop per note event, this generates a SMALL,
FIXED set of generic, parameterized functions -- @synth_event (waveform
chosen by a RUNTIME switch, scf.index_switch, not a compile-time
specialization) and one function per effect (@apply_lowpass,
@apply_highpass, @apply_distortion, @apply_tremolo, @apply_delay). Each
note event becomes a call to @synth_event with its data (freq,
start_sample, n_samples, waveform_id, velocity) as arguments, not a
freshly-generated block of inlined arithmetic. This mirrors how the C++
backend calls its templated synth_event<W>() once per event, except here
the waveform dispatch itself is a genuine runtime switch inside the IR,
not a compile-time template instantiation -- so it's MORE general than
the C++ version, not less.

SCOPE: everything reference.py renders -- the six waveforms, velocity,
gain, `slide` glides, per-instrument `envelope`, the drum `kit` (voices
synthesized in MLIR with reference.kit_voice's formulas), `pan`/stereo
output, per-instrument effects and all 6 effects (lowpass, highpass,
distortion, tremolo, delay, and reverb as FFT convolution in MLIR).

Two render paths, chosen as reference.render_tracks chooses:
  * legacy: one shared mono buffer, master effects, normalize (no kit,
    no per-instrument effects, no pan, no reverb). @run_program(%buf,
    %total); delays run in the C driver.
  * stems: each track renders into its own buffer (synth at
    velocity*gain, kit hits, then the instrument's effects), is
    equal-power panned when stereo and summed; master effects then run
    per channel. @run_program(%left, %right) does all of it, delay and
    reverb included; the C driver only normalizes and writes the WAV.

Pipeline (all real, shell out and verify yourself):
    mlir-opt-21        (lowers scf/arith/math/memref/func -> llvm dialect)
    mlir-translate-21  (llvm dialect MLIR -> LLVM IR text)
    llc-21             (LLVM IR -> native object file)
    gcc                (links the object file with a small C driver + WAV writer)
"""

import subprocess
import tempfile
import os
import shutil
from typing import TypedDict

from semantic import SemanticResult, has_pitch_mod, bend_segments
from codegen import (backend_events, event_sample_range, event_amplitude,
                     total_sample_count, kit_voice_key)
from indian_kit import INDIAN_KIT, kit_recipe, kit_seed
import mixing
import reference as ref

SAMPLE_RATE = 44100
WAVEFORM_ID = {"sine": 0, "square": 1, "saw": 2, "triangle": 3, "pulse": 4, "noise": 5,
               # timbres (reference.timbre_sample)
               "supersaw": 9, "warmpad": 10, "subbass": 11, "epiano": 12,
               # harmonic stacks (reference.HARMONIC_TIMBRES)
               "flute": 13, "bowed": 14}
# polyBLEP (result.bandlimit); the supersaw keeps its id and runs polyBLEP when dt > 0
BL_WAVEFORM_ID = {"saw": 6, "square": 7, "pulse": 8, "supersaw": 9}
EFFECT_ID = {"lowpass": 0, "highpass": 1, "distortion": 2, "tremolo": 3, "delay": 4}


class MlirBackendError(Exception):
    pass


# The fixed, generic function library -- written once, called many times.
# Verified independently (see mlir_test/synth_event_prototype.mlir and
# mlir_test/effects_prototype.mlir) before being embedded here: each was
# compiled through the full mlir-opt -> mlir-translate -> llc pipeline and
# numerically diffed against reference.py, waveform by waveform and
# effect by effect, prior to this integration.
_MLIR_FUNCTION_LIBRARY = r"""
// polyBLEP residual of a unit upward step at phase 0 (reference.poly_blep),
// same operations in the same order; both sides computed, then selected
func.func @poly_blep(%t: f64, %dt: f64, %idt: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %zero = arith.constant 0.0 : f64
  %x1 = arith.mulf %t, %idt : f64
  %s1 = arith.addf %x1, %x1 : f64
  %q1 = arith.mulf %x1, %x1 : f64
  %d1 = arith.subf %s1, %q1 : f64
  %a = arith.subf %d1, %one : f64
  %tm1 = arith.subf %t, %one : f64
  %x2 = arith.mulf %tm1, %idt : f64
  %q2 = arith.mulf %x2, %x2 : f64
  %e1 = arith.addf %q2, %x2 : f64
  %e2 = arith.addf %e1, %x2 : f64
  %b = arith.addf %e2, %one : f64
  %lim = arith.subf %one, %dt : f64
  %c1 = arith.cmpf olt, %t, %dt : f64
  %c2 = arith.cmpf ogt, %t, %lim : f64
  %r2 = arith.select %c2, %b, %zero : f64
  %r = arith.select %c1, %a, %r2 : f64
  return %r : f64
}

// timbre helpers (reference.timbre_sample): a detuned voice's phase
// frac(raw * ratio + offset), a polyBLEP saw, a soft (warmpad) voice
func.func @frac_voice(%raw: f64, %ratio: f64, %offset: f64) -> f64 {
  %m = arith.mulf %raw, %ratio : f64
  %q = arith.addf %m, %offset : f64
  %f = math.floor %q : f64
  %r = arith.subf %q, %f : f64
  return %r : f64
}

// harmonic stack (reference.harmonic_stack): sin a + w2 sin 2a + ... +
// w8 sin 8a, times gain, sin(k a) by the Chebyshev recurrence
func.func @harmonic_stack(%p: f64, %w2: f64, %w3: f64, %w4: f64, %w5: f64,
                          %w6: f64, %w7: f64, %w8: f64, %gain: f64) -> f64 {
  %two_pi = arith.constant 6.283185307179586 : f64
  %a = arith.mulf %two_pi, %p : f64
  %s1 = math.sin %a : f64
  %c = math.cos %a : f64
  %c2 = arith.addf %c, %c : f64
  %s2 = arith.mulf %c2, %s1 : f64
  %m2 = arith.mulf %w2, %s2 : f64
  %a2 = arith.addf %s1, %m2 : f64
  %t3 = arith.mulf %c2, %s2 : f64
  %s3 = arith.subf %t3, %s1 : f64
  %m3 = arith.mulf %w3, %s3 : f64
  %a3 = arith.addf %a2, %m3 : f64
  %t4 = arith.mulf %c2, %s3 : f64
  %s4 = arith.subf %t4, %s2 : f64
  %m4 = arith.mulf %w4, %s4 : f64
  %a4 = arith.addf %a3, %m4 : f64
  %t5 = arith.mulf %c2, %s4 : f64
  %s5 = arith.subf %t5, %s3 : f64
  %m5 = arith.mulf %w5, %s5 : f64
  %a5 = arith.addf %a4, %m5 : f64
  %t6 = arith.mulf %c2, %s5 : f64
  %s6 = arith.subf %t6, %s4 : f64
  %m6 = arith.mulf %w6, %s6 : f64
  %a6 = arith.addf %a5, %m6 : f64
  %t7 = arith.mulf %c2, %s6 : f64
  %s7 = arith.subf %t7, %s5 : f64
  %m7 = arith.mulf %w7, %s7 : f64
  %a7 = arith.addf %a6, %m7 : f64
  %t8 = arith.mulf %c2, %s7 : f64
  %s8 = arith.subf %t8, %s6 : f64
  %m8 = arith.mulf %w8, %s8 : f64
  %a8 = arith.addf %a7, %m8 : f64
  %r = arith.mulf %a8, %gain : f64
  return %r : f64
}

func.func @blep_saw(%p: f64, %dt: f64, %idt: f64) -> f64 {
  %two = arith.constant 2.0 : f64
  %one = arith.constant 1.0 : f64
  %scaled = arith.mulf %two, %p : f64
  %naive = arith.subf %scaled, %one : f64
  %bp = func.call @poly_blep(%p, %dt, %idt) : (f64, f64, f64) -> f64
  %r = arith.subf %naive, %bp : f64
  return %r : f64
}

func.func @soft_voice(%p: f64) -> f64 {
  %two_pi = arith.constant 6.283185307179586 : f64
  %three = arith.constant 3.0 : f64
  %four = arith.constant 4.0 : f64
  %w2 = arith.constant 0.25 : f64
  %w3 = arith.constant 0.08 : f64
  %a = arith.mulf %two_pi, %p : f64
  %s = math.sin %a : f64
  %c = math.cos %a : f64
  %ss = arith.addf %s, %s : f64
  %h2 = arith.mulf %ss, %c : f64
  %sq = arith.mulf %s, %s : f64
  %sq4 = arith.mulf %four, %sq : f64
  %k3 = arith.subf %three, %sq4 : f64
  %h3 = arith.mulf %s, %k3 : f64
  %m2 = arith.mulf %w2, %h2 : f64
  %a2 = arith.addf %s, %m2 : f64
  %m3 = arith.mulf %w3, %h3 : f64
  %r = arith.addf %a2, %m3 : f64
  return %r : f64
}

func.func @synth_event(%buffer: memref<?xf64>, %total_samples: index,
                        %freq: f64, %start_sample: index, %n_samples: index,
                        %waveform_id: index, %velocity: f64,
                        %attack: index, %release: index,
                        %attack_step: f64, %release_step: f64,
                        %slide: i1, %slide_from: f64, %slide_df: f64, %slide_two_t: f64,
                        %bl_dt: f64, %bl_idt: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %remaining = arith.subi %total_samples, %start_sample : index
  %hi_cmp = arith.cmpi slt, %n_samples, %remaining : index
  %hi = arith.select %hi_cmp, %n_samples, %remaining : index
  %sample_rate = arith.constant 44100.0 : f64
  %rel_start = arith.subi %n_samples, %release : index
  %attack_m1 = arith.subi %attack, %c1 : index
  %release_m1 = arith.subi %release, %c1 : index
  %attack_gt1 = arith.cmpi sgt, %attack, %c1 : index
  %release_gt1 = arith.cmpi sgt, %release, %c1 : index
  %hi_gt_lo = arith.cmpi sgt, %hi, %c0 : index
  scf.if %hi_gt_lo {
    scf.for %s = %c0 to %hi step %c1 {
      %s_i64 = arith.index_cast %s : index to i64
      %s_f = arith.sitofp %s_i64 : i64 to f64
      %t = arith.divf %s_f, %sample_rate : f64
      %raw, %bdt, %bidt = scf.if %slide -> (f64, f64, f64) {
        // linear glide: phase = f1*t + (f2-f1)*t^2/(2T)
        %f1t = arith.mulf %slide_from, %t : f64
        %tt = arith.mulf %t, %t : f64
        %dft = arith.mulf %slide_df, %tt : f64
        %q = arith.divf %dft, %slide_two_t : f64
        %g = arith.addf %f1t, %q : f64
        // band-limit step per sample: (f1 + (df*t)/T) / sr, at most 0.5
        %hlf = arith.constant 0.5 : f64
        %one_s = arith.constant 1.0 : f64
        %T_s = arith.mulf %slide_two_t, %hlf : f64
        %dfl = arith.mulf %slide_df, %t : f64
        %dfq = arith.divf %dfl, %T_s : f64
        %fr_s = arith.addf %slide_from, %dfq : f64
        %st_s = arith.divf %fr_s, %sample_rate : f64
        %dt_s = arith.minimumf %st_s, %hlf : f64
        %idt_s = arith.divf %one_s, %dt_s : f64
        // only band-limited notes (bl_dt > 0) take it: a plain supersaw keeps 0
        %zero_s = arith.constant 0.0 : f64
        %bl_on = arith.cmpf ogt, %bl_dt, %zero_s : f64
        %dt_g = arith.select %bl_on, %dt_s, %bl_dt : f64
        %idt_g = arith.select %bl_on, %idt_s, %bl_idt : f64
        scf.yield %g, %dt_g, %idt_g : f64, f64, f64
      } else {
        %p = arith.mulf %freq, %t : f64
        scf.yield %p, %bl_dt, %bl_idt : f64, f64, f64
      }
      %raw_floor = math.floor %raw : f64
      %phase = arith.subf %raw, %raw_floor : f64
      %abs_idx = arith.addi %s, %start_sample : index
      %abs_idx_i64 = arith.index_cast %abs_idx : index to i64
      %abs_idx_i32 = arith.trunci %abs_idx_i64 : i64 to i32
      %wave = scf.index_switch %waveform_id -> f64
      case 0 {
        %two_pi = arith.constant 6.283185307179586 : f64
        %angle = arith.mulf %phase, %two_pi : f64
        %v = math.sin %angle : f64
        scf.yield %v : f64
      }
      case 1 {
        %two = arith.constant 2.0 : f64
        %scaled = arith.mulf %phase, %two : f64
        %floored = math.floor %scaled : f64
        %term = arith.mulf %floored, %two : f64
        %one = arith.constant 1.0 : f64
        %v = arith.subf %one, %term : f64
        scf.yield %v : f64
      }
      case 2 {
        %two = arith.constant 2.0 : f64
        %scaled = arith.mulf %phase, %two : f64
        %one = arith.constant 1.0 : f64
        %v = arith.subf %scaled, %one : f64
        scf.yield %v : f64
      }
      case 3 {
        %two = arith.constant 2.0 : f64
        %scaled = arith.mulf %phase, %two : f64
        %one = arith.constant 1.0 : f64
        %centered = arith.subf %scaled, %one : f64
        %absv = math.absf %centered : f64
        %doubled = arith.mulf %absv, %two : f64
        %one2 = arith.constant 1.0 : f64
        %v = arith.subf %doubled, %one2 : f64
        scf.yield %v : f64
      }
      case 4 {
        %four = arith.constant 4.0 : f64
        %scaled = arith.mulf %phase, %four : f64
        %floored = math.floor %scaled : f64
        %one_f = arith.constant 1.0 : f64
        %capped = arith.minimumf %floored, %one_f : f64
        %two = arith.constant 2.0 : f64
        %term = arith.mulf %capped, %two : f64
        %v = arith.subf %one_f, %term : f64
        scf.yield %v : f64
      }
      case 5 {
        %c16 = arith.constant 16 : i32
        %c15 = arith.constant 15 : i32
        %m1 = arith.constant 2146121005 : i32
        %m2 = arith.constant -2073254261 : i32
        %s1 = arith.shrui %abs_idx_i32, %c16 : i32
        %x1 = arith.xori %abs_idx_i32, %s1 : i32
        %x2 = arith.muli %x1, %m1 : i32
        %s2 = arith.shrui %x2, %c15 : i32
        %x3 = arith.xori %x2, %s2 : i32
        %x4 = arith.muli %x3, %m2 : i32
        %s3 = arith.shrui %x4, %c16 : i32
        %x5 = arith.xori %x4, %s3 : i32
        %h_f = arith.uitofp %x5 : i32 to f64
        %denom = arith.constant 4294967295.0 : f64
        %ratio = arith.divf %h_f, %denom : f64
        %two = arith.constant 2.0 : f64
        %scaled = arith.mulf %ratio, %two : f64
        %one = arith.constant 1.0 : f64
        %v = arith.subf %scaled, %one : f64
        scf.yield %v : f64
      }
      case 6 {
        // polyBLEP saw: (2p - 1) - blep(p)
        %two = arith.constant 2.0 : f64
        %one = arith.constant 1.0 : f64
        %scaled = arith.mulf %phase, %two : f64
        %naive = arith.subf %scaled, %one : f64
        %bp = func.call @poly_blep(%phase, %bdt, %bidt) : (f64, f64, f64) -> f64
        %v = arith.subf %naive, %bp : f64
        scf.yield %v : f64
      }
      case 7 {
        // polyBLEP square: (naive + blep(p)) - blep(frac(p + 0.5))
        %two = arith.constant 2.0 : f64
        %one = arith.constant 1.0 : f64
        %half = arith.constant 0.5 : f64
        %scaled = arith.mulf %phase, %two : f64
        %floored = math.floor %scaled : f64
        %term = arith.mulf %floored, %two : f64
        %naive = arith.subf %one, %term : f64
        %q0 = arith.addf %phase, %half : f64
        %qf = math.floor %q0 : f64
        %q = arith.subf %q0, %qf : f64
        %bp = func.call @poly_blep(%phase, %bdt, %bidt) : (f64, f64, f64) -> f64
        %bq = func.call @poly_blep(%q, %bdt, %bidt) : (f64, f64, f64) -> f64
        %up = arith.addf %naive, %bp : f64
        %v = arith.subf %up, %bq : f64
        scf.yield %v : f64
      }
      case 8 {
        // polyBLEP pulse (25 %): (naive + blep(p)) - blep(frac(p + 0.75))
        %four = arith.constant 4.0 : f64
        %two = arith.constant 2.0 : f64
        %one = arith.constant 1.0 : f64
        %tq = arith.constant 0.75 : f64
        %scaled = arith.mulf %phase, %four : f64
        %floored = math.floor %scaled : f64
        %capped = arith.minimumf %floored, %one : f64
        %term = arith.mulf %capped, %two : f64
        %naive = arith.subf %one, %term : f64
        %q0 = arith.addf %phase, %tq : f64
        %qf = math.floor %q0 : f64
        %q = arith.subf %q0, %qf : f64
        %bp = func.call @poly_blep(%phase, %bdt, %bidt) : (f64, f64, f64) -> f64
        %bq = func.call @poly_blep(%q, %bdt, %bidt) : (f64, f64, f64) -> f64
        %up = arith.addf %naive, %bp : f64
        %v0 = arith.subf %up, %bq : f64
        // + 0.5: zero mean (reference.waveform_sample)
        %hv = arith.constant 0.5 : f64
        %v = arith.addf %v0, %hv : f64
        scf.yield %v : f64
      }
      case 9 {
        // supersaw (reference.timbre_sample); bdt = bidt = 0 makes poly_blep 0
        %r1 = arith.constant 1.007 : f64
        %o1 = arith.constant 0.31 : f64
        %r2 = arith.constant 0.993 : f64
        %o2 = arith.constant 0.67 : f64
        %p1 = func.call @frac_voice(%raw, %r1, %o1) : (f64, f64, f64) -> f64
        %p2 = func.call @frac_voice(%raw, %r2, %o2) : (f64, f64, f64) -> f64
        %s0 = func.call @blep_saw(%phase, %bdt, %bidt) : (f64, f64, f64) -> f64
        %s1 = func.call @blep_saw(%p1, %bdt, %bidt) : (f64, f64, f64) -> f64
        %s2 = func.call @blep_saw(%p2, %bdt, %bidt) : (f64, f64, f64) -> f64
        %side = arith.constant 0.7 : f64
        %gain = arith.constant 0.42 : f64
        %m1 = arith.mulf %side, %s1 : f64
        %a1 = arith.addf %s0, %m1 : f64
        %m2 = arith.mulf %side, %s2 : f64
        %a2 = arith.addf %a1, %m2 : f64
        %v = arith.mulf %a2, %gain : f64
        scf.yield %v : f64
      }
      case 10 {
        // warmpad: three soft voices
        %r1 = arith.constant 1.004 : f64
        %o1 = arith.constant 0.23 : f64
        %r2 = arith.constant 0.996 : f64
        %o2 = arith.constant 0.61 : f64
        %p1 = func.call @frac_voice(%raw, %r1, %o1) : (f64, f64, f64) -> f64
        %p2 = func.call @frac_voice(%raw, %r2, %o2) : (f64, f64, f64) -> f64
        %v0 = func.call @soft_voice(%phase) : (f64) -> f64
        %v1 = func.call @soft_voice(%p1) : (f64) -> f64
        %v2 = func.call @soft_voice(%p2) : (f64) -> f64
        %side = arith.constant 0.4 : f64
        %gain = arith.constant 0.5 : f64
        %m1 = arith.mulf %side, %v1 : f64
        %a1 = arith.addf %v0, %m1 : f64
        %m2 = arith.mulf %side, %v2 : f64
        %a2 = arith.addf %a1, %m2 : f64
        %v = arith.mulf %a2, %gain : f64
        scf.yield %v : f64
      }
      case 11 {
        // subbass: fundamental, sub octave, weak 2nd and 3rd harmonics
        %two_pi = arith.constant 6.283185307179586 : f64
        %half = arith.constant 0.5 : f64
        %zero = arith.constant 0.0 : f64
        %angle = arith.mulf %two_pi, %phase : f64
        %sv = math.sin %angle : f64
        %c = math.cos %angle : f64
        %ps = func.call @frac_voice(%raw, %half, %zero) : (f64, f64, f64) -> f64
        %sa = arith.mulf %two_pi, %ps : f64
        %sub = math.sin %sa : f64
        %ss = arith.addf %sv, %sv : f64
        %h2 = arith.mulf %ss, %c : f64
        %three = arith.constant 3.0 : f64
        %four = arith.constant 4.0 : f64
        %sq = arith.mulf %sv, %sv : f64
        %sq4 = arith.mulf %four, %sq : f64
        %k3 = arith.subf %three, %sq4 : f64
        %h3 = arith.mulf %sv, %k3 : f64
        %w2 = arith.constant 0.3 : f64
        %w3 = arith.constant 0.15 : f64
        %m0 = arith.mulf %half, %sub : f64
        %a0 = arith.addf %sv, %m0 : f64
        %m1 = arith.mulf %w2, %h2 : f64
        %a1 = arith.addf %a0, %m1 : f64
        %m2 = arith.mulf %w3, %h3 : f64
        %a2 = arith.addf %a1, %m2 : f64
        %gain = arith.constant 0.7 : f64
        %v = arith.mulf %a2, %gain : f64
        scf.yield %v : f64
      }
      case 12 {
        // epiano: FM, ratio 1, decaying index and level
        %two_pi = arith.constant 6.283185307179586 : f64
        %k60 = arith.constant -6.907755278982137 : f64
        %l_idx = arith.constant 0.8 : f64
        %l_amp = arith.constant 3.0 : f64
        %i0 = arith.constant 0.3 : f64
        %i1 = arith.constant 1.6 : f64
        %a = arith.mulf %two_pi, %phase : f64
        %kt = arith.mulf %k60, %t : f64
        %e1 = arith.divf %kt, %l_idx : f64
        %d1 = math.exp %e1 : f64
        %id1 = arith.mulf %i1, %d1 : f64
        %index = arith.addf %i0, %id1 : f64
        %m = math.sin %a : f64
        %im = arith.mulf %index, %m : f64
        %arg = arith.addf %a, %im : f64
        %car = math.sin %arg : f64
        %e2 = arith.divf %kt, %l_amp : f64
        %d2 = math.exp %e2 : f64
        %v = arith.mulf %car, %d2 : f64
        scf.yield %v : f64
      }
@HARMONIC_CASES@      default {
        %zero = arith.constant 0.0 : f64
        scf.yield %zero : f64
      }
      // envelope as reference.py builds it: linspace(0, 1, attack) on the
      // first samples, linspace(1, 0, release) on the last ones
      %one_e = arith.constant 1.0 : f64
      %zero_e = arith.constant 0.0 : f64
      %in_att = arith.cmpi slt, %s, %attack : index
      %att_lin = arith.mulf %s_f, %attack_step : f64
      %att_last0 = arith.cmpi eq, %s, %attack_m1 : index
      %att_last = arith.andi %att_last0, %attack_gt1 : i1
      %att_v = arith.select %att_last, %one_e, %att_lin : f64
      %env1 = arith.select %in_att, %att_v, %one_e : f64
      %in_rel = arith.cmpi sge, %s, %rel_start : index
      %j_rel = arith.subi %s, %rel_start : index
      %j_i64 = arith.index_cast %j_rel : index to i64
      %j_f = arith.sitofp %j_i64 : i64 to f64
      %rel_mul = arith.mulf %j_f, %release_step : f64
      %rel_lin = arith.addf %rel_mul, %one_e : f64
      %rel_last0 = arith.cmpi eq, %j_rel, %release_m1 : index
      %rel_last = arith.andi %rel_last0, %release_gt1 : i1
      %rel_v = arith.select %rel_last, %zero_e, %rel_lin : f64
      %env = arith.select %in_rel, %rel_v, %env1 : f64
      %contrib1 = arith.mulf %wave, %env : f64
      %contrib2 = arith.mulf %contrib1, %velocity : f64
      %old = memref.load %buffer[%abs_idx] : memref<?xf64>
      %new = arith.addf %old, %contrib2 : f64
      memref.store %new, %buffer[%abs_idx] : memref<?xf64>
    }
  }
  return
}

func.func @apply_lowpass(%buffer: memref<?xf64>, %n: index, %cutoff_hz: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %cutoff_gt_0 = arith.cmpf ogt, %cutoff_hz, %zero : f64
  scf.if %cutoff_gt_0 {
    %dt = arith.constant 2.2675736961451248e-05 : f64
    %one = arith.constant 1.0 : f64
    %two_pi = arith.constant 6.283185307179586 : f64
    %rc_denom = arith.mulf %two_pi, %cutoff_hz : f64
    %rc = arith.divf %one, %rc_denom : f64
    %alpha_denom = arith.addf %rc, %dt : f64
    %alpha = arith.divf %dt, %alpha_denom : f64
    %final = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %zero) -> f64 {
      %x = memref.load %buffer[%i] : memref<?xf64>
      %diff = arith.subf %x, %prev : f64
      %delta = arith.mulf %alpha, %diff : f64
      %new = arith.addf %prev, %delta : f64
      memref.store %new, %buffer[%i] : memref<?xf64>
      scf.yield %new : f64
    }
  }
  return
}

func.func @apply_highpass(%buffer: memref<?xf64>, %n: index, %cutoff_hz: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %cutoff_gt_0 = arith.cmpf ogt, %cutoff_hz, %zero : f64
  scf.if %cutoff_gt_0 {
    %dt = arith.constant 2.2675736961451248e-05 : f64
    %one = arith.constant 1.0 : f64
    %two_pi = arith.constant 6.283185307179586 : f64
    %rc_denom = arith.mulf %two_pi, %cutoff_hz : f64
    %rc = arith.divf %one, %rc_denom : f64
    %alpha_denom = arith.addf %rc, %dt : f64
    %alpha = arith.divf %rc, %alpha_denom : f64
    %x0 = memref.load %buffer[%c0] : memref<?xf64>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%prev_y = %zero, %prev_x = %x0) -> (f64, f64) {
      %x = memref.load %buffer[%i] : memref<?xf64>
      %sum1 = arith.addf %prev_y, %x : f64
      %sum2 = arith.subf %sum1, %prev_x : f64
      %new_y = arith.mulf %alpha, %sum2 : f64
      memref.store %new_y, %buffer[%i] : memref<?xf64>
      scf.yield %new_y, %x : f64, f64
    }
  }
  return
}

func.func @apply_distortion(%buffer: memref<?xf64>, %n: index, %drive: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %drive_gt_0 = arith.cmpf ogt, %drive, %zero : f64
  scf.if %drive_gt_0 {
    %norm = math.tanh %drive : f64
    %eps = arith.constant 0.000000001 : f64
    %norm_ok = arith.cmpf oge, %norm, %eps : f64
    scf.if %norm_ok {
      scf.for %i = %c0 to %n step %c1 {
        %x = memref.load %buffer[%i] : memref<?xf64>
        %scaled = arith.mulf %drive, %x : f64
        %t = math.tanh %scaled : f64
        %v = arith.divf %t, %norm : f64
        memref.store %v, %buffer[%i] : memref<?xf64>
      }
    }
  }
  return
}

func.func @apply_tremolo(%buffer: memref<?xf64>, %n: index, %rate_hz: f64, %depth_in: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %rate_ok = arith.cmpf ogt, %rate_hz, %zero : f64
  %depth_ok = arith.cmpf ogt, %depth_in, %zero : f64
  %both_ok = arith.andi %rate_ok, %depth_ok : i1
  scf.if %both_ok {
    %one = arith.constant 1.0 : f64
    %depth_cap = arith.minimumf %depth_in, %one : f64
    %sample_rate = arith.constant 44100.0 : f64
    %two_pi = arith.constant 6.283185307179586 : f64
    %half = arith.constant 0.5 : f64
    %w = arith.mulf %two_pi, %rate_hz : f64
    scf.for %i = %c0 to %n step %c1 {
      %i_i64 = arith.index_cast %i : index to i64
      %i_f = arith.sitofp %i_i64 : i64 to f64
      %t = arith.divf %i_f, %sample_rate : f64
      %angle2 = arith.mulf %w, %t : f64
      %s = math.sin %angle2 : f64
      %s_half = arith.mulf %half, %s : f64
      %lfo = arith.addf %half, %s_half : f64
      %atten = arith.mulf %depth_cap, %lfo : f64
      %gain = arith.subf %one, %atten : f64
      %x = memref.load %buffer[%i] : memref<?xf64>
      %v = arith.mulf %x, %gain : f64
      memref.store %v, %buffer[%i] : memref<?xf64>
    }
  }
  return
}

func.func @apply_delay(%in_buf: memref<?xf64>, %out_buf: memref<?xf64>,
                        %in_n: index, %out_n: index,
                        %delay_samples: index, %feedback: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  scf.for %i = %c0 to %out_n step %c1 {
    %in_bounds = arith.cmpi slt, %i, %in_n : index
    %x = scf.if %in_bounds -> f64 {
      %v = memref.load %in_buf[%i] : memref<?xf64>
      scf.yield %v : f64
    } else {
      scf.yield %zero : f64
    }
    %has_delay = arith.cmpi sge, %i, %delay_samples : index
    %fb = scf.if %has_delay -> f64 {
      %lag_idx = arith.subi %i, %delay_samples : index
      %prev_out = memref.load %out_buf[%lag_idx] : memref<?xf64>
      %scaled = arith.mulf %prev_out, %feedback : f64
      scf.yield %scaled : f64
    } else {
      scf.yield %zero : f64
    }
    %y = arith.addf %x, %fb : f64
    memref.store %y, %out_buf[%i] : memref<?xf64>
  }
  return
}
"""



def _harmonic_cases() -> str:
    """scf.index_switch cases calling @harmonic_stack with each
    reference.HARMONIC_TIMBRES entry's weights and gain."""
    out = []
    for name, (weights, gain) in ref.HARMONIC_TIMBRES.items():
        assert len(weights) == 7, name
        lines = [f"      case {WAVEFORM_ID[name]} {{", f"        // {name}: harmonic stack"]
        names = []
        for k, v in enumerate(tuple(weights) + (gain,)):
            lines.append(f"        %hw{k} = arith.constant {float(v)!r} : f64")
            names.append(f"%hw{k}")
        lines.append(f"        %v = func.call @harmonic_stack(%phase, {', '.join(names)}) : "
                     f"({', '.join(['f64'] * 9)}) -> f64")
        lines += ["        scf.yield %v : f64", "      }", ""]
        out.append("\n".join(lines))
    return "".join(out)


_MLIR_FUNCTION_LIBRARY = _MLIR_FUNCTION_LIBRARY.replace("@HARMONIC_CASES@", _harmonic_cases())


# Second part of the library: buffer helpers, the drum-kit voice building
# blocks, an iterative radix-2 FFT and the convolution reverb built on it.
# Used by the per-track (stem) render path; see _generate_stems.
_MLIR_STEM_LIBRARY = r"""
func.func @fill_zero(%buf: memref<?xf64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  scf.for %i = %c0 to %n step %c1 {
    memref.store %zero, %buf[%i] : memref<?xf64>
  }
  return
}

func.func @copy_buf(%dst: memref<?xf64>, %src: memref<?xf64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %x = memref.load %src[%i] : memref<?xf64>
    memref.store %x, %dst[%i] : memref<?xf64>
  }
  return
}

// dst[i] = dst[i] + src[i] * g  (g = 1.0 for mono, the pan gain for stereo)
func.func @mix_into(%dst: memref<?xf64>, %src: memref<?xf64>, %n: index, %g: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %x = memref.load %src[%i] : memref<?xf64>
    %y = arith.mulf %x, %g : f64
    %old = memref.load %dst[%i] : memref<?xf64>
    %new = arith.addf %old, %y : f64
    memref.store %new, %dst[%i] : memref<?xf64>
  }
  return
}

// one drum hit: dst[start + k] += voice[k] * amp
func.func @add_voice(%dst: memref<?xf64>, %voice: memref<?xf64>, %start: index,
                     %len: index, %amp: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %k = %c0 to %len step %c1 {
    %v = memref.load %voice[%k] : memref<?xf64>
    %y = arith.mulf %v, %amp : f64
    %i = arith.addi %k, %start : index
    %old = memref.load %dst[%i] : memref<?xf64>
    %new = arith.addf %old, %y : f64
    memref.store %new, %dst[%i] : memref<?xf64>
  }
  return
}

// triple32 hash of the low 32 bits of idx, mapped to [-1, 1]
func.func @hash_noise(%idx: i64) -> f64 {
  %x0 = arith.trunci %idx : i64 to i32
  %c16 = arith.constant 16 : i32
  %c15 = arith.constant 15 : i32
  %m1 = arith.constant 2146121005 : i32
  %m2 = arith.constant -2073254261 : i32
  %s1 = arith.shrui %x0, %c16 : i32
  %x1 = arith.xori %x0, %s1 : i32
  %x2 = arith.muli %x1, %m1 : i32
  %s2 = arith.shrui %x2, %c15 : i32
  %x3 = arith.xori %x2, %s2 : i32
  %x4 = arith.muli %x3, %m2 : i32
  %s3 = arith.shrui %x4, %c16 : i32
  %x5 = arith.xori %x4, %s3 : i32
  %h_f = arith.uitofp %x5 : i32 to f64
  %denom = arith.constant 4294967295.0 : f64
  %ratio = arith.divf %h_f, %denom : f64
  %two = arith.constant 2.0 : f64
  %scaled = arith.mulf %ratio, %two : f64
  %one = arith.constant 1.0 : f64
  %v = arith.subf %scaled, %one : f64
  return %v : f64
}

func.func @kit_noise(%dst: memref<?xf64>, %n: index, %seed: i64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %i64 = arith.index_cast %i : index to i64
    %idx = arith.addi %i64, %seed : i64
    %v = func.call @hash_noise(%idx) : (i64) -> f64
    memref.store %v, %dst[%i] : memref<?xf64>
  }
  return
}

// sin of an exponential pitch sweep; phase is the running sum of the
// frequency (reference._sweep's cumsum), offset so it starts at zero
func.func @kit_sweep(%dst: memref<?xf64>, %n: index, %f_end: f64, %f_diff: f64,
                     %sweep_sec: f64, %freq0_sr: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %sr = arith.constant 44100.0 : f64
  %two_pi = arith.constant 6.283185307179586 : f64
  %final = scf.for %i = %c0 to %n step %c1 iter_args(%cum = %zero) -> f64 {
    %i64 = arith.index_cast %i : index to i64
    %i_f = arith.sitofp %i64 : i64 to f64
    %t = arith.divf %i_f, %sr : f64
    %nt = arith.negf %t : f64
    %arg = arith.divf %nt, %sweep_sec : f64
    %e = math.exp %arg : f64
    %de = arith.mulf %f_diff, %e : f64
    %freq = arith.addf %f_end, %de : f64
    %cum2 = arith.addf %cum, %freq : f64
    %phase = arith.divf %cum2, %sr : f64
    %rel = arith.subf %phase, %freq0_sr : f64
    %ang = arith.mulf %two_pi, %rel : f64
    %v = math.sin %ang : f64
    memref.store %v, %dst[%i] : memref<?xf64>
    scf.yield %cum2 : f64
  }
  return
}

// the five detuned squares under crash and ride
func.func @kit_squares(%dst: memref<?xf64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %mone = arith.constant -1.0 : f64
  %half = arith.constant 0.5 : f64
  %sr = arith.constant 44100.0 : f64
  %f1 = arith.constant 296.0 : f64
  %f2 = arith.constant 383.0 : f64
  %f3 = arith.constant 517.0 : f64
  %f4 = arith.constant 673.0 : f64
  %f5 = arith.constant 811.0 : f64
  scf.for %i = %c0 to %n step %c1 {
    %i64 = arith.index_cast %i : index to i64
    %i_f = arith.sitofp %i64 : i64 to f64
    %t = arith.divf %i_f, %sr : f64
    %p1 = arith.mulf %f1, %t : f64
    %r1 = math.floor %p1 : f64
    %m1 = arith.subf %p1, %r1 : f64
    %b1 = arith.cmpf olt, %m1, %half : f64
    %q1 = arith.select %b1, %one, %mone : f64
    %a1 = arith.addf %zero, %q1 : f64
    %p2 = arith.mulf %f2, %t : f64
    %r2 = math.floor %p2 : f64
    %m2 = arith.subf %p2, %r2 : f64
    %b2 = arith.cmpf olt, %m2, %half : f64
    %q2 = arith.select %b2, %one, %mone : f64
    %a2 = arith.addf %a1, %q2 : f64
    %p3 = arith.mulf %f3, %t : f64
    %r3 = math.floor %p3 : f64
    %m3 = arith.subf %p3, %r3 : f64
    %b3 = arith.cmpf olt, %m3, %half : f64
    %q3 = arith.select %b3, %one, %mone : f64
    %a3 = arith.addf %a2, %q3 : f64
    %p4 = arith.mulf %f4, %t : f64
    %r4 = math.floor %p4 : f64
    %m4 = arith.subf %p4, %r4 : f64
    %b4 = arith.cmpf olt, %m4, %half : f64
    %q4 = arith.select %b4, %one, %mone : f64
    %a4 = arith.addf %a3, %q4 : f64
    %p5 = arith.mulf %f5, %t : f64
    %r5 = math.floor %p5 : f64
    %m5 = arith.subf %p5, %r5 : f64
    %b5 = arith.cmpf olt, %m5, %half : f64
    %q5 = arith.select %b5, %one, %mone : f64
    %a5 = arith.addf %a4, %q5 : f64
    memref.store %a5, %dst[%i] : memref<?xf64>
  }
  return
}

// peak-normalize a kit voice, then the linspace(0, 1, m) click guard
func.func @kit_finish(%v: memref<?xf64>, %n: index, %m: index, %step: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %peak = scf.for %i = %c0 to %n step %c1 iter_args(%p = %zero) -> f64 {
    %x = memref.load %v[%i] : memref<?xf64>
    %a = math.absf %x : f64
    %p2 = arith.maximumf %p, %a : f64
    scf.yield %p2 : f64
  }
  %has_peak = arith.cmpf ogt, %peak, %zero : f64
  scf.if %has_peak {
    scf.for %i = %c0 to %n step %c1 {
      %x = memref.load %v[%i] : memref<?xf64>
      %y = arith.divf %x, %peak : f64
      memref.store %y, %v[%i] : memref<?xf64>
    }
  }
  %m_m1 = arith.subi %m, %c1 : index
  %m_gt1 = arith.cmpi sgt, %m, %c1 : index
  scf.for %i = %c0 to %m step %c1 {
    %i64 = arith.index_cast %i : index to i64
    %i_f = arith.sitofp %i64 : i64 to f64
    %lin0 = arith.mulf %i_f, %step : f64
    %last0 = arith.cmpi eq, %i, %m_m1 : index
    %last = arith.andi %last0, %m_gt1 : i1
    %lin = arith.select %last, %one, %lin0 : f64
    %x = memref.load %v[%i] : memref<?xf64>
    %y = arith.mulf %x, %lin : f64
    memref.store %y, %v[%i] : memref<?xf64>
  }
  return
}

// In-place radix-2 FFTs, the same algorithm and operation order as the C++
// backend (fft_dif / ifft_dit) and reference._fft_dif / _ifft_dit, so the
// three give bit-identical doubles. n is a power of two; twr/twi hold cos and
// -sin of (2 pi k) / n for k < n/2. @fft_dif is the forward transform
// (e^{-2 pi i k t / n}) by decimation in frequency: natural order in,
// bit-reversed order out. @ifft_dit is the unscaled inverse by decimation in
// time with conjugate twiddles: bit-reversed order in, natural order out.
func.func @fft_dif(%re: memref<?xf64>, %im: memref<?xf64>, %n: index, %log2n: index,
                   %twr: memref<?xf64>, %twi: memref<?xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %s = %c0 to %log2n step %c1 {
    %span = arith.shrui %n, %s : index
    %half = arith.shrui %span, %c1 : index
    %tstep = arith.shli %c1, %s : index
    scf.for %k = %c0 to %n step %span {
      scf.for %j = %c0 to %half step %c1 {
        %ti = arith.muli %j, %tstep : index
        %wr = memref.load %twr[%ti] : memref<?xf64>
        %wi = memref.load %twi[%ti] : memref<?xf64>
        %p = arith.addi %k, %j : index
        %q = arith.addi %p, %half : index
        %ur = memref.load %re[%p] : memref<?xf64>
        %ui = memref.load %im[%p] : memref<?xf64>
        %vr = memref.load %re[%q] : memref<?xf64>
        %vi = memref.load %im[%q] : memref<?xf64>
        %sr = arith.addf %ur, %vr : f64
        %si = arith.addf %ui, %vi : f64
        %dr = arith.subf %ur, %vr : f64
        %di = arith.subf %ui, %vi : f64
        %t1 = arith.mulf %dr, %wr : f64
        %t2 = arith.mulf %di, %wi : f64
        %qr = arith.subf %t1, %t2 : f64
        %t3 = arith.mulf %dr, %wi : f64
        %t4 = arith.mulf %di, %wr : f64
        %qi = arith.addf %t3, %t4 : f64
        memref.store %sr, %re[%p] : memref<?xf64>
        memref.store %si, %im[%p] : memref<?xf64>
        memref.store %qr, %re[%q] : memref<?xf64>
        memref.store %qi, %im[%q] : memref<?xf64>
      }
    }
  }
  return
}

func.func @ifft_dit(%re: memref<?xf64>, %im: memref<?xf64>, %n: index, %log2n: index,
                    %twr: memref<?xf64>, %twi: memref<?xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %stages = arith.addi %log2n, %c1 : index
  scf.for %s = %c1 to %stages step %c1 {
    %span = arith.shli %c1, %s : index
    %half = arith.shrui %span, %c1 : index
    %tstep = arith.shrui %n, %s : index
    scf.for %k = %c0 to %n step %span {
      scf.for %j = %c0 to %half step %c1 {
        %ti = arith.muli %j, %tstep : index
        %wr = memref.load %twr[%ti] : memref<?xf64>
        %wi = memref.load %twi[%ti] : memref<?xf64>
        %p = arith.addi %k, %j : index
        %q = arith.addi %p, %half : index
        %ur = memref.load %re[%p] : memref<?xf64>
        %ui = memref.load %im[%p] : memref<?xf64>
        %xr = memref.load %re[%q] : memref<?xf64>
        %xi = memref.load %im[%q] : memref<?xf64>
        %t1 = arith.mulf %xr, %wr : f64
        %t2 = arith.mulf %xi, %wi : f64
        %vr = arith.addf %t1, %t2 : f64
        %t3 = arith.mulf %xi, %wr : f64
        %t4 = arith.mulf %xr, %wi : f64
        %vi = arith.subf %t3, %t4 : f64
        %or = arith.addf %ur, %vr : f64
        %oi = arith.addf %ui, %vi : f64
        %qr = arith.subf %ur, %vr : f64
        %qi = arith.subf %ui, %vi : f64
        memref.store %or, %re[%p] : memref<?xf64>
        memref.store %oi, %im[%p] : memref<?xf64>
        memref.store %qr, %re[%q] : memref<?xf64>
        memref.store %qi, %im[%q] : memref<?xf64>
      }
    }
  }
  return
}

// Convolution reverb (reference.apply_reverb): buf[0, n_in) is the dry
// signal; on return buf[0, n_in + n_ir) holds (1-mix)*dry + mix*(dry * IR).
// The IR is hash noise (seed 0x5EED) under a -60 dB/decay_sec envelope,
// scaled to unit energy. Signal and IR get one forward FFT each, the
// spectra are multiplied in bit-reversed order and @ifft_dit inverts:
// every step as in the C++ fx_reverb and reference.apply_reverb.
// buf must hold at least n_in + n_ir values.
func.func @apply_reverb(%buf: memref<?xf64>, %n_in: index, %n_ir: index,
                        %decay: f64, %mix: f64, %nfft: index, %log2n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %sr = arith.constant 44100.0 : f64
  %k60 = arith.constant -6.907755278982137 : f64
  %two_pi = arith.constant 6.283185307179586 : f64
  %seed = arith.constant 24301 : i64
  %re = memref.alloc(%nfft) : memref<?xf64>
  %im = memref.alloc(%nfft) : memref<?xf64>
  %hre = memref.alloc(%nfft) : memref<?xf64>
  %him = memref.alloc(%nfft) : memref<?xf64>
  %nhalf = arith.shrui %nfft, %c1 : index
  %twr = memref.alloc(%nhalf) : memref<?xf64>
  %twi = memref.alloc(%nhalf) : memref<?xf64>
  %energy = scf.for %i = %c0 to %nfft step %c1 iter_args(%acc = %zero) -> f64 {
    %in_sig = arith.cmpi ult, %i, %n_in : index
    %x = scf.if %in_sig -> f64 {
      %v = memref.load %buf[%i] : memref<?xf64>
      scf.yield %v : f64
    } else {
      scf.yield %zero : f64
    }
    memref.store %x, %re[%i] : memref<?xf64>
    memref.store %zero, %im[%i] : memref<?xf64>
    memref.store %zero, %him[%i] : memref<?xf64>
    %in_ir = arith.cmpi ult, %i, %n_ir : index
    %h = scf.if %in_ir -> f64 {
      %i64 = arith.index_cast %i : index to i64
      %idx = arith.addi %i64, %seed : i64
      %nz = func.call @hash_noise(%idx) : (i64) -> f64
      %i_f = arith.sitofp %i64 : i64 to f64
      %t = arith.divf %i_f, %sr : f64
      %kt = arith.mulf %k60, %t : f64
      %arg = arith.divf %kt, %decay : f64
      %e = math.exp %arg : f64
      %hv = arith.mulf %nz, %e : f64
      scf.yield %hv : f64
    } else {
      scf.yield %zero : f64
    }
    memref.store %h, %hre[%i] : memref<?xf64>
    %sq = arith.mulf %h, %h : f64
    %acc2 = arith.addf %acc, %sq : f64
    scf.yield %acc2 : f64
  }
  %norm = math.sqrt %energy : f64
  scf.for %i = %c0 to %n_ir step %c1 {
    %h = memref.load %hre[%i] : memref<?xf64>
    %hn = arith.divf %h, %norm : f64
    memref.store %hn, %hre[%i] : memref<?xf64>
  }
  %nfft_i64 = arith.index_cast %nfft : index to i64
  %nfft_f = arith.sitofp %nfft_i64 : i64 to f64
  scf.for %k = %c0 to %nhalf step %c1 {
    %k64 = arith.index_cast %k : index to i64
    %k_f = arith.sitofp %k64 : i64 to f64
    %a0 = arith.mulf %two_pi, %k_f : f64
    %ang = arith.divf %a0, %nfft_f : f64
    %cv = math.cos %ang : f64
    %sv = math.sin %ang : f64
    %nsv = arith.negf %sv : f64
    memref.store %cv, %twr[%k] : memref<?xf64>
    memref.store %nsv, %twi[%k] : memref<?xf64>
  }
  func.call @fft_dif(%re, %im, %nfft, %log2n, %twr, %twi)
      : (memref<?xf64>, memref<?xf64>, index, index, memref<?xf64>, memref<?xf64>) -> ()
  func.call @fft_dif(%hre, %him, %nfft, %log2n, %twr, %twi)
      : (memref<?xf64>, memref<?xf64>, index, index, memref<?xf64>, memref<?xf64>) -> ()
  // Y = X * H, both in bit-reversed order
  scf.for %k = %c0 to %nfft step %c1 {
    %a = memref.load %re[%k] : memref<?xf64>
    %b = memref.load %im[%k] : memref<?xf64>
    %c = memref.load %hre[%k] : memref<?xf64>
    %d = memref.load %him[%k] : memref<?xf64>
    %y1 = arith.mulf %a, %c : f64
    %y2 = arith.mulf %b, %d : f64
    %yr = arith.subf %y1, %y2 : f64
    %y3 = arith.mulf %a, %d : f64
    %y4 = arith.mulf %b, %c : f64
    %yi = arith.addf %y3, %y4 : f64
    memref.store %yr, %re[%k] : memref<?xf64>
    memref.store %yi, %im[%k] : memref<?xf64>
  }
  func.call @ifft_dit(%re, %im, %nfft, %log2n, %twr, %twi)
      : (memref<?xf64>, memref<?xf64>, index, index, memref<?xf64>, memref<?xf64>) -> ()
  %out_n = arith.addi %n_in, %n_ir : index
  %dry_w = arith.subf %one, %mix : f64
  scf.for %i = %c0 to %out_n step %c1 {
    %w0 = memref.load %re[%i] : memref<?xf64>
    %wet = arith.divf %w0, %nfft_f : f64
    %in_sig = arith.cmpi ult, %i, %n_in : index
    %dry = scf.if %in_sig -> f64 {
      %v = memref.load %buf[%i] : memref<?xf64>
      scf.yield %v : f64
    } else {
      scf.yield %zero : f64
    }
    %dp = arith.mulf %dry_w, %dry : f64
    %wp = arith.mulf %mix, %wet : f64
    %y = arith.addf %dp, %wp : f64
    memref.store %y, %buf[%i] : memref<?xf64>
  }
  memref.dealloc %re : memref<?xf64>
  memref.dealloc %im : memref<?xf64>
  memref.dealloc %hre : memref<?xf64>
  memref.dealloc %him : memref<?xf64>
  memref.dealloc %twr : memref<?xf64>
  memref.dealloc %twi : memref<?xf64>
  return
}
"""

_SYNTH_SIG = ("memref<?xf64>, index, f64, index, index, index, f64, index, index, "
              "f64, f64, i1, f64, f64, f64, f64, f64")


_MLIR_MIX_LIBRARY = r"""
// -- mixing stage (mixing.py), same operation order --

// transposed direct form II in place, scipy.signal.lfilter's order
func.func @biquad(%x: memref<?xf64>, %n: index, %b0: f64, %b1: f64, %b2: f64,
                  %a1: f64, %a2: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%z1 = %zero, %z2 = %zero) -> (f64, f64) {
    %v = memref.load %x[%i] : memref<?xf64>
    %t0 = arith.mulf %b0, %v : f64
    %y = arith.addf %z1, %t0 : f64
    %t1 = arith.mulf %v, %b1 : f64
    %t2 = arith.addf %z2, %t1 : f64
    %t3 = arith.mulf %y, %a1 : f64
    %nz1 = arith.subf %t2, %t3 : f64
    %t4 = arith.mulf %v, %b2 : f64
    %t5 = arith.mulf %y, %a2 : f64
    %nz2 = arith.subf %t4, %t5 : f64
    memref.store %y, %x[%i] : memref<?xf64>
    scf.yield %nz1, %nz2 : f64, f64
  }
  return
}

// mixing.compress_gain into %g[0..n): level max(|d0|, |d1|), 0 past
// each detector's length (len1 = 0: no second detector)
func.func @comp_gain(%d0: memref<?xf64>, %len0: index, %d1: memref<?xf64>, %len1: index,
                     %n: index, %g: memref<?xf64>, %thr: f64, %nslope: f64, %knee: f64,
                     %half_knee: f64, %two_knee: f64, %lin_lo: f64, %att: f64, %oma: f64,
                     %rel: f64, %omr: f64, %makeup: f64, %maxgr: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %c20 = arith.constant 20.0 : f64
  %c10 = arith.constant 10.0 : f64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%y = %zero) -> (f64) {
    %in0 = arith.cmpi ult, %i, %len0 : index
    %a0 = scf.if %in0 -> (f64) {
      %v = memref.load %d0[%i] : memref<?xf64>
      %av = math.absf %v : f64
      scf.yield %av : f64
    } else {
      scf.yield %zero : f64
    }
    %in1 = arith.cmpi ult, %i, %len1 : index
    %b = scf.if %in1 -> (f64) {
      %v = memref.load %d1[%i] : memref<?xf64>
      %av = math.absf %v : f64
      scf.yield %av : f64
    } else {
      scf.yield %zero : f64
    }
    %bgt = arith.cmpf ogt, %b, %a0 : f64
    %a = arith.select %bgt, %b, %a0 : f64
    %low = arith.cmpf ole, %a, %lin_lo : f64
    %r = scf.if %low -> (f64) {
      scf.yield %zero : f64
    } else {
      %lg = math.log10 %a : f64
      %db = arith.mulf %c20, %lg : f64
      %over = arith.subf %db, %thr : f64
      %kpos = arith.cmpf ogt, %knee, %zero : f64
      %inknee = arith.cmpf olt, %over, %half_knee : f64
      %useknee = arith.andi %kpos, %inknee : i1
      %rk = scf.if %useknee -> (f64) {
        %t = arith.addf %over, %half_knee : f64
        %tt = arith.mulf %t, %t : f64
        %ntt = arith.mulf %nslope, %tt : f64
        %kr = arith.divf %ntt, %two_knee : f64
        %tpos = arith.cmpf ogt, %t, %zero : f64
        %kr2 = arith.select %tpos, %kr, %zero : f64
        scf.yield %kr2 : f64
      } else {
        %lr = arith.mulf %nslope, %over : f64
        %opos = arith.cmpf ogt, %over, %zero : f64
        %lr2 = arith.select %opos, %lr, %zero : f64
        scf.yield %lr2 : f64
      }
      %big = arith.cmpf ogt, %rk, %maxgr : f64
      %r1 = arith.select %big, %maxgr, %rk : f64
      scf.yield %r1 : f64
    }
    %up = arith.cmpf ogt, %r, %y : f64
    %ya0 = arith.mulf %att, %y : f64
    %ya1 = arith.mulf %oma, %r : f64
    %ya = arith.addf %ya0, %ya1 : f64
    %yr0 = arith.mulf %rel, %y : f64
    %yr1 = arith.mulf %omr, %r : f64
    %yr = arith.addf %yr0, %yr1 : f64
    %ny = arith.select %up, %ya, %yr : f64
    %e = arith.subf %makeup, %ny : f64
    %e2 = arith.divf %e, %c20 : f64
    %gv = math.powf %c10, %e2 : f64
    memref.store %gv, %g[%i] : memref<?xf64>
    scf.yield %ny : f64
  }
  return
}

// x[i] = x[i] * g[i]
func.func @apply_gain(%x: memref<?xf64>, %n: index, %g: memref<?xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %x[%i] : memref<?xf64>
    %w = memref.load %g[%i] : memref<?xf64>
    %y = arith.mulf %v, %w : f64
    memref.store %y, %x[%i] : memref<?xf64>
  }
  return
}

// dst[i] = src[i] * s
func.func @scale_into(%dst: memref<?xf64>, %src: memref<?xf64>, %n: index, %s: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %src[%i] : memref<?xf64>
    %y = arith.mulf %v, %s : f64
    memref.store %y, %dst[%i] : memref<?xf64>
  }
  return
}

// mixing.apply_width: M = (L+R)*0.5, S = (L-R)*sg, L = M+S, R = M-S
func.func @width(%l: memref<?xf64>, %r: memref<?xf64>, %n: index, %sg: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %half = arith.constant 0.5 : f64
  scf.for %i = %c0 to %n step %c1 {
    %a = memref.load %l[%i] : memref<?xf64>
    %b = memref.load %r[%i] : memref<?xf64>
    %s0 = arith.addf %a, %b : f64
    %mid = arith.mulf %s0, %half : f64
    %d0 = arith.subf %a, %b : f64
    %side = arith.mulf %d0, %sg : f64
    %nl = arith.addf %mid, %side : f64
    %nr = arith.subf %mid, %side : f64
    memref.store %nl, %l[%i] : memref<?xf64>
    memref.store %nr, %r[%i] : memref<?xf64>
  }
  return
}

// one channel of mixing.integrated_lufs: K-weight a copy, 100 ms segment
// sums (sequential), 400 ms block powers added into %power
func.func @lufs_channel(%src: memref<?xf64>, %n: index, %seg: index, %nseg: index,
                        %power: memref<?xf64>, %first: i1, %tmp: memref<?xf64>,
                        %s: memref<?xf64>, %p0: f64, %p1: f64, %p2: f64, %p3: f64, %p4: f64,
                        %q0: f64, %q1: f64, %q2: f64, %q3: f64, %q4: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0.0 : f64
  func.call @copy_buf(%tmp, %src, %n) : (memref<?xf64>, memref<?xf64>, index) -> ()
  func.call @biquad(%tmp, %n, %p0, %p1, %p2, %p3, %p4)
      : (memref<?xf64>, index, f64, f64, f64, f64, f64) -> ()
  func.call @biquad(%tmp, %n, %q0, %q1, %q2, %q3, %q4)
      : (memref<?xf64>, index, f64, f64, f64, f64, f64) -> ()
  scf.for %j = %c0 to %nseg step %c1 {
    %base = arith.muli %j, %seg : index
    %acc = scf.for %q = %c0 to %seg step %c1 iter_args(%a = %zero) -> (f64) {
      %k = arith.addi %base, %q : index
      %v = memref.load %tmp[%k] : memref<?xf64>
      %vv = arith.mulf %v, %v : f64
      %na = arith.addf %a, %vv : f64
      scf.yield %na : f64
    }
    memref.store %acc, %s[%j] : memref<?xf64>
  }
  %seg4 = arith.muli %seg, %c4 : index
  %seg4i = arith.index_cast %seg4 : index to i64
  %denom = arith.sitofp %seg4i : i64 to f64
  %nb = arith.subi %nseg, %c3 : index
  scf.for %b = %c0 to %nb step %c1 {
    %i1 = arith.addi %b, %c1 : index
    %i2 = arith.addi %i1, %c1 : index
    %i3 = arith.addi %i2, %c1 : index
    %s0 = memref.load %s[%b] : memref<?xf64>
    %s1 = memref.load %s[%i1] : memref<?xf64>
    %s2 = memref.load %s[%i2] : memref<?xf64>
    %s3 = memref.load %s[%i3] : memref<?xf64>
    %u0 = arith.addf %s0, %s1 : f64
    %u1 = arith.addf %u0, %s2 : f64
    %u2 = arith.addf %u1, %s3 : f64
    %z = arith.divf %u2, %denom : f64
    %old = memref.load %power[%b] : memref<?xf64>
    %sum = arith.addf %old, %z : f64
    %pz = arith.select %first, %z, %sum : f64
    memref.store %pz, %power[%b] : memref<?xf64>
  }
  return
}

// block loudness, -1000 for a silent block
func.func @block_loud(%p: f64) -> f64 {
  %zero = arith.constant 0.0 : f64
  %ten = arith.constant 10.0 : f64
  %off = arith.constant -0.691 : f64
  %none = arith.constant -1000.0 : f64
  %pos = arith.cmpf ogt, %p, %zero : f64
  %l = scf.if %pos -> (f64) {
    %lg = math.log10 %p : f64
    %t = arith.mulf %ten, %lg : f64
    %v = arith.addf %off, %t : f64
    scf.yield %v : f64
  } else {
    scf.yield %none : f64
  }
  return %l : f64
}

// mixing.integrated_lufs over 1 or 2 channels (-1000 = no loudness)
func.func @lufs(%l: memref<?xf64>, %r: memref<?xf64>, %n: index, %stereo: i1, %seg: index,
                %p0: f64, %p1: f64, %p2: f64, %p3: f64, %p4: f64,
                %q0: f64, %q1: f64, %q2: f64, %q3: f64, %q4: f64) -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0.0 : f64
  %ten = arith.constant 10.0 : f64
  %off = arith.constant -0.691 : f64
  %none = arith.constant -1000.0 : f64
  %gate_abs = arith.constant -70.0 : f64
  %true = arith.constant true
  %false = arith.constant false
  %nseg = arith.divui %n, %seg : index
  %short = arith.cmpi ult, %nseg, %c4 : index
  %out = scf.if %short -> (f64) {
    scf.yield %none : f64
  } else {
    %nb = arith.subi %nseg, %c3 : index
    %power = memref.alloc(%nb) : memref<?xf64>
    %tmp = memref.alloc(%n) : memref<?xf64>
    %s = memref.alloc(%nseg) : memref<?xf64>
    func.call @lufs_channel(%l, %n, %seg, %nseg, %power, %true, %tmp, %s,
                            %p0, %p1, %p2, %p3, %p4, %q0, %q1, %q2, %q3, %q4)
        : (memref<?xf64>, index, index, index, memref<?xf64>, i1, memref<?xf64>, memref<?xf64>,
           f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
    scf.if %stereo {
      func.call @lufs_channel(%r, %n, %seg, %nseg, %power, %false, %tmp, %s,
                              %p0, %p1, %p2, %p3, %p4, %q0, %q1, %q2, %q3, %q4)
          : (memref<?xf64>, index, index, index, memref<?xf64>, i1, memref<?xf64>, memref<?xf64>,
             f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
    }
    %ci0 = arith.constant 0 : i64
    %ci1 = arith.constant 1 : i64
    %r1:2 = scf.for %b = %c0 to %nb step %c1 iter_args(%t = %zero, %c = %ci0) -> (f64, i64) {
      %p = memref.load %power[%b] : memref<?xf64>
      %lb = func.call @block_loud(%p) : (f64) -> f64
      %ok = arith.cmpf ogt, %lb, %gate_abs : f64
      %nt = arith.addf %t, %p : f64
      %nc = arith.addi %c, %ci1 : i64
      %t2 = arith.select %ok, %nt, %t : f64
      %c2 = arith.select %ok, %nc, %c : i64
      scf.yield %t2, %c2 : f64, i64
    }
    %none1 = arith.cmpi eq, %r1#1, %ci0 : i64
    %res = scf.if %none1 -> (f64) {
      scf.yield %none : f64
    } else {
      %cf = arith.sitofp %r1#1 : i64 to f64
      %mean = arith.divf %r1#0, %cf : f64
      %lg = math.log10 %mean : f64
      %t10 = arith.mulf %ten, %lg : f64
      %g0 = arith.addf %off, %t10 : f64
      %gate = arith.subf %g0, %ten : f64
      %r2:2 = scf.for %b = %c0 to %nb step %c1 iter_args(%t = %zero, %c = %ci0) -> (f64, i64) {
        %p = memref.load %power[%b] : memref<?xf64>
        %lb = func.call @block_loud(%p) : (f64) -> f64
        %ok1 = arith.cmpf ogt, %lb, %gate_abs : f64
        %ok2 = arith.cmpf ogt, %lb, %gate : f64
        %ok = arith.andi %ok1, %ok2 : i1
        %nt = arith.addf %t, %p : f64
        %nc = arith.addi %c, %ci1 : i64
        %t2 = arith.select %ok, %nt, %t : f64
        %c2 = arith.select %ok, %nc, %c : i64
        scf.yield %t2, %c2 : f64, i64
      }
      %none2 = arith.cmpi eq, %r2#1, %ci0 : i64
      %fin = scf.if %none2 -> (f64) {
        scf.yield %none : f64
      } else {
        %cf2 = arith.sitofp %r2#1 : i64 to f64
        %mean2 = arith.divf %r2#0, %cf2 : f64
        %lg2 = math.log10 %mean2 : f64
        %t102 = arith.mulf %ten, %lg2 : f64
        %v = arith.addf %off, %t102 : f64
        scf.yield %v : f64
      }
      scf.yield %fin : f64
    }
    memref.dealloc %power : memref<?xf64>
    memref.dealloc %tmp : memref<?xf64>
    memref.dealloc %s : memref<?xf64>
    scf.yield %res : f64
  }
  return %out : f64
}

// mixing.loudness_gain: 10^((target - lufs)/20), 1 when not measurable
func.func @loudness_gain(%l: memref<?xf64>, %r: memref<?xf64>, %n: index, %stereo: i1,
                         %seg: index, %p0: f64, %p1: f64, %p2: f64, %p3: f64, %p4: f64,
                         %q0: f64, %q1: f64, %q2: f64, %q3: f64, %q4: f64,
                         %target: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %ten = arith.constant 10.0 : f64
  %c20 = arith.constant 20.0 : f64
  %none = arith.constant -1000.0 : f64
  %lufs = func.call @lufs(%l, %r, %n, %stereo, %seg, %p0, %p1, %p2, %p3, %p4,
                          %q0, %q1, %q2, %q3, %q4)
      : (memref<?xf64>, memref<?xf64>, index, i1, index, f64, f64, f64, f64, f64,
         f64, f64, f64, f64, f64) -> f64
  %bad = arith.cmpf ole, %lufs, %none : f64
  %d = arith.subf %target, %lufs : f64
  %e = arith.divf %d, %c20 : f64
  %g = math.powf %ten, %e : f64
  %res = arith.select %bad, %one, %g : f64
  return %res : f64
}

// mixing.tp_level into %peak: max(|x[i]|, |x(i + p)|) over the
// interpolated points (taps in @tp_kernels, 0 outside the buffer);
// %first = false takes the max with the values already in %peak
func.func @tp_level(%x: memref<?xf64>, %n: index, %peak: memref<?xf64>, %first: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %phases = arith.constant @TP_PHASES@ : index
  %span = arith.constant @TP_SPAN@ : index
  %back = arith.constant @TP_BACK@ : index
  %k = memref.get_global @tp_kernels : memref<@TP_TOTAL@xf64>
  // zero-padded copy: xp[back + k] = x[k]
  %np = arith.addi %n, %span : index
  %xp = memref.alloc(%np) : memref<?xf64>
  scf.for %i = %c0 to %np step %c1 {
    memref.store %zero, %xp[%i] : memref<?xf64>
  }
  scf.for %i = %c0 to %n step %c1 {
    %xv = memref.load %x[%i] : memref<?xf64>
    %ib = arith.addi %i, %back : index
    memref.store %xv, %xp[%ib] : memref<?xf64>
  }
  scf.for %i = %c0 to %n step %c1 {
    %xv = memref.load %x[%i] : memref<?xf64>
    %ax = math.absf %xv : f64
    %pk = scf.for %p = %c0 to %phases step %c1 iter_args(%m = %ax) -> (f64) {
      %base = arith.muli %p, %span : index
      %acc = scf.for %j = %c0 to %span step %c1 iter_args(%a = %zero) -> (f64) {
        %ij = arith.addi %i, %j : index
        %v = memref.load %xp[%ij] : memref<?xf64>
        %ti = arith.addi %base, %j : index
        %t = memref.load %k[%ti] : memref<@TP_TOTAL@xf64>
        %tv = arith.mulf %t, %v : f64
        %na = arith.addf %a, %tv : f64
        scf.yield %na : f64
      }
      %aa = math.absf %acc : f64
      %gt = arith.cmpf ogt, %aa, %m : f64
      %nm = arith.select %gt, %aa, %m : f64
      scf.yield %nm : f64
    }
    %old = scf.if %first -> (f64) {
      scf.yield %pk : f64
    } else {
      %o = memref.load %peak[%i] : memref<?xf64>
      %gt = arith.cmpf ogt, %pk, %o : f64
      %mx = arith.select %gt, %pk, %o : f64
      scf.yield %mx : f64
    }
    memref.store %old, %peak[%i] : memref<?xf64>
  }
  memref.dealloc %xp : memref<?xf64>
  return
}

// mixing.limit on (x * gain) into %ol/%or: peak = %lvl * gain (true-peak
// level of the unscaled input), lookahead hold (block prefix/suffix minima),
// release smoothing, %la-sample moving average from prefix sums, clip to
// +/-ceiling
func.func @limit(%l: memref<?xf64>, %r: memref<?xf64>, %ol: memref<?xf64>, %or: memref<?xf64>,
                 %lvl: memref<?xf64>, %n: index, %stereo: i1, %gain: f64, %ceiling: f64,
                 %la: index, %rel: f64, %omr: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1.0 : f64
  %zero = arith.constant 0.0 : f64
  %nceil = arith.negf %ceiling : f64
  func.call @scale_into(%ol, %l, %n, %gain) : (memref<?xf64>, memref<?xf64>, index, f64) -> ()
  scf.if %stereo {
    func.call @scale_into(%or, %r, %n, %gain) : (memref<?xf64>, memref<?xf64>, index, f64) -> ()
  }
  %peak = memref.alloc(%n) : memref<?xf64>
  scf.for %i = %c0 to %n step %c1 {
    %lv = memref.load %lvl[%i] : memref<?xf64>
    %pg = arith.mulf %lv, %gain : f64
    memref.store %pg, %peak[%i] : memref<?xf64>
  }
  // m = ceil((n + la - 1) / la) * la; pad = need, then 1.0
  %la1 = arith.subi %la, %c1 : index
  %nl = arith.addi %n, %la1 : index
  %nl2 = arith.addi %nl, %la1 : index
  %nblk = arith.divui %nl2, %la : index
  %m = arith.muli %nblk, %la : index
  %pad = memref.alloc(%m) : memref<?xf64>
  scf.for %i = %c0 to %m step %c1 {
    %inr = arith.cmpi ult, %i, %n : index
    %nd = scf.if %inr -> (f64) {
      %pk = memref.load %peak[%i] : memref<?xf64>
      %over = arith.cmpf ogt, %pk, %ceiling : f64
      %q = arith.divf %ceiling, %pk : f64
      %v = arith.select %over, %q, %one : f64
      scf.yield %v : f64
    } else {
      scf.yield %one : f64
    }
    memref.store %nd, %pad[%i] : memref<?xf64>
  }
  %pre = memref.alloc(%m) : memref<?xf64>
  %suf = memref.alloc(%m) : memref<?xf64>
  %rp = scf.for %i = %c0 to %m step %c1 iter_args(%cur = %one) -> (f64) {
    %v = memref.load %pad[%i] : memref<?xf64>
    %k = arith.remui %i, %la : index
    %st = arith.cmpi eq, %k, %c0 : index
    %lt = arith.cmpf olt, %v, %cur : f64
    %mn = arith.select %lt, %v, %cur : f64
    %nv = arith.select %st, %v, %mn : f64
    memref.store %nv, %pre[%i] : memref<?xf64>
    scf.yield %nv : f64
  }
  %rs = scf.for %j = %c0 to %m step %c1 iter_args(%cur = %one) -> (f64) {
    %mj = arith.subi %m, %j : index
    %i = arith.subi %mj, %c1 : index
    %v = memref.load %pad[%i] : memref<?xf64>
    %k = arith.remui %mj, %la : index
    %st = arith.cmpi eq, %k, %c0 : index
    %lt = arith.cmpf olt, %v, %cur : f64
    %mn = arith.select %lt, %v, %cur : f64
    %nv = arith.select %st, %v, %mn : f64
    memref.store %nv, %suf[%i] : memref<?xf64>
    scf.yield %nv : f64
  }
  // h[i] = min(suf[i], pre[i + la - 1]), then the release smoothing
  %h = memref.alloc(%n) : memref<?xf64>
  %rr = scf.for %i = %c0 to %n step %c1 iter_args(%rv = %one) -> (f64) {
    %a = memref.load %suf[%i] : memref<?xf64>
    %ib = arith.addi %i, %la1 : index
    %b = memref.load %pre[%ib] : memref<?xf64>
    %lt = arith.cmpf olt, %b, %a : f64
    %hv = arith.select %lt, %b, %a : f64
    %s0 = arith.mulf %rel, %rv : f64
    %s1 = arith.mulf %omr, %hv : f64
    %s = arith.addf %s0, %s1 : f64
    %lt2 = arith.cmpf olt, %hv, %s : f64
    %nr = arith.select %lt2, %hv, %s : f64
    memref.store %nr, %h[%i] : memref<?xf64>
    scf.yield %nr : f64
  }
  // prefix sums S of (la - 1 copies of h[0], then h)
  %ns = arith.addi %n, %la1 : index
  %S = memref.alloc(%ns) : memref<?xf64>
  %h0 = memref.load %h[%c0] : memref<?xf64>
  %ra = scf.for %k = %c0 to %ns step %c1 iter_args(%acc = %zero) -> (f64) {
    %early = arith.cmpi ult, %k, %la1 : index
    %v = scf.if %early -> (f64) {
      scf.yield %h0 : f64
    } else {
      %hi = arith.subi %k, %la1 : index
      %hv = memref.load %h[%hi] : memref<?xf64>
      scf.yield %hv : f64
    }
    %na = arith.addf %acc, %v : f64
    memref.store %na, %S[%k] : memref<?xf64>
    scf.yield %na : f64
  }
  %lai = arith.index_cast %la : index to i64
  %laf = arith.sitofp %lai : i64 to f64
  scf.for %i = %c0 to %n step %c1 {
    %first = arith.cmpi eq, %i, %c0 : index
    %lo = scf.if %first -> (f64) {
      scf.yield %zero : f64
    } else {
      %im = arith.subi %i, %c1 : index
      %sv = memref.load %S[%im] : memref<?xf64>
      scf.yield %sv : f64
    }
    %ih = arith.addi %i, %la1 : index
    %hv = memref.load %S[%ih] : memref<?xf64>
    %d = arith.subf %hv, %lo : f64
    %g = arith.divf %d, %laf : f64
    %a = memref.load %ol[%i] : memref<?xf64>
    %ag = arith.mulf %a, %g : f64
    %alo = arith.cmpf olt, %ag, %nceil : f64
    %a1 = arith.select %alo, %nceil, %ag : f64
    %ahi = arith.cmpf ogt, %a1, %ceiling : f64
    %a2 = arith.select %ahi, %ceiling, %a1 : f64
    memref.store %a2, %ol[%i] : memref<?xf64>
    scf.if %stereo {
      %b = memref.load %or[%i] : memref<?xf64>
      %bg = arith.mulf %b, %g : f64
      %blo = arith.cmpf olt, %bg, %nceil : f64
      %b1 = arith.select %blo, %nceil, %bg : f64
      %bhi = arith.cmpf ogt, %b1, %ceiling : f64
      %b2 = arith.select %bhi, %ceiling, %b1 : f64
      memref.store %b2, %or[%i] : memref<?xf64>
    }
  }
  memref.dealloc %peak : memref<?xf64>
  memref.dealloc %pad : memref<?xf64>
  memref.dealloc %pre : memref<?xf64>
  memref.dealloc %suf : memref<?xf64>
  memref.dealloc %h : memref<?xf64>
  memref.dealloc %S : memref<?xf64>
  return
}

// mixing.tp_trim: true peak of the limited output (both channels when
// %stereo); scale by %tpc / tp when it is over %tpc
func.func @tp_trim(%ol: memref<?xf64>, %or: memref<?xf64>, %n: index, %stereo: i1, %tpc: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f64
  %true = arith.constant true
  %false = arith.constant false
  %peak = memref.alloc(%n) : memref<?xf64>
  func.call @tp_level(%ol, %n, %peak, %true) : (memref<?xf64>, index, memref<?xf64>, i1) -> ()
  scf.if %stereo {
    func.call @tp_level(%or, %n, %peak, %false) : (memref<?xf64>, index, memref<?xf64>, i1) -> ()
  }
  %tp = scf.for %i = %c0 to %n step %c1 iter_args(%m = %zero) -> (f64) {
    %pv = memref.load %peak[%i] : memref<?xf64>
    %gt = arith.cmpf ogt, %pv, %m : f64
    %nm = arith.select %gt, %pv, %m : f64
    scf.yield %nm : f64
  }
  %tover = arith.cmpf ogt, %tp, %tpc : f64
  scf.if %tover {
    %ts = arith.divf %tpc, %tp : f64
    scf.for %i = %c0 to %n step %c1 {
      %a = memref.load %ol[%i] : memref<?xf64>
      %as = arith.mulf %a, %ts : f64
      memref.store %as, %ol[%i] : memref<?xf64>
    }
    scf.if %stereo {
      scf.for %i = %c0 to %n step %c1 {
        %b = memref.load %or[%i] : memref<?xf64>
        %bs = arith.mulf %b, %ts : f64
        memref.store %bs, %or[%i] : memref<?xf64>
      }
    }
  }
  memref.dealloc %peak : memref<?xf64>
  return
}
"""


# Send buses and volume automation (mixing.apply_automation,
# reference.apply_bus_effects); linked in only when a program uses them.
_MLIR_BUS_LIBRARY = r"""
// dst[i] = dst[i] - src[i]  (a bus delay keeps its echoes only)
func.func @sub_into(%dst: memref<?xf64>, %src: memref<?xf64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %x = memref.load %dst[%i] : memref<?xf64>
    %y = memref.load %src[%i] : memref<?xf64>
    %d = arith.subf %x, %y : f64
    memref.store %d, %dst[%i] : memref<?xf64>
  }
  return
}

// mixing.saturate: u = clamp(x*k, -1.5, 1.5), s = u - c3*(u*u*u),
// y = x*dry + (s*ik)*wet
func.func @saturate(%x: memref<?xf64>, %n: index, %k: f64, %ik: f64, %wet: f64,
                    %dry: f64, %c3: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lo = arith.constant -1.5 : f64
  %hi = arith.constant 1.5 : f64
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %x[%i] : memref<?xf64>
    %u0 = arith.mulf %v, %k : f64
    %blo = arith.cmpf olt, %u0, %lo : f64
    %bhi = arith.cmpf ogt, %u0, %hi : f64
    %u1 = arith.select %bhi, %hi, %u0 : f64
    %u = arith.select %blo, %lo, %u1 : f64
    %uu = arith.mulf %u, %u : f64
    %uuu = arith.mulf %uu, %u : f64
    %t = arith.mulf %c3, %uuu : f64
    %s = arith.subf %u, %t : f64
    %xd = arith.mulf %v, %dry : f64
    %si = arith.mulf %s, %ik : f64
    %sw = arith.mulf %si, %wet : f64
    %y = arith.addf %xd, %sw : f64
    memref.store %y, %x[%i] : memref<?xf64>
  }
  return
}

// one automation piece on x[s0, e): j = i - s0, lin = a + b*j,
// gain = lin (amplitude) or 10^(lin / 20) (%db)
func.func @auto_piece(%x: memref<?xf64>, %s0: index, %e: index, %db: i1, %a: f64, %b: f64) {
  %c1 = arith.constant 1 : index
  %ten = arith.constant 10.0 : f64
  %twenty = arith.constant 20.0 : f64
  scf.for %i = %s0 to %e step %c1 {
    %k = arith.subi %i, %s0 : index
    %ki = arith.index_cast %k : index to i64
    %j = arith.sitofp %ki : i64 to f64
    %bj = arith.mulf %b, %j : f64
    %lin = arith.addf %a, %bj : f64
    %g = scf.if %db -> f64 {
      %q = arith.divf %lin, %twenty : f64
      %p = math.powf %ten, %q : f64
      scf.yield %p : f64
    } else {
      scf.yield %lin : f64
    }
    %v = memref.load %x[%i] : memref<?xf64>
    %y = arith.mulf %v, %g : f64
    memref.store %y, %x[%i] : memref<?xf64>
  }
  return
}
"""


def _auto_calls(body, buf, cur, pieces):
    """mixing.apply_automation on buf[0, cur)."""
    for s0, s1, kind, a, b in pieces:
        e = cur if s1 < 0 else min(s1, cur)
        if s0 >= e:
            continue
        body.emit(f"func.call @auto_piece({buf}, {body.index(s0)}, {body.index(e)}, "
                  f"{body.i1(bool(kind))}, {body.f64(a)}, {body.f64(b)}) "
                  f": (memref<?xf64>, index, index, i1, f64, f64) -> ()")


def _phased_synth_event():
    """@synth_event_phased: @synth_event with the phase integral replaced by
    a load from a precomputed running-phase buffer (see @mod_phase)."""
    lib = _MLIR_FUNCTION_LIBRARY
    fn = lib[lib.index("func.func @synth_event("):lib.index("func.func @apply_lowpass(")]
    fn = fn.replace("func.func @synth_event(%buffer: memref<?xf64>,",
                    "func.func @synth_event_phased(%phase_buf: memref<?xf64>, "
                    "%buffer: memref<?xf64>,", 1)
    lo = fn.index("      %raw, %bdt, %bidt = scf.if %slide")
    hi = fn.index("      %raw_floor")
    load = ("      %raw = memref.load %phase_buf[%s] : memref<?xf64>\n"
            "      %s_n = arith.addi %s, %n_samples : index\n"
            "      %st_m = memref.load %phase_buf[%s_n] : memref<?xf64>\n"
            "      %hlf_m = arith.constant 0.5 : f64\n"
            "      %one_m = arith.constant 1.0 : f64\n"
            "      %dt_m = arith.minimumf %st_m, %hlf_m : f64\n"
            "      %idt_m = arith.divf %one_m, %dt_m : f64\n"
            "      %is_bl = arith.cmpf ogt, %bl_dt, %hlf_m : f64\n")
    # band-limited notes (bl_dt > 0) use the per-sample step, the rest keep bl_dt
    load = load.replace("%is_bl = arith.cmpf ogt, %bl_dt, %hlf_m", "%is_bl = arith.cmpf ogt, %bl_dt, %zero_m")
    load += ("      %bdt = arith.select %is_bl, %dt_m, %bl_dt : f64\n"
             "      %bidt = arith.select %is_bl, %idt_m, %bl_idt : f64\n")
    load = "      %zero_m = arith.constant 0.0 : f64\n" + load
    return fn[:lo] + load + fn[hi:]


# Running phase of a note whose pitch moves (reference.mod_phase):
# pbuf[s] = sum_{k<s} f(k/sr)/sr, with f = base * 2^((bend + vib)/12);
# pbuf[n + s] = f(s/sr)/sr, the step (band-limited oscillators use it).
# pts holds (x, y, slope) triples of the bend curve.
_MLIR_MOD_LIBRARY = r"""
func.func @mod_phase(%pbuf: memref<?xf64>, %n: index, %freq: f64, %slide: i1,
                     %f1: f64, %df: f64, %T: f64, %vib: i1, %w: f64, %depth: f64,
                     %delay: f64, %pts: memref<?xf64>, %npts: index, %y0: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %sr = arith.constant 44100.0 : f64
  %zero = arith.constant 0.0 : f64
  %twelve = arith.constant 12.0 : f64
  %end = scf.for %s = %c0 to %n step %c1 iter_args(%acc = %zero) -> (f64) {
    %s_i64 = arith.index_cast %s : index to i64
    %s_f = arith.sitofp %s_i64 : i64 to f64
    %t = arith.divf %s_f, %sr : f64
    %u = arith.divf %t, %T : f64
    %semis_b = scf.for %j = %c0 to %npts step %c1 iter_args(%y = %y0) -> (f64) {
      %b0 = arith.muli %j, %c3 : index
      %b1 = arith.addi %b0, %c1 : index
      %b2 = arith.addi %b0, %c2 : index
      %x = memref.load %pts[%b0] : memref<?xf64>
      %yv = memref.load %pts[%b1] : memref<?xf64>
      %sl = memref.load %pts[%b2] : memref<?xf64>
      %ge = arith.cmpf oge, %u, %x : f64
      %du = arith.subf %u, %x : f64
      %m = arith.mulf %sl, %du : f64
      %v = arith.addf %yv, %m : f64
      %r = arith.select %ge, %v, %y : f64
      scf.yield %r : f64
    }
    %semis = scf.if %vib -> f64 {
      %tge = arith.cmpf oge, %t, %delay : f64
      %vv = scf.if %tge -> f64 {
        %td = arith.subf %t, %delay : f64
        %a = arith.mulf %w, %td : f64
        %sn = math.sin %a : f64
        %dv = arith.mulf %depth, %sn : f64
        scf.yield %dv : f64
      } else {
        scf.yield %zero : f64
      }
      %sum = arith.addf %semis_b, %vv : f64
      scf.yield %sum : f64
    } else {
      scf.yield %semis_b : f64
    }
    %base = scf.if %slide -> f64 {
      %mu = arith.mulf %df, %u : f64
      %bs = arith.addf %f1, %mu : f64
      scf.yield %bs : f64
    } else {
      scf.yield %freq : f64
    }
    %e = arith.divf %semis, %twelve : f64
    %p = math.exp2 %e : f64
    %fr = arith.mulf %base, %p : f64
    memref.store %acc, %pbuf[%s] : memref<?xf64>
    %q = arith.divf %fr, %sr : f64
    %sn = arith.addi %s, %n : index
    memref.store %q, %pbuf[%sn] : memref<?xf64>
    %acc2 = arith.addf %acc, %q : f64
    scf.yield %acc2 : f64
  }
  return
}
"""

_MOD_SIG = ("memref<?xf64>, index, f64, i1, f64, f64, f64, i1, f64, f64, f64, "
            "memref<?xf64>, index, f64")


def _with_mod_library(text):
    """Adds @mod_phase and @synth_event_phased only to modules that call them."""
    if "@synth_event_phased(" not in text:
        return text
    return text.replace(_MLIR_FUNCTION_LIBRARY,
                        _MLIR_FUNCTION_LIBRARY + _MLIR_MOD_LIBRARY + _phased_synth_event(), 1)

# reference.kit_voice: natural length (sec) of each kit piece
_KIT_LENGTH = {"kick": 0.35, "snare": 0.18, "rim": 0.04, "clap": 0.2, "hihat": 0.05,
               "pedalhat": 0.08, "openhat": 0.35, "lowtom": 0.4, "midtom": 0.35,
               "hitom": 0.3, "crash": 1.2, "ride": 1.2, "tambourine": 0.25,
               "cowbell": 0.3, "shaker": 0.12}
_KIT_LENGTH.update({name: spec[0] for name, spec in INDIAN_KIT.items()})
_K60 = -6.907755278982137   # ln(1e-3): -60 dB


def _f64(v) -> str:
    """Round-trip float literal that MLIR accepts (it needs a '.')."""
    r = repr(float(v))
    if r in ("inf", "-inf", "nan"):
        raise MlirBackendError(f"non-finite constant {r} in program")
    mant, _, exp = r.partition("e")
    if "." not in mant:
        mant += ".0"
    return mant + ("e" + exp if exp else "")


def _envelope_args(ev, n, sample_rate):
    """(attack, release, attack_step, release_step) for synth_event, as
    reference._mix_events computes the envelope (5 ms default fade, each
    side clamped to half the note, numpy.linspace steps)."""
    default_fade = int(0.005 * sample_rate)
    attack_sec = getattr(ev, "attack_sec", None)
    release_sec = getattr(ev, "release_sec", None)
    a = int(round(attack_sec * sample_rate)) if attack_sec is not None else default_fade
    r = int(round(release_sec * sample_rate)) if release_sec is not None else default_fade
    a = min(a, n // 2)
    r = min(r, n // 2)
    if a < 0 or r < 0:
        raise MlirBackendError("negative envelope time")
    a_step = 1.0 / (a - 1) if a > 1 else 0.0
    r_step = -1.0 / (r - 1) if r > 1 else 0.0
    return a, r, a_step, r_step


class _Body:
    """Emits SSA lines for one MLIR function body."""

    def __init__(self, prefix="v", indent="  "):
        self.lines = []
        self.prefix = prefix
        self.indent = indent
        self.count = 0

    def name(self):
        self.count += 1
        return f"%{self.prefix}{self.count}"

    def emit(self, line):
        self.lines.append(self.indent + line)

    def index(self, v):
        n = self.name()
        self.emit(f"{n} = arith.constant {int(v)} : index")
        return n

    def f64(self, v):
        n = self.name()
        self.emit(f"{n} = arith.constant {_f64(v)} : f64")
        return n

    def i1(self, v):
        n = self.name()
        self.emit(f"{n} = arith.constant {'true' if v else 'false'}")
        return n

    def op(self, opname, *args):
        n = self.name()
        self.emit(f"{n} = {opname} {', '.join(args)} : f64")
        return n

    def cmp(self, pred, a, b):
        n = self.name()
        self.emit(f"{n} = arith.cmpf {pred}, {a}, {b} : f64")
        return n

    def select(self, c, a, b):
        n = self.name()
        self.emit(f"{n} = arith.select {c}, {a}, {b} : f64")
        return n

    def text(self):
        return "\n".join(self.lines) + "\n"


def _synth_call(body, buf, cur_len, ev, start_sample, n_samples, amp, sample_rate,
                bandlimit=False):
    """One func.call @synth_event for a pitched event."""
    a, r, a_step, r_step = _envelope_args(ev, n_samples, sample_rate)
    slide_from = getattr(ev, "slide_from_freq", None)
    if slide_from is not None:
        f1 = float(slide_from)
        df = float(ev.freq_hz) - f1
        two_t = 2.0 * (n_samples / sample_rate)
    else:
        f1 = df = 0.0
        two_t = 1.0
    blep = ref.blep_params(ev, bandlimit, sample_rate)
    dt, idt = blep if blep is not None else (0.0, 0.0)
    wid = BL_WAVEFORM_ID[ev.waveform] if blep is not None else WAVEFORM_ID[ev.waveform]
    args = [buf, body.index(cur_len), body.f64(ev.freq_hz), body.index(start_sample),
            body.index(n_samples), body.index(wid), body.f64(amp),
            body.index(a), body.index(r), body.f64(a_step), body.f64(r_step),
            body.i1(slide_from is not None), body.f64(f1), body.f64(df), body.f64(two_t),
            body.f64(dt), body.f64(idt)]
    if not has_pitch_mod(ev):
        body.emit(f"func.call @synth_event({', '.join(args)}) : ({_SYNTH_SIG}) -> ()")
        return
    # vibrato / bend: precompute the running phase, then synthesize from it
    flat = [float(v) for seg in (bend_segments(ev.bend) if ev.bend is not None else ())
            for v in seg]
    y0 = bend_segments(ev.bend)[0][1] if ev.bend is not None else 0.0
    if ev.vibrato is not None:
        rate, depth, delay = ev.vibrato
        vib, w = True, 2.0 * 3.141592653589793 * rate
    else:
        vib, w, depth, delay = False, 0.0, 0.0, 0.0
    pbuf, pts = body.name(), body.name()
    nn = body.index(n_samples)
    body.emit(f"{pbuf} = memref.alloc({body.index(2 * n_samples)}) : memref<?xf64>")
    body.emit(f"{pts} = memref.alloc({body.index(max(len(flat), 1))}) : memref<?xf64>")
    for i, v in enumerate(flat):
        body.emit(f"memref.store {body.f64(v)}, {pts}[{body.index(i)}] : memref<?xf64>")
    margs = [pbuf, nn, body.f64(ev.freq_hz), body.i1(slide_from is not None), body.f64(f1),
             body.f64(df), body.f64(n_samples / sample_rate), body.i1(vib), body.f64(w),
             body.f64(depth), body.f64(delay), pts, body.index(len(flat) // 3), body.f64(y0)]
    body.emit(f"func.call @mod_phase({', '.join(margs)}) : ({_MOD_SIG}) -> ()")
    body.emit(f"func.call @synth_event_phased({pbuf}, {', '.join(args)}) "
              f": (memref<?xf64>, {_SYNTH_SIG}) -> ()")
    body.emit(f"memref.dealloc {pbuf} : memref<?xf64>")
    body.emit(f"memref.dealloc {pts} : memref<?xf64>")


def _kit_function(name, sample_rate, tune=None, fname=None):
    """func.func @kit_<fname>: reference.kit_voice for one piece (an
    Indian piece at the given tune), written into a caller-provided buffer
    of _kit_len(name) samples."""
    fname = fname or name
    length = _KIT_LENGTH[name]
    n = int(round(length * sample_rate))
    seed = kit_seed(name)
    recipe = kit_recipe(name, tune) if name in INDIAN_KIT else None
    hp = {"snare": 1500.0, "rim": 3000.0, "clap": 1000.0, "hihat": 7000.0,
          "pedalhat": 7000.0, "openhat": 7000.0, "shaker": 5000.0, "crash": 4000.0,
          "ride": 4000.0, "tambourine": 6000.0}.get(name)
    sweep = {"kick": (150.0, 50.0, 0.05), "lowtom": (110.0, 80.0, 0.08),
             "midtom": (150.0, 110.0, 0.08), "hitom": (200.0, 150.0, 0.08)}.get(name)
    squares = name in ("crash", "ride")
    partials, glide, noise = (), None, None
    if recipe is not None:
        _, partials, glide, noise = recipe
        if noise is not None:
            hp = noise[2]
        if glide is not None:
            sweep = (glide[0], glide[1], glide[2])

    pre = _Body("p")
    pre.emit("%c0 = arith.constant 0 : index")
    pre.emit("%c1 = arith.constant 1 : index")
    pre.emit(f"%n = arith.constant {n} : index")
    allocs = []
    if hp is not None:
        pre.emit("%nz = memref.alloc(%n) : memref<?xf64>")
        pre.emit(f"%seed = arith.constant {seed} : i64")
        pre.emit("func.call @kit_noise(%nz, %n, %seed) : (memref<?xf64>, index, i64) -> ()")
        if hp > 0:                    # an Indian piece's noise may stay unfiltered
            cut = pre.f64(hp)
            pre.emit(f"func.call @apply_highpass(%nz, %n, {cut}) "
                     f": (memref<?xf64>, index, f64) -> ()")
        if noise is not None and noise[3] > 0:     # an Indian piece's noise lowpass
            cut = pre.f64(noise[3])
            pre.emit(f"func.call @apply_lowpass(%nz, %n, {cut}) "
                     f": (memref<?xf64>, index, f64) -> ()")
        allocs.append("%nz")
    if sweep is not None:
        f_start, f_end, sweep_sec = sweep
        f_diff = f_start - f_end
        freq0 = f_end + f_diff * 1.0
        pre.emit("%sw = memref.alloc(%n) : memref<?xf64>")
        args = [pre.f64(f_end), pre.f64(f_diff), pre.f64(sweep_sec), pre.f64(freq0 / sample_rate)]
        pre.emit(f"func.call @kit_sweep(%sw, %n, {', '.join(args)}) "
                 f": (memref<?xf64>, index, f64, f64, f64, f64) -> ()")
        allocs.append("%sw")
    if squares:
        pre.emit("%sq = memref.alloc(%n) : memref<?xf64>")
        pre.emit("func.call @kit_squares(%sq, %n) : (memref<?xf64>, index) -> ()")
        cut = pre.f64(2000.0)
        pre.emit(f"func.call @apply_highpass(%sq, %n, {cut}) : (memref<?xf64>, index, f64) -> ()")
        allocs.append("%sq")

    b = _Body("b", indent="    ")
    b.emit("%i64 = arith.index_cast %i : index to i64")
    b.emit("%i_f = arith.sitofp %i64 : i64 to f64")
    sr = b.f64(float(sample_rate))
    t = b.op("arith.divf", "%i_f", sr)

    def decay(len_sec):
        return b.op("math.exp", b.op("arith.divf", b.op("arith.mulf", b.f64(_K60), t),
                                     b.f64(len_sec)))

    def square_wave(freq):
        p = b.op("arith.mulf", b.f64(freq), t)
        frac = b.op("arith.subf", p, b.op("math.floor", p))
        return b.select(b.cmp("olt", frac, b.f64(0.5)), b.f64(1.0), b.f64(-1.0))

    def load(buf):
        nm = b.name()
        b.emit(f"{nm} = memref.load {buf}[%i] : memref<?xf64>")
        return nm

    def sine(freq):
        return b.op("math.sin", b.op("arith.mulf", b.f64(2 * 3.141592653589793 * freq), t))

    env = decay(length)
    mul = lambda x, y: b.op("arith.mulf", x, y)
    add = lambda x, y: b.op("arith.addf", x, y)
    nz = load("%nz") if hp is not None else None
    if recipe is not None:
        # reference._tonal_voice: partials, then glide, then noise, in order
        wave = b.f64(0.0)
        for f, amp, dec in partials:
            wave = add(wave, mul(mul(b.f64(amp), sine(f)), decay(dec)))
        if glide is not None:
            wave = add(wave, mul(mul(b.f64(glide[3]), load("%sw")), decay(glide[4])))
        if noise is not None:
            wave = add(wave, mul(mul(b.f64(noise[0]), nz), decay(noise[1])))
    elif name in ("kick", "lowtom", "midtom", "hitom"):
        wave = mul(load("%sw"), env)
    elif name == "snare":
        wave = add(mul(mul(b.f64(0.5), sine(185.0)), decay(0.1)),
                   mul(mul(b.f64(0.7), nz), env))
    elif name == "rim":
        wave = mul(add(mul(b.f64(0.6), sine(1700.0)), mul(b.f64(0.4), nz)), env)
    elif name == "clap":
        bursts = b.f64(0.0)
        zero = b.f64(0.0)
        for start in (0.0, 0.011, 0.022):
            tt = b.op("arith.subf", t, b.f64(start))
            ge = b.cmp("oge", tt, zero)
            d = b.op("math.exp", b.op("arith.divf",
                                      b.op("arith.mulf", b.f64(_K60),
                                           b.op("arith.maximumf", tt, zero)),
                                      b.f64(0.02)))
            bursts = add(bursts, b.select(ge, d, zero))
        wave = mul(nz, b.op("arith.maximumf", bursts, mul(b.f64(0.3), env)))
    elif name in ("hihat", "pedalhat", "openhat", "shaker"):
        wave = mul(nz, env)
    elif name in ("crash", "ride"):
        amt = 0.8 if name == "crash" else 0.35
        wave = mul(add(mul(b.f64(amt), nz), mul(b.f64(0.1), load("%sq"))), env)
    elif name == "tambourine":
        jingle = add(b.f64(0.5), mul(b.f64(0.5), sine(18.0)))
        wave = mul(mul(nz, env), jingle)
    elif name == "cowbell":
        wave = mul(mul(b.f64(0.5), add(square_wave(540.0), square_wave(800.0))), env)
    else:
        raise MlirBackendError(f"unknown kit piece {name!r}")
    b.emit(f"memref.store {wave}, %v[%i] : memref<?xf64>")

    m = min(n, 22)
    post = _Body("q")
    for buf in allocs:
        post.emit(f"memref.dealloc {buf} : memref<?xf64>")
    mm = post.index(m)
    step = post.f64(1.0 / (m - 1) if m > 1 else 0.0)
    post.emit(f"func.call @kit_finish(%v, %n, {mm}, {step}) : (memref<?xf64>, index, index, f64) -> ()")
    return (f"func.func @kit_{fname}(%v: memref<?xf64>) {{\n{pre.text()}"
            f"  scf.for %i = %c0 to %n step %c1 {{\n{b.text()}  }}\n"
            f"{post.text()}  return\n}}\n"), n


def _effect_calls(body, buf, cur, effects, sample_rate, bus=False):
    """Emits the effect chain on buf (capacity >= the grown length), as
    reference.apply_effects (reference.apply_bus_effects with bus=True:
    a delay keeps its echoes only); returns the new length."""
    sig1 = "(memref<?xf64>, index, f64) -> ()"
    for name, args in effects:
        if name in ("lowpass", "highpass", "distortion"):
            if cur == 0:
                continue
            body.emit(f"func.call @apply_{name}({buf}, {body.index(cur)}, {body.f64(args[0])}) : {sig1}")
        elif name == "tremolo":
            if cur == 0:
                continue
            body.emit(f"func.call @apply_tremolo({buf}, {body.index(cur)}, {body.f64(args[0])}, "
                      f"{body.f64(args[1])}) : (memref<?xf64>, index, f64, f64) -> ()")
        elif name == "delay":
            d = int(round(args[0] * sample_rate))
            if bus and d <= 0 and cur > 0:
                body.emit(f"func.call @fill_zero({buf}, {body.index(cur)}) : (memref<?xf64>, index) -> ()")
                continue
            if d <= 0 or cur == 0:
                continue
            dry = None
            if bus:
                dry = body.name()
                body.emit(f"{dry} = memref.alloc({body.index(cur)}) : memref<?xf64>")
                body.emit(f"func.call @copy_buf({dry}, {buf}, {body.index(cur)}) "
                          f": (memref<?xf64>, memref<?xf64>, index) -> ()")
            new = cur + 4 * d
            nn = body.index(new)
            tmp = body.name()
            body.emit(f"{tmp} = memref.alloc({nn}) : memref<?xf64>")
            body.emit(f"func.call @apply_delay({buf}, {tmp}, {body.index(cur)}, {nn}, {body.index(d)}, "
                      f"{body.f64(args[1])}) : (memref<?xf64>, memref<?xf64>, index, index, index, f64) -> ()")
            body.emit(f"func.call @copy_buf({buf}, {tmp}, {nn}) : (memref<?xf64>, memref<?xf64>, index) -> ()")
            body.emit(f"memref.dealloc {tmp} : memref<?xf64>")
            if dry is not None:
                body.emit(f"func.call @sub_into({buf}, {dry}, {body.index(cur)}) "
                          f": (memref<?xf64>, memref<?xf64>, index) -> ()")
                body.emit(f"memref.dealloc {dry} : memref<?xf64>")
            cur = new
        elif name == "reverb":
            n_ir = int(round(args[0] * sample_rate))
            if n_ir <= 0 or cur == 0:
                continue
            out_len = cur + n_ir
            nfft = 1 << (out_len - 1).bit_length()
            body.emit(f"func.call @apply_reverb({buf}, {body.index(cur)}, {body.index(n_ir)}, "
                      f"{body.f64(args[0])}, {body.f64(args[1])}, {body.index(nfft)}, "
                      f"{body.index(nfft.bit_length() - 1)}) "
                      f": (memref<?xf64>, index, index, f64, f64, index, index) -> ()")
            cur = out_len
        else:
            raise MlirBackendError(f"unknown effect {name!r}")
    return cur


def _grown_length(cur, effects, sample_rate):
    for name, args in effects:
        if name == "delay":
            d = int(round(args[0] * sample_rate))
            if d > 0 and cur > 0:
                cur += 4 * d
        elif name == "reverb":
            n_ir = int(round(args[0] * sample_rate))
            if n_ir > 0 and cur > 0:
                cur += n_ir
    return cur


def _info(result, name):
    return result.instrument_info.get(name)


def _needs_stems(result):
    """True when reference.render_tracks takes its per-track path, or the
    program uses reverb / drum hits (not handled by the legacy driver)."""
    if result.stereo or any(getattr(t, "effects", None) for t in result.tracks):
        return True
    for track in result.tracks:
        info = _info(result, track.instrument)
        if info is not None and (info.effects or info.is_drums
                                 or mixing.has_track_mixing(info)):
            return True
    if getattr(result, "master", None) is not None or mixing.has_bus_or_automation(result):
        return True
    if any(name == "reverb" for name, _ in (result.effects or [])):
        return True
    return any(getattr(ev, "drum", None) is not None for ev in backend_events(result))


def _generate_stems(result, sample_rate):
    """@run_program(%left, %right) for the general path: each group of
    events (one per track, or all events when reference.render_tracks uses
    its shared buffer) renders into its own stem, runs its instrument
    effects, is panned and summed into the output; the master effects then
    run per channel. Returns (mlir_text, out_samples, channels)."""
    import numpy as np   # for the pan gains: same np.cos/np.sin as reference.py

    stereo = bool(result.stereo)
    channels = 2 if stereo else 1
    events = backend_events(result)
    body = _Body("r")
    kit_funcs = {}
    if not events:
        return _assemble_stems(body, kit_funcs), 0, channels

    total = total_sample_count(result, events, sample_rate)
    per_track = stereo or mixing.has_bus_or_automation(result) or any(
        (_info(result, t.instrument) is not None
         and (_info(result, t.instrument).effects or _info(result, t.instrument).is_drums
              or mixing.has_track_mixing(_info(result, t.instrument))))
        or getattr(t, "effects", None) for t in result.tracks)

    groups = []   # (events, gain_lookup, effects, (gain_l, gain_r) or None)
    if per_track:
        for track in result.tracks:
            info = _info(result, track.instrument)
            gain = info.gain if info is not None else 1.0
            pan = None
            if stereo:
                angle = ((info.pan if info is not None else 0.0) + 1.0) * np.pi / 4.0
                pan = (float(np.cos(angle)), float(np.sin(angle)))
            effects = list(info.effects) if info is not None else []
            effects += list(getattr(track, "effects", None) or [])
            groups.append((track.events, {track.instrument: gain}, effects, pan, info))
    else:
        gains = {name: info.gain for name, info in result.instrument_info.items()}
        groups.append((events, gains, [], None, None))

    voices = {}       # kit_voice_key -> (voice buffer, length)
    for ev in events:
        drum = getattr(ev, "drum", None)
        if drum is not None and kit_voice_key(ev) not in voices:
            if drum not in _KIT_LENGTH:
                raise MlirBackendError(f"unknown kit piece {drum!r}")
            key = kit_voice_key(ev)
            # a tuned Indian piece gets its own function per tune
            fname = drum if key[1] is None else f"{drum}_{len(voices)}"
            text, n = _kit_function(drum, sample_rate, key[1], fname)
            kit_funcs[fname] = text
            vbuf = f"%kv_{fname}"
            body.emit(f"{vbuf} = memref.alloc({body.index(n)}) : memref<?xf64>")
            body.emit(f"func.call @kit_{fname}({vbuf}) : (memref<?xf64>) -> ()")
            voices[key] = (vbuf, n)

    def synth_length(gevents):
        # buffer lengths are static: replay reference._mix_events' growth
        cur = total
        for ev in gevents:
            drum = getattr(ev, "drum", None)
            if drum is not None:
                start, _ = event_sample_range(ev, result, sample_rate)
                cur = max(cur, start + voices[kit_voice_key(ev)][1])
        return cur

    def render_events(stem, gevents, gains):
        cur = total
        for ev in gevents:
            gain = gains.get(getattr(ev, "instrument", None), 1.0)
            drum = getattr(ev, "drum", None)
            if drum is not None:
                start, _ = event_sample_range(ev, result, sample_rate)
                vbuf, vlen = voices[kit_voice_key(ev)]
                body.emit(f"func.call @add_voice({stem}, {vbuf}, {body.index(start)}, "
                          f"{body.index(vlen)}, {body.f64(ev.velocity * gain)}) "
                          f": (memref<?xf64>, memref<?xf64>, index, index, f64) -> ()")
                cur = max(cur, start + vlen)
                continue
            if ev.freq_hz is None:
                continue
            start, n = event_sample_range(ev, result, sample_rate)
            if n <= 0:
                continue
            vel = getattr(ev, "velocity", 1.0)
            amp = vel * gain if gain != 1.0 else vel
            _synth_call(body, stem, cur, ev, start, n, amp, sample_rate,
                        getattr(result, "bandlimit", False))

    # duck keys (reference.render_key): the key's events, synth only
    key_bufs = {}
    for _, _, _, _, info in groups:
        duck = getattr(info, "duck", None)
        if duck is None or (duck.key, duck.key_pieces) in key_bufs:
            continue
        kevents = mixing.key_events(result, duck)
        kinfo = _info(result, duck.key)
        kgains = {duck.key: kinfo.gain if kinfo is not None else 1.0}
        klen = synth_length(kevents)
        kbuf = f"%key{len(key_bufs)}"
        kn = body.index(klen)
        body.emit(f"{kbuf} = memref.alloc({kn}) : memref<?xf64>")
        body.emit(f"func.call @fill_zero({kbuf}, {kn}) : (memref<?xf64>, index) -> ()")
        render_events(kbuf, kevents, kgains)
        key_bufs[(duck.key, duck.key_pieces)] = (kbuf, klen)

    # send buses: static lengths (reference.render_tracks sums the sends
    # into a buffer as long as the longest sent stem)
    buses = getattr(result, "buses", None) or []
    bus_len = [0] * len(buses)
    for gevents, _, effects, _, info in groups:
        glen = _grown_length(synth_length(gevents), effects, sample_rate)
        for b, _, _ in (getattr(info, "sends", None) or []):
            bus_len[b] = max(bus_len[b], glen)
    bus_bufs = []
    for bi, bus in enumerate(buses):
        cap = _grown_length(bus_len[bi], bus.effects, sample_rate)
        bbuf = f"%bus{bi}"
        if cap > 0:
            capn = body.index(cap)
            body.emit(f"{bbuf} = memref.alloc({capn}) : memref<?xf64>")
            body.emit(f"func.call @fill_zero({bbuf}, {capn}) : (memref<?xf64>, index) -> ()")
        bus_bufs.append(bbuf)
    auto_cache = {}

    mix_len = 0
    for gi, (gevents, gains, effects, pan, info) in enumerate(groups):
        cur = synth_length(gevents)
        cap = max(cur, _grown_length(cur, effects, sample_rate))
        stem = f"%stem{gi}"
        capn = body.index(cap)
        body.emit(f"{stem} = memref.alloc({capn}) : memref<?xf64>")
        body.emit(f"func.call @fill_zero({stem}, {capn}) : (memref<?xf64>, index) -> ()")
        render_events(stem, gevents, gains)
        cur = _effect_calls(body, stem, cur, effects, sample_rate)
        if info is not None and mixing.has_track_mixing(info):
            _track_mix_calls(body, stem, cur, info, key_bufs, sample_rate)
        sig = "(memref<?xf64>, memref<?xf64>, index, f64) -> ()"
        if info is not None and cur > 0:
            # reference._volume_and_sends
            sends = getattr(info, "sends", None) or []
            for b, sg, pre in sends:
                if pre:
                    body.emit(f"func.call @mix_into({bus_bufs[b]}, {stem}, {body.index(cur)}, "
                              f"{body.f64(sg)}) : {sig}")
            if getattr(info, "volume", None):
                if info.name not in auto_cache:
                    auto_cache[info.name] = mixing.automation_pieces(info.volume, sample_rate)
                _auto_calls(body, stem, cur, auto_cache[info.name])
            for b, sg, pre in sends:
                if not pre:
                    body.emit(f"func.call @mix_into({bus_bufs[b]}, {stem}, {body.index(cur)}, "
                              f"{body.f64(sg)}) : {sig}")
        curn = body.index(cur)
        if pan is None:
            body.emit(f"func.call @mix_into(%left, {stem}, {curn}, {body.f64(1.0)}) : {sig}")
        else:
            body.emit(f"func.call @mix_into(%left, {stem}, {curn}, {body.f64(pan[0])}) : {sig}")
            body.emit(f"func.call @mix_into(%right, {stem}, {curn}, {body.f64(pan[1])}) : {sig}")
        body.emit(f"memref.dealloc {stem} : memref<?xf64>")
        mix_len = max(mix_len, cur)

    if buses:
        rl, rr = _return_gains(stereo)
        sig = "(memref<?xf64>, memref<?xf64>, index, f64) -> ()"
        for bi, bus in enumerate(buses):
            if bus_len[bi] == 0:
                continue
            bbuf = bus_bufs[bi]
            blen = _effect_calls(body, bbuf, bus_len[bi], bus.effects, sample_rate, bus=True)
            bn = body.index(blen)
            if stereo:
                body.emit(f"func.call @mix_into(%left, {bbuf}, {bn}, {body.f64(rl)}) : {sig}")
                body.emit(f"func.call @mix_into(%right, {bbuf}, {bn}, {body.f64(rr)}) : {sig}")
            else:
                body.emit(f"func.call @mix_into(%left, {bbuf}, {bn}, {body.f64(1.0)}) : {sig}")
            body.emit(f"memref.dealloc {bbuf} : memref<?xf64>")
            mix_len = max(mix_len, blen)

    out_len = mix_len
    if result.effects:
        out_len = _effect_calls(body, "%left", mix_len, result.effects, sample_rate)
        if stereo:
            _effect_calls(body, "%right", mix_len, result.effects, sample_rate)
    mv = getattr(result, "master_volume", None)
    mv_pieces = mixing.automation_pieces(mv, sample_rate) if mv else None
    if getattr(result, "master", None) is not None:
        _master_calls(body, out_len, stereo, result.master, sample_rate, mv_pieces)
    elif mv_pieces:
        _auto_calls(body, "%left", out_len, mv_pieces)
        if stereo:
            _auto_calls(body, "%right", out_len, mv_pieces)
    for kbuf, _ in key_bufs.values():
        body.emit(f"memref.dealloc {kbuf} : memref<?xf64>")
    for drum, (vbuf, _) in voices.items():
        body.emit(f"memref.dealloc {vbuf} : memref<?xf64>")
    return _assemble_stems(body, kit_funcs), out_len, channels


def _mix_library():
    """_MLIR_MIX_LIBRARY with the true-peak kernels as a global constant."""
    kernels = mixing.tp_kernels()
    flat = [v for k in kernels for v in k]
    span = 2 * mixing.TP_HALF
    glob = (f"memref.global \"private\" constant @tp_kernels : memref<{len(flat)}xf64> = "
            f"dense<[{', '.join(_f64(v) for v in flat)}]>\n")
    lib = (_MLIR_MIX_LIBRARY.replace("@TP_PHASES@", str(len(kernels)))
           .replace("@TP_SPAN@", str(span)).replace("@TP_BACK@", str(mixing.TP_HALF - 1))
           .replace("@TP_TOTAL@", str(len(flat))))
    return "\n" + glob + lib


def _bq_args(body, coeffs):
    return ", ".join(body.f64(v) for v in coeffs)


_BQ_SIG = "(memref<?xf64>, index, f64, f64, f64, f64, f64) -> ()"
_COMP_SIG = ("(memref<?xf64>, index, memref<?xf64>, index, index, memref<?xf64>, "
             + ", ".join(["f64"] * 12) + ") -> ()")
_COMP_FIELDS = ("thr", "nslope", "knee", "half_knee", "two_knee", "lin_lo",
                "att", "oma", "rel", "omr", "makeup", "maxgr")


def _comp_call(body, d0, len0, d1, len1, n, gbuf, comp, sample_rate):
    k = mixing.comp_constants(comp, sample_rate)
    consts = ", ".join(body.f64(k[f]) for f in _COMP_FIELDS)
    body.emit(f"func.call @comp_gain({d0}, {len0}, {d1}, {len1}, {n}, {gbuf}, {consts}) : {_COMP_SIG}")


def _track_mix_calls(body, stem, cur, info, key_bufs, sample_rate):
    """mixing.process_track on one stem of length cur: eq, compressor, duck."""
    if cur == 0:
        return
    n = body.index(cur)
    for band in info.eq:
        body.emit(f"func.call @biquad({stem}, {n}, "
                  f"{_bq_args(body, mixing.biquad_coeffs(band, sample_rate))}) : {_BQ_SIG}")
    gsig = "(memref<?xf64>, index, memref<?xf64>) -> ()"
    if info.compressor is not None or info.duck is not None:
        g = body.name()
        body.emit(f"{g} = memref.alloc({n}) : memref<?xf64>")
        zero = body.index(0)
        if info.compressor is not None:
            _comp_call(body, stem, n, stem, zero, n, g, info.compressor, sample_rate)
            body.emit(f"func.call @apply_gain({stem}, {n}, {g}) : {gsig}")
        if info.duck is not None:
            kbuf, klen = key_bufs[(info.duck.key, info.duck.key_pieces)]
            _comp_call(body, kbuf, body.index(klen), kbuf, zero, n, g, info.duck, sample_rate)
            body.emit(f"func.call @apply_gain({stem}, {n}, {g}) : {gsig}")
        body.emit(f"memref.dealloc {g} : memref<?xf64>")


def _return_gains(stereo):
    """reference.bus_return_gains, same expression."""
    import numpy as np
    if not stereo:
        return 1.0, 0.0
    angle = (0.0 + 1.0) * np.pi / 4.0
    return float(np.cos(angle)), float(np.sin(angle))


def _master_calls(body, n_out, stereo, master, sample_rate, volume=None):
    """mixing.master_bus on %left (and %right) of length n_out (volume:
    master automation pieces, or None)."""
    if n_out == 0:
        return
    n = body.index(n_out)
    st = body.i1(stereo)
    right = "%right" if stereo else "%left"
    seg = body.index(int(round(mixing.LUFS_SEGMENT_SEC * sample_rate)))
    kw = mixing.kweight_coeffs(sample_rate)
    kwa = _bq_args(body, kw[0]) + ", " + _bq_args(body, kw[1])
    lg_sig = ("(memref<?xf64>, memref<?xf64>, index, i1, index, "
              + ", ".join(["f64"] * 11) + ") -> f64")
    lu_sig = ("(memref<?xf64>, memref<?xf64>, index, i1, index, "
              + ", ".join(["f64"] * 10) + ") -> f64")
    ssig = "(memref<?xf64>, memref<?xf64>, index, f64) -> ()"
    chans = ["%left", "%right"] if stereo else ["%left"]
    g0 = body.name()
    body.emit(f"{g0} = func.call @loudness_gain(%left, {right}, {n}, {st}, {seg}, {kwa}, "
              f"{body.f64(mixing.TRIM_LUFS)}) : {lg_sig}")
    for c in chans:
        body.emit(f"func.call @scale_into({c}, {c}, {n}, {g0}) : {ssig}")
    for band in master.eq:
        args = _bq_args(body, mixing.biquad_coeffs(band, sample_rate))
        for c in chans:
            body.emit(f"func.call @biquad({c}, {n}, {args}) : {_BQ_SIG}")
    if master.multiband is not None:
        _multiband_calls(body, chans, n, master.multiband, sample_rate)
    if master.compressor is not None:
        g = body.name()
        body.emit(f"{g} = memref.alloc({n}) : memref<?xf64>")
        _comp_call(body, "%left", n, right, n if stereo else body.index(0), n, g,
                   master.compressor, sample_rate)
        for c in chans:
            body.emit(f"func.call @apply_gain({c}, {n}, {g}) : (memref<?xf64>, index, memref<?xf64>) -> ()")
        body.emit(f"memref.dealloc {g} : memref<?xf64>")
    if master.drive_db > 0.0:
        sk = mixing.saturation_constants(master)
        sargs = ", ".join(body.f64(v) for v in (sk["k"], sk["ik"], sk["wet"], sk["dry"],
                                                mixing.SAT_C3))
        lp = _bq_args(body, mixing.biquad_coeffs(mixing.EqBand("lowpass", mixing.SAT_LP_HZ),
                                                 sample_rate))
        for c in chans:
            body.emit(f"func.call @saturate({c}, {n}, {sargs}) "
                      f": (memref<?xf64>, index, f64, f64, f64, f64, f64) -> ()")
            body.emit(f"func.call @biquad({c}, {n}, {lp}) : {_BQ_SIG}")
    if stereo and master.width != 1.0:
        body.emit(f"func.call @width(%left, %right, {n}, {body.f64(mixing.width_side_gain(master.width))}) "
                  f": (memref<?xf64>, memref<?xf64>, index, f64) -> ()")
    lk = mixing.limiter_constants(master, sample_rate)
    ol, orr = body.name(), body.name()
    body.emit(f"{ol} = memref.alloc({n}) : memref<?xf64>")
    if stereo:
        body.emit(f"{orr} = memref.alloc({n}) : memref<?xf64>")
    else:
        orr = ol
    lvl = body.name()
    tsig = "(memref<?xf64>, index, memref<?xf64>, i1) -> ()"
    body.emit(f"{lvl} = memref.alloc({n}) : memref<?xf64>")
    body.emit(f"func.call @tp_level(%left, {n}, {lvl}, {body.i1(True)}) : {tsig}")
    if stereo:
        body.emit(f"func.call @tp_level(%right, {n}, {lvl}, {body.i1(False)}) : {tsig}")
    lim_args = (f"{body.f64(lk['ceiling'])}, {body.index(lk['la'])}, {body.f64(lk['rel'])}, "
                f"{body.f64(lk['omr'])}")
    lim_sig = ("(memref<?xf64>, memref<?xf64>, memref<?xf64>, memref<?xf64>, memref<?xf64>, "
               "index, i1, f64, f64, index, f64, f64) -> ()")
    target = body.f64(master.loudness_lufs)
    g = body.name()
    body.emit(f"{g} = func.call @loudness_gain(%left, {right}, {n}, {st}, {seg}, {kwa}, {target}) : {lg_sig}")
    body.emit(f"func.call @limit(%left, {right}, {ol}, {orr}, {lvl}, {n}, {st}, {g}, {lim_args}) : {lim_sig}")
    for _ in range(mixing.LOUDNESS_PASSES - 1):
        lu = body.name()
        body.emit(f"{lu} = func.call @lufs({ol}, {orr}, {n}, {st}, {seg}, {kwa}) : {lu_sig}")
        bad = body.cmp("ole", lu, body.f64(mixing.NO_LOUDNESS))
        d = body.op("arith.subf", target, lu)
        e = body.op("arith.divf", d, body.f64(20.0))
        p = body.op("math.powf", body.f64(10.0), e)
        gp = body.op("arith.mulf", g, p)
        g = body.select(bad, g, gp)
        body.emit(f"func.call @limit(%left, {right}, {ol}, {orr}, {lvl}, {n}, {st}, {g}, {lim_args}) : {lim_sig}")
    body.emit(f"memref.dealloc {lvl} : memref<?xf64>")
    if volume:
        _auto_calls(body, ol, n_out, volume)
        if stereo:
            _auto_calls(body, orr, n_out, volume)
    body.emit(f"func.call @tp_trim({ol}, {orr}, {n}, {st}, {body.f64(lk['tp_ceiling'])}) "
              f": (memref<?xf64>, memref<?xf64>, index, i1, f64) -> ()")
    csig = "(memref<?xf64>, memref<?xf64>, index) -> ()"
    body.emit(f"func.call @copy_buf(%left, {ol}, {n}) : {csig}")
    body.emit(f"memref.dealloc {ol} : memref<?xf64>")
    if stereo:
        body.emit(f"func.call @copy_buf(%right, {orr}, {n}) : {csig}")
        body.emit(f"memref.dealloc {orr} : memref<?xf64>")


def _multiband_calls(body, chans, n, mb, sample_rate):
    """mixing.multiband on chans (length n)."""
    lp1, hp1, _ = mixing.crossover_coeffs(mb.lo_hz, sample_rate)
    lp2, hp2, ap2 = mixing.crossover_coeffs(mb.hi_hz, sample_rate)
    chain = [[lp1, lp1, ap2], [hp1, hp1, lp2, lp2], [hp1, hp1, hp2, hp2]]
    csig = "(memref<?xf64>, memref<?xf64>, index) -> ()"
    msig = "(memref<?xf64>, memref<?xf64>, index, f64) -> ()"
    gsig = "(memref<?xf64>, index, memref<?xf64>) -> ()"
    acc = None
    for b, comp in enumerate(mb.bands):
        bands = []
        for c in chans:
            buf = body.name()
            body.emit(f"{buf} = memref.alloc({n}) : memref<?xf64>")
            body.emit(f"func.call @copy_buf({buf}, {c}, {n}) : {csig}")
            for co in chain[b]:
                body.emit(f"func.call @biquad({buf}, {n}, {_bq_args(body, co)}) : {_BQ_SIG}")
            bands.append(buf)
        g = body.name()
        body.emit(f"{g} = memref.alloc({n}) : memref<?xf64>")
        d1 = bands[1] if len(bands) > 1 else bands[0]
        len1 = n if len(bands) > 1 else body.index(0)
        _comp_call(body, bands[0], n, d1, len1, n, g, comp, sample_rate)
        for buf in bands:
            body.emit(f"func.call @apply_gain({buf}, {n}, {g}) : {gsig}")
        body.emit(f"memref.dealloc {g} : memref<?xf64>")
        if acc is None:
            acc = bands
        else:
            for a, buf in zip(acc, bands):
                body.emit(f"func.call @mix_into({a}, {buf}, {n}, {body.f64(1.0)}) : {msig}")
                body.emit(f"memref.dealloc {buf} : memref<?xf64>")
    if acc is None:                   # no bands: the channels stay as they are
        return
    for c, a in zip(chans, acc):
        body.emit(f"func.call @copy_buf({c}, {a}, {n}) : {csig}")
        body.emit(f"memref.dealloc {a} : memref<?xf64>")


def _assemble_stems(body, kit_funcs):
    kits = "".join(kit_funcs[k] for k in sorted(kit_funcs))
    text = body.text()
    mix = _mix_library() if ("@biquad(" in text or "@comp_gain(" in text
                             or "@limit(" in text) else ""
    if "@auto_piece(" in text or "@sub_into(" in text or "@saturate(" in text:
        mix += _MLIR_BUS_LIBRARY
    return f"""// Auto-generated by Tune DSL codegen_mlir.py -- standard MLIR dialects
// only (func, arith, scf, memref, math). No custom Tune dialect.
// Per-track stem path: synth + kit hits per track, instrument effects,
// equal-power pan, sum, master effects (see codegen_mlir.py).
{_MLIR_FUNCTION_LIBRARY}{_MLIR_STEM_LIBRARY}{mix}
{kits}
func.func @run_program(%left: memref<?xf64>, %right: memref<?xf64>) {{
{text}  return
}}
"""


class _GeneratedRequired(TypedDict):
    text: str
    total_samples: int
    delay_effects: list
    channels: int
    stems: bool


class _Generated(_GeneratedRequired, total=False):
    """What _generate returns: the module text and what the C driver needs.
    Only `master` may be missing (stems path only)."""
    master: bool


def _generate(result, sample_rate) -> _Generated:
    """dict(text, total_samples, delay_effects, channels, stems[, master])."""
    if not backend_events(result):
        # reference.render_tracks returns an empty buffer (mono, or (0, 2)
        # stereo) before any effect, bus or master stage runs
        text, _, _ = _generate_legacy(result, sample_rate, empty=True)
        return _Generated(text=_with_mod_library(text), total_samples=0, delay_effects=[],
                    channels=2 if result.stereo else 1, stems=False)
    if _needs_stems(result):
        text, n, channels = _generate_stems(result, sample_rate)
        text = _with_mod_library(text)
        return _Generated(text=text, total_samples=n, delay_effects=[], channels=channels, stems=True,
                    master=getattr(result, "master", None) is not None)
    text, n, delays = _generate_legacy(result, sample_rate)
    text = _with_mod_library(text)
    return _Generated(text=text, total_samples=n, delay_effects=delays, channels=1, stems=False)


def generate_mlir(result: SemanticResult, sample_rate: int = SAMPLE_RATE):
    """Generates the MLIR module: the fixed function library above, plus a
    @run_program function that CALLS those generic functions once per
    note event / effect with per-event data as arguments (not inlined,
    freshly-generated arithmetic per event). Returns (mlir_text,
    total_samples, delay_effects); delay_effects is non-empty only on the
    legacy single-buffer path, where the C driver runs the delays."""
    g = _generate(result, sample_rate)
    return g["text"], g["total_samples"], g["delay_effects"]


def _generate_legacy(result: SemanticResult, sample_rate: int = SAMPLE_RATE, empty=False):
    """Single shared mono buffer (reference.render_tracks' legacy path,
    no kit, no per-instrument effects, no reverb): @run_program(%buf,
    %total) synthesizes every event and runs the in-place master effects;
    delays run in the C driver."""
    all_events = backend_events(result)
    total_samples = 0 if empty else total_sample_count(result, all_events, sample_rate)

    body = _Body("c")
    calls = 0
    for ev in all_events:
        if ev.freq_hz is None:
            continue
        start_sample, n_samples = event_sample_range(ev, result, sample_rate)
        if n_samples <= 0:
            continue
        _synth_call(body, "%buf", total_samples, ev, start_sample, n_samples,
                    event_amplitude(ev, result), sample_rate,
                    getattr(result, "bandlimit", False))
        calls += 1
    synth_calls = body.text() if calls else "  // (no pitched events)\n"

    # delay needs a resized buffer (a host-side/C concern, same as the
    # C++ backend's std::vector resize), so it's handled by the C driver,
    # not called from @run_program. Everything else modifies in place. The
    # effects run in program order: the in-place effects before the first
    # delay run at the end of @run_program, those after delay k in
    # @post_delay_k, which the driver calls right after that delay.
    segments = [[]]          # in-place effect lines, one list per delay gap
    delay_effects = []
    eid = 0
    for name, args in ([] if empty else (result.effects or [])):
        if name == "delay":
            delay_effects.append(args)
            segments.append([])
            continue
        if name in ("lowpass", "highpass", "distortion"):
            segments[-1].append(
                f"  %ec{eid} = arith.constant {_f64(args[0])} : f64\n"
                f"  func.call @apply_{name}(%buf, %total, %ec{eid}) : (memref<?xf64>, index, f64) -> ()\n"
            )
        elif name == "tremolo":
            segments[-1].append(
                f"  %ec{eid}a = arith.constant {_f64(args[0])} : f64\n"
                f"  %ec{eid}b = arith.constant {_f64(args[1])} : f64\n"
                f"  func.call @apply_tremolo(%buf, %total, %ec{eid}a, %ec{eid}b) "
                f": (memref<?xf64>, index, f64, f64) -> ()\n"
            )
        else:
            raise MlirBackendError(f"unknown effect {name!r}")
        eid += 1
    effect_calls = "".join(segments[0])
    post_delay = "".join(
        f"func.func @post_delay_{k}(%buf: memref<?xf64>, %total: index) {{\n"
        f"{''.join(seg)}  return\n}}\n"
        for k, seg in enumerate(segments[1:]))

    mlir_text = f"""// Auto-generated by Tune DSL codegen_mlir.py -- standard MLIR dialects
// only (func, arith, scf, memref, math, index). No custom Tune dialect.
// See codegen_mlir.py for the design rationale (generic functions called
// per event, runtime waveform dispatch, not per-event unrolled code).
{_MLIR_FUNCTION_LIBRARY}
func.func @run_program(%buf: memref<?xf64>, %total: index) {{
{synth_calls}{effect_calls}  return
}}
{post_delay}"""
    return mlir_text, total_samples, delay_effects


_WAV_WRITER_C = r"""
static void write_wav(const char* path, const int16_t* pcm, size_t frames,
                      uint16_t num_channels, int sample_rate) {
    FILE* f = fopen(path, "wb");
    uint32_t data_bytes = (uint32_t)(frames * num_channels * sizeof(int16_t));
    uint16_t bits_per_sample = 16;
    uint32_t byte_rate = sample_rate * num_channels * bits_per_sample / 8;
    uint16_t block_align = num_channels * bits_per_sample / 8;
    uint32_t riff_size = 36 + data_bytes;
    uint32_t fmt_size = 16;
    uint16_t audio_format = 1;
    uint32_t sr = sample_rate;
    fwrite("RIFF", 1, 4, f); fwrite(&riff_size, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_size, 4, 1, f); fwrite(&audio_format, 2, 1, f);
    fwrite(&num_channels, 2, 1, f); fwrite(&sr, 4, 1, f); fwrite(&byte_rate, 4, 1, f);
    fwrite(&block_align, 2, 1, f); fwrite(&bits_per_sample, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_bytes, 4, 1, f);
    if (frames) fwrite(pcm, sizeof(int16_t), frames * num_channels, f);
    fclose(f);
}
"""


def _legacy_driver(total_samples, delay_effects, sample_rate, channels=1):
    """channels: 2 only for the empty stereo program (0 frames)."""
    delay_code = ""
    if delay_effects:
        steps = []
        for k, (delay_sec, feedback) in enumerate(delay_effects):
            delay_samples = int(round(delay_sec * sample_rate))
            tail = delay_samples * 4
            steps.append(f"""
    {{
        int64_t delay_samples = {delay_samples};
        int64_t tail = {tail};
        int64_t out_n = n + tail;
        double* out_buf = (double*)calloc(out_n, sizeof(double));
        apply_delay(buf, buf, 0, n, 1, out_buf, out_buf, 0, out_n, 1, n, out_n, delay_samples, {feedback!r});
        free(buf);
        buf = out_buf;
        n = out_n;
        post_delay_{k}(buf, buf, 0, n, 1, n);
    }}""")
        delay_code = "".join(steps)
    # @post_delay_k: the in-place effects that follow delay k (see _generate_legacy)
    post_decls = "".join(
        f"extern void post_delay_{k}(double* allocated, double* aligned, int64_t offset,\n"
        f"                           int64_t size0, int64_t stride0, int64_t total_as_index);\n"
        for k in range(len(delay_effects)))

    return f"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

extern void run_program(double* allocated, double* aligned, int64_t offset,
                         int64_t size0, int64_t stride0, int64_t total_as_index);
extern void apply_delay(double* ia, double* ial, int64_t ioff, int64_t isz, int64_t ist,
                         double* oa, double* oal, int64_t ooff, int64_t osz, int64_t ost,
                         int64_t in_n, int64_t out_n, int64_t delay_samples, double feedback);
{post_decls}{_WAV_WRITER_C}
int main(int argc, char** argv) {{
    const char* out_path = argc > 1 ? argv[1] : "output.wav";
    int64_t n = {total_samples};
    double* buf = (double*)calloc(n, sizeof(double));

    run_program(buf, buf, 0, n, 1, n);
{delay_code}

    // normalize and quantize exactly as reference._normalize + write_wav:
    // x / peak * 0.95 in double, cast to float32, clip, * 32767 in
    // float32, truncate toward zero (numpy astype(int16)).
    double peak = 0.0;
    for (int64_t i = 0; i < n; i++) {{ double a = fabs(buf[i]); if (a > peak) peak = a; }}

    int16_t* pcm = (int16_t*)malloc((n + 1) * sizeof(int16_t));
    for (int64_t i = 0; i < n; i++) {{
        double x = buf[i];
        if (peak > 1e-9) x = x / peak * 0.95;
        float v = (float)x;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        float s = v * 32767.0f;
        pcm[i] = (int16_t)(int32_t)s;
    }}

    write_wav(out_path, pcm, n, {channels}, {sample_rate});
    printf("wrote %s (%lld samples, %.2f sec) [MLIR backend]\\n", out_path, (long long)n, (double)n / {sample_rate});
    free(buf); free(pcm);
    return 0;
}}
"""


def _stems_driver(total_samples, channels, sample_rate, master=False):
    """Allocates the output channel(s), runs @run_program, then normalizes
    and quantizes as reference._normalize + write_wav do: x / peak * 0.95
    in double, cast to float32, clip, * 32767 in float32, truncate. With
    the master bus (master=True, run inside @run_program) the normalize
    is skipped, as reference._finish."""
    return f"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

extern void run_program(double* la, double* lal, int64_t loff, int64_t lsz, int64_t lst,
                         double* ra, double* ral, int64_t roff, int64_t rsz, int64_t rst);
{_WAV_WRITER_C}
int main(int argc, char** argv) {{
    const char* out_path = argc > 1 ? argv[1] : "output.wav";
    int64_t n = {total_samples};
    int ch = {channels};
    int master = {1 if master else 0};
    double* left = (double*)calloc(n + 1, sizeof(double));
    double* right = ch == 2 ? (double*)calloc(n + 1, sizeof(double)) : left;

    run_program(left, left, 0, n, 1, right, right, 0, n, 1);

    double peak = 0.0;
    for (int64_t i = 0; i < n; i++) {{
        double a = fabs(left[i]); if (a > peak) peak = a;
        if (ch == 2) {{ a = fabs(right[i]); if (a > peak) peak = a; }}
    }}
    int16_t* pcm = (int16_t*)malloc((n * ch + 1) * sizeof(int16_t));
    for (int64_t i = 0; i < n; i++) {{
        for (int c = 0; c < ch; c++) {{
            double x = c == 0 ? left[i] : right[i];
            if (!master && peak > 1e-9) x = x / peak * 0.95;
            float v = (float)x;
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            float s = v * 32767.0f;
            pcm[i * ch + c] = (int16_t)(int32_t)s;
        }}
    }}

    write_wav(out_path, pcm, n, (uint16_t)ch, {sample_rate});
    printf("wrote %s (%lld samples, %.2f sec%s) [MLIR backend]\\n", out_path, (long long)n,
           (double)n / {sample_rate}, ch == 2 ? ", stereo" : "");
    free(left); if (ch == 2) free(right); free(pcm);
    return 0;
}}
"""


def compile_and_run_mlir(result: SemanticResult, out_wav_path: str, sample_rate: int = SAMPLE_RATE):
    """Runs the real pipeline end to end. Requires mlir-opt-21,
    mlir-translate-21, llc-21, and gcc on PATH."""
    for tool in ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc"):
        if shutil.which(tool) is None:
            raise MlirBackendError(f"required tool {tool!r} not found on PATH")

    g = _generate(result, sample_rate)
    mlir_text = g["text"]

    with tempfile.TemporaryDirectory() as tmp:
        mlir_path = os.path.join(tmp, "synth.mlir")
        lowered_path = os.path.join(tmp, "lowered.mlir")
        ll_path = os.path.join(tmp, "synth.ll")
        obj_path = os.path.join(tmp, "synth.o")
        driver_path = os.path.join(tmp, "driver.c")
        exe_path = os.path.join(tmp, "synth")

        with open(mlir_path, "w") as f:
            f.write(mlir_text)

        r = subprocess.run(
            ["mlir-opt-21", mlir_path,
             "--canonicalize", "--cse",
             "--convert-scf-to-cf", "--convert-math-to-libm",
             "--convert-math-to-llvm", "--convert-arith-to-llvm",
             "--finalize-memref-to-llvm", "--convert-func-to-llvm",
             "--convert-cf-to-llvm", "--convert-index-to-llvm",
             "--reconcile-unrealized-casts", "--canonicalize", "--cse",
             "-o", lowered_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise MlirBackendError(f"mlir-opt failed:\n{r.stderr}\n\nGenerated MLIR was:\n{mlir_text}")

        r = subprocess.run(
            ["mlir-translate-21", "--mlir-to-llvmir", lowered_path, "-o", ll_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise MlirBackendError(f"mlir-translate failed:\n{r.stderr}")

        r = subprocess.run(
            ["llc-21", "-O3", "-filetype=obj", ll_path, "-o", obj_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise MlirBackendError(f"llc failed:\n{r.stderr}")

        if g["stems"]:
            driver_c = _stems_driver(g["total_samples"], g["channels"], sample_rate,
                                     g.get("master", False))
        else:
            driver_c = _legacy_driver(g["total_samples"], g["delay_effects"], sample_rate,
                                      g["channels"])
        with open(driver_path, "w") as f:
            f.write(driver_c)

        r = subprocess.run(
            ["gcc", "-no-pie", driver_path, obj_path, "-o", exe_path, "-lm"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise MlirBackendError(f"gcc link failed:\n{r.stderr}")

        r = subprocess.run([exe_path, out_wav_path], capture_output=True, text=True)
        if r.returncode != 0:
            raise MlirBackendError(f"compiled binary failed to run:\n{r.stderr}")
        return r.stdout.strip()
