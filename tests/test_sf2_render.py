import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import wave

import numpy as np
import pytest

from parser import parse
from semantic import (analyze, SemanticResult, NoteEvent, InstrumentInfo, TempoPoint)
from pitch import pitch_to_freq
import sf2_render
from sf2_render import (render_sf2, find_default_soundfont, write_wav_any,
                        Sf2RenderError, Sf2DependencyError)

SR = 44100

try:
    import tinysoundfont  # noqa: F401
    HAVE_TSF = True
except ImportError:
    HAVE_TSF = False

requires_sf2 = pytest.mark.skipif(
    not HAVE_TSF or find_default_soundfont() is None,
    reason="tinysoundfont or a default soundfont not installed (requirements-sf2.txt)")

# the pan tests measure GeneralUser GS (soundfonts/, gitignored): its GM lead
# 81 is a centred preset; FluidR3_GM and TimGM6mb pan their leads differently
_DEFAULT_SF = find_default_soundfont()
requires_generaluser = pytest.mark.skipif(
    not HAVE_TSF or _DEFAULT_SF is None
    or "generaluser" not in os.path.basename(_DEFAULT_SF).lower(),
    reason="pan tests need the GeneralUser GS soundfont (soundfonts/GeneralUser-GS.sf2)")


def _one_instrument(info, events, tempo_bpm=120.0, tempo_map=None, effects=None):
    return SemanticResult(
        tempo_bpm=tempo_bpm, instruments={info.name: info.waveform},
        note_events={"m": events}, plays=[(info.name, "m")], effects=effects,
        instrument_info={info.name: info}, tempo_map=tempo_map)


def _spectrum(mono):
    spec = np.abs(np.fft.rfft(mono.astype(np.float64) * np.hanning(len(mono))))
    return np.fft.rfftfreq(len(mono), 1.0 / SR), spec


@requires_sf2
def test_piano_c4_fundamental_and_shape():
    result = _one_instrument(InstrumentInfo("keys", "sine", program=1),
                             [NoteEvent(pitch_to_freq("C4"), 0.0, 2.0, "sine")])
    out = render_sf2(result)
    assert out.dtype == np.float32 and out.ndim == 2 and out.shape[1] == 2
    assert np.max(np.abs(out)) > 0.1
    freqs, spec = _spectrum(out[: SR, 0])
    # fundamental = lowest spectral peak with at least 10% of the strongest
    # one (a soundfont piano's 2nd harmonic can be louder than the 1st)
    band = (freqs > 50) & (freqs < 2000)
    strong = np.where(band & (spec >= 0.1 * spec[band].max()))[0]
    k = strong[0]
    while k + 1 < len(spec) and spec[k + 1] > spec[k]:
        k += 1
    assert abs(freqs[k] - 261.63) < 3.0


@requires_sf2
def test_kit_kick_energy_is_low():
    kit = InstrumentInfo("drums", "kit", program=1)
    result = _one_instrument(kit, [NoteEvent(None, 0.0, 1.0, "kit", drum="kick", midi_note=36)])
    out = render_sf2(result)
    assert np.max(np.abs(out)) > 0.1
    freqs, spec = _spectrum(out[: SR // 2, 0])
    power = spec ** 2
    assert power[freqs < 150].sum() > 0.5 * power.sum()


def _balance(pan):
    """(L - R) / (L + R) of the RMS of a centred GM lead at `pan`: 1 is left
    only, -1 right only (a ratio L / R would divide by zero at pan -1,
    where the right channel is silent)."""
    info = InstrumentInfo("lead", "square", pan=pan, program=81)
    out = render_sf2(_one_instrument(info, [NoteEvent(pitch_to_freq("A4"), 0.0, 1.0, "sine")]))
    rms = np.sqrt(np.mean(out.astype(np.float64) ** 2, axis=0))
    return (rms[0] - rms[1]) / (rms[0] + rms[1])


@requires_generaluser
def test_pan_moves_the_stereo_image():
    # tinysoundfont's CC10 covers the whole field: pan -1 leaves the right
    # channel silent, pan 1 leaves about 9 % on the left (CC10 stops at 127)
    left, centre, right = _balance(-1.0), _balance(0.0), _balance(1.0)
    assert left > 0.99
    assert abs(centre) < 0.01
    assert right < -0.8


@requires_generaluser
def test_sample_pan_law_matches_the_synth():
    # the sampled tabla and mridangam hits are panned by _pan_gains: it must
    # place a source where tinysoundfont's CC10 places a centred preset
    from sf2_render import _pan_gains
    for pan in (-1.0, -0.5, 0.3, 1.0):
        lg, rg = _pan_gains(pan)
        assert abs((lg - rg) / (lg + rg) - _balance(pan)) < 0.01


@requires_sf2
def test_gain_scales_amplitude_linearly():
    # same note on two instruments at different times: gain 0.5 vs 1.0
    # gives half the amplitude, as in the synth backends
    info = {"a": InstrumentInfo("a", "sine", program=81),
            "b": InstrumentInfo("b", "sine", program=81, gain=0.5)}
    result = SemanticResult(
        tempo_bpm=120.0, instruments={"a": "sine", "b": "sine"},
        note_events={"x": [NoteEvent(pitch_to_freq("A4"), 0.0, 1.0, "sine")],
                     "y": [NoteEvent(pitch_to_freq("A4"), 4.0, 1.0, "sine")]},
        plays=[("a", "x"), ("b", "y")], instrument_info=info)
    out = render_sf2(result).astype(np.float64)
    rms = lambda seg: np.sqrt(np.mean(seg ** 2))
    ratio = rms(out[2 * SR: 2 * SR + SR // 2]) / rms(out[: SR // 2])
    assert abs(ratio - 0.5) < 0.05


def test_midi_velocity_rounds_to_the_note_on_range():
    assert sf2_render._midi_velocity(1.0) == 127
    assert sf2_render._midi_velocity(0.5) == 64
    assert sf2_render._midi_velocity(0.0) == 1
    assert sf2_render._midi_velocity(2.0) == 127


@requires_sf2
def test_tempo_map_places_note_by_start_sec():
    # tempo 120, then 60 from beat 4: beat 8 is at 2.0 + 4 * 1.0 = 6.0 s
    tmap = [TempoPoint(0.0, 120.0, 0.0), TempoPoint(4.0, 60.0, 2.0)]
    info = InstrumentInfo("keys", "sine")
    result = _one_instrument(info, [NoteEvent(None, 0.0, 8.0, "sine"),
                                    NoteEvent(pitch_to_freq("C4"), 8.0, 1.0, "sine")],
                             tempo_map=tmap)
    assert result.tracks is not None
    assert result.tracks[0].events[1].start_sec == 6.0
    out = render_sf2(result)
    onset = np.argmax(np.abs(out[:, 0]) > 0.01) / SR
    assert 6.0 <= onset < 6.05
    assert result.total_sec is not None
    assert len(out) >= int((result.total_sec + sf2_render.TAIL_SEC) * SR)


@requires_sf2
def test_track_effect_applies_to_its_instrument_only():
    def song(effects):
        info = {"a": InstrumentInfo("a", "sine", program=81, effects=effects),
                "b": InstrumentInfo("b", "sine", program=81)}
        return SemanticResult(
            tempo_bpm=120.0, instruments={"a": "sine", "b": "sine"},
            note_events={"x": [NoteEvent(pitch_to_freq("C5"), 0.0, 1.0, "sine")],
                         "y": [NoteEvent(pitch_to_freq("C5"), 4.0, 1.0, "sine")]},
            plays=[("a", "x"), ("b", "y")], instrument_info=info)
    dry = render_sf2(song([])).astype(np.float64)
    wet = render_sf2(song([("lowpass", [300.0])])).astype(np.float64)
    def hf(seg):
        f, s = _spectrum(seg[:, 0])
        return (s[f > 1500] ** 2).sum() / (s ** 2).sum()
    first, second = slice(0, SR // 2), slice(2 * SR, 2 * SR + SR // 2)
    assert hf(wet[first]) < 0.2 * hf(dry[first])           # `a` is filtered
    assert abs(hf(wet[second]) - hf(dry[second])) < 0.02 * hf(dry[second]) + 1e-12  # `b` is not


@requires_sf2
def test_legacy_program_renders_and_master_effects_apply():
    src = ("effect lowpass 2000\ninstrument lead = sine\n"
           "pattern m {\n  note C4 : 1/2\n  note E4 : 1/2\n}\nplay lead m\n")
    out = render_sf2(analyze(parse(src)))
    assert out.shape[1] == 2
    assert abs(np.max(np.abs(out)) - 0.95) < 1e-3


@requires_sf2
def test_empty_result_gives_empty_stereo():
    out = render_sf2(analyze(parse("instrument lead = sine\npattern m { note C4 : 1/4 }\n")))
    assert out.shape == (0, 2)


@pytest.mark.skipif(not HAVE_TSF, reason="tinysoundfont not installed")
def test_missing_soundfont_file_errors():
    result = _one_instrument(InstrumentInfo("keys", "sine"),
                             [NoteEvent(pitch_to_freq("C4"), 0.0, 1.0, "sine")])
    with pytest.raises(Sf2RenderError, match="soundfont not found"):
        render_sf2(result, soundfont="/nonexistent.sf2")


def test_missing_tinysoundfont_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "tinysoundfont", None)   # import now raises ImportError
    result = _one_instrument(InstrumentInfo("keys", "sine"),
                             [NoteEvent(pitch_to_freq("C4"), 0.0, 1.0, "sine")])
    with pytest.raises(Sf2DependencyError, match="requirements-sf2.txt") as exc:
        render_sf2(result)
    assert "--no-deps" in str(exc.value)


def test_find_default_soundfont_prefers_system_fluidr3(monkeypatch, tmp_path):
    fake = tmp_path / "FluidR3_GM.sf2"
    fake.write_bytes(b"RIFF")
    monkeypatch.delenv(sf2_render.ENV_SOUNDFONT, raising=False)
    monkeypatch.setattr(sf2_render, "REPO_SOUNDFONTS", (str(tmp_path / "no-gu.sf2"),))
    monkeypatch.setattr(sf2_render, "SYSTEM_SOUNDFONTS", (str(fake),))
    assert find_default_soundfont() == str(fake)
    monkeypatch.setattr(sf2_render, "SYSTEM_SOUNDFONTS", (str(tmp_path / "missing.sf2"),))
    found = find_default_soundfont()
    assert found is None or found.endswith("TimGM6mb.sf2")


def test_find_default_soundfont_order_env_repo_system(monkeypatch, tmp_path):
    gu, fluid, env = (tmp_path / n for n in ("GeneralUser-GS.sf2", "FluidR3_GM.sf2", "mine.sf2"))
    for p in (gu, fluid, env):
        p.write_bytes(b"RIFF")
    monkeypatch.setattr(sf2_render, "REPO_SOUNDFONTS", (str(gu),))
    monkeypatch.setattr(sf2_render, "SYSTEM_SOUNDFONTS", (str(fluid),))
    monkeypatch.setenv(sf2_render.ENV_SOUNDFONT, str(env))
    assert find_default_soundfont() == str(env)
    monkeypatch.delenv(sf2_render.ENV_SOUNDFONT)
    assert find_default_soundfont() == str(gu)              # repo GeneralUser GS before FluidR3
    gu.unlink()
    assert find_default_soundfont() == str(fluid)


def test_missing_env_soundfont_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv(sf2_render.ENV_SOUNDFONT, str(tmp_path / "typo.sf2"))
    if not HAVE_TSF:
        pytest.skip("tinysoundfont not installed")
    result = _one_instrument(InstrumentInfo("lead", "sine"),
                             [NoteEvent(pitch_to_freq("C4"), 0.0, 1.0, "sine")])
    with pytest.raises(Sf2RenderError, match="soundfont not found: .*typo.sf2"):
        render_sf2(result)


GU_PATH = sf2_render.REPO_SOUNDFONTS[0]


@pytest.mark.skipif(not HAVE_TSF or not os.path.isfile(GU_PATH),
                    reason="GeneralUser GS not downloaded (setup.sh) or tinysoundfont missing")
def test_generaluser_gs_plays_every_gm_program_and_the_drum_kits():
    import tinysoundfont
    synth = tinysoundfont.Synth(samplerate=SR)
    sfid = synth.sfload(GU_PATH)
    for preset in range(128):
        synth.program_select(0, sfid, 0, preset, False)
        synth.noteon(0, 60, 100)
        assert np.abs(np.frombuffer(synth.generate(4410), dtype=np.float32)).max() > 1e-4, preset
        synth.noteoff(0, 60)
        synth.sounds_off(0)
    for preset in (0, 8, 25, 7):                  # 7 has no kit: GS fallback to Standard
        synth.program_select(9, sfid, 0, preset, True)
        for key in (36, 38, 42, 41, 60, 64, 67):  # drums and the tabla/mridangam notes
            synth.noteon(9, key, 100)
            assert np.abs(np.frombuffer(synth.generate(2205), dtype=np.float32)).max() > 1e-3
            synth.sounds_off(9)


def _gu_note(sf, bank, program, key, velocity, drums=False):
    import tinysoundfont
    synth = tinysoundfont.Synth(samplerate=SR)
    sfid = synth.sfload(sf)
    synth.program_select(0, sfid, bank, program, drums)
    synth.noteon(0, key, velocity)
    return np.frombuffer(synth.generate(SR // 2), dtype=np.float32).reshape(-1, 2)[:, 0].copy()


def _hf_share_db(x):
    seg = x[SR // 20:]
    p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return 10 * np.log10(p[f > 4000].sum() / p.sum() + 1e-20)


@pytest.mark.skipif(not HAVE_TSF or not os.path.isfile(GU_PATH),
                    reason="GeneralUser GS not downloaded (setup.sh) or tinysoundfont missing")
def test_velocity_filter_layers_darken_soft_melodic_notes_only():
    # GeneralUser's synth lead (program 81) has the same spectrum at every
    # velocity in tinysoundfont; with the default velocity-to-cutoff
    # modulator applied a soft note loses high end, a full one keeps it,
    # and the drum kit (bank 128, which the sampled tabla matches) is untouched
    data = open(GU_PATH, "rb").read()
    patched = sf2_render.velocity_filter_layers(data, frozenset({80}))
    assert patched != data and patched[:4] == b"RIFF"
    soft = _hf_share_db(_gu_note(patched, 0, 80, 60, 32)) - _hf_share_db(_gu_note(data, 0, 80, 60, 32))
    full = _hf_share_db(_gu_note(patched, 0, 80, 60, 127)) - _hf_share_db(_gu_note(data, 0, 80, 60, 127))
    assert soft < -10.0 and abs(full) < 1.0
    for key in (38, 60, 64):
        assert np.array_equal(_gu_note(patched, 128, 0, key, 64, True),
                              _gu_note(data, 128, 0, key, 64, True))
    assert sf2_render.velocity_filter_layers(b"not a soundfont", frozenset({80})) == b"not a soundfont"
    assert sf2_render.velocity_filter_layers(data, frozenset()) == data


def test_velocity_filter_switch(monkeypatch, tmp_path):
    path = str(tmp_path / "x.sf2")
    with open(path, "wb") as f:
        f.write(b"RIFF\0\0\0\0sfbk")
    monkeypatch.setenv(sf2_render.ENV_VEL_FILTER, "0")
    assert not sf2_render.vel_filter_enabled()
    assert sf2_render._soundfont_for(path, {0}) == path
    monkeypatch.delenv(sf2_render.ENV_VEL_FILTER)
    assert sf2_render.vel_filter_enabled()
    assert sf2_render._soundfont_for(path, set()) == path


def test_write_wav_any_writes_stereo_and_mono(tmp_path):
    t = np.arange(SR // 10) / SR
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * t), np.zeros_like(t)], axis=1)
    path = str(tmp_path / "s.wav")
    write_wav_any(path, stereo)
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 2 and w.getnframes() == len(t)
        data = np.frombuffer(w.readframes(len(t)), dtype="<i2").reshape(-1, 2)
    assert np.abs(data[:, 1]).max() == 0 and np.abs(data[:, 0]).max() > 16000
    write_wav_any(path, stereo[:, 0])
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getnframes() == len(t)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# -- review regressions: channel-layout errors surface as Sf2RenderError --

@requires_sf2
def test_render_sf2_too_many_instruments_is_render_error():
    src = "".join(f"instrument i{n} = sine program {n}\n" for n in range(1, 17))
    src += "pattern p { note C4 : 1 }\n" + "".join(f"play i{n} p\n" for n in range(1, 17))
    with pytest.raises(Sf2RenderError, match="too many melodic instruments"):
        render_sf2(analyze(parse(src)))


@requires_sf2
def test_render_sf2_kits_with_different_programs():
    src = ("instrument d = kit program 1\ninstrument e = kit program 26\n"
           "pattern h { hit kick : 1 }\nplay d h\nplay e h\n")
    out = render_sf2(analyze(parse(src)))
    assert out.shape[1] == 2 and np.abs(out).max() > 0.1


@pytest.mark.skipif(not os.path.isfile(GU_PATH), reason="GeneralUser GS not downloaded (setup.sh)")
def test_velocity_filter_layers_index_overflow_falls_back():
    # every melodic program split 128 ways passes the SF2 16-bit bag/gen
    # indices: fewer layers (or the font as it is), not a struct.error
    with open(GU_PATH, "rb") as f:
        sf = f.read()
    out = sf2_render.velocity_filter_layers(sf, range(128), 128)
    assert out[:4] == b"RIFF" and len(out) >= len(sf)
    assert len(sf2_render.velocity_filter_layers(sf, [0])) > len(sf)
