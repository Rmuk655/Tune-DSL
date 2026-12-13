import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gui"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import json
import shutil
import wave
import io

import pytest

import app as gui_app


@pytest.fixture
def client():
    gui_app.app.config["TESTING"] = True
    with gui_app.app.test_client() as c:
        yield c


def test_index_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Tune DSL Playground" in r.data
    assert b"CodeMirror" in r.data  # the editor library is actually referenced


def test_examples_endpoint_lists_bundled_tune_files(client):
    r = client.get("/api/examples")
    assert r.status_code == 200
    data = json.loads(r.data)
    assert "melody.tune" in data
    assert "tempo" in data["melody.tune"]  # actual file content, not a stub


def test_compile_python_backend_returns_valid_wav(client):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "python"})
    assert r.status_code == 200
    data = json.loads(r.data)
    assert data["ok"] is True
    assert data["tempo"] == 120.0
    assert data["num_instruments"] == 1

    audio_resp = client.get(data["audio_url"])
    assert audio_resp.status_code == 200
    assert audio_resp.data[:4] == b"RIFF"
    # actually parse it as a WAV to confirm it's structurally valid
    with wave.open(io.BytesIO(audio_resp.data), "rb") as w:
        assert w.getnframes() > 0
        assert w.getframerate() == 44100


def test_compile_reports_lex_errors_cleanly(client):
    r = client.post("/api/compile", json={"source": "@@@ not valid @@@", "backend": "python"})
    assert r.status_code == 400
    data = json.loads(r.data)
    assert data["ok"] is False
    assert "error" in data


def test_compile_reports_parse_errors_cleanly(client):
    r = client.post("/api/compile", json={"source": "tempo 120 instrument x = sine\n", "backend": "python"})
    assert r.status_code == 400
    data = json.loads(r.data)
    assert data["ok"] is False


def test_compile_reports_semantic_errors_cleanly(client):
    src = "instrument lead = bogus_waveform\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "python"})
    assert r.status_code == 400
    data = json.loads(r.data)
    assert data["ok"] is False


def test_compile_warns_on_no_play_statements(client):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\n"
    r = client.post("/api/compile", json={"source": src, "backend": "python"})
    data = json.loads(r.data)
    assert data["ok"] is True
    assert data["warning"] is not None
    assert "play" in data["warning"].lower()


def test_compile_reports_dce_stats(client):
    src = (
        "instrument lead = sine\n"
        "pattern m {\n  note C4 : 1/4 @ 0\n  note E4 : 1/4\n}\nplay lead m\n"
    )
    r = client.post("/api/compile", json={"source": src, "backend": "python"})
    data = json.loads(r.data)
    assert data["dce_eliminated"] == 1


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
def test_compile_cpp_backend_returns_valid_wav(client):
    src = "instrument lead = square\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "cpp"})
    assert r.status_code == 200
    data = json.loads(r.data)
    assert data["ok"] is True
    audio_resp = client.get(data["audio_url"])
    assert audio_resp.data[:4] == b"RIFF"


@pytest.mark.skipif(
    any(shutil.which(t) is None for t in ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")),
    reason="MLIR toolchain not available",
)
def test_compile_mlir_backend_returns_valid_wav(client):
    src = "instrument lead = triangle\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "mlir"})
    assert r.status_code == 200
    data = json.loads(r.data)
    assert data["ok"] is True
    audio_resp = client.get(data["audio_url"])
    assert audio_resp.data[:4] == b"RIFF"


def test_export_midi_returns_valid_midi_file(client):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/export-midi", json={"source": src})
    assert r.status_code == 200
    data = json.loads(r.data)
    assert data["ok"] is True

    midi_resp = client.get(data["midi_url"])
    assert midi_resp.status_code == 200
    assert midi_resp.data[:4] == b"MThd"


def test_export_midi_reports_errors_cleanly(client):
    r = client.post("/api/export-midi", json={"source": "not valid !!!"})
    assert r.status_code == 400
    data = json.loads(r.data)
    assert data["ok"] is False


def test_unknown_backend_falls_back_gracefully(client):
    # an unrecognized backend string should behave like the default
    # (python) rather than crashing the server
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "nonsense"})
    assert r.status_code == 200
    data = json.loads(r.data)
    assert data["ok"] is True


def _have_sf2():
    try:
        import tinysoundfont  # noqa: F401
        from sf2_render import find_default_soundfont
    except ImportError:
        return False
    return find_default_soundfont() is not None


def test_index_page_has_renderer_select_and_wider_upload(client):
    r = client.get("/")
    assert b'id="rendererSelect"' in r.data
    assert b'value="sf2"' in r.data
    assert b'accept=".wav,.flac,.ogg,.mp3"' in r.data


@pytest.mark.skipif(not _have_sf2(), reason="sf2 extras not installed (requirements-sf2.txt)")
def test_compile_sf2_renderer_returns_stereo_wav(client):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "python", "renderer": "sf2"})
    assert r.status_code == 200, r.data
    data = json.loads(r.data)
    assert data["ok"] is True and data["renderer"] == "sf2"
    audio_resp = client.get(data["audio_url"])
    with wave.open(io.BytesIO(audio_resp.data), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getnframes() > 0


def test_compile_sf2_renderer_rejects_cpp_backend(client):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    r = client.post("/api/compile", json={"source": src, "backend": "cpp", "renderer": "sf2"})
    assert r.status_code == 400
    assert json.loads(r.data)["ok"] is False


def test_export_midi_reports_too_many_instruments(client):
    src = "".join(f"instrument i{k} = sine\n" for k in range(16))
    src += "pattern m { note C4 : 1/4 }\n" + "".join(f"play i{k} m\n" for k in range(16))
    r = client.post("/api/export-midi", json={"source": src})
    assert r.status_code == 400
    assert "at most 15" in json.loads(r.data)["error"]


def test_export_midi_uses_v2_writer(client):
    mido = pytest.importorskip("mido")
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    data = json.loads(client.post("/api/export-midi", json={"source": src}).data)
    mid = mido.MidiFile(file=io.BytesIO(client.get(data["midi_url"]).data))
    assert mid.tracks[0].name == "lead"
    assert any(m.type == "time_signature" for m in mid.tracks[0])

@pytest.mark.parametrize("route", ["/api/compile", "/api/export-midi"])
@pytest.mark.parametrize("body", [[1, 2], {"source": 5}])
def test_malformed_json_bodies_are_400_not_500(client, route, body):
    r = client.post(route, json=body)
    assert r.status_code == 400
    assert json.loads(r.data)["ok"] is False


def _tiny_wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x10" * 4410)
    return buf.getvalue()


def test_compare_token_cannot_point_outside_the_output_dir(client, tmp_path):
    # actual_token is joined onto the server's output dir: a path in it
    # must not let a request read any .wav elsewhere on disk
    (tmp_path / "secret.wav").write_bytes(_tiny_wav_bytes())
    for token in (str(tmp_path / "secret"),
                  os.path.relpath(str(tmp_path / "secret"), gui_app.OUTPUT_DIR)):
        r = client.post("/api/compare", data={
            "actual_token": token,
            "audio": (io.BytesIO(_tiny_wav_bytes()), "ref.wav"),
        }, content_type="multipart/form-data")
        assert r.status_code == 400
        assert "metrics" not in json.loads(r.data)


@pytest.mark.parametrize("tempo", ["abc", "nan", "0", "1e9"])
def test_transcribe_bad_tempo_is_400(client, tempo):
    r = client.post("/api/transcribe", data={
        "tempo": tempo,
        "audio": (io.BytesIO(_tiny_wav_bytes()), "ref.wav"),
    }, content_type="multipart/form-data")
    assert r.status_code == 400
    assert "tempo" in json.loads(r.data)["error"]


def test_oversized_body_is_refused(client, monkeypatch):
    assert gui_app.app.config["MAX_CONTENT_LENGTH"] is not None
    monkeypatch.setitem(gui_app.app.config, "MAX_CONTENT_LENGTH", 1000)
    r = client.post("/api/compile", data=b"{" + b" " * 5000 + b"}",
                    content_type="application/json")
    assert r.status_code == 413


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
