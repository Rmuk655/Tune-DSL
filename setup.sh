#!/usr/bin/env bash
# Setup for Ubuntu/WSL: g++ (C++ backend), optional MLIR toolchain, Python venv, test suite.
# Run:  bash setup.sh          (MLIR_TOOLS=0 bash setup.sh skips the optional MLIR packages;
#                               EXTRAS=sf2,transcribe adds the optional Python extras;
#                               SOUNDFONT=0 skips the GeneralUser GS download;
#                               TABLA_SAMPLES=0 skips the tabla stroke samples)
# Then: source .venv/bin/activate && python tune.py ...   (see README.md / docs/development/BUILD.md)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

sudo apt-get update
sudo apt-get install -y build-essential python3 python3-venv python3-pip

# Optional backend 3 (MLIR) needs mlir-opt-21, mlir-translate-21, llc-21 (BUILD.md); package names vary by release.
if [ "${MLIR_TOOLS:-1}" = "1" ]; then
  sudo apt-get install -y llvm-21 mlir-21-tools \
    || echo "WARNING: llvm-21/mlir-21-tools not in your apt sources; MLIR backend tests will be skipped (see docs/development/BUILD.md)."
fi

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
  || { echo "error: Python 3.11 or newer is required (math.exp2)"; exit 1; }
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-dev.txt   # includes requirements.txt + pytest

# Optional Python extras: EXTRAS=sf2,transcribe bash setup.sh
#   sf2:        SoundFont renderer (tune.py --renderer sf2); tinysoundfont needs --no-deps
#   transcribe: polyphonic transcription; basic-pitch needs --no-deps (its tensorflow pin)
case ",${EXTRAS:-}," in *,sf2,*)
  .venv/bin/pip install -r requirements-sf2.txt
  .venv/bin/pip install --no-deps tinysoundfont==0.3.7 ;;
esac
case ",${EXTRAS:-}," in *,transcribe,*)
  if [ -f requirements-transcribe.txt ]; then
    .venv/bin/pip install -r requirements-transcribe.txt
    .venv/bin/pip install --no-deps basic-pitch==0.4.0
  else
    echo "WARNING: requirements-transcribe.txt not found; skipping the transcribe extras."
  fi ;;
esac

# Default SoundFont for --renderer sf2: GeneralUser GS by S. Christian Collins (about 31 MB,
# license in soundfonts/GeneralUser-GS-LICENSE.txt; docs/architecture/SOUNDFONT.md).
# SOUNDFONT=0 bash setup.sh skips it; an existing file is kept.
if [ "${SOUNDFONT:-1}" = "1" ] && [ ! -f soundfonts/GeneralUser-GS.sf2 ]; then
  .venv/bin/python - <<'PY' || echo "WARNING: GeneralUser GS download failed; sf2 renders fall back to FluidR3_GM or TimGM6mb."
import os, urllib.request
base = "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/"
os.makedirs("soundfonts", exist_ok=True)
for remote, local in (("documentation/LICENSE.txt", "GeneralUser-GS-LICENSE.txt"),
                      ("GeneralUser-GS.sf2", "GeneralUser-GS.sf2")):
    dest = os.path.join("soundfonts", local)
    tmp = dest + ".part"
    with urllib.request.urlopen(base + remote, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if local.endswith(".sf2"):
        with open(tmp, "rb") as f:
            head = f.read(12)
        size = os.path.getsize(tmp)
        if head[:4] != b"RIFF" or head[8:12] != b"sfbk" or size < 30_000_000:
            os.remove(tmp)
            raise SystemExit(f"not a full SoundFont (header {head!r}, {size} bytes)")
    os.replace(tmp, dest)
print("GeneralUser GS installed in soundfonts/")
PY
fi

# Recorded tabla strokes for --renderer sf2: "Tabla strokes dataset" by S. Deolekar
# (Zenodo, DOI 10.5281/zenodo.4327350, CC-BY-4.0), takes 01-12 of its 13 classes
# (156 WAVs, about 10 MB) into samples/tabla_deolekar/ (gitignored; ATTRIBUTION.txt there).
# Each file is md5-checked against the Zenodo record; files already present are kept.
# TABLA_SAMPLES=0 bash setup.sh skips it (sf2 renders then play tabla strokes on GM hand drums).
if [ "${TABLA_SAMPLES:-1}" = "1" ]; then
  .venv/bin/python - <<'PY' || echo "WARNING: tabla sample download incomplete; sf2 renders use GM hand drums for tabla strokes (rerun setup.sh to resume)."
import hashlib, json, os, re, time, urllib.request
dest = os.path.join("samples", "tabla_deolekar")
os.makedirs(dest, exist_ok=True)
def get(url):
    for attempt in range(8):            # Zenodo throttles bursts (429/504): back off
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise SystemExit(f"download failed: {url}")
record = json.loads(get("https://zenodo.org/api/records/4327350"))
wanted = [f for f in record["files"]
          if re.fullmatch(r"[A-Za-z]{1,3}_Test(0[1-9]|1[0-2])\.wav", f["key"])]
for f in wanted:
    path = os.path.join(dest, f["key"])
    if os.path.isfile(path) and os.path.getsize(path) == f["size"]:
        continue
    data = get(f["links"]["self"])
    if hashlib.md5(data).hexdigest() != f["checksum"].split(":")[-1] or data[:4] != b"RIFF":
        raise SystemExit(f"checksum mismatch: {f['key']}")
    with open(path + ".part", "wb") as out:
        out.write(data)
    os.replace(path + ".part", path)
with open(os.path.join(dest, "ATTRIBUTION.txt"), "w") as out:
    out.write("Tabla strokes dataset\nAuthor: Subodh Deolekar\nPublished: Zenodo, 2020-12-16\n"
              "DOI: 10.5281/zenodo.4327350 (https://doi.org/10.5281/zenodo.4327350)\n"
              "License: Creative Commons Attribution 4.0 International (CC-BY-4.0)\n"
              "         https://creativecommons.org/licenses/by/4.0/\n\n"
              "Contents here: takes 01-12 of each of the 13 stroke classes (Da, Dh, Di, Ge,\n"
              "Ka, N, Na, T, Ta, Ti, Tin, Tr, Tu), 156 of the record's 650 WAV files,\n"
              "unmodified (downloaded by setup.sh, md5-checked against the Zenodo record).\n"
              "Tune DSL's SoundFont renderer trims, normalizes, resamples and pitch-shifts\n"
              "them at render time (src/tabla_samples.py); the files themselves are not\n"
              "changed or redistributed by the repository (samples/ is gitignored).\n")
print(f"tabla samples installed in {dest}/ ({len(wanted)} files)")
PY
fi

.venv/bin/python -m pytest -q || echo "NOTE: some tests failed or were skipped (missing optional tools)."
echo "Done. Activate with: source .venv/bin/activate"
