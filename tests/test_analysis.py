"""Theory and audio analysis: the pure engines and the two MCP tools end to end."""

import asyncio
import base64
import math
import struct
import sys
import wave
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp_server"))

from livebridge_mcp import audio_analysis, spectrogram, theory  # noqa: E402

from test_consistency import _APP, call_tool  # noqa: E402


def chord(pitches, start, duration=4.0, velocity=90):
    return [[p, start, duration, velocity, False] for p in pitches]


F_MINOR_PAD = (chord([53, 56, 60], 0) + chord([49, 53, 56], 4) + chord([56, 60, 63], 8)
               + chord([51, 55, 58], 12))


def test_key_chords_and_progression():
    bass = [[29, 0, 3, 100], [25, 4, 3, 96], [32, 8, 3, 100], [27, 12, 3, 104]]
    result = theory.analyze_parts([{"name": "Pad", "notes": F_MINOR_PAD, "length": 16},
                                   {"name": "Bass", "notes": bass, "length": 16}])
    assert result["key"]["name"] == "F minor"
    assert [c["name"] for c in result["chords"]] == ["Fm", "Db", "Ab", "Eb"]
    assert result["progression"] == "i VI III VII"
    assert result["out_of_key"] == [] and result["clashes"] == []
    assert result["scale_notes"] == ["F", "G", "Ab", "Bb", "C", "Db", "Eb"]


def test_wrong_bass_note_is_reported_as_clash_and_out_of_key():
    bass = [[29, 0, 2, 100], [33, 2, 1, 100], [25, 4, 3, 100], [32, 8, 3, 100], [27, 12, 3, 100]]
    result = theory.analyze_parts([{"name": "Pad", "notes": F_MINOR_PAD, "length": 16},
                                   {"name": "Bass", "notes": bass, "length": 16}])
    assert result["out_of_key"][0]["note"] == "A" and result["out_of_key"][0]["part"] == "Bass"
    clash = result["clashes"][0]
    assert clash["kind"] == "semitone" and clash["at"] == [2.0]
    assert any("semitone rub" in text for text in result["suggestions"])


def test_major_seventh_inside_the_key_is_not_a_clash():
    pad = chord([53, 57, 60, 64], 0)                       # Fmaj7: F bass against E is colour
    result = theory.analyze_parts([{"name": "Pad", "notes": pad, "length": 4},
                                   {"name": "Bass", "notes": [[29, 0, 4, 100]], "length": 4}],
                                  key={"tonic": 0, "mode": "major"})
    assert result["clashes"] == []
    assert result["chords"][0]["name"] == "Fmaj7" and result["chords"][0]["roman"] == "IVmaj7"


def test_low_mud_mode_hint_and_drums():
    low = [[36, 0, 4, 100], [39, 0, 4, 100]]               # C1 + Eb1 together
    result = theory.analyze_parts([{"name": "Low", "notes": low, "length": 4}])
    assert result["clashes"][0]["kind"] == "low_mud"
    stab = [[57, 0, .5, 100], [58, 1, .5, 90], [57, 2, .5, 100], [60, 3, .5, 100],
            [64, 3.5, .5, 80], [55, 2.5, .25, 80]]
    assert theory.analyze_parts([{"name": "Stab", "notes": stab}])["key"]["name"] == "A phrygian"
    drums = theory.analyze_parts([{"name": "Kit", "drums": True,
                                   "notes": [[36, b, .25, 100] for b in range(8)]}])
    assert drums["key"] is None and drums["parts"][0]["drums"] is True
    assert any("same velocity" in text for text in drums["suggestions"])
    assert theory.analyze_parts([])["parts"] == []


# --------------------------------------------------------------------------- tools

def test_theory_tool_end_to_end(tcp_bridge, song):
    _APP.bridge.switch(host="127.0.0.1", port=tcp_bridge.port, token="")
    result = call_tool(_APP, "live_theory_analyze",
                       {"clips": [{"track": "Bass", "slot": 0}, {"track": "Drums", "slot": 0}]})
    names = [p["name"] for p in result["parts"]]
    assert names[0].startswith("Bass") and result["parts"][1].get("drums") is True
    assert result["key"]["name"].startswith("C")            # C1 + G1 bassline
    skipped = call_tool(_APP, "live_theory_analyze",
                        {"clips": [{"track": "Drums", "slot": 0}], "drums": "skip"})
    assert skipped["parts"] == [] and skipped["key"] is None
    forced = call_tool(_APP, "live_theory_analyze", {"track": "Bass", "slot": 0, "key": "song"})
    assert forced["key"]["name"] == "C major" and "confidence" not in forced["key"]
    for bad in ({"track": "Bass", "slot": 0, "key": "H minor"},
                {"track": "Bass", "slot": 0, "clips": ["x"]}, {"clips": []},
                {"track": "Bass", "slot": 0, "drums": "maybe"}):
        assert call_tool(_APP, "live_theory_analyze", bad)["type"] == "bad_args"


def write_loop(path, seconds=12.0, bpm=124.0, rate=22050):
    """A kick on every beat plus an A minor triad (16-bit stereo WAV, stdlib only)."""
    beat = 60.0 / bpm
    frames = bytearray()
    for n in range(int(seconds * rate)):
        t = n / rate
        phase = t % beat
        kick = 0.7 * math.sin(2 * math.pi * (50 + 80 * math.exp(-phase * 30)) * phase) \
            * math.exp(-phase * 14)
        tone = sum(0.06 * math.sin(2 * math.pi * f * t) for f in (220.0, 261.63, 329.63))
        value = int(max(-1.0, min(1.0, kick + tone)) * 32000)
        frames += struct.pack("<hh", value, value)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return str(path)


def test_audio_tool_measures_a_loop(tcp_bridge, song, tmp_path):
    pytest.importorskip("soundfile")
    pytest.importorskip("pyloudnorm")
    _APP.bridge.switch(host="127.0.0.1", port=tcp_bridge.port, token="")
    loop = write_loop(tmp_path / "loop.wav")
    result = call_tool(_APP, "live_audio_analyze", {"file_path": loop, "reference": loop})
    assert result["kind"] == "loop"
    assert abs(result["tempo"]["bpm"] - 124.0) < 1.5
    assert result["key"]["name"] == "A minor"
    assert -30 < result["loudness"]["lufs"] < -5 and result["stereo"]["width"] == 0.0
    assert set(result["spectrum"]["bands_db"]) >= {"sub", "bass", "mud", "presence"}
    assert result["comparison"]["lufs"] == 0.0 and result["comparison"]["notes"] == []
    window = call_tool(_APP, "live_audio_analyze", {"file_path": loop, "start": 2, "duration": 1})
    assert window["kind"] == "one_shot" and window["file"]["analysed"] == [2.0, 3.0]


def test_audio_tool_refusals(tcp_bridge, song, tmp_path, monkeypatch):
    _APP.bridge.switch(host="127.0.0.1", port=tcp_bridge.port, token="")
    assert call_tool(_APP, "live_audio_analyze", {})["type"] == "bad_args"
    assert call_tool(_APP, "live_audio_analyze", {"file_path": "x", "kind": "song"})["type"] \
        == "bad_args"
    missing = call_tool(_APP, "live_audio_analyze", {"file_path": str(tmp_path / "no.wav")})
    assert missing["type"] == "not_found"
    midi = call_tool(_APP, "live_audio_analyze", {"track": "Bass", "slot": 0})
    assert midi["type"] == "invalid_state" and "live_theory_analyze" in midi["error"]
    # the audio clip of the stub set points at a file that is not on this disk
    assert call_tool(_APP, "live_audio_analyze", {"track": "Vocals", "slot": 0})["type"] \
        == "not_found"

    def no_deps():
        raise audio_analysis.MissingDependency("audio analysis needs numpy: "
                                               + audio_analysis.INSTALL_HINT)
    monkeypatch.setattr(audio_analysis, "_deps", no_deps)
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    refused = call_tool(_APP, "live_audio_analyze", {"file_path": str(wav)})
    assert refused["type"] == "unsupported" and "pip install" in refused["error"]


def test_production_guide_is_served_and_names_real_tools():
    import asyncio
    import re

    from livebridge_mcp import server as server_mod

    assert server_mod.PRODUCTION_PATH.is_file()
    resources = asyncio.run(_APP.list_resources())
    assert any(str(r.uri) == server_mod.PRODUCTION_URI for r in resources)
    text = server_mod.PRODUCTION_PATH.read_text(encoding="utf-8")
    tools = {t.name for t in asyncio.run(_APP.list_tools())}
    mentioned = set(re.findall(r"`(live_[a-z_]+)", text))
    assert mentioned and mentioned <= tools, sorted(mentioned - tools)


def write_wav(path, data, rate=44100):
    import soundfile
    soundfile.write(str(path), data, rate)
    return str(path)


def spectrogram_call(args):
    """``(rows of palette indices, the JSON part)`` of a live_audio_spectrogram call."""
    result = asyncio.run(_APP.call_tool("live_audio_spectrogram", args))
    content = getattr(result, "content", None) or (result[0] if isinstance(result, tuple)
                                                   else result)
    assert [b.type for b in content] == ["image", "text"]
    png = base64.b64decode(content[0].data)
    width, height = struct.unpack(">II", png[16:24])
    at, packed = 8, b""
    while at < len(png):
        size = struct.unpack(">I", png[at:at + 4])[0]
        if png[at + 4:at + 8] == b"IDAT":
            packed += png[at + 8:at + 8 + size]
        at += size + 12
    raw = zlib.decompress(packed)
    rows = [raw[y * (width + 1) + 1:(y + 1) * (width + 1)] for y in range(height)]
    return rows, call_tool(_APP, "live_audio_spectrogram", args)


def plot_of(np, rows, index=0):
    top = index * (spectrogram.TOP + spectrogram.HEIGHT + spectrogram.BOTTOM) + spectrogram.TOP
    image = np.array([list(r) for r in rows])
    return image[top:top + spectrogram.HEIGHT,
                 spectrogram.LEFT:spectrogram.LEFT + spectrogram.WIDTH]


def test_spectrogram_shows_a_click_a_gap_and_a_wrong_note_where_they_are(tcp_bridge, song, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    pytest.importorskip("pyloudnorm")
    _APP.bridge.switch(host="127.0.0.1", port=tcp_bridge.port, token="")
    rate, seconds = 44100, 10.0
    t = np.arange(int(rate * seconds)) / rate
    hz = np.where((t >= 5) & (t < 6), 466.16, 440.0)          # a B flat in a held A
    good = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    bad = 0.3 * np.sin(2 * np.pi * np.cumsum(hz) / rate)
    bad[int(2.0 * rate)] = 0.9                                 # one sample
    bad[int(8.0 * rate):int(8.4 * rate)] = 0.0
    rows, info = spectrogram_call({"file_path": write_wav(tmp_path / "bad.wav", bad),
                                   "compare": write_wav(tmp_path / "good.wav", good)})
    assert [p["name"] for p in info["panels"]] == ["bad.wav", "good.wav"]
    assert info["panels"][0]["shown"] == [0.0, 10.0]
    bad_plot, good_plot = plot_of(np, rows, 0), plot_of(np, rows, 1)

    def column(second):
        return int(second / seconds * spectrogram.WIDTH) + 5   # beside the grid line

    def row(frequency):
        return spectrogram._row(frequency, spectrogram.HIGH_HZ)

    highs = slice(row(9000), row(6000))
    click = bad_plot[highs].mean(axis=0)
    assert abs(int(click.argmax()) - column(2.0)) < 12
    assert click.max() > good_plot[highs].mean(axis=0).max() + 40
    assert bad_plot[:, column(8.2)].max() < 60 < bad_plot[:, column(7.5)].max()
    assert abs(int(bad_plot[:, column(3.5)].argmax()) - row(440.0)) <= 1
    assert abs(int(bad_plot[:, column(5.5)].argmax()) - row(466.16)) <= 1
    assert row(440.0) - row(466.16) >= 3


def test_spectrogram_keeps_a_click_in_a_long_window():
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    pytest.importorskip("pyloudnorm")
    rate = 22050
    data = np.zeros((rate * 120, 2), dtype="float32")
    data[rate * 77] = (0.9, -0.9)                              # opposite phase: silent in mono
    picture, high, peak = spectrogram.levels(data, rate)
    assert picture.shape == (spectrogram.HEIGHT, spectrogram.WIDTH) and high == rate / 2
    assert abs(int(picture.max(axis=0).argmax()) - 770) <= 2 and peak > -80


def test_spectrogram_window_and_refusals(tcp_bridge, song, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    pytest.importorskip("pyloudnorm")
    _APP.bridge.switch(host="127.0.0.1", port=tcp_bridge.port, token="")
    wav = write_wav(tmp_path / "silence.wav", np.zeros(44100 * 3))

    def call(**args):
        return call_tool(_APP, "live_audio_spectrogram", args)

    rows, info = spectrogram_call({"file_path": wav, "start": 1.5, "duration": 1})
    assert info["panels"][0]["shown"] == [1.5, 2.5] and info["panels"][0]["peak_db"] <= -100
    assert plot_of(np, rows).max() <= spectrogram._GRID_LIFT * 2       # black, not noise
    assert call()["type"] == "bad_args"
    assert call(file_path=wav, track="Bass")["type"] == "bad_args"
    assert call(file_path=wav, start=-1)["type"] == "bad_args"
    assert call(file_path=wav, duration=500)["type"] == "bad_args"
    past_end = call(file_path=wav, start=60)
    assert past_end["type"] == "invalid_state" and "3 s long" in past_end["error"]
    assert call(file_path=str(tmp_path / "no.wav"))["type"] == "not_found"
    assert call(file_path=wav, compare="no such clip")["type"] == "not_found"
    midi = call(track="Bass", slot=0)
    assert midi["type"] == "invalid_state" and "live_theory_analyze" in midi["error"]
    assert call(track="Vocals", slot=0)["type"] == "not_found"  # not on this disk

    def no_deps():
        raise audio_analysis.MissingDependency("audio analysis needs numpy: "
                                               + audio_analysis.INSTALL_HINT)
    monkeypatch.setattr(spectrogram, "_deps", no_deps)
    refused = call(file_path=wav)
    assert refused["type"] == "unsupported" and "pip install" in refused["error"]
