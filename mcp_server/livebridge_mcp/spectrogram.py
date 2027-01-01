"""Spectrogram pictures for `live_audio_spectrogram`: log-frequency panels with time, Hz and note
labels, written as a palette PNG with numpy/scipy and the standard library only (no matplotlib or
Pillow, which the `audio` extra does not install).
"""

from __future__ import annotations

import math
import struct
import zlib
from typing import Any

from .audio_analysis import _deps, _load

#: Longest window of one picture; more seconds per pixel hide the details it is for.
MAX_SECONDS = 120.0
WIDTH, HEIGHT = 1200, 400          # plot area of one panel
LEFT, RIGHT, TOP, BOTTOM = 52, 34, 10, 26
LOW_HZ, HIGH_HZ = 40.0, 16000.0
RANGE_DB = 80.0                    # black = this far below the panel's loudest point
SILENCE_DB = -100.0

_LEVELS = 240                      # palette indices 0..239 are brightness, then the two below
_BACKGROUND, _TEXT = 240, 241
_GRID_LIFT = 28
_STOPS = ((0, 0, 4), (60, 15, 110), (150, 45, 120), (225, 90, 60), (250, 175, 40), (252, 255, 190))
_HZ_TICKS = ((50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"), (2000, "2k"),
             (5000, "5k"), (10000, "10k"))
_TIME_STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)

#: 5x7 glyphs, one row per string.
_FONT = {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00110 01000 10000 11111", "3": "01110 10001 00001 00110 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "01110 10000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00001 01110",
    ".": "00000 00000 00000 00000 00000 01100 01100", "k": "10000 10000 10010 10100 11000 10100 10010",
    "C": "01110 10001 10000 10000 10000 10001 01110", "s": "00000 00000 01111 10000 01110 00001 11110",
}


def _row(hz: float, high: float) -> int:
    """Pixel row (from the top of the panel) of a frequency."""
    return round((HEIGHT - 1) * math.log(high / hz) / math.log(high / LOW_HZ))


def levels(data: Any, rate: int) -> tuple[Any, float, float]:
    """``(HEIGHT x WIDTH array in dB, top frequency, loudest point in dB)`` of (frames, channels)
    audio. Every sample lands in a column: a column shows the loudest frame it covers, so a click
    stays visible however long the window is."""
    np, signal, _sf, _pyln = _deps()
    frames = len(data)
    size = 2 ** round(np.log2(rate * (0.046 if frames <= 3 * rate else 0.093)))
    hop = max(min(frames // WIDTH, size // 4), 16)
    power = 0.0
    for channel in range(data.shape[1]):  # power per channel: a mono sum hides opposite phase
        freqs, times, spec = signal.stft(data[:, channel], rate, nperseg=size,
                                         noverlap=size - hop, boundary="zeros", padded=True)
        power = power + np.abs(spec) ** 2
    db = 10 * np.log10(power / data.shape[1] + 1e-14)

    centres = times * rate / frames * WIDTH
    edges = np.searchsorted(centres, np.arange(WIDTH + 1))
    nearest = np.clip(np.round(np.interp(np.arange(WIDTH) + 0.5, centres,
                                         np.arange(len(centres)))).astype(int), 0, len(centres) - 1)
    columns = np.stack([db[:, a:b].max(axis=1) if b > a else db[:, n]
                        for a, b, n in zip(edges[:-1], edges[1:], nearest)], axis=1)

    high = min(HIGH_HZ, rate / 2.0)
    wanted = np.geomspace(high, LOW_HZ, HEIGHT) / freqs[1]
    below = np.minimum(wanted.astype(int), len(freqs) - 2)
    mix = np.minimum(wanted - below, 1.0)[:, None]
    picture = columns[below] * (1 - mix) + columns[below + 1] * mix
    return picture, high, float(picture.max())


def _write(image: Any, text: str, x: int, y: int) -> None:
    """Draw ``text`` with its top left corner at (x, y)."""
    for char in text:
        for dy, row in enumerate(_FONT[char].split()):
            for dx, bit in enumerate(row):
                if bit == "1":
                    image[y + dy, x + dx] = _TEXT
        x += 6


def _panel(data: Any, rate: int, start: float) -> tuple[Any, float]:
    """One labelled panel as palette indices, and its loudest point in dB."""
    np = _deps()[0]
    picture, high, peak = levels(data, rate)
    shade = np.clip(1 + (picture - max(peak, SILENCE_DB)) / RANGE_DB, 0, 1)
    if peak <= SILENCE_DB:
        shade[:] = 0
    plot = (shade * (_LEVELS - 1)).astype(np.uint8)
    image = np.full((TOP + HEIGHT + BOTTOM, LEFT + WIDTH + RIGHT), _BACKGROUND, np.uint8)
    lifted = np.minimum(plot.astype(int) + _GRID_LIFT, _LEVELS - 1).astype(np.uint8)
    for hz, label in _HZ_TICKS:
        if hz < high:
            row = _row(hz, high)
            plot[row] = lifted[row]
            _write(image, label, LEFT - 6 - 6 * len(label), TOP + row - 3)
    for octave in range(9):
        hz = 440.0 * 2 ** ((12 * (octave + 2) - 69) / 12)  # Live's naming: note 60 = C3
        if LOW_HZ < hz < high:
            _write(image, f"C{octave}", LEFT + WIDTH + 6, TOP + _row(hz, high) - 3)
    seconds = len(data) / rate
    step = next((s for s in _TIME_STEPS if seconds / s <= 13), _TIME_STEPS[-1])
    for index in range(int(np.ceil(start / step - 1e-6)), int((start + seconds) / step) + 1):
        x = int((index * step - start) / seconds * WIDTH)
        if 0 <= x < WIDTH:
            plot[:, x] = lifted[:, x]
            label = f"{index * step:.2f}".rstrip("0").rstrip(".") + "s"
            _write(image, label, min(LEFT + x - 3, image.shape[1] - 6 * len(label)),
                   TOP + HEIGHT + 8)
    image[TOP:TOP + HEIGHT, LEFT:LEFT + WIDTH] = plot
    return image, peak


def _png(image: Any) -> bytes:
    """A palette PNG of a 2-D array of palette indices."""
    palette = bytearray()
    for index in range(_LEVELS):
        place = index / (_LEVELS - 1) * (len(_STOPS) - 1)
        stop = min(int(place), len(_STOPS) - 2)
        palette += bytes(round(a + (b - a) * (place - stop))
                         for a, b in zip(_STOPS[stop], _STOPS[stop + 1]))
    palette += bytes((24, 24, 28)) + bytes((235, 235, 235))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    height, width = image.shape
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", bytes(palette)) + chunk(b"IDAT", zlib.compress(rows, 9))
            + chunk(b"IEND", b""))


def render(paths: list[str], start: float = 0.0,
           duration: float | None = None) -> tuple[bytes, list[dict[str, Any]]]:
    """A PNG with one panel per file (same window of each, stacked top to bottom) and
    ``[{path, name, duration, shown: [from, to], peak_db}]``.

    Raises:
        MissingDependency: the `audio` extra is not installed.
        ValueError: the window lies outside a file.
    """
    np = _deps()[0]
    images, panels = [], []
    for path in paths:
        data, rate, meta = _load(path, start, min(duration or MAX_SECONDS, MAX_SECONDS))
        if len(data) < 64:
            raise ValueError(f"nothing to show at {start:g} s: the file is "
                             f"{meta['duration']:g} s long")
        image, peak = _panel(data, rate, start)
        images.append(image)
        panels.append({"path": path, "name": meta["name"], "duration": meta["duration"],
                       "shown": [round(start, 3), round(start + len(data) / rate, 3)],
                       "peak_db": round(max(peak, -120.0), 1)})
    return _png(np.vstack(images)), panels
