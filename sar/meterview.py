"""Live meter drawing for the GUI: Levels, Waveform and Spectrum views.

Everything here runs on the Tk thread, except LevelAccumulator.add, which the capture thread calls once per block.
Canvas items are created once per view, size and source set, then moved with coords() and itemconfigure().
"""

import math
import threading
from collections import deque
from dataclasses import dataclass
from tkinter import Canvas
from typing import Any

import numpy as np

from sar.levels import SILENCE_DB, Levels, to_db
from sar.scope import SPECTRUM_HIGH_HZ, SPECTRUM_LOW_HZ, Ring, spectrum, waveform

VIEWS = ("Levels", "Waveform", "Spectrum")
LABELS = ("system", "mic")
SHORT_NAMES = {"system": "SYS", "mic": "MIC"}
SILENT = Levels(rms=(0.0, 0.0), peak=(0.0, 0.0))
FLOOR_DB = -60.0
RMS_FALL_DB_S = 24.0
PEAK_FALL_DB_S = 40.0
HOLD_S = 1.5
HOLD_FALL_DB_S = 12.0
CLIP_HOLD_S = 1.5
HISTORY_LEN = 80
HISTORY_STEP_S = 0.05
WAVE_WINDOW_S = 0.1
SPECTRUM_SAMPLES = 4096
SPECTRUM_BANDS = 48
SPECTRUM_FLOOR_DB = -90.0
SPECTRUM_FALL_DB_S = 30.0
MAX_DT_S = 0.25


@dataclass(frozen=True)
class MeterColors:
    bg: str
    track: str
    grid: str
    text: str
    muted: str
    system: str
    mic: str
    record: str
    low: str
    mid: str
    high: str

    def source(self, label: str) -> str:
        return self.system if label == "system" else self.mic

    def zone(self, db: float) -> str:
        if db >= -3:
            return self.high
        if db >= -12:
            return self.mid
        return self.low


def _fraction(db: float, floor: float = FLOOR_DB) -> float:
    return min(1.0, max(0.0, (db - floor) / -floor))


def _db_y(db: float, floor: float, top: float, bottom: float) -> float:
    return bottom - _fraction(db, floor) * (bottom - top)


class LevelAccumulator:
    """Collects block levels between GUI frames. add() runs on the capture thread, take() on the Tk thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sum_sq = [0.0, 0.0]
        self._frames = 0
        self._peak = [0.0, 0.0]

    def add(self, levels: Levels, frames: int) -> None:
        with self._lock:
            for ch in (0, 1):
                self._sum_sq[ch] += levels.rms[ch] ** 2 * frames
                if levels.peak[ch] > self._peak[ch]:
                    self._peak[ch] = levels.peak[ch]
            self._frames += frames

    def take(self) -> Levels:
        with self._lock:
            frames = self._frames
            rms = (math.sqrt(self._sum_sq[0] / frames), math.sqrt(self._sum_sq[1] / frames)) if frames else (0.0, 0.0)
            peak = (self._peak[0], self._peak[1])
            self._sum_sq = [0.0, 0.0]
            self._frames = 0
            self._peak = [0.0, 0.0]
        return Levels(rms=rms, peak=peak)


@dataclass
class _Channel:
    rms_db: float = SILENCE_DB
    peak_db: float = SILENCE_DB
    hold_db: float = SILENCE_DB
    hold_until: float = 0.0
    clip_until: float = 0.0

    def step(self, rms_db: float, peak_db: float, now: float, dt: float) -> None:
        """Instant attack, dB-per-second decay. Independent of frame rate because dt is measured."""
        self.rms_db = max(SILENCE_DB, rms_db, self.rms_db - RMS_FALL_DB_S * dt)
        self.peak_db = max(SILENCE_DB, peak_db, self.peak_db - PEAK_FALL_DB_S * dt)
        if peak_db > self.hold_db:
            self.hold_db = peak_db
            self.hold_until = now + HOLD_S
        elif now >= self.hold_until:
            self.hold_db = max(SILENCE_DB, peak_db, self.hold_db - HOLD_FALL_DB_S * dt)
        if peak_db >= 0.0:
            self.clip_until = now + CLIP_HOLD_S


@dataclass(frozen=True)
class _LevelRow:
    y: float
    rms: int
    peak: int
    hold: int
    readout: int
    clip: int


class MeterCanvas:
    def __init__(self, canvas: Canvas, colors: MeterColors, family: str) -> None:
        self._canvas = canvas
        self._colors = colors
        self._family = family
        self._view = VIEWS[0]
        self._key: tuple[Any, ...] | None = None
        self._last: float | None = None
        self._level_rows: dict[tuple[str, int], _LevelRow] = {}
        self._channels: dict[tuple[str, int], _Channel] = {}
        self._bar_span = (0.0, 0.0)
        self._hist_box = (0.0, 0.0)
        self._hist_lines: dict[str, int] = {}
        self._history: dict[str, deque[float]] = {label: deque(maxlen=HISTORY_LEN) for label in LABELS}
        self._hist_peak = {label: 0.0 for label in LABELS}
        self._hist_due = 0.0
        self._wave_cols = 0
        self._wave_x = np.zeros(0)
        self._waves: dict[tuple[str, int], tuple[int, float, float]] = {}
        self._spec_x = np.zeros(0)
        self._spec_box = (0.0, 0.0, 0.0, 0.0)
        self._spec_polys: dict[str, int] = {}
        self._spec_db: dict[str, np.ndarray] = {}

    def set_view(self, view: str) -> None:
        self._view = view

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()
        self._hist_peak = {label: 0.0 for label in LABELS}
        self._hist_due = 0.0
        self._channels.clear()
        self._spec_db.clear()
        self._last = None

    def draw(
        self,
        now: float,
        active: tuple[str, ...],
        levels: dict[str, Levels],
        gains: dict[str, float],
        rings: dict[str, Ring],
        sample_rate: int,
        ceiling_db: float = math.inf,
    ) -> None:
        canvas = self._canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 40 or height < 40:
            return
        dt = 0.0 if self._last is None else min(MAX_DT_S, max(0.0, now - self._last))
        self._last = now
        self._advance_history(now, levels)
        key = (self._view, active, width, height, sample_rate)
        if key != self._key:
            self._key = key
            self._rebuild(width, height, active, sample_rate)
        if not active:
            return
        if self._view == "Levels":
            self._update_levels(width, now, dt, levels, gains, ceiling_db)
        elif self._view == "Waveform":
            self._update_waveform(active, gains, rings, sample_rate)
        else:
            self._update_spectrum(active, dt, gains, rings, sample_rate)

    def _advance_history(self, now: float, levels: dict[str, Levels]) -> None:
        for label in LABELS:
            peak = max(levels.get(label, SILENT).peak)
            if peak > self._hist_peak[label]:
                self._hist_peak[label] = peak
        if now >= self._hist_due:
            self._hist_due = now + HISTORY_STEP_S
            for label in LABELS:
                self._history[label].append(to_db(self._hist_peak[label]))
                self._hist_peak[label] = 0.0

    def _rebuild(self, width: int, height: int, active: tuple[str, ...], sample_rate: int) -> None:
        self._canvas.delete("all")
        self._level_rows = {}
        self._hist_lines = {}
        self._waves = {}
        self._spec_polys = {}
        if not active:
            self._canvas.create_text(
                width / 2, height / 2, text="No input device open", fill=self._colors.muted, font=(self._family, 10)
            )
            return
        if self._view == "Levels":
            self._build_levels(width, height, active)
        elif self._view == "Waveform":
            self._build_waveform(width, height, active)
        else:
            self._build_spectrum(width, height, active, sample_rate)

    # Levels: stereo bars with peak tick, peak hold, CLIP, and the level history underneath.

    def _build_levels(self, width: int, height: int, active: tuple[str, ...]) -> None:
        c, k, family = self._canvas, self._colors, self._family
        rows = [(label, ch) for label in active for ch in (0, 1)]
        left, right = 70.0, width - 70.0
        top, bottom = 8.0, height * 0.62
        self._bar_span = (left, right)
        row_h = (bottom - top) / len(rows)
        for index, key in enumerate(rows):
            label, ch = key
            y = top + row_h * (index + 0.5)
            name = f"{SHORT_NAMES[label]} {'LR'[ch]}"
            c.create_text(12, y, text=name, anchor="w", fill=k.source(label), font=(family, 10, "bold"))
            c.create_rectangle(left, y - 6, right, y + 6, fill=k.track, outline="")
            rms = c.create_rectangle(left, y - 6, left, y + 6, fill=k.low, outline="", state="hidden")
            peak = c.create_line(left, y - 8, left, y + 8, fill=k.text, width=2, state="hidden")
            hold = c.create_line(left, y - 8, left, y + 8, fill=k.text, width=2, state="hidden")
            readout = c.create_text(right + 8, y, text="--", anchor="w", fill=k.muted, font=(family, 9))
            clip = c.create_text(
                right + 8, y, text="CLIP", anchor="w", fill=k.record, font=(family, 9, "bold"), state="hidden"
            )
            self._level_rows[key] = _LevelRow(y, rms, peak, hold, readout, clip)

        self._hist_box = (bottom + 10, height - 6)
        hist_top, hist_bottom = self._hist_box
        for db in (-12, -24, -48):
            y = _db_y(db, FLOOR_DB, hist_top, hist_bottom)
            c.create_line(0, y, width, y, fill=k.grid, dash=(2, 4))
        for label in active:
            self._hist_lines[label] = c.create_line(
                0, 0, 1, 1, fill=k.source(label), width=2, state="hidden"
            )

    def _update_levels(
        self,
        width: int,
        now: float,
        dt: float,
        levels: dict[str, Levels],
        gains: dict[str, float],
        ceiling_db: float,
    ) -> None:
        c, k = self._canvas, self._colors
        left, right = self._bar_span
        span = right - left
        for key, row in self._level_rows.items():
            label, ch = key
            state = self._channels.setdefault(key, _Channel())
            gain = gains.get(label, 0.0)
            lv = levels.get(label, SILENT)
            state.step(
                min(to_db(lv.rms[ch]) + gain, ceiling_db),
                min(to_db(lv.peak[ch]) + gain, ceiling_db),
                now,
                dt,
            )

            rms_x = left + _fraction(state.rms_db) * span
            c.coords(row.rms, left, row.y - 6, rms_x, row.y + 6)
            c.itemconfigure(row.rms, fill=k.zone(state.rms_db), state="normal" if rms_x > left else "hidden")

            peak_x = left + _fraction(state.peak_db) * span
            c.coords(row.peak, peak_x, row.y - 8, peak_x, row.y + 8)
            c.itemconfigure(
                row.peak, fill=k.zone(state.peak_db), state="normal" if state.peak_db > FLOOR_DB else "hidden"
            )

            hold_x = left + _fraction(state.hold_db) * span
            c.coords(row.hold, hold_x, row.y - 8, hold_x, row.y + 8)
            c.itemconfigure(row.hold, state="normal" if state.hold_db > FLOOR_DB else "hidden")
            c.itemconfigure(
                row.readout, text=f"{state.hold_db:.0f} dB" if state.hold_db > FLOOR_DB else "--"
            )
            c.itemconfigure(row.clip, state="normal" if now < state.clip_until else "hidden")
        self._update_history(width, gains, ceiling_db)

    def _update_history(self, width: int, gains: dict[str, float], ceiling_db: float) -> None:
        c = self._canvas
        top, bottom = self._hist_box
        step = width / (HISTORY_LEN - 1)
        for label, line in self._hist_lines.items():
            samples = self._history[label]
            count = len(samples)
            if count < 2:
                c.itemconfigure(line, state="hidden")
                continue
            gain = gains.get(label, 0.0)
            coords: list[float] = []
            for index, db in enumerate(samples):
                coords.append(width - (count - 1 - index) * step)
                coords.append(_db_y(min(db + gain, ceiling_db), FLOOR_DB, top, bottom))
            c.coords(line, coords)
            c.itemconfigure(line, state="normal")

    # Waveform: min/max envelope per pixel column over the last WAVE_WINDOW_S, one band per channel.

    def _build_waveform(self, width: int, height: int, active: tuple[str, ...]) -> None:
        c, k, family = self._canvas, self._colors, self._family
        rows = [(label, ch) for label in active for ch in (0, 1)]
        left, right = 70.0, width - 10.0
        band = height / len(rows)
        cols = max(2, int((right - left) / 2))
        self._wave_cols = cols
        self._wave_x = left + (np.arange(cols) + 0.5) * ((right - left) / cols)
        for index, key in enumerate(rows):
            label, ch = key
            cy = band * (index + 0.5)
            color = k.source(label)
            name = f"{SHORT_NAMES[label]} {'LR'[ch]}"
            c.create_text(12, cy, text=name, anchor="w", fill=color, font=(family, 10, "bold"))
            c.create_line(left, cy, right, cy, fill=k.grid)
            poly = c.create_polygon(*([0.0] * (4 * cols)), fill=color, outline="")
            self._waves[key] = (poly, cy, band * 0.42)

    def _update_waveform(
        self, active: tuple[str, ...], gains: dict[str, float], rings: dict[str, Ring], sample_rate: int
    ) -> None:
        c = self._canvas
        cols = self._wave_cols
        window = max(2, int(sample_rate * WAVE_WINDOW_S))
        xs = self._wave_x
        for label in active:
            scale = 10 ** (gains.get(label, 0.0) / 20)
            samples = rings[label].latest(window)
            for ch in (0, 1):
                poly, cy, half = self._waves[(label, ch)]
                mins, maxs = waveform(samples[:, ch], cols)
                lo = np.clip(mins * scale, -1.0, 1.0)
                hi = np.clip(maxs * scale, -1.0, 1.0)
                top = np.column_stack((xs, cy - hi * half))
                bottom = np.column_stack((xs[::-1], cy - lo[::-1] * half))
                c.coords(poly, np.vstack((top, bottom)).ravel().tolist())

    # Spectrum: log-spaced bands over 4096 mono samples, with a smoothed dB decay.

    def _build_spectrum(self, width: int, height: int, active: tuple[str, ...], sample_rate: int) -> None:
        c, k, family = self._canvas, self._colors, self._family
        left, right = 40.0, width - 10.0
        top, bottom = 8.0, height - 18.0
        self._spec_box = (left, right, top, bottom)
        high = min(SPECTRUM_HIGH_HZ, sample_rate / 2)
        log_span = math.log(high / SPECTRUM_LOW_HZ)
        edges = np.geomspace(SPECTRUM_LOW_HZ, high, SPECTRUM_BANDS + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
        self._spec_x = left + np.log(centers / SPECTRUM_LOW_HZ) / log_span * (right - left)
        for db in (-30, -60):
            y = _db_y(db, SPECTRUM_FLOOR_DB, top, bottom)
            c.create_line(left, y, right, y, fill=k.grid, dash=(2, 4))
        for freq, text in ((100, "100 Hz"), (1000, "1 kHz"), (10000, "10 kHz")):
            if SPECTRUM_LOW_HZ < freq < high:
                x = left + math.log(freq / SPECTRUM_LOW_HZ) / log_span * (right - left)
                c.create_text(x, height - 4, text=text, anchor="s", fill=k.muted, font=(family, 8))
        point_count = SPECTRUM_BANDS + 2
        for label in active:
            self._spec_polys[label] = c.create_polygon(
                *([0.0] * (2 * point_count)),
                fill=k.source(label),
                outline=k.source(label),
                stipple="gray50",
            )

    def _update_spectrum(
        self, active: tuple[str, ...], dt: float, gains: dict[str, float], rings: dict[str, Ring], sample_rate: int
    ) -> None:
        c = self._canvas
        left, right, top, bottom = self._spec_box
        xs = self._spec_x
        for label in active:
            samples = rings[label].latest(SPECTRUM_SAMPLES)
            db = spectrum(samples, sample_rate, bands=SPECTRUM_BANDS)
            previous = self._spec_db.get(label)
            if previous is not None and dt > 0.0:
                db = np.maximum(db, previous - SPECTRUM_FALL_DB_S * dt)
            self._spec_db[label] = db
            shown = np.clip(db + gains.get(label, 0.0), SPECTRUM_FLOOR_DB, 0.0)
            ys = bottom - (shown - SPECTRUM_FLOOR_DB) / -SPECTRUM_FLOOR_DB * (bottom - top)
            points = np.vstack(([[left, bottom]], np.column_stack((xs, ys)), [[right, bottom]]))
            c.coords(self._spec_polys[label], points.ravel().tolist())
