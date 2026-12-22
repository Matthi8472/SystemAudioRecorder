import datetime
import math
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from tkinter import Canvas, filedialog, messagebox
from typing import Any

import customtkinter as ctk

from sar import devices
from sar.capture import capture_errors
from sar.config import RecordingConfig
from sar.devices import DeviceError
from sar.estimate import estimate_bytes, format_size
from sar.levels import measure
from sar.meterview import LABELS, VIEWS, LevelAccumulator, MeterCanvas, MeterColors
from sar.monitor import LiveInputs
from sar.scope import Ring
from sar.session import MP3_LIMIT_DB, WAV_LIMIT_DB, RecordingResult, RecordingSession

FONT = "Segoe UI"
TICK_MS = 16
RING_FRAMES = 1 << 16
DEFAULT_SYSTEM = "Default playback device"
DEFAULT_MIC = "Default microphone"
SAMPLE_RATES = {"48 kHz": 48000, "44.1 kHz": 44100}
BIT_DEPTHS = {"16-bit": 16, "24-bit": 24}
OUTPUT_FORMATS = {"WAV": "wav", "MP3": "mp3"}

BG = "#0d1117"
CARD = "#161b22"
CARD_BORDER = "#262d38"
HOVER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#7d8590"
SYSTEM = "#58a6ff"
MIC = "#3fb950"
RECORD = "#f85149"
RECORD_HOVER = "#da3633"
WARN = "#d29922"
ZONE_LOW = "#2ea043"
ZONE_MID = "#d29922"
ZONE_HIGH = "#f85149"
METER_COLORS = MeterColors(
    bg=BG,
    track=CARD_BORDER,
    grid=CARD_BORDER,
    text=TEXT,
    muted=MUTED,
    system=SYSTEM,
    mic=MIC,
    record=RECORD,
    low=ZONE_LOW,
    mid=ZONE_MID,
    high=ZONE_HIGH,
)


def _format_duration(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _labelled(found: Sequence[Any]) -> dict[str, str]:
    counts = Counter(d.name for d in found)
    seen: Counter[str] = Counter()
    labels: dict[str, str] = {}
    for device in found:
        seen[device.name] += 1
        label = device.name if counts[device.name] == 1 else f"{device.name} #{seen[device.name]}"
        labels[label] = device.id
    return labels


class RecorderApp(ctk.CTk):
    def __init__(self, icon_path: Path | None = None) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("System Audio Recorder")
        self.configure(fg_color=BG)
        if icon_path is not None:
            self.iconbitmap(str(icon_path))

        self._session: RecordingSession | None = None
        self._inputs = LiveInputs(on_block=self._on_block)
        self._state = "idle"
        self._sample_rate = 48000
        self._output_format = "wav"
        self._bit_depth = 16
        self._started_at = 0.0
        self._quit_when_done = False
        self._events: queue.Queue[Callable[[], None]] = queue.Queue()
        self._rings = {label: Ring(RING_FRAMES, channels=2) for label in LABELS}
        self._accumulators = {label: LevelAccumulator() for label in LABELS}
        self._shown: dict[str, str] = {}
        self._reported_errors: set[str] = set()
        self._system_ids: dict[str, str | None] = {}
        self._mic_ids: dict[str, str | None] = {}

        self._build_ui()
        self.update_idletasks()
        fit_height = round(self.winfo_reqheight() / ctk.ScalingTracker.get_window_scaling(self))
        self.geometry(f"800x{fit_height}")
        self.minsize(760, fit_height)
        self._refresh_devices()
        self._set_status("Ready. Choose your sources, then press Start recording.")
        self._open_inputs()
        self._refresh_size()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(TICK_MS, self._tick)

    def _font(self, size: int, weight: str = "normal") -> ctk.CTkFont:
        return ctk.CTkFont(family=FONT, size=size, weight=weight)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="System Audio Recorder", font=self._font(22, "bold"), text_color=TEXT).grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkLabel(
            header,
            text="Captures system audio, optionally mixed with your microphone into one file",
            font=self._font(12),
            text_color=MUTED,
        ).grid(row=1, column=0, sticky="w")
        self._topmost = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            header,
            text="Always on top",
            variable=self._topmost,
            command=self._apply_topmost,
            font=self._font(12),
            text_color=TEXT,
            progress_color=SYSTEM,
        ).grid(row=0, column=1, rowspan=2, sticky="e")
        self._apply_topmost()

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=24, pady=8)
        body.grid_columnconfigure((0, 1), weight=1, uniform="column")
        body.grid_rowconfigure(1, weight=1)
        self._build_sources(body).grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
        self._build_output(body).grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 8))
        self._build_meter(body).grid(row=1, column=0, columnspan=2, sticky="nsew")

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=24, pady=(8, 20))
        footer.grid_columnconfigure(0, weight=1)
        self._record_button = ctk.CTkButton(
            footer,
            text="",
            command=self._on_record_clicked,
            height=56,
            corner_radius=14,
            font=self._font(16, "bold"),
            fg_color=RECORD,
            hover_color=RECORD_HOVER,
        )
        self._record_button.grid(row=0, column=0, sticky="ew")
        self._status = ctk.CTkLabel(
            footer, text="", font=self._font(12), text_color=MUTED, anchor="w", justify="left", wraplength=740
        )
        self._status.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self._sync_controls()
        self._update_record_button()

    def _card(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16, border_width=1, border_color=CARD_BORDER)

    def _section_label(self, parent: ctk.CTkFrame, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(parent, text=text, font=self._font(11, "bold"), text_color=MUTED)

    def _divider(self, parent: ctk.CTkFrame) -> None:
        ctk.CTkFrame(parent, height=1, fg_color=CARD_BORDER).pack(fill="x", padx=18, pady=14)

    def _build_sources(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        card = self._card(parent)

        header = ctk.CTkFrame(card, fg_color="transparent")
        header.pack(fill="x", padx=18, pady=(16, 0))
        self._section_label(header, "SOURCES").pack(side="left")
        self._refresh_button = ctk.CTkButton(
            header,
            text="Refresh devices",
            width=120,
            height=26,
            corner_radius=8,
            fg_color=CARD_BORDER,
            hover_color=HOVER,
            text_color=TEXT,
            font=self._font(11),
            command=self._on_refresh,
        )
        self._refresh_button.pack(side="right")

        ctk.CTkLabel(card, text="System audio", font=self._font(12, "bold"), text_color=SYSTEM, anchor="w").pack(
            fill="x", padx=18, pady=(12, 0)
        )
        self._system_combo = self._device_combo(card, DEFAULT_SYSTEM)
        self._system_gain = self._slider(card, "Gain", -10, 30, 40, SYSTEM, lambda v: f"{v:+.1f} dB")

        self._divider(card)

        self._mic_enabled = ctk.BooleanVar(value=False)
        self._mic_switch = ctk.CTkSwitch(
            card,
            text="Include microphone",
            variable=self._mic_enabled,
            command=self._on_mic_toggled,
            font=self._font(12, "bold"),
            text_color=TEXT,
            progress_color=MIC,
        )
        self._mic_switch.pack(anchor="w", padx=18)
        self._mic_combo = self._device_combo(card, DEFAULT_MIC)
        self._mic_gain = self._slider(card, "Gain", -10, 30, 40, MIC, lambda v: f"{v:+.1f} dB")
        self._mic_offset = self._slider(card, "Timing offset", -500, 500, 1000, MIC, lambda v: f"{v:+.0f} ms")
        ctk.CTkFrame(card, height=10, fg_color="transparent").pack(pady=(0, 4))
        return card

    def _device_combo(self, parent: ctk.CTkFrame, initial: str) -> ctk.CTkComboBox:
        combo = ctk.CTkComboBox(
            parent,
            values=[initial],
            state="readonly",
            height=34,
            corner_radius=8,
            fg_color=BG,
            border_color=CARD_BORDER,
            button_color=CARD_BORDER,
            button_hover_color=HOVER,
            dropdown_fg_color=CARD,
            text_color=TEXT,
            font=self._font(12),
            command=lambda _choice: self._open_inputs(),
        )
        combo.set(initial)
        combo.pack(fill="x", padx=18, pady=(6, 0))
        return combo

    def _slider(
        self,
        parent: ctk.CTkFrame,
        title: str,
        low: float,
        high: float,
        steps: int,
        color: str,
        fmt: Callable[[float], str],
    ) -> ctk.CTkSlider:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(10, 0))
        ctk.CTkLabel(row, text=title, font=self._font(11), text_color=MUTED).pack(side="left")
        value_label = ctk.CTkLabel(row, text=fmt(0.0), font=self._font(11, "bold"), text_color=TEXT)
        value_label.pack(side="right")
        slider = ctk.CTkSlider(
            parent,
            from_=low,
            to=high,
            number_of_steps=steps,
            height=16,
            progress_color=color,
            button_color=TEXT,
            button_hover_color="#ffffff",
            command=lambda value: value_label.configure(text=fmt(value)),
        )
        slider.set(0.0)
        slider.pack(fill="x", padx=18, pady=(2, 0))
        return slider

    def _segmented(
        self,
        parent: ctk.CTkFrame,
        values: list[str],
        initial: str,
        command: Callable[[str], None] | None = None,
        height: int = 32,
    ) -> ctk.CTkSegmentedButton:
        control = ctk.CTkSegmentedButton(
            parent,
            values=values,
            height=height,
            selected_color=SYSTEM,
            selected_hover_color="#79b8ff",
            unselected_color=BG,
            unselected_hover_color=CARD_BORDER,
            text_color=TEXT,
            font=self._font(11, "bold"),
            command=command,
        )
        control.set(initial)
        return control

    def _output_row(
        self,
        parent: ctk.CTkFrame,
        title: str,
        values: list[str],
        initial: str,
        command: Callable[[str], None],
    ) -> ctk.CTkSegmentedButton:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=4)
        ctk.CTkLabel(row, text=title, font=self._font(10), text_color=MUTED, width=72, anchor="w").pack(side="left")
        control = self._segmented(row, values, initial, command, height=34)
        for index in range(len(values)):
            control.grid_columnconfigure(index, uniform="segments")
        control.pack(side="left", fill="x", expand=True)
        return control

    def _build_output(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        card = self._card(parent)

        self._section_label(card, "OUTPUT").pack(anchor="w", padx=18, pady=(12, 2))
        self._format_switch = self._output_row(
            card, "File format", list(OUTPUT_FORMATS), "WAV", lambda _value: self._sync_controls()
        )
        self._rate_switch = self._output_row(card, "Sample rate", list(SAMPLE_RATES), "48 kHz", self._on_rate_changed)
        self._depth_switch = self._output_row(
            card, "Bit depth", list(BIT_DEPTHS), "16-bit", lambda _value: self._sync_controls()
        )

        self._divider(card)

        self._section_label(card, "PROCESSING").pack(anchor="w", padx=18)
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(6, 0))
        self._auto_gain = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            row,
            text="Auto-gain",
            variable=self._auto_gain,
            command=self._on_auto_gain,
            font=self._font(12, "bold"),
            text_color=TEXT,
            progress_color=SYSTEM,
        ).pack(side="left")
        self._gain_label = ctk.CTkLabel(row, text="", font=self._font(11, "bold"), text_color=MUTED)
        self._gain_label.pack(side="right")
        ctk.CTkLabel(
            card,
            text="Auto-gain targets about 0 dBFS with a peak limiter below 0 dBFS. "
            "Gain and timing offset are applied when the file is saved.",
            font=self._font(10),
            text_color=MUTED,
            anchor="w",
            justify="left",
            wraplength=300,
        ).pack(fill="x", padx=18, pady=(10, 12))
        return card

    def _build_meter(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        card = self._card(parent)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(12, 0))
        self._section_label(top, "LIVE").pack(side="left")
        self._timer = ctk.CTkLabel(top, text="00:00:00", font=self._font(22, "bold"), text_color=TEXT)
        self._timer.pack(side="left", padx=(12, 0))
        self._size_label = ctk.CTkLabel(top, text="", font=self._font(11), text_color=MUTED)
        self._size_label.pack(side="left", padx=(10, 0))
        self._view_switch = self._segmented(top, list(VIEWS), VIEWS[0], self._on_view_changed, height=26)
        self._view_switch.configure(width=270)
        self._view_switch.pack(side="right")

        legend = ctk.CTkFrame(card, fg_color="transparent")
        legend.pack(side="bottom", anchor="w", padx=18, pady=(0, 12))
        ctk.CTkLabel(legend, text="● System", font=self._font(11), text_color=SYSTEM).pack(side="left")
        ctk.CTkLabel(legend, text="● Microphone", font=self._font(11), text_color=MIC).pack(side="left", padx=(12, 0))

        self._meter_canvas = Canvas(card, height=100, bg=BG, highlightthickness=0)
        self._meter_canvas.pack(fill="both", expand=True, padx=18, pady=(8, 8))
        self._meter = MeterCanvas(self._meter_canvas, METER_COLORS, FONT)
        return card

    def _apply_topmost(self) -> None:
        self.attributes("-topmost", bool(self._topmost.get()))

    def _set_status(self, text: str, color: str = MUTED) -> None:
        self._status.configure(text=text, text_color=color)

    def _refresh_devices(self) -> None:
        try:
            loopbacks = devices.list_loopbacks()
            microphones = devices.list_microphones()
        except Exception as exc:
            self._set_status(f"Could not list audio devices: {exc}", WARN)
            return
        self._system_ids = {DEFAULT_SYSTEM: None, **_labelled(loopbacks)}
        self._mic_ids = {DEFAULT_MIC: None, **_labelled(microphones)}
        self._fill_combo(self._system_combo, self._system_ids, DEFAULT_SYSTEM)
        self._fill_combo(self._mic_combo, self._mic_ids, DEFAULT_MIC)

    @staticmethod
    def _fill_combo(combo: ctk.CTkComboBox, choices: dict[str, str | None], default: str) -> None:
        previous = combo.get()
        combo.configure(values=list(choices))
        combo.set(previous if previous in choices else default)

    def _on_refresh(self) -> None:
        self._refresh_devices()
        self._open_inputs()

    def _on_mic_toggled(self) -> None:
        self._sync_controls()
        self._open_inputs()

    def _current_config(self) -> RecordingConfig:
        return RecordingConfig(
            sample_rate=SAMPLE_RATES[self._rate_switch.get()],
            bit_depth=BIT_DEPTHS[self._depth_switch.get()],
            output_format=OUTPUT_FORMATS[self._format_switch.get()],
            auto_gain=bool(self._auto_gain.get()),
            include_mic=bool(self._mic_enabled.get()),
            system_device=self._system_ids.get(self._system_combo.get()),
            system_gain_db=float(self._system_gain.get()),
            mic_device=self._mic_ids.get(self._mic_combo.get()),
            mic_gain_db=float(self._mic_gain.get()),
            mic_offset_ms=float(self._mic_offset.get()),
        )

    def _open_inputs(self) -> None:
        try:
            self._inputs.configure(self._current_config())
        except DeviceError as exc:
            self._set_status(f"Meters unavailable: {exc}", WARN)

    def _on_rate_changed(self, _value: str) -> None:
        self._open_inputs()
        self._sync_controls()

    def _on_auto_gain(self) -> None:
        enabled = bool(self._auto_gain.get())
        self._inputs.set_auto_gain(enabled)
        if enabled and self._session is not None:
            self._session.auto_gain_used = True

    def _on_view_changed(self, value: str) -> None:
        self._meter.set_view(value)

    def _sync_controls(self) -> None:
        locked = self._state != "idle"
        mic_on = bool(self._mic_enabled.get())
        self._system_combo.configure(state="disabled" if locked else "readonly")
        self._mic_combo.configure(state="disabled" if locked or not mic_on else "readonly")
        interactive = "disabled" if locked else "normal"
        self._mic_switch.configure(state=interactive)
        self._refresh_button.configure(state=interactive)
        self._rate_switch.configure(state=interactive)
        self._format_switch.configure(state=interactive)
        depth_state = "disabled" if locked or self._format_switch.get() != "WAV" else "normal"
        self._depth_switch.configure(state=depth_state)
        mic_sliders = "normal" if mic_on else "disabled"
        self._mic_gain.configure(state=mic_sliders)
        self._mic_offset.configure(state=mic_sliders)
        self._refresh_size()

    def _refresh_size(self) -> None:
        if self._state == "recording":
            return
        output_format = OUTPUT_FORMATS[self._format_switch.get()]
        bit_depth = BIT_DEPTHS[self._depth_switch.get()]
        sample_rate = SAMPLE_RATES[self._rate_switch.get()]
        size = format_size(estimate_bytes(output_format, sample_rate, bit_depth, 60))
        self._show("size", self._size_label, f"≈ {size} / min")

    def _show(self, name: str, widget: ctk.CTkLabel, text: str) -> None:
        if self._shown.get(name) != text:
            self._shown[name] = text
            widget.configure(text=text)

    def _update_record_button(self) -> None:
        if self._state == "idle":
            self._record_button.configure(text="●  Start recording", state="normal")
        elif self._state == "recording":
            self._record_button.configure(text="■  Stop recording", state="normal")
        elif self._state == "stopping":
            self._record_button.configure(text="Stopping…", state="disabled")
        else:
            self._record_button.configure(text="Saving…", state="disabled")

    def _on_record_clicked(self) -> None:
        if self._state == "idle":
            self._start_recording()
        elif self._state == "recording":
            self._stop_recording()

    def _start_recording(self) -> None:
        config = self._current_config()
        self._meter.reset()
        self._reported_errors.clear()
        try:
            self._inputs.configure(config)
        except DeviceError as exc:
            messagebox.showerror("Could not start recording", str(exc), parent=self)
            return
        session = RecordingSession(config, self._inputs.sources)
        try:
            session.start()
        except (OSError, RuntimeError) as exc:
            session.discard()
            messagebox.showerror("Could not start recording", str(exc), parent=self)
            return

        self._session = session
        self._sample_rate = config.sample_rate
        self._bit_depth = config.bit_depth
        self._output_format = config.output_format
        self._started_at = time.monotonic()
        self._state = "recording"
        self._sync_controls()
        self._update_record_button()
        sources = "system audio + microphone" if config.include_mic else "system audio"
        encoding = "MP3" if config.output_format == "mp3" else f"{config.bit_depth}-bit"
        self._set_status(f"Recording {sources} at {config.sample_rate / 1000:g} kHz, {encoding}.", SYSTEM)

    def _on_block(self, label: str, block: Any) -> None:
        self._accumulators[label].add(measure(block), len(block))
        self._rings[label].write(block)

    def _stop_recording(self) -> None:
        session = self._session
        self._state = "stopping"
        self._sync_controls()
        self._update_record_button()
        self._set_status("Stopping capture…")
        threading.Thread(target=self._stop_capture_worker, args=(session,), daemon=True).start()

    def _stop_capture_worker(self, session: RecordingSession) -> None:
        session.stop_capture()
        self._events.put(partial(self._ask_save_location, session))

    def _ask_save_location(self, session: RecordingSession) -> None:
        extension = self._output_format
        suggested = datetime.datetime.now().strftime(f"recording_%Y%m%d_%H%M%S.{extension}")
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save Recording As",
            initialfile=suggested,
            defaultextension=f".{extension}",
            filetypes=[(f"{extension.upper()} files", f"*.{extension}"), ("All files", "*.*")],
        )
        if path:
            self._state = "processing"
            self._sync_controls()
            self._update_record_button()
            self._set_status("Mixing and saving…")
            threading.Thread(target=self._finalize_worker, args=(session, Path(path)), daemon=True).start()
            return
        discard = messagebox.askyesno(
            "Discard recording?",
            f"No file was saved. Discard the recording?\n\nChoosing No keeps the captured audio in:\n{session.work_dir}",
            parent=self,
        )
        if discard:
            session.discard()
            self._finish("Recording discarded.")
        else:
            self._finish(f"Recording kept in {session.work_dir}", WARN)

    def _finalize_worker(self, session: RecordingSession, path: Path) -> None:
        try:
            result = session.finalize(path)
        except Exception as exc:
            self._events.put(partial(self._on_save_failed, session, exc))
            return
        self._events.put(partial(self._on_saved, result))

    def _on_saved(self, result: RecordingResult) -> None:
        if result.warnings:
            messagebox.showwarning("Saved with warnings", "\n".join(result.warnings), parent=self)
        seconds = result.frames / self._sample_rate
        self._finish(f"Saved {seconds:.1f} s to {result.output_path}")

    def _on_save_failed(self, session: RecordingSession, exc: Exception) -> None:
        messagebox.showerror(
            "Save failed",
            f"{exc}\n\nThe captured audio is still in:\n{session.work_dir}",
            parent=self,
        )
        self._finish(f"Save failed. Audio kept in {session.work_dir}", WARN)

    def _finish(self, message: str, color: str = MUTED) -> None:
        self._session = None
        self._state = "idle"
        self._show("timer", self._timer, "00:00:00")
        self._sync_controls()
        self._update_record_button()
        self._set_status(message, color)
        if self._quit_when_done:
            self.destroy()

    def destroy(self) -> None:
        self._inputs.close()
        super().destroy()

    def _on_close(self) -> None:
        if self._state == "idle":
            self.destroy()
            return
        self._quit_when_done = True
        if self._state == "recording":
            self._stop_recording()

    def _tick(self) -> None:
        while True:
            try:
                action = self._events.get_nowait()
            except queue.Empty:
                break
            action()
        now = time.monotonic()
        if self._state == "recording":
            elapsed = now - self._started_at
            self._show("timer", self._timer, _format_duration(elapsed))
            size = format_size(estimate_bytes(self._output_format, self._sample_rate, self._bit_depth, elapsed))
            self._show("size", self._size_label, f"≈ {size}")
        for message in capture_errors(self._inputs.sources):
            if message not in self._reported_errors:
                self._reported_errors.add(message)
                self._set_status(f"Warning: {message}", WARN)
        self._draw_meter(now)
        self._refresh_gain_readout()
        self.after(TICK_MS, self._tick)

    def _gain(self, label: str) -> float:
        return float(self._system_gain.get() if label == "system" else self._mic_gain.get())

    def _draw_meter(self, now: float) -> None:
        sources = self._inputs.sources
        active = tuple(label for label in LABELS if label in sources)
        levels = {label: self._accumulators[label].take() for label in LABELS}
        gains = {label: self._gain(label) for label in active}
        rate = SAMPLE_RATES[self._rate_switch.get()]
        self._meter.draw(now, active, levels, gains, self._rings, rate, self._preview_ceiling())

    def _preview_ceiling(self) -> float:
        """Auto-gain's saved mix is peak-limited below 0 dBFS, so the Levels preview is capped there too."""
        if not (self._auto_gain.get() or (self._session is not None and self._session.auto_gain_used)):
            return math.inf
        return MP3_LIMIT_DB if self._format_switch.get() == "MP3" else WAV_LIMIT_DB

    def _refresh_gain_readout(self) -> None:
        parts = []
        for label, name in (("system", "SYS"), ("mic", "MIC")):
            if label not in self._inputs.sources:
                continue
            gain = self._inputs.gain_db(label)
            parts.append(f"{name} --" if gain is None else f"{name} {gain:+.1f} dB")
        self._show("gain", self._gain_label, "   ".join(parts))


def run(icon_path: Path | None = None) -> None:
    RecorderApp(icon_path).mainloop()
