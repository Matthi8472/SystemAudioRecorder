# SystemAudioRecorder

## Architecture
- `sar/` is the new recording core and CLI (`python -m sar`). It records system loopback, optionally the microphone, and mixes them offline.
- `sar/capture.py`: `CaptureSource` holds one device open on a daemon thread (200 ms device buffer, 20 ms reads), runs each read through its `AutoGain` and passes it to `on_block` for metering. It writes a 16-bit track WAV only between `record_to` and `stop_recording`, and keeps a timeline of (frames, perf_counter) per written block.
- `sar/autogain.py`: `AutoGain` normalizes toward a target peak (5 ms hops, envelope, silence gate) with a limiter that never exceeds the ceiling; it delays audio by about 10 ms, also when disabled.
- `sar/scope.py`: `Ring` buffer, `spectrum` and `waveform` helpers. `sar/meterview.py`: `MeterCanvas` draws the Levels, Waveform and Spectrum views; `LevelAccumulator` collects block levels between frames.
- `sar/estimate.py`: `estimate_bytes` and `format_size` for the live file size.
- `sar/monitor.py`: `LiveInputs` opens the system and mic devices and keeps them open for metering. `configure` reopens only what changed (device id, missing or failed source, sample rate); `close` releases all. `resolve_devices` maps the config to devices. `set_auto_gain` and `gain_db` control and read the per-source auto-gain.
- `sar/mp3.py`: `Mp3Writer` encodes through pedalboard's LAME-based `AudioFile` at `MP3_QUALITY` (192k).
- `sar/timing.py`: `fit_clock` fits the real sample rate and start time of each track from its timeline (drift measurement).
- `sar/align.py`: `aligned_blocks` resamples a track with soxr at its measured rate and prepends silence for its start offset.
- `sar/mix.py`: `FrameReader` re-chunks blocks, `mix_readers` sums tracks with gains, `make_effects_chain` is the Gain/Compressor/Limiter chain from the legacy app.
- `sar/session.py`: `RecordingSession(config, sources)` (`start` begins writing each already-open source to a track, `stop_capture`, `finalize(path)`, `discard`) and `finalize` (pure function over track specs; applies per-track gain and mic offset, writes one mixed WAV or MP3 (when auto-gain was used, a transparent limiter replaces the compressor chain), appends LIST-INFO tags to WAV only).
- `sar/levels.py`: per-block RMS/peak measurement for the GUI meters.
- `sar/gui.py`: customtkinter GUI. `LiveInputs` posts blocks through `on_block`, and `_tick` redraws every 16 ms on the Tk thread. Start recording reuses the open sources.
- `sar/devices.py`, `sar/config.py`, `sar/wavio.py`: device lookup, validated config (`RecordingConfig` has no output path; `output_format` is `wav` or `mp3`; `auto_gain` defaults to off), WAV I/O (16/24-bit, LIST-INFO tags).
- `system_audio_recorder.py` is a launcher that calls `sar.gui.run`. `audio_recorder.py`, `audio_processor.py`, `ui_components.py` are legacy and unused; deletion is pending user approval.

## Run
- `pip install -r requirements.txt` (`requirements-dev.txt` adds pytest)
- `python system_audio_recorder.py` (GUI)
- `build_exe.bat` builds the one-file `dist\SystemAudioRecorder.exe` from `SystemAudioRecorder.spec` (needs `pip install pyinstaller`).
- `python -m sar list-devices`
- `python -m sar record` (system only, Enter or Ctrl+C to stop)
- `python -m sar record --mic [--mic-device NAME] [--mic-gain-db X] [--mic-offset-ms X] [--sample-rate 44100] [--bit-depth 24] [--auto-gain] [--duration S] -o out.wav`

## Test
- `python -m pytest` runs hardware-free tests (timing, resampling, mixing, WAV I/O and tags, levels, devices, capture with fake devices, live monitor lifecycle, session alignment, WAV and MP3 output with a tone round trip, CLI, auto-gain, size estimate, scope).
- Hardware checks, including audio quality with auto-gain, are manual.

## Key decisions
- Default sample rate is 48 kHz; the GUI also offers 44.1 kHz. WAV output is 16-bit or 24-bit. Default format is WAV; the GUI can select MP3, which ignores bit depth.
- MP3 uses pedalboard's bundled LAME encoder at 192 kbps, so no new dependency. 192 kbps is a judgment call, not checked against an external source. MP3 has no tags and its encoder padding is not trimmed.
- Devices are opened once by `LiveInputs` and reused for recording, so Start does not reopen them. The CLI opens its own sources for each run and writes WAV only.
- The GUI window is sized to its content at startup, and that height is also the minimum. CTk scales `geometry` and `minsize` values itself, so the requested pixel height is divided by the window scaling factor.
- Known limitation: a Windows default-device change is picked up at the next configure (refresh, rate change, or Start).
- Auto-gain is a real-time envelope follower in `sar/autogain.py` (target -1 dBFS, ceiling -0.3 dBFS WAV / -1.0 dBFS MP3, max +40 dB, gate -55 dBFS). pyloudnorm measures the whole signal at once, so it was not adopted.
- The app saves no settings, so the output format is not remembered between runs.
- One mixed output file. Track WAVs are temporary and removed after finalize.
- Tracks are recorded separately and aligned at stop, so each source keeps its own clock. The clock fit uses host arrival times, so a constant offset between devices is not measured; the mic timing offset (`--mic-offset-ms`, GUI slider) tunes it by hand.
- Resampling uses soxr with the measured rate, so drift is corrected over the whole recording.
- Effects chain on the mix without auto-gain: Gain, Compressor (-12 dB, 4:1), Limiter (-0.5 dB, 50 ms). With auto-gain: peak limiter only. Per-source gains are applied at finalize.
- System loopback is the default; mic is opt-in.
- Removed from the legacy app: pause, 8-bit, Auto Level (the current auto-gain is a separate implementation), crash recovery.
- No sounddevice: it has no high-level WASAPI loopback. PyAudioWPatch was not adopted.
- Known facts: soundcard on Windows records garbage when a single channel is requested, so both sources are requested as stereo.
- Known limitation: stopping does not flush the auto-gain delay, so the last 10 ms or so of each track is not written.
