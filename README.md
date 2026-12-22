# System Audio Recorder

A Windows desktop app that records system audio (what you hear) and optionally your microphone into one mixed WAV or MP3 file.

![System Audio Recorder](docs/screenshot.png)

## Features

- **System audio by default.** Records a playback device through WASAPI loopback. Choose any output device.
- **Optional microphone.** Enable "Include microphone" to mix in an input device, with its own gain and timing offset.
- **One mixed output.** Both sources are aligned, resampled to a common clock, mixed, and written as a single file.
- **File format:** WAV (default) or MP3 (192 kbps).
- **Sample rate:** 48 kHz (default) or 44.1 kHz.
- **Bit depth:** 16-bit or 24-bit PCM (WAV only).
- **Auto-gain (optional):** Normalizes the audio in real time toward -1 dBFS, whatever the playback volume. Gain is at most +40 dB, and signals below -55 dBFS are not boosted, so background noise stays quiet. Peaks are kept below -0.3 dBFS (WAV) or -1.0 dBFS (MP3). Latency is about 10 ms. The file is limited by a transparent limiter instead of the compressor chain.
- **Processing chain:** Without auto-gain, Gain, Compressor (-12 dB, 4:1), and Limiter (-0.5 dB, 50 ms release), applied to the mix.
- **Metadata:** Title, artist, album, comment, copyright, and software tags are written as a LIST-INFO chunk (WAV only).
- **Live meters** for each source from the moment the app opens, before you press Start. Three views: Levels (stereo peak and RMS bars with peak hold, clip indicator, and level history), Waveform, and Spectrum.
- **Live size estimate:** The LIVE card shows the approximate file size while recording, based on the format, sample rate, bit depth, or MP3 bitrate. Idle, the output row shows the size per minute.

## Requirements

- Windows 10 or 11
- Python 3.12 or newer
- A playback device that supports WASAPI loopback (standard on Windows)

## Install

```
pip install -r requirements.txt
```

For tests, also install `requirements-dev.txt`.

## Run the GUI

```
python system_audio_recorder.py
```

1. Pick the system playback device and gain. Optionally enable the microphone and pick its device, gain, and timing offset.
2. Choose the file format (WAV or MP3), the sample rate (48 kHz or 44.1 kHz), and for WAV the bit depth (16-bit or 24-bit). Optionally turn on **Auto-gain** in the Processing section.
3. Press **Start recording**. Devices, sample rate, and format are locked while recording. Gains, the timing offset, and Auto-gain remain adjustable.
4. Press **Stop recording**. A save dialog opens. Gains are applied when the file is written.

## Command line

```
python -m sar list-devices
python -m sar record -o out.wav
python -m sar record --mic --mic-gain-db 3 --mic-offset-ms 0 --sample-rate 44100 --bit-depth 24 -o out.wav
python -m sar record --auto-gain -o out.wav
python -m sar record --duration 60 -o out.wav
```

Recording stops on Enter, Ctrl+C, or after `--duration` seconds.

## Tests

```
python -m pytest
```

The test suite does not need audio hardware. Capture is tested with fake devices.

## Build an executable (optional)

```
pip install pyinstaller
build_exe.bat
```

`build_exe.bat` runs PyInstaller on `SystemAudioRecorder.spec`, which produces a single file: `dist\SystemAudioRecorder.exe`.

## Troubleshooting

- **No devices listed:** Check that Windows sees the device under Sound settings, then press **Refresh devices** in the app.
- **Silent recording:** Make sure audio is playing through the selected output device, that the Windows volume mixer has not muted the app, and that the gain is not set too low.
- **Quiet recording with Auto-gain:** Auto-gain does not boost signals below -55 dBFS, so very quiet playback stays quiet. Raise the playback volume.
- **Microphone missing:** The mic list is empty when no capture device is present. Enable the microphone in Windows sound settings first.

## License and Credits

This project is released under the MIT License, granting permission to any person obtaining a copy of this software to use, copy, modify, merge, publish, distribute, sublicense, and sell copies of the software without restriction. The software is provided "as is" without warranty of any kind, express or implied.

The application was created by Matthias Piplak with AI assistance.

## License

GPL-3.0, see [LICENSE](LICENSE). The application bundles [pedalboard](https://github.com/spotify/pedalboard), which is licensed under GPL-3.0.
