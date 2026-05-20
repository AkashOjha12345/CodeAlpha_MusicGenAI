# 🎵 AI Music Composer

A full-stack AI music generation system with a web interface, supporting LSTM and GAN models, piano roll visualization, genre selection, melody continuation, MIDI-to-MP3 conversion, and real-time generation feedback.

---

## Features

| Feature | Description |
|---|---|
| **Genre Selection** | Classical, Jazz, Pop, Rock, General — organize MIDI datasets by subfolder |
| **LSTM Generation** | Sequence-to-sequence LSTM with temperature-controlled creativity |
| **GAN Generation** | Adversarial generator for more varied, unpredictable compositions |
| **Melody Continuation** | Upload your own MIDI and let the AI continue it |
| **Piano Roll Visualization** | Color-coded piano roll rendered per genre |
| **MIDI → MP3** | Automatic conversion via FluidSynth, timidity, or ffmpeg |
| **Real-time Composer** | Server-Sent Events stream shows live generation progress |
| **Web Interface** | Clean dark-mode Flask UI with audio player and download buttons |

---

## Project Structure

```
├── app.py              # Flask web server
├── preprocess.py       # MIDI parsing → notes.pkl
├── train.py            # LSTM + GAN training
├── generate.py         # Music generation (LSTM / GAN)
├── midi_utils.py       # Piano roll visualization + MIDI→MP3
├── requirements.txt
├── templates/
│   └── index.html      # Single-page web UI
├── dataset/
│   └── midi_songs/
│       ├── classical/  # ← put classical MIDIs here
│       ├── jazz/
│       ├── pop/
│       ├── rock/
│       └── *.mid       # or flat (tagged as 'general')
├── model/              # Saved models go here
└── generated_music/    # Output MIDIs and MP3s
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For MP3 conversion (optional), install one of:
- **FluidSynth** + a GM soundfont (best quality)
- **timidity** + ffmpeg
- **ffmpeg** alone (pydub fallback)

### 2. Add MIDI files

Drop `.mid` files into `dataset/midi_songs/` or into genre subfolders:

```
dataset/midi_songs/classical/beethoven.mid
dataset/midi_songs/jazz/coltrane.mid
```

### 3. Preprocess

```bash
python preprocess.py
```

### 4. Train

```bash
python train.py
```

This trains both the LSTM and GAN models. Models are saved to `model/`.

### 5. Launch the web app

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

---

## CLI Usage

Generate directly from the command line:

```bash
# LSTM generation
python generate.py --model lstm --notes 400 --temperature 0.8 --tempo 130

# GAN generation
python generate.py --model gan --notes 300 --tempo 100
```

---

## MP3 Conversion Notes

The converter tries three methods in order:

1. **FluidSynth** — requires `fluidsynth` binary and a `.sf2` soundfont file
2. **timidity** — requires `timidity` binary and `ffmpeg`
3. **pydub + ffmpeg** — requires `ffmpeg` on PATH

If none are available, MIDI files are still generated and playable in most browsers.

---

## Temperature Guide

| Value | Effect |
|---|---|
| 0.2–0.5 | Conservative, repetitive, safe |
| 0.8–1.2 | Balanced creativity (recommended) |
| 1.5–2.0 | Experimental, chaotic |
