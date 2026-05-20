"""
midi_utils.py - Utilities for MIDI to MP3 conversion and piano roll visualization.
"""

import os
import io
import base64
import subprocess
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba

from music21 import converter, note, chord


# ─────────────────────────────────────────────
# MIDI → MP3
# ─────────────────────────────────────────────

def midi_to_mp3(midi_path: str, output_path: str = None) -> str:
    """
    Convert a MIDI file to MP3.
    Tries FluidSynth first (best quality), falls back to timidity,
    then pydub as a last resort.
    Returns the path to the MP3 file.
    """
    if output_path is None:
        output_path = os.path.splitext(midi_path)[0] + ".mp3"

    # Try FluidSynth
    if _try_fluidsynth(midi_path, output_path):
        return output_path

    # Try timidity
    if _try_timidity(midi_path, output_path):
        return output_path

    # Try pydub (requires ffmpeg)
    if _try_pydub(midi_path, output_path):
        return output_path

    raise RuntimeError(
        "Could not convert MIDI to MP3. "
        "Install FluidSynth (fluidsynth + soundfont), timidity, or ffmpeg+pydub."
    )


def _try_fluidsynth(midi_path, mp3_path):
    try:
        wav_path = mp3_path.replace(".mp3", "_tmp.wav")
        # Look for a soundfont
        sf_candidates = [
            "/usr/share/sounds/sf2/FluidR3_GM.sf2",
            "/usr/share/soundfonts/FluidR3_GM.sf2",
            "C:/soundfonts/FluidR3_GM.sf2",
        ]
        sf = next((p for p in sf_candidates if os.path.exists(p)), None)
        if sf is None:
            return False

        result = subprocess.run(
            ["fluidsynth", "-ni", sf, midi_path, "-F", wav_path, "-r", "44100"],
            capture_output=True, timeout=60,
        )
        if result.returncode != 0 or not os.path.exists(wav_path):
            return False

        # Convert WAV → MP3 with ffmpeg
        result2 = subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-qscale:a", "2", mp3_path],
            capture_output=True, timeout=60,
        )
        os.remove(wav_path)
        return result2.returncode == 0 and os.path.exists(mp3_path)
    except Exception:
        return False


def _try_timidity(midi_path, mp3_path):
    try:
        result = subprocess.run(
            ["timidity", midi_path, "-Ow", "-o", "-"],
            capture_output=True, timeout=60,
        )
        if result.returncode != 0:
            return False
        # Pipe WAV bytes through ffmpeg
        proc = subprocess.run(
            ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-codec:a", "libmp3lame", mp3_path],
            input=result.stdout, capture_output=True, timeout=60,
        )
        return proc.returncode == 0 and os.path.exists(mp3_path)
    except Exception:
        return False


def _try_pydub(midi_path, mp3_path):
    try:
        from pydub import AudioSegment
        # pydub can't read MIDI directly; needs a WAV first via ffmpeg
        wav_path = mp3_path.replace(".mp3", "_tmp.wav")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", midi_path, wav_path],
            capture_output=True, timeout=60,
        )
        if result.returncode != 0 or not os.path.exists(wav_path):
            return False
        audio = AudioSegment.from_wav(wav_path)
        audio.export(mp3_path, format="mp3")
        os.remove(wav_path)
        return os.path.exists(mp3_path)
    except Exception:
        return False


# ─────────────────────────────────────────────
# Piano Roll Visualization
# ─────────────────────────────────────────────

# Genre → color mapping
GENRE_COLORS = {
    "classical": "#4e79a7",
    "jazz":      "#f28e2b",
    "pop":       "#e15759",
    "rock":      "#76b7b2",
    "general":   "#59a14f",
}


def midi_to_piano_roll_image(midi_path: str, genre: str = "general") -> str:
    """
    Parse a MIDI file and return a base64-encoded PNG of the piano roll.
    """
    color = GENRE_COLORS.get(genre.lower(), GENRE_COLORS["general"])

    try:
        score = converter.parse(midi_path)
    except Exception as e:
        return _error_image(str(e))

    events = []  # (pitch_midi, start_offset, duration)

    for element in score.flatten().notesAndRests:
        if isinstance(element, note.Note):
            events.append((element.pitch.midi, float(element.offset), float(element.duration.quarterLength)))
        elif isinstance(element, chord.Chord):
            for n in element.notes:
                events.append((n.pitch.midi, float(element.offset), float(element.duration.quarterLength)))

    if not events:
        return _error_image("No notes found in MIDI file.")

    pitches = [e[0] for e in events]
    min_pitch = max(0, min(pitches) - 2)
    max_pitch = min(127, max(pitches) + 2)
    max_time = max(e[1] + e[2] for e in events)

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    rgba = to_rgba(color, alpha=0.85)

    for pitch, start, dur in events:
        rect = mpatches.FancyBboxPatch(
            (start, pitch - 0.4), dur, 0.8,
            boxstyle="round,pad=0.05",
            linewidth=0,
            facecolor=rgba,
        )
        ax.add_patch(rect)

    # Grid lines for octaves
    for p in range(0, 128, 12):
        if min_pitch <= p <= max_pitch:
            ax.axhline(p, color="#ffffff22", linewidth=0.5, linestyle="--")

    ax.set_xlim(0, max_time)
    ax.set_ylim(min_pitch, max_pitch)
    ax.set_xlabel("Time (quarter notes)", color="white", fontsize=10)
    ax.set_ylabel("MIDI Pitch", color="white", fontsize=10)
    ax.set_title(f"Piano Roll — {genre.capitalize()}", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#ffffff33")

    # Add note name labels on y-axis
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    yticks = [p for p in range(int(min_pitch), int(max_pitch) + 1) if p % 12 == 0]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{note_names[p % 12]}{p // 12 - 1}" for p in yticks], color="white", fontsize=8)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _error_image(message: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.text(0.5, 0.5, f"Error: {message}", ha="center", va="center",
            color="red", fontsize=12, transform=ax.transAxes)
    ax.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
