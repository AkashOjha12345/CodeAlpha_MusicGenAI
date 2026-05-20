"""
generate.py - Generate music using LSTM or GAN model.
Supports genre filtering, melody continuation, and temperature sampling.
"""

import os
import pickle
import numpy as np

from music21 import instrument, note, chord, stream
from tensorflow.keras.models import load_model

SEQUENCE_LENGTH = 100
MODEL_DIR = "model"
OUTPUT_DIR = "generated_music"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LATENT_DIM = 100  # must match train.py


def load_vocab():
    path = os.path.join(MODEL_DIR, "pitchnames.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError("pitchnames.pkl not found. Run train.py first.")
    with open(path, "rb") as f:
        pitchnames = pickle.load(f)
    note_to_int = {n: i for i, n in enumerate(pitchnames)}
    int_to_note = {i: n for i, n in enumerate(pitchnames)}
    return pitchnames, note_to_int, int_to_note


def sample_with_temperature(predictions, temperature=1.0):
    """Sample an index from a probability array using temperature."""
    predictions = np.asarray(predictions).astype("float64")
    predictions = np.log(predictions + 1e-8) / temperature
    exp_preds = np.exp(predictions)
    predictions = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(predictions), p=predictions)


def notes_to_midi(prediction_output, filename="output.mid", tempo=120):
    """Convert a list of note/chord strings to a MIDI file."""
    offset = 0
    output_notes = []
    step = 60.0 / tempo  # quarter note duration in seconds → music21 offset units

    for pattern in prediction_output:
        if "." in pattern or pattern.isdigit():
            # Chord
            notes_in_chord = pattern.split(".")
            chord_notes = []
            for current_note in notes_in_chord:
                try:
                    new_note = note.Note(int(current_note))
                    new_note.storedInstrument = instrument.Piano()
                    chord_notes.append(new_note)
                except Exception:
                    pass
            if chord_notes:
                new_chord = chord.Chord(chord_notes)
                new_chord.offset = offset
                output_notes.append(new_chord)
        else:
            try:
                new_note = note.Note(pattern)
                new_note.offset = offset
                new_note.storedInstrument = instrument.Piano()
                output_notes.append(new_note)
            except Exception:
                pass
        offset += step

    midi_stream = stream.Stream(output_notes)
    out_path = os.path.join(OUTPUT_DIR, filename)
    midi_stream.write("midi", fp=out_path)
    return out_path


# ─────────────────────────────────────────────
# LSTM Generation
# ─────────────────────────────────────────────

def generate_lstm(
    num_notes=500,
    temperature=1.0,
    seed_notes=None,
    filename="output_lstm.mid",
    tempo=120,
):
    """Generate music using the trained LSTM model."""
    pitchnames, note_to_int, int_to_note = load_vocab()
    n_vocab = len(pitchnames)

    model_path = os.path.join(MODEL_DIR, "music_model.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError("music_model.h5 not found. Run train.py first.")
    model = load_model(model_path)

    # Build seed pattern
    if seed_notes:
        # Melody continuation: use provided seed
        pattern = [note_to_int.get(n, 0) for n in seed_notes[-SEQUENCE_LENGTH:]]
        # Pad if shorter than sequence length
        while len(pattern) < SEQUENCE_LENGTH:
            pattern = [0] + pattern
    else:
        # Random seed from vocabulary
        pattern = [np.random.randint(0, n_vocab) for _ in range(SEQUENCE_LENGTH)]

    prediction_output = []

    for _ in range(num_notes):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
        prediction = model.predict(prediction_input, verbose=0)[0]
        index = sample_with_temperature(prediction, temperature)
        result = int_to_note[index]
        prediction_output.append(result)
        pattern.append(index)
        pattern = pattern[1:]

    return notes_to_midi(prediction_output, filename=filename, tempo=tempo)


# ─────────────────────────────────────────────
# GAN Generation
# ─────────────────────────────────────────────

def generate_gan(num_notes=500, filename="output_gan.mid", tempo=120):
    """Generate music using the trained GAN generator."""
    pitchnames, _, int_to_note = load_vocab()
    n_vocab = len(pitchnames)

    gen_path = os.path.join(MODEL_DIR, "gan_generator.h5")
    if not os.path.exists(gen_path):
        raise FileNotFoundError("gan_generator.h5 not found. Run train.py first.")
    generator = load_model(gen_path)

    prediction_output = []
    generated_sequences = 0

    while len(prediction_output) < num_notes:
        noise = np.random.normal(0, 1, (1, LATENT_DIM))
        gen_seq = generator.predict(noise, verbose=0)[0]  # shape: (seq_len, n_vocab)

        for step in gen_seq:
            index = np.argmax(step)
            prediction_output.append(int_to_note[index])
            if len(prediction_output) >= num_notes:
                break
        generated_sequences += 1

    return notes_to_midi(prediction_output, filename=filename, tempo=tempo)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate music")
    parser.add_argument("--model", choices=["lstm", "gan"], default="lstm")
    parser.add_argument("--notes", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--tempo", type=int, default=120)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.model == "lstm":
        fname = args.output or "output_lstm.mid"
        path = generate_lstm(
            num_notes=args.notes,
            temperature=args.temperature,
            filename=fname,
            tempo=args.tempo,
        )
    else:
        fname = args.output or "output_gan.mid"
        path = generate_gan(num_notes=args.notes, filename=fname, tempo=args.tempo)

    print(f"Generated: {path}")
