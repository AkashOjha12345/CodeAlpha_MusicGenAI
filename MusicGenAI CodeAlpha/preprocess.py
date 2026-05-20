"""
preprocess.py - Parse MIDI files and extract notes/chords for training.
Supports genre tagging via subfolder structure:
  dataset/midi_songs/<genre>/*.mid
  dataset/midi_songs/*.mid  (tagged as 'general')
"""

import glob
import os
import pickle

from music21 import converter, instrument, note, chord


def parse_midi_files(dataset_path="dataset/midi_songs"):
    """Parse all MIDI files and return notes list and genre mapping."""
    notes = []
    genre_map = {}  # index -> genre

    patterns = glob.glob(os.path.join(dataset_path, "**/*.mid"), recursive=True)
    patterns += glob.glob(os.path.join(dataset_path, "*.mid"))
    patterns = list(set(patterns))

    if not patterns:
        print(f"No MIDI files found in {dataset_path}")
        return notes, genre_map

    for file in patterns:
        # Determine genre from subfolder name
        rel = os.path.relpath(file, dataset_path)
        parts = rel.split(os.sep)
        genre = parts[0] if len(parts) > 1 else "general"

        midi = converter.parse(file)
        print(f"Parsing [{genre}]: {file}")

        notes_to_parse = None
        try:
            parts_by_instrument = instrument.partitionByInstrument(midi)
            if parts_by_instrument:
                notes_to_parse = parts_by_instrument.parts[0].recurse()
            else:
                notes_to_parse = midi.flatten().notes
        except Exception:
            notes_to_parse = midi.flatten().notes

        for element in notes_to_parse:
            idx = len(notes)
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
                genre_map[idx] = genre
            elif isinstance(element, chord.Chord):
                notes.append(".".join(str(n) for n in element.normalOrder))
                genre_map[idx] = genre

    print(f"Total notes extracted: {len(notes)}")
    return notes, genre_map


if __name__ == "__main__":
    notes, genre_map = parse_midi_files()

    with open("notes.pkl", "wb") as f:
        pickle.dump(notes, f)

    with open("genre_map.pkl", "wb") as f:
        pickle.dump(genre_map, f)

    print("Saved notes.pkl and genre_map.pkl")
