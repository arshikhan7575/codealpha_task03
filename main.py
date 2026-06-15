"""
============================================================
  AI Music Generation using LSTM (Deep Learning)
  Tools: music21, TensorFlow/Keras, numpy
============================================================
  Pipeline:
    1. Load & parse MIDI files with music21
    2. Preprocess note sequences
    3. Build & train LSTM model
    4. Generate new music sequences
    5. Convert output to MIDI file
============================================================
"""

import os
import glob
import pickle
import numpy as np
import random
import time

from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
MIDI_DIR       = "midi_dataset/"        # Folder containing your MIDI files
OUTPUT_DIR     = "outputs/"             # Where generated MIDI files will be saved
MODEL_PATH     = "models/music_model.h5"
NOTES_PATH     = "models/notes.pkl"

SEQUENCE_LEN   = 100                    # How many notes to look back
EPOCHS         = 100
BATCH_SIZE     = 64
LSTM_UNITS     = 512
DROPOUT_RATE   = 0.3
LEARNING_RATE  = 0.001
GENERATE_LEN   = 500                    # Notes to generate
TEMPERATURE    = 1.0                    # Creativity: <1 = conservative, >1 = creative

os.makedirs("models", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  STEP 1: LOAD & PARSE MIDI FILES
# ─────────────────────────────────────────────
def load_midi_notes(midi_dir: str) -> list:
    """
    Parse all MIDI files in the given directory.
    Extracts individual notes and chords as strings.
    Returns a flat list of note/chord tokens.
    """
    all_notes = []
    midi_files = glob.glob(os.path.join(midi_dir, "**/*.mid"), recursive=True) + \
                 glob.glob(os.path.join(midi_dir, "**/*.midi"), recursive=True)

    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found in '{midi_dir}'.\n"
            "Download a dataset e.g. from https://www.midiworld.com or "
            "https://www.kaggle.com/datasets/soumikrakshit/classical-music-midi"
        )

    print(f"Found {len(midi_files)} MIDI file(s). Parsing...")

    for file_path in midi_files:
        try:
            midi = converter.parse(file_path)
            print(f"  Parsing: {os.path.basename(file_path)}")

            # Try to separate parts by instrument
            try:
                parts = instrument.partitionByInstrument(midi)
                notes_to_parse = parts.parts[0].recurse()
            except Exception:
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    # Single note → store as pitch string e.g. "C4"
                    all_notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    # Chord → store as dot-separated MIDI numbers e.g. "60.64.67"
                    all_notes.append(".".join(str(n) for n in element.normalOrder))

        except Exception as e:
            print(f"  Skipping {file_path}: {e}")

    print(f"\nTotal notes/chords extracted: {len(all_notes)}")
    return all_notes


# ─────────────────────────────────────────────
#  STEP 2: PREPROCESS DATA
# ─────────────────────────────────────────────
def preprocess(notes: list, sequence_len: int):
    """
    Converts raw note list into:
      - Integer-encoded input sequences  (X)
      - One-hot-encoded target vectors   (y)
      - Vocabulary mappings
    """
    unique_notes = sorted(set(notes))
    n_vocab = len(unique_notes)
    print(f"Vocabulary size (unique notes/chords): {n_vocab}")

    # Create lookup tables
    note_to_int = {note: idx for idx, note in enumerate(unique_notes)}
    int_to_note = {idx: note for idx, note in enumerate(unique_notes)}

    # Build input → output pairs
    X, y = [], []
    for i in range(len(notes) - sequence_len):
        seq_in  = notes[i: i + sequence_len]
        seq_out = notes[i + sequence_len]
        X.append([note_to_int[n] for n in seq_in])
        y.append(note_to_int[seq_out])

    n_patterns = len(X)
    print(f"Training patterns: {n_patterns}")

    # Reshape & normalize for LSTM
    X = np.reshape(X, (n_patterns, sequence_len, 1))
    X = X / float(n_vocab)                          # Normalize to [0, 1]
    y = to_categorical(y, num_classes=n_vocab)       # One-hot encode targets

    return X, y, note_to_int, int_to_note, n_vocab


# ─────────────────────────────────────────────
#  STEP 3: BUILD LSTM MODEL
# ─────────────────────────────────────────────
def build_model(sequence_len: int, n_vocab: int) -> Sequential:
    """
    Deep LSTM network:
      LSTM → BatchNorm → Dropout →
      LSTM → BatchNorm → Dropout →
      Dense → Dropout → Dense(softmax)
    """
    model = Sequential([
        # Layer 1: LSTM (return sequences for stacking)
        LSTM(LSTM_UNITS,
             input_shape=(sequence_len, 1),
             return_sequences=True),
        BatchNormalization(),
        Dropout(DROPOUT_RATE),

        # Layer 2: LSTM
        LSTM(LSTM_UNITS, return_sequences=True),
        BatchNormalization(),
        Dropout(DROPOUT_RATE),

        # Layer 3: LSTM (final)
        LSTM(LSTM_UNITS // 2),
        BatchNormalization(),
        Dropout(DROPOUT_RATE),

        # Dense layers
        Dense(256),
        Activation("relu"),
        Dropout(0.3),

        # Output layer — probability over entire vocabulary
        Dense(n_vocab),
        Activation("softmax"),
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=LEARNING_RATE),
        metrics=["accuracy"]
    )

    model.summary()
    return model


# ─────────────────────────────────────────────
#  STEP 4: TRAIN THE MODEL
# ─────────────────────────────────────────────
def train(model: Sequential, X: np.ndarray, y: np.ndarray):
    """
    Train with:
      - ModelCheckpoint   → save best weights
      - EarlyStopping     → prevent overfitting
      - ReduceLROnPlateau → adaptive learning rate
    """
    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="loss",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    print("\nStarting training...")
    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True
    )
    return model, history


# ─────────────────────────────────────────────
#  STEP 5: GENERATE MUSIC SEQUENCES
# ─────────────────────────────────────────────
def sample_with_temperature(predictions: np.ndarray, temperature: float) -> int:
    """
    Sample an index from predictions using temperature scaling.
    Low temperature  → more deterministic (safe choices)
    High temperature → more random (creative choices)
    """
    predictions = np.asarray(predictions).astype("float64")
    predictions = np.log(predictions + 1e-8) / temperature
    exp_preds = np.exp(predictions)
    predictions = exp_preds / np.sum(exp_preds)
    return np.argmax(np.random.multinomial(1, predictions, 1))


def generate_notes(
    model,
    notes: list,
    note_to_int: dict,
    int_to_note: dict,
    n_vocab: int,
    generate_len: int = GENERATE_LEN,
    temperature: float = TEMPERATURE
) -> list:
    """
    Generate a sequence of notes using the trained model.
    Picks a random seed from the training data and iterates.
    """
    start_idx = random.randint(0, len(notes) - SEQUENCE_LEN - 1)
    seed_seq  = notes[start_idx: start_idx + SEQUENCE_LEN]
    pattern   = [note_to_int[n] for n in seed_seq]
    output    = []

    print(f"\nGenerating {generate_len} notes (temperature={temperature})...")

    for i in range(generate_len):
        input_seq = np.reshape(pattern, (1, len(pattern), 1))
        input_seq = input_seq / float(n_vocab)

        prediction = model.predict(input_seq, verbose=0)[0]
        idx = sample_with_temperature(prediction, temperature)

        output.append(int_to_note[idx])
        pattern.append(idx)
        pattern = pattern[1:]

        if (i + 1) % 100 == 0:
            print(f"  Generated {i + 1}/{generate_len} notes...")

    return output


# ─────────────────────────────────────────────
#  STEP 6: CONVERT TO MIDI & SAVE
# ─────────────────────────────────────────────
def notes_to_midi(generated_notes: list, output_path: str):
    """
    Convert generated note/chord tokens back to a playable MIDI file.
    """
    offset   = 0
    elements = []

    for token in generated_notes:
        if "." in token:
            # Chord
            midi_numbers = [int(n) for n in token.split(".")]
            chord_notes  = [note.Note(midi=m) for m in midi_numbers]
            for cn in chord_notes:
                cn.storedInstrument = instrument.Piano()
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            elements.append(new_chord)
        else:
            # Single note
            try:
                # Check if it's a MIDI number (integer string)
                if token.lstrip('-').isdigit():
                    new_note = note.Note(midi=int(token))
                else:
                    new_note = note.Note(token)
            except Exception:
                continue  # skip bad tokens
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            elements.append(new_note)

        offset += 0.5   # Advance by a half-beat each step

    midi_stream = stream.Stream(elements)
    midi_stream.insert(0, instrument.Piano())

    print(f"\nSaving MIDI to: {output_path}")
    midi_stream.write("midi", fp=output_path)
    print("Done!")


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────
def main(mode: str = "train"):
    if mode == "train":
        notes = load_midi_notes(MIDI_DIR)
        with open(NOTES_PATH, "wb") as f:
            pickle.dump(notes, f)
        X, y, note_to_int, int_to_note, n_vocab = preprocess(notes, SEQUENCE_LEN)
        model = build_model(SEQUENCE_LEN, n_vocab)
        model, history = train(model, X, y)

    elif mode == "generate":
        print("Loading saved model and notes...")
        model = load_model(MODEL_PATH)
        with open(NOTES_PATH, "rb") as f:
            notes = pickle.load(f)
        unique_notes = sorted(set(notes))
        n_vocab      = len(unique_notes)
        note_to_int  = {n: i for i, n in enumerate(unique_notes)}
        int_to_note  = {i: n for i, n in enumerate(unique_notes)}

    else:
        raise ValueError("mode must be 'train' or 'generate'")

    generated = generate_notes(
        model, notes, note_to_int, int_to_note, n_vocab,
        generate_len=GENERATE_LEN,
        temperature=TEMPERATURE
    )

    output_file = os.path.join(OUTPUT_DIR, f"generated_music_{int(time.time())}.mid")
    notes_to_midi(generated, output_file)

    print(f"\n✅ Music generated → {output_file}")
    print("Open with GarageBand, VLC, MuseScore, or any MIDI player.")

# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AI Music Generator (LSTM)")
    parser.add_argument(
        "--mode",
        choices=["train", "generate"],
        default="train",
        help="'train' to train from scratch, 'generate' to use saved model"
    )
    args = parser.parse_args()
    main(mode=args.mode)
