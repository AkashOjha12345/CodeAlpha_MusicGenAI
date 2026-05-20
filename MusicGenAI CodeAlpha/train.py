"""
train.py - Train the LSTM model for music generation.
Also includes a simple GAN trainer for adversarial music generation.
"""

import os
import pickle
import numpy as np

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, Dropout, LSTM, Input, LeakyReLU, BatchNormalization, Reshape, Flatten
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

SEQUENCE_LENGTH = 100
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# LSTM Model
# ─────────────────────────────────────────────

def build_lstm_model(n_vocab, seq_len=SEQUENCE_LENGTH, fast=False):
    units = 128 if fast else 512
    model = Sequential([
        LSTM(units, input_shape=(seq_len, 1), return_sequences=True),
        Dropout(0.3),
        LSTM(units),
        Dropout(0.3),
        Dense(128 if fast else 256),
        Dropout(0.3),
        Dense(n_vocab, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


def train_lstm(notes, epochs=50, batch_size=64, fast=False):
    pitchnames = sorted(set(notes))
    n_vocab = len(pitchnames)
    note_to_int = {n: i for i, n in enumerate(pitchnames)}

    network_input, network_output = [], []
    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq_in = notes[i: i + SEQUENCE_LENGTH]
        seq_out = notes[i + SEQUENCE_LENGTH]
        network_input.append([note_to_int[c] for c in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    X = np.reshape(network_input, (n_patterns, SEQUENCE_LENGTH, 1)) / float(n_vocab)
    y = to_categorical(network_output, num_classes=n_vocab)

    model = build_lstm_model(n_vocab, fast=fast)

    # Save vocabulary immediately so the web app knows the model is being trained
    with open(os.path.join(MODEL_DIR, "pitchnames.pkl"), "wb") as f:
        pickle.dump(pitchnames, f)
    print(f"Vocabulary saved ({n_vocab} pitches). Starting training…")

    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_DIR, "music_model.h5"),
        monitor="loss", verbose=1, save_best_only=True, mode="min",
    )
    early_stop = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)

    model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[checkpoint, early_stop])

    # Re-save vocabulary (already saved above, but keep consistent)
    with open(os.path.join(MODEL_DIR, "pitchnames.pkl"), "wb") as f:
        pickle.dump(pitchnames, f)

    print("LSTM training complete. Model saved to model/music_model.h5")
    return model


# ─────────────────────────────────────────────
# GAN Model
# ─────────────────────────────────────────────

LATENT_DIM = 100


def build_generator(latent_dim, seq_len, n_vocab):
    model = Sequential([
        Dense(256, input_dim=latent_dim),
        LeakyReLU(0.2),
        BatchNormalization(momentum=0.8),
        Dense(512),
        LeakyReLU(0.2),
        BatchNormalization(momentum=0.8),
        Dense(seq_len * n_vocab),
        Reshape((seq_len, n_vocab)),
    ], name="generator")
    return model


def build_discriminator(seq_len, n_vocab):
    model = Sequential([
        Flatten(input_shape=(seq_len, n_vocab)),
        Dense(512),
        LeakyReLU(0.2),
        Dropout(0.3),
        Dense(256),
        LeakyReLU(0.2),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ], name="discriminator")
    model.compile(loss="binary_crossentropy", optimizer=Adam(0.0002, 0.5), metrics=["accuracy"])
    return model


def train_gan(notes, epochs=200, batch_size=64):
    pitchnames = sorted(set(notes))
    n_vocab = len(pitchnames)
    note_to_int = {n: i for i, n in enumerate(pitchnames)}

    # Build one-hot sequences
    sequences = []
    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq = notes[i: i + SEQUENCE_LENGTH]
        one_hot = np.zeros((SEQUENCE_LENGTH, n_vocab))
        for j, n in enumerate(seq):
            one_hot[j, note_to_int[n]] = 1.0
        sequences.append(one_hot)
    X = np.array(sequences)

    discriminator = build_discriminator(SEQUENCE_LENGTH, n_vocab)
    generator = build_generator(LATENT_DIM, SEQUENCE_LENGTH, n_vocab)

    # Combined GAN
    z = Input(shape=(LATENT_DIM,))
    generated = generator(z)
    discriminator.trainable = False
    validity = discriminator(generated)
    combined = Model(z, validity)
    combined.compile(loss="binary_crossentropy", optimizer=Adam(0.0002, 0.5))

    real = np.ones((batch_size, 1))
    fake = np.zeros((batch_size, 1))

    for epoch in range(epochs):
        # Train discriminator
        idx = np.random.randint(0, X.shape[0], batch_size)
        real_seqs = X[idx]
        noise = np.random.normal(0, 1, (batch_size, LATENT_DIM))
        gen_seqs = generator.predict(noise, verbose=0)

        d_loss_real = discriminator.train_on_batch(real_seqs, real)
        d_loss_fake = discriminator.train_on_batch(gen_seqs, fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # Train generator
        noise = np.random.normal(0, 1, (batch_size, LATENT_DIM))
        g_loss = combined.train_on_batch(noise, real)

        if epoch % 50 == 0:
            print(f"[GAN] Epoch {epoch}/{epochs} | D loss: {d_loss[0]:.4f} | G loss: {g_loss:.4f}")

    generator.save(os.path.join(MODEL_DIR, "gan_generator.h5"))
    print("GAN training complete. Generator saved to model/gan_generator.h5")
    return generator


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch",  type=int, default=64)
    parser.add_argument("--fast",   action="store_true", help="Use smaller model (faster CPU training)")
    parser.add_argument("--no-gan", action="store_true", help="Skip GAN training")
    args = parser.parse_args()

    with open("notes.pkl", "rb") as f:
        notes = pickle.load(f)

    print(f"Loaded {len(notes)} notes. Vocabulary size: {len(set(notes))}")

    print("\n=== Training LSTM ===")
    train_lstm(notes, epochs=args.epochs, batch_size=args.batch, fast=args.fast)

    if not args.no_gan:
        print("\n=== Training GAN ===")
        train_gan(notes, epochs=200, batch_size=args.batch)
