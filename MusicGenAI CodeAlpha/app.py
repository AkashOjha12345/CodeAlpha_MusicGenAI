"""
app.py - Flask web interface for the AI Music Composer.

Routes:
  GET  /                  → Main UI
  POST /generate          → Generate music (LSTM or GAN)
  POST /continue          → Continue a melody from uploaded MIDI
  GET  /download/<file>   → Download generated MIDI or MP3
  GET  /piano_roll/<file> → Piano roll image for a generated file
  GET  /stream/<file>     → Stream audio (MIDI or MP3)
  GET  /status            → Model availability status
"""

import os
import uuid
import pickle
import threading
import time

from flask import (
    Flask, request, jsonify, send_file, render_template,
    send_from_directory,
)

from generate import generate_lstm, generate_gan, load_vocab
from midi_utils import midi_to_piano_roll_image, midi_to_mp3

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

OUTPUT_DIR = "generated_music"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# In-memory job tracker for real-time composer
jobs = {}  # job_id → {"status": ..., "file": ..., "error": ...}


@app.route("/")
def index():
    return render_template("index.html")


# ─────────────────────────────────────────────
# Model status
# ─────────────────────────────────────────────

@app.route("/status")
def status():
    lstm_ready = os.path.exists("model/music_model.h5") and os.path.exists("model/pitchnames.pkl")
    gan_ready = os.path.exists("model/gan_generator.h5") and os.path.exists("model/pitchnames.pkl")
    return jsonify({"lstm": lstm_ready, "gan": gan_ready})


# ─────────────────────────────────────────────
# Generate music (async job)
# ─────────────────────────────────────────────

@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    model_type = data.get("model", "lstm")
    num_notes = int(data.get("num_notes", 300))
    temperature = float(data.get("temperature", 1.0))
    tempo = int(data.get("tempo", 120))
    genre = data.get("genre", "general")
    convert_mp3 = data.get("convert_mp3", False)

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "running", "file": None, "mp3": None, "error": None, "genre": genre}

    def run():
        try:
            filename = f"{job_id}_{model_type}.mid"
            if model_type == "gan":
                path = generate_gan(num_notes=num_notes, filename=filename, tempo=tempo)
            else:
                path = generate_lstm(
                    num_notes=num_notes,
                    temperature=temperature,
                    filename=filename,
                    tempo=tempo,
                )
            jobs[job_id]["file"] = os.path.basename(path)

            if convert_mp3:
                try:
                    mp3_path = midi_to_mp3(path)
                    jobs[job_id]["mp3"] = os.path.basename(mp3_path)
                except Exception as e:
                    jobs[job_id]["mp3_error"] = str(e)

            jobs[job_id]["status"] = "done"
        except Exception as e:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(e)

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/job/<job_id>")
def job_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


# ─────────────────────────────────────────────
# Melody continuation
# ─────────────────────────────────────────────

@app.route("/continue", methods=["POST"])
def continue_melody():
    """Accept an uploaded MIDI file and continue it with the LSTM model."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename.endswith(".mid"):
        return jsonify({"error": "Only .mid files accepted"}), 400

    num_notes = int(request.form.get("num_notes", 200))
    temperature = float(request.form.get("temperature", 1.0))
    tempo = int(request.form.get("tempo", 120))

    # Save upload temporarily
    upload_path = os.path.join(OUTPUT_DIR, f"upload_{uuid.uuid4().hex[:6]}.mid")
    f.save(upload_path)

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "running", "file": None, "error": None, "genre": "continuation"}

    def run():
        try:
            from music21 import converter as m21conv, note as m21note, chord as m21chord

            score = m21conv.parse(upload_path)
            seed_notes = []
            for element in score.flat.notesAndRests:
                if isinstance(element, m21note.Note):
                    seed_notes.append(str(element.pitch))
                elif isinstance(element, m21chord.Chord):
                    seed_notes.append(".".join(str(n) for n in element.normalOrder))

            filename = f"{job_id}_continuation.mid"
            path = generate_lstm(
                num_notes=num_notes,
                temperature=temperature,
                seed_notes=seed_notes,
                filename=filename,
                tempo=tempo,
            )
            jobs[job_id]["file"] = os.path.basename(path)
            jobs[job_id]["status"] = "done"
        except Exception as e:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(e)
        finally:
            if os.path.exists(upload_path):
                os.remove(upload_path)

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


# ─────────────────────────────────────────────
# Piano roll
# ─────────────────────────────────────────────

@app.route("/piano_roll/<filename>")
def piano_roll(filename):
    genre = request.args.get("genre", "general")
    midi_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(midi_path):
        return jsonify({"error": "File not found"}), 404
    img_b64 = midi_to_piano_roll_image(midi_path, genre=genre)
    return jsonify({"image": img_b64})


# ─────────────────────────────────────────────
# Download / stream
# ─────────────────────────────────────────────

@app.route("/download/<filename>")
def download(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


@app.route("/stream/<filename>")
def stream_audio(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    mimetype = "audio/mpeg" if filename.endswith(".mp3") else "audio/midi"
    return send_file(path, mimetype=mimetype)


# ─────────────────────────────────────────────
# Real-time composer (SSE)
# ─────────────────────────────────────────────

@app.route("/realtime_stream/<job_id>")
def realtime_stream(job_id):
    """Server-Sent Events endpoint — pushes job progress to the browser."""
    from flask import Response

    def event_stream():
        while True:
            job = jobs.get(job_id)
            if not job:
                yield f"data: {{\"error\": \"Job not found\"}}\n\n"
                break
            import json
            yield f"data: {json.dumps(job)}\n\n"
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.5)

    return Response(event_stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
