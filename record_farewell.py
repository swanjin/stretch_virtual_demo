"""Record Mimi's goodbye line for the thank-you screen (data/tour_content.json "farewell_line")
into static/clips/farewell.wav, with the same model, voice and read-aloud instruction as record_clips.py.

    py -3.14 record_farewell.py
"""
import json, os, wave
import record_clips as R

R.load_env()
model = os.environ.get("REALTIME_MODEL", "gpt-realtime-2"); voice = os.environ.get("REALTIME_VOICE", "marin")
text = json.loads((R.HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))["farewell_line"].strip()
best = None
for attempt in range(3):
    pcm, said, tok = R.record(text, model, voice)
    exact = R.norm(said) == R.norm(text)
    if best is None or exact: best = (pcm, said, exact, tok)
    if exact: break
pcm, said, exact, tok = best
pcm, _gain = R.normalize(pcm)
with wave.open(str(R.OUT / "farewell.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
print(f"farewell.wav {len(pcm) / 48000:.1f} s  {'exact' if exact else 'WORDS DIFFER: ' + said}  audio tokens {tok}")
