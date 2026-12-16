"""Record the fixed A / B description of every stop once, in Mimi's realtime voice.

    py -3.14 record_clips.py            record what is missing or out of date
    py -3.14 record_clips.py --all      record everything again
    py -3.14 record_clips.py kitchen    only this stop (missing or out of date)
    py -3.14 record_clips.py --check    list the state of every clip; nothing is recorded
    py -3.14 record_clips.py --normalize   set every clip in static/clips to the same loudness; nothing is recorded

Output: static/clips/<stop>_<a|b>.wav (24 kHz mono) and static/clips/manifest.json, which stores the text each
clip was recorded from. The app plays a clip only when that text is still the stop's script in
data/tour_content.json, so after a script is edited the old clip is not used (the model reads the line live
again) until this is run again.

Uses the OpenAI realtime API (one spoken reply per clip): same model, voice and read-aloud instruction as the
tour. Needs the websocket-client package and OPENAI_API_KEY in .env.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "static" / "clips"
MANIFEST = OUT / "manifest.json"
READ = ("Your whole reply is the line below, read aloud exactly as written, word for word. "
        "Start with its first word and stop after its last word. Do NOT use a preamble: say nothing "
        "before the line and nothing after it. Do not react to what the visitor just said (the line "
        "already does that), and do not comment on what you are about to do.\n\nLINE:\n")


def load_env():
    f = HERE / ".env"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


# Loudness. The clips were recorded with gpt-realtime-2 and the tour speaks live with gpt-realtime-2.1-mini, which
# is louder: three lines read by each model on 2026-12-15 gave a voiced level of -22.7 dBFS (mini) against -25.1
# (gpt-realtime-2), and the 21 clips were at -22.1 to -26.2. Every clip is therefore brought to TARGET_DB, the level
# of the live voice, by one gain for the whole clip (no compression). The gain stops where the peak reaches PEAK_DB.
TARGET_DB, PEAK_DB = -22.5, -1.0


def level(pcm):
    """(peak dBFS, voiced level dBFS) of 16-bit mono PCM. Voiced level = mean RMS of the 20 ms frames above -40 dBFS."""
    import array, math
    a = array.array("h", bytes(pcm))
    if not a:
        return -120.0, -120.0
    pk = max(1, max(abs(x) for x in a)) / 32768
    r = [math.sqrt(sum(x * x for x in a[i:i + 480]) / 480) / 32768 for i in range(0, max(1, len(a) - 480), 480)]
    v = [x for x in r if x > 0.01] or [1e-6]
    return 20 * math.log10(pk), 20 * math.log10(sum(v) / len(v))


def normalize(pcm):
    """The same audio at TARGET_DB (or as close as PEAK_DB allows). Returns (pcm bytes, gain in dB)."""
    import array
    pk, rms = level(pcm)
    gain = min(TARGET_DB - rms, PEAK_DB - pk)
    k = 10 ** (gain / 20)
    a = array.array("h", bytes(pcm))
    return array.array("h", [max(-32768, min(32767, round(x * k))) for x in a]).tobytes(), gain


def normalize_files():
    for f in sorted(OUT.glob("*.wav")):
        with wave.open(str(f), "rb") as w:
            params, pcm = w.getparams(), w.readframes(w.getnframes())
        before = level(pcm)
        out, gain = normalize(pcm)
        after = level(out)
        if abs(gain) >= 0.05:
            with wave.open(str(f), "wb") as w:
                w.setparams(params); w.writeframes(out)
        print(f"{f.name:20} {before[1]:6.1f} -> {after[1]:6.1f} dBFS  (gain {gain:+.1f} dB, peak {after[0]:.1f})")


def norm(t):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in t).split())


def record(text, model, voice):
    """One read. Returns (pcm bytes, transcript, output audio tokens)."""
    import websocket
    ws = websocket.create_connection(f"wss://api.openai.com/v1/realtime?model={model}",
                                     header=["Authorization: Bearer " + os.environ["OPENAI_API_KEY"]], timeout=90)
    ws.send(json.dumps({"type": "session.update", "session": {
        "type": "realtime", "output_modalities": ["audio"],
        "instructions": "You are Mimi, a tour-guide robot. Speak only in English.",
        "audio": {"output": {"voice": voice, "format": {"type": "audio/pcm", "rate": 24000}}}}}))
    ws.send(json.dumps({"type": "response.create",
                        "response": {"output_modalities": ["audio"], "instructions": READ + text}}))
    pcm, said, tokens = bytearray(), "", 0
    try:
        while True:
            ev = json.loads(ws.recv())
            t = ev.get("type", "")
            if t == "response.output_audio.delta":
                pcm += base64.b64decode(ev["delta"])
            elif t == "response.output_audio_transcript.done":
                said += ev.get("transcript", "")
            elif t == "error":
                raise RuntimeError(str(ev.get("error")))
            elif t == "response.done":
                u = (ev.get("response") or {}).get("usage") or {}
                tokens = (u.get("output_token_details") or {}).get("audio_tokens", 0)
                break
    finally:
        ws.close()
    return bytes(pcm), said.strip(), tokens


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    every, check = "--all" in sys.argv, "--check" in sys.argv
    if "--normalize" in sys.argv:
        normalize_files(); return
    load_env()
    model = os.environ.get("REALTIME_MODEL", "gpt-realtime-2")
    voice = os.environ.get("REALTIME_VOICE", "marin")
    tour = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    stops = tour.get("stops", tour)
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    total = 0
    for name, s in stops.items():
        if not isinstance(s, dict) or (args and name not in args):
            continue
        for k in ("a", "b", "a2", "b2"):   # a2 / b2: practice scripts for the swapped persona order
            text = (s.get(k) or "").strip()
            if not text:
                continue
            key, f = f"{name}_{k}", OUT / f"{name}_{k}.wav"
            ok = f.exists() and (man.get(key) or {}).get("text") == text
            if check:
                print(f"{key:18} {'ok' if ok else 'missing' if not f.exists() else 'OUT OF DATE'}")
                continue
            if ok and not every:
                continue
            best = None
            for attempt in range(3):                       # read again when the words differ from the script
                pcm, said, tok = record(text, model, voice)
                total += tok
                exact = norm(said) == norm(text)
                if best is None or exact:
                    best = (pcm, said, exact)
                if exact:
                    break
            pcm, said, exact = best
            pcm, _gain = normalize(pcm)
            with wave.open(str(f), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
            man[key] = {"text": text, "voice": voice, "model": model, "seconds": round(len(pcm) / 48000, 1), "exact": exact}
            MANIFEST.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{key:18} {len(pcm) / 48000:5.1f} s  {'exact' if exact else 'WORDS DIFFER: ' + said}", flush=True)
    if not check:
        print("output audio tokens used:", total)


if __name__ == "__main__":
    main()
