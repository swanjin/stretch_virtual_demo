/*
 * RealtimeVoice — browser voice client for the OpenAI GA Realtime API over WebRTC.
 *
 * Security: never touches the real API key. It fetches a short-lived ephemeral
 * token from the server (/realtime_token) and connects directly to OpenAI via
 * WebRTC. Audio is handled NATIVELY by the browser (mic track out, assistant
 * voice in via a remote media track) — no manual PCM plumbing.
 *
 * Realtime EVENTS travel over a data channel ("oai-events"); we only consume
 * the user transcript + the assistant transcript + response lifecycle.
 *
 * Callbacks (all optional):
 *   onUserText(text)        user speech-to-text finished
 *   onAssistantText(text)   assistant's full spoken text (on response.done)
 *   onResponseStart()       assistant began responding
 *   onResponseDone(text)    assistant finished
 *   onError(err)
 */
class RealtimeVoice {
  constructor(callbacks = {}) {
    this.cb = callbacks;
    this.pc = null;
    this.dc = null;
    this.micStream = null;
    this.audioEl = null;
    this._asstText = "";   // whole-response buffer (all items joined)
    this._itemText = "";   // current item's streaming buffer
    this._userText = "";
    this._emitted = false;
    this._speakResolve = null;
    this._micWanted = true;      // app intent (off during A/B)
    this._autoMute = false;      // true while Mimi is speaking (anti-echo)
    this._audioActive = false;   // true between output_audio_buffer.started/stopped
    this._responseActive = false;// true between response.created/done
    this.debug = !!callbacks.debug;
    // Push-to-talk (tap to talk, tap again to send) instead of server VAD. The mic stays OFF
    // until startTalking(); stopTalking() commits the turn and asks for the reply.
    this.ptt = !!callbacks.pushToTalk;
    this._talking = false;
    this._talkStart = 0;
    this._autoRespond = true;    // PTT equivalent of server_vad create_response
    this._transcribeModel = "gpt-realtime-whisper";
    // Web_search guidance appended to every session instruction. Its TEXT comes from app.js
    // (SEARCH_HINT, via the searchHint option) so ALL prompt content lives in one place — it is NOT
    // hardcoded here. Only the voice model needs it (it decides to CALL the web_search function tool
    // declared below); the text driver never calls a tool, so it ignores this option.
    this._toolNote = callbacks.searchHint || "";
    // Web search belongs to the at-location Q&A only. While walking it let the model look up and
    // reveal the next stop ("let me check" + the answer = two turns in a row with no visitor turn).
    this._searchOK = () => !callbacks.getPhase || callbacks.getPhase() === "qa";
    this._pendingInstr = null;   // instructions waiting for the current response to finish
    this._read = null;           // speak() in progress: { text, tries, redo, muted } (preamble guard)
    // Domain vocabulary that WOULD bias speech-to-text toward tour terms (e.g. "CODA" -> "corner").
    // NOTE: currently UNUSED — this realtime transcription model REJECTS a transcription.prompt param,
    // and that rejection fails the WHOLE session.update (dropping instructions + transcription). Kept
    // for reference / future vocab biasing via a supported mechanism.
    this._transcribePrompt =
      "Tour of the Georgia Tech CODA building in Tech Square, Atlanta. Terms: CODA, Georgia Tech, Tech Square, " +
      "Chill Space, Spiral Staircase, Collaborative Core, Professor Neha Kumar, Professor Sehoon Ha, " +
      "Professor Jennifer Kim, Motion Capture Lab, Midtown, Costa Coffee, robotics, reinforcement learning, " +
      "HCI, HRI, humanoid robot, Mimi.";
  }

  async connect({ instructions = "", history = [], greet = false, greetText = "" } = {}) {
    // 1) short-lived token from our server (real key stays server-side)
    const tok = await fetch("/realtime_token", { method: "POST" }).then((r) => r.json());
    if (!tok.ok) throw new Error(tok.error || "realtime_token failed");
    const EK = tok.value;
    const MODEL = tok.model || "gpt-realtime-2";
    this._transcribeModel = tok.transcribe_model || this._transcribeModel;

    // 2) microphone
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });

    // 3) peer connection — assistant audio plays through a hidden <audio>
    this.pc = new RTCPeerConnection();
    this.audioEl = document.createElement("audio");
    this.audioEl.autoplay = true;
    this.pc.ontrack = (e) => { this.audioEl.srcObject = e.streams[0]; };
    this.micStream.getTracks().forEach((t) => this.pc.addTrack(t, this.micStream));

    // 4) data channel for realtime events
    this.dc = this.pc.createDataChannel("oai-events");
    this.dc.onmessage = (e) => this._onEvent(e.data);
    this.dc.onopen = () => this._onOpen(instructions, history, greet, greetText);

    // 5) SDP offer → OpenAI, ephemeral token as bearer
    const offer = await this.pc.createOffer();
    await this.pc.setLocalDescription(offer);
    const res = await fetch(`https://api.openai.com/v1/realtime/calls?model=${encodeURIComponent(MODEL)}`, {
      method: "POST",
      body: offer.sdp,
      headers: { Authorization: `Bearer ${EK}`, "Content-Type": "application/sdp" },
    });
    if (!res.ok) throw new Error(`SDP exchange failed: ${res.status} ${await res.text()}`);
    await this.pc.setRemoteDescription({ type: "answer", sdp: await res.text() });
    return true;
  }

  _send(obj) {
    if (this.dc && this.dc.readyState === "open") this.dc.send(JSON.stringify(obj));
  }

  _onOpen(instructions, history, greet, greetText) {
    this._send({
      type: "session.update",
      session: {
        type: "realtime",
        instructions: (instructions || "You are a friendly assistant. Speak only in English.") + (this._searchOK() ? this._toolNote : ""),
        tools: [{
          type: "function",
          name: "web_search",
          description: "Search the web for a current/factual answer you don't know (specific dates, names, numbers, or facts about people, papers, or places). Do NOT use for small talk or opinions.",
          parameters: { type: "object", properties: { query: { type: "string", description: "concise search query" } }, required: ["query"] },
        }],
        tool_choice: "auto",
        // Audio only — the spoken-text transcript is delivered automatically via
        // response.output_audio_transcript.*. Adding "text" routes text out a
        // separate channel and can suppress the audio transcript + greeting.
        output_modalities: ["audio"],
        audio: {
          input: {
            // Server VAD auto-creates exactly ONE reply per user turn. We add no other
            // reply trigger after a turn (no item/session.update/manual response) — each
            // of those spawned a second, parallel reply on top of this one.
            turn_detection: this.ptt ? null : { type: "server_vad" },
            // Force English transcription (English-native study) so STT can't render speech as Korean.
            transcription: { model: this._transcribeModel, language: "en" },
          },
        },
      },
    });

    // seed prior conversation so the model has context
    for (const m of history || []) {
      const isAsst = m.role === "assistant";
      this._send({
        type: "conversation.item.create",
        item: {
          type: "message",
          role: isAsst ? "assistant" : "user",
          content: [{ type: isAsst ? "output_text" : "input_text", text: m.text }],
        },
      });
    }

    if (greet) {
      // Small delay so session.update (instructions, transcription, modalities)
      // is applied before this proactive greeting response is generated.
      setTimeout(() => this._send({
        type: "response.create",
        response: {
          output_modalities: ["audio"],
          instructions: greetText || "Greet the visitor warmly and ask if they'd like a tour. 1-2 short sentences, English only.",
        },
      }), 300);
    }
  }

  /**
   * Speak an exact line in the SAME realtime voice as the rest of Mimi (not a
   * separate TTS engine). Resolves when the spoken response finishes.
   */
  speak(text) {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => { if (!done) { done = true; this._speakResolve = null; this._endRead(); resolve(); } };
      this._speakResolve = finish;
      this._read = { text, tries: 0, redo: false, muted: null };
      this._sendRead(text);
      // safety: never hang the tour if 'done' is missed (long scripted lines need more than 20 s)
      setTimeout(finish, Math.max(20000, (text || "").split(/\s+/).length * 700));
    });
  }

  /** One read-aloud request. The model must say ONLY the line: no preamble before it. */
  _sendRead(text) {
    this._send({
      type: "response.create",
      response: {
        output_modalities: ["audio"],
        instructions:
          "Your whole reply is the line below, read aloud exactly as written, word for word. " +
          "Start with its first word and stop after its last word. Do NOT use a preamble: say nothing " +
          "before the line and nothing after it. Do not react to what the visitor just said (the line " +
          "already does that), and do not comment on what you are about to do.\n\nLINE:\n" + text,
      },
    });
  }
  /** Leave read mode; give the speaker back if the guard muted it. */
  _endRead() {
    const r = this._read; this._read = null;
    if (r && r.muted !== null && this.audioEl) this.audioEl.muted = r.muted;
  }

  /** Mute/unmute the assistant's voice (used while A/B options are on screen). */
  setMuted(muted) {
    if (this.audioEl) this.audioEl.muted = !!muted;
  }

  /** App-level mic intent (turned off while A/B options are on screen). */
  setMicEnabled(enabled) {
    this._micWanted = !!enabled;
    if (!enabled && this._talking) { this._talking = false; this._send({ type: "input_audio_buffer.clear" }); }
    this._applyMic();
    this.cb.onMicAllowed && this.cb.onMicAllowed(this._micWanted);
  }
  get micAllowed() { return this._micWanted; }

  /** Actual mic. VAD: app wants it AND Mimi isn't speaking (anti-echo).
   *  PTT: app wants it AND the visitor is holding the turn (Mimi was cut off when it started). */
  _applyMic() {
    const on = this.ptt ? (this._micWanted && this._talking) : (this._micWanted && !this._autoMute);
    if (this.micStream) this.micStream.getAudioTracks().forEach((t) => { t.enabled = on; });
  }

  /** Cancel Mimi's in-progress reply (used at arrival so she doesn't talk over the A/B). */
  cancelResponse() { if (this._responseActive) this._send({ type: "response.cancel" }); }
  /** Stop Mimi right now (Skip / Back): cancel the reply being generated, drop the audio that is still
   *  playing out (a finished reply can keep playing for many seconds), and release speak()/generateWith(). */
  interrupt() {
    this.cancelResponse();
    if (this._audioActive) this._send({ type: "output_audio_buffer.clear" });
    this._speakAfterAudio = false;
    if (this._speakResolve) this._speakResolve();
  }

  /**
   * Re-steer the model for the current phase by replacing the session instructions.
   * session.update does NOT trigger a response, so applying it between turns is safe.
   */
  setInstructions(text) {
    // Changing instructions in the MIDDLE of a reply made the model restart it (two utterances in one
    // response). So while a reply is in progress, hold the update and apply it at response.done.
    if (this._responseActive) { this._pendingInstr = text || ""; return; }
    this._pendingInstr = null;
    this._send({ type: "session.update", session: { type: "realtime",
      instructions: (text || "") + (this._searchOK() ? this._toolNote : "") } });
  }

  /** Toggle the server-VAD auto-reply. OFF during arrival/A-B so the model can't talk over the A/B
   *  guide line; ON during walking/Q&A. (VAD still transcribes the user either way.) */
  setAutoRespond(on) {
    if (this.ptt) { this._autoRespond = !!on; return; }   // no VAD in PTT; stopTalking() honours this
    // Resend the FULL input config (incl. transcription) so this partial update can't drop it.
    this._send({ type: "session.update", session: { type: "realtime", audio: { input: {
      turn_detection: { type: "server_vad", create_response: !!on },
      transcription: { model: this._transcribeModel, language: "en" },
    } } } });
  }

  /** PTT: visitor starts a turn. Interrupts Mimi if she is talking. Returns false if not allowed. */
  startTalking() {
    if (!this.ptt || !this._micWanted || !this.dc || this.dc.readyState !== "open") return false;
    if (this.audioEl && this.audioEl.paused) this.audioEl.play().catch(() => {});   // iOS: unlock audio on a tap
    if (this._responseActive) this._send({ type: "response.cancel" });
    if (this._audioActive) this._send({ type: "output_audio_buffer.clear" });
    this._send({ type: "input_audio_buffer.clear" });
    this._talking = true; this._talkStart = Date.now(); this._autoMute = false;
    this._applyMic();
    (window.__rtlog = window.__rtlog || []).push("[rt] PTT start");
    return true;
  }

  /** PTT: visitor ends the turn. Commits the audio (after a short tail so the last syllable
   *  arrives over WebRTC) and requests the reply, unless auto-reply is off (arrival hold).
   *  Returns false when the tap was too short to contain speech (nothing is sent). */
  stopTalking() {
    if (!this.ptt || !this._talking) return false;
    this._talking = false;
    const held = Date.now() - this._talkStart;
    setTimeout(() => {
      this._applyMic();
      if (held < 400) { this._send({ type: "input_audio_buffer.clear" }); (window.__rtlog = window.__rtlog || []).push("[rt] PTT too short, dropped"); return; }
      this._send({ type: "input_audio_buffer.commit" });
      if (this._autoRespond) this._send({ type: "response.create" });
      (window.__rtlog = window.__rtlog || []).push("[rt] PTT commit (" + held + "ms, reply=" + this._autoRespond + ")");
    }, 350);
    return held >= 400;
  }
  get talking() { return this._talking; }

  /** Generate a reply under a GIVEN instruction (overrides the session for THIS one response).
   *  Resolves when the spoken reply finishes. Used by the manual skip transition. */
  generateWith(instructions) {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => { if (!done) { done = true; this._speakResolve = null; resolve(); } };
      this._speakResolve = finish;
      this._send({ type: "response.create", response: { output_modalities: ["audio"], instructions } });
      setTimeout(finish, 20000);
    });
  }

  /** Run a web_search tool call server-side (/search), hand the result back to the session, then
   *  trigger the answer. The function_call_output + response.create pair MUST both fire — without
   *  the response.create the model says "let me check" and then hangs. */
  async _handleToolCall(fc) {
    let query = "";
    try { query = JSON.parse(fc.arguments || "{}").query || ""; } catch (_) {}
    (window.__rtlog = window.__rtlog || []).push("[rt] web_search -> " + query);
    let result = "Sorry, I couldn't find that right now.";
    if (!this._searchOK()) {
      (window.__rtlog = window.__rtlog || []).push("[rt] web_search refused (not in Q&A)");
      this._send({ type: "conversation.item.create", item: { type: "function_call_output", call_id: fc.call_id,
        output: "Search is not available right now. Do NOT state any fact about a place. In one short sentence, " +
                "tell the visitor they will find out when you get there." } });
      this._send({ type: "response.create" });
      return;
    }
    try {
      const r = await fetch("/search", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }) }).then((r) => r.json());
      if (r && r.ok && r.result) result = r.result;
    } catch (e) { /* keep the fallback line */ }
    (window.__rtlog = window.__rtlog || []).push("[rt] web_search result -> " + (result || "").slice(0, 220));
    this._send({ type: "conversation.item.create",
      item: { type: "function_call_output", call_id: fc.call_id, output: result } });
    this._send({ type: "response.create" });
  }

  _onEvent(raw) {
    let ev;
    try { ev = JSON.parse(raw); } catch { return; }
    const t = ev.type || "";
    if (!t.endsWith(".delta")) {
      let line = t;
      if (ev.response && ev.response.id) line += " #" + String(ev.response.id).slice(-6);
      if (ev.transcript) line += ` "${ev.transcript}"`;
      if (this.debug) console.log("[rt]", line);
      (window.__rtlog = window.__rtlog || []).push(line);
    }

    // assistant streaming deltas (audio transcript or text) — accumulate the CURRENT item
    if (/^response\.(output_audio_transcript|audio_transcript|output_text|text)\.delta$/.test(t)) {
      this._itemText += ev.delta || "";
      return;
    }
    // An output ITEM finished — append its transcript to the response buffer. A single
    // response can contain MULTIPLE message items; we join them into ONE chat bubble
    // (emitted on response.done) instead of rendering one bubble per item.
    if (/^response\.(output_audio_transcript|audio_transcript|output_text|text)\.done$/.test(t)) {
      const itemTxt = (ev.transcript || ev.text || this._itemText || "").trim();
      if (itemTxt) this._asstText += (this._asstText ? " " : "") + itemTxt;
      this._itemText = "";
      return;
    }

    // Read-aloud guard. gpt-realtime-2 can open a reply with a "preamble" item (phase "commentary",
    // e.g. "Cool, let me put on my tour guide voice") before the real one. During speak() that is an
    // unscripted line, so cancel the response, keep it silent, and ask for the read again.
    if (t === "response.output_item.added" && this._read && !this._read.redo &&
        ev.item && ev.item.phase === "commentary" && this._read.tries < 2) {
      const r = this._read;
      r.redo = true; r.tries++;
      if (this.audioEl) { if (r.muted === null) r.muted = this.audioEl.muted; this.audioEl.muted = true; }
      this._send({ type: "response.cancel" });
      this._send({ type: "output_audio_buffer.clear" });
      (window.__rtlog = window.__rtlog || []).push("[rt] read: preamble cancelled (try " + r.tries + ")");
      return;
    }

    // anti-echo mic gating tied to Mimi's actual audio playback
    if (t === "output_audio_buffer.started") { this._audioActive = true; this._autoMute = true; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(true); return; }
    if (t === "output_audio_buffer.stopped" || t === "output_audio_buffer.cleared") {
      this._audioActive = false; this._autoMute = false; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(false);
      // speak() was waiting for the voice to finish playing (see response.done)
      if (this._speakAfterAudio) { this._speakAfterAudio = false; if (this._speakResolve) this._speakResolve(); }
      return;
    }

    // user speech-to-text (streaming delta + final completed)
    if (t.startsWith("conversation.item.input_audio_transcription")) {
      if (t.endsWith(".delta")) { this._userText += ev.delta || ""; return; }
      if (t.endsWith(".completed")) {
        const txt = (ev.transcript || this._userText || "").trim();
        this._userText = "";
        if (txt && this.cb.onUserText) this.cb.onUserText(txt);
        this.cb.onUserTranscribed && this.cb.onUserTranscribed(txt);
      }
      return;
    }

    switch (t) {
      case "response.created": {
        this._responseActive = true;
        this._autoMute = true; this._applyMic();   // mute mic while Mimi speaks (anti-echo)
        // Flush any leftover from a previous (interrupted) response before resetting.
        if (!this._emitted && this._asstText.trim() && this.cb.onAssistantText) {
          this.cb.onAssistantText(this._asstText.trim());
        }
        this._asstText = ""; this._itemText = "";
        this._emitted = false;
        this.cb.onResponseStart && this.cb.onResponseStart();
        break;
      }
      case "response.done": {
        this._responseActive = false;
        if (this._pendingInstr != null) { const p = this._pendingInstr; this.setInstructions(p); }   // held update
        // The read was cancelled because it opened with a preamble: drop that text and read again.
        if (this._read && this._read.redo) {
          const r = this._read;
          r.redo = false;
          this._asstText = ""; this._itemText = ""; this._emitted = true;
          if (this.audioEl && r.muted !== null) { this.audioEl.muted = r.muted; r.muted = null; }
          this._sendRead(r.text);
          break;
        }
        // Tool call? Run web_search server-side, return result, then let Mimi voice the answer.
        const _fc = ((ev.response && ev.response.output) || []).find((it) => it && it.type === "function_call");
        if (_fc && _fc.name === "web_search") { this._handleToolCall(_fc); }
        // Unmute now only if no audio is still playing out; otherwise wait for
        // output_audio_buffer.stopped so the audio tail can't echo back in.
        if (!this._audioActive) { this._autoMute = false; this._applyMic(); }
        // Emit the WHOLE response (all items joined) as ONE bubble.
        if (!this._emitted) {
          const txt = this._asstText.trim();
          if (txt && this.cb.onAssistantText) this.cb.onAssistantText(txt);
        }
        this.cb.onResponseDone && this.cb.onResponseDone(this._asstText.trim());
        this._asstText = ""; this._itemText = "";
        this._emitted = true;
        // Unblock speak(). The text is done before the voice has finished playing, so while audio is
        // still playing wait for output_audio_buffer.stopped: what comes next must not cover the voice.
        if (this._speakResolve) { if (this._audioActive) this._speakAfterAudio = true; else this._speakResolve(); }
        break;
      }
      case "error":
        (window.__rtlog = window.__rtlog || []).push("[rt] ERROR " + JSON.stringify(ev.error || ev).slice(0, 260));
        this.cb.onError && this.cb.onError(ev.error || ev);
        break;
    }
  }

  disconnect() {
    try { this.dc && this.dc.close(); } catch {}
    try { this.pc && this.pc.close(); } catch {}
    try { this.micStream && this.micStream.getTracks().forEach((t) => t.stop()); } catch {}
    if (this.audioEl) { this.audioEl.srcObject = null; this.audioEl = null; }
    this.dc = this.pc = this.micStream = null;
  }
}

window.RealtimeVoice = RealtimeVoice;
