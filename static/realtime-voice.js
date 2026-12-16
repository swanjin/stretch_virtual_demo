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
    this._greetPending = false;  // welcome asked for at connect but not requested yet
    this._greetAwaitCreate = false;   // welcome requested, response.created not seen yet
    this._cancelGreet = false;   // interrupt() came in that gap: cancel the welcome as soon as it is created
    this.debug = !!callbacks.debug;
    // Push-to-talk (tap to talk, tap again to send) instead of server VAD. The mic stays OFF
    // until startTalking(); stopTalking() commits the turn and asks for the reply.
    this.ptt = !!callbacks.pushToTalk;
    this._talking = false;
    this._talkStart = 0;
    this._autoRespond = true;    // PTT equivalent of server_vad create_response
    this._transcribeModel = "gpt-realtime-whisper";
    // Cost: every reply is billed for the WHOLE conversation so far, and past turns kept as audio are
    // the largest part of it. With textHistory on, a finished turn's audio item is replaced by its
    // transcript (same place in the conversation). The turn being spoken now stays audio.
    this.textHistory = callbacks.textHistory !== false;
    this._histPending = [];      // finished audio items waiting to be replaced: {id, role, text}
    this._histN = 0;
    // Web_search guidance appended to every session instruction. Its TEXT comes from app.js
    // (SEARCH_HINT, via the searchHint option) so ALL prompt content lives in one place — it is NOT
    // hardcoded here. Only the voice model needs it (it decides to CALL the web_search function tool
    // declared below); the text driver never calls a tool, so it ignores this option.
    this._toolNote = callbacks.searchHint || "";
    // Web search belongs to the at-location Q&A only. While walking it let the model look up and
    // reveal the next stop ("let me check" + the answer = two turns in a row with no visitor turn).
    this._searchOK = () => !callbacks.getPhase || callbacks.getPhase() === "qa";
    this._pendingInstr = null;   // instructions waiting for the current response to finish
    this._read = null;           // speak() in progress: { text, tries, redo, muted, hold } (preamble guard)
    // The visitor's latest turn: is its transcript still to come, and did it contain any words? A turn can come
    // back with NO words (unclear speech); the model still hears the audio and has then repeated its last
    // search and answer (web_search is refused for such a turn, see _handleToolCall).
    this._turnPending = false; this._turnHeard = true;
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
    this._greetPending = !!greet;
    // 1) short-lived token from our server (real key stays server-side)
    const tok = await fetch("/realtime_token", { method: "POST" }).then((r) => r.json());
    if (!tok.ok) throw new Error(tok.error || "realtime_token failed");
    const EK = tok.value;
    const MODEL = tok.model || "gpt-realtime-2";
    this._transcribeModel = tok.transcribe_model || this._transcribeModel;
    this._tm("voice_session", { model: MODEL, transcribe: this._transcribeModel, voice: tok.voice || "" });   // which models this session is billed for

    // 2) microphone
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });

    // 3) peer connection — assistant audio plays through a hidden <audio>
    this.pc = new RTCPeerConnection();
    this.audioEl = document.createElement("audio");
    this.audioEl.autoplay = true;
    this.pc.ontrack = (e) => { this.audioEl.srcObject = e.streams[0]; this._meter(e.streams[0]); };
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
        tool_choice: this._searchOK() ? "auto" : "none",   // search exists only in Q&A (setInstructions keeps this current)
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

    if (greet && this._greetPending) {
      // Small delay so session.update (instructions, transcription, modalities)
      // is applied before this proactive greeting response is generated.
      setTimeout(() => {
        if (!this._greetPending) return;   // Skip / Back was pressed meanwhile: no welcome
        this._greetPending = false; this._greetAwaitCreate = true;
        this._send({
          type: "response.create",
          response: {
            output_modalities: ["audio"],
            instructions: greetText || "Greet the visitor warmly and ask if they'd like a tour. 1-2 short sentences, English only.",
          },
        });
      }, 300);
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
    // The speaker stays off until the first item of the reply is known: a preamble is cancelled (guard below),
    // and once its sound had already started before the cancel arrived. A real line is let through at once.
    const r = this._read;
    if (r && this.audioEl && r.muted === null) { r.muted = this.audioEl.muted; this.audioEl.muted = true; r.hold = true; }
    // The visitor's last turn is still unanswered when a line is read (the A/B opening line on arrival), and
    // gpt-realtime-2.1-mini then often answered that turn in its own words instead of reading: 8 of 28 reads in a
    // test of 2026-12-15, and 4 of 6 opening lines of a real session (a long, warm reply ending in a question
    // where the line was "Okay."). With the same instruction ALSO placed in the conversation, as a system note
    // right after the visitor's turn, 45 of 45 reads were exact. The conversation itself is kept as it is; the
    // note is deleted when the read ends (_endRead), so it cannot steer a later turn.
    if (r && !r.noteId) {
      r.noteId = "rd_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
      this._send({ type: "conversation.item.create", item: { id: r.noteId, type: "message", role: "system",
        content: [{ type: "input_text", text: "The reply to the visitor's message above is scripted. Your next output " +
          "must be exactly this text and nothing else: " + text }] } });
    }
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
  /** Level of the live voice as the browser receives it (robot_audio_end gets "db": voiced level in dBFS), to
   *  compare with the recorded clips (record_clips.py brings those to -22.5 dBFS). Measuring only: the sound that
   *  is played does not pass through this. No value when the browser keeps the audio context suspended. */
  _meter(stream) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      // Test sessions only (?admin=1, ?debug, ?meter=1): an extra audio context on a phone is not tried with participants.
      if (!AC || this._lvlTimer || !/[?&](admin=1|debug|meter=1)/.test(location.search)) return;
      const ctx = this._lvlCtx = new AC();
      const an = ctx.createAnalyser(); an.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(an);
      const buf = new Float32Array(an.fftSize);
      this._lvl = [];
      this._lvlTimer = setInterval(() => {
        if (!this._audioActive || this._clip) return;
        if (ctx.state !== "running") { ctx.resume && ctx.resume().catch(() => {}); return; }
        an.getFloatTimeDomainData(buf);
        let s = 0; for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
        const r = Math.sqrt(s / buf.length);
        if (r > 0.01) this._lvl.push(r);          // voiced frames only (above -40 dBFS), as in record_clips.py
      }, 50);
    } catch (_) {}
  }
  _lvlTake() {
    const v = this._lvl || []; this._lvl = [];
    if (v.length < 5) return undefined;
    return Math.round(200 * Math.log10(v.reduce((a, b) => a + b, 0) / v.length)) / 10;
  }

  /** Leave read mode; give the speaker back if the guard muted it. */
  _endRead() {
    const r = this._read; this._read = null;
    if (r && r.muted !== null && this.audioEl) this.audioEl.muted = r.muted;
    if (r && r.noteId) this._send({ type: "conversation.item.delete", item_id: r.noteId, event_id: "rdel_" + r.noteId });
  }

  /** Mute/unmute the assistant's voice (used while A/B options are on screen). */
  setMuted(muted) {
    if (this.audioEl) this.audioEl.muted = !!muted;
    if (this._clip) this._clip.muted = !!muted;
  }

  /** Play a pre-recorded line (the same voice, recorded once) instead of generating it. The mic lock, the
   *  speaking state and the timing markers follow the clip the way they follow generated audio. When the
   *  clip starts, its text is added to the conversation so the model knows what it said.
   *  `src` is a URL or an <audio> element that is already loading. Resolves true when the clip played (also
   *  when Skip cut it short), false when it never started (blocked or failed to load): the caller then has
   *  the model read the line instead. */
  playClip(src, text) {
    return new Promise((resolve) => {
      const a = typeof src === "string" ? new Audio(src) : src;
      this._clip = a;
      a.muted = !!(this.audioEl && this.audioEl.muted);
      let started = false, done = false, timer = null;
      const log = (m) => (window.__rtlog = window.__rtlog || []).push("[rt] clip " + m);
      const end = (cut, why) => {
        if (done) return;
        done = true; this._clip = null; this._clipEnd = null; clearTimeout(timer);
        try { a.pause(); } catch (_) {}
        log(started ? (cut ? "cut short" : "ended") : "did not start (" + (why || "stopped") + ")");
        if (started) {
          this._tm("robot_audio_end", { cut: !!cut, clip: true });
          this._audioActive = false; this._autoMute = false; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(false);
        }
        resolve(started || why === "stopped");
      };
      this._clipEnd = () => end(true, "stopped");
      a.onplaying = () => {
        if (started || done) return;
        started = true;
        log("start");
        if (text) this._send({ type: "conversation.item.create",
          item: { type: "message", role: "assistant", content: [{ type: "output_text", text }] } });
        this._tm("robot_audio_start", { clip: true });
        this._audioActive = true; this._autoMute = true; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(true);
        clearTimeout(timer);
        timer = setTimeout(() => end(false, "timeout"), ((isFinite(a.duration) ? a.duration : 60) + 5) * 1000);
      };
      a.onended = () => end(false);
      a.onerror = () => end(true, "load error");
      timer = setTimeout(() => { if (!started) end(true, "no audio after 4 s"); }, 4000);
      const p = a.play(); if (p && p.catch) p.catch((e) => end(true, (e && e.name) || "play refused"));
    });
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
    this._greetPending = false;                               // welcome not requested yet: never request it
    if (this._greetAwaitCreate) this._cancelGreet = true;     // requested but not created yet: cancel on creation
    this.cancelResponse();
    if (this._clipEnd) this._clipEnd();                   // a recorded line is playing: stop it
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
    this._tm("instructions_set", { chars: (text || "").length });
    // Outside Q&A the model may not call web_search at all: while walking it used to say "let me check ..." and
    // then got the refusal, so the visitor heard a promise followed by "you'll find out when we get there".
    this._send({ type: "session.update", session: { type: "realtime",
      instructions: (text || "") + (this._searchOK() ? this._toolNote : ""),
      tool_choice: this._searchOK() ? "auto" : "none" } });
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
    this._tm("user_talk_start", { cut_robot: !!this._audioActive });
    this._talking = true; this._talkStart = Date.now(); this._autoMute = false;
    this._applyMic();
    this._voiceWatch();
    (window.__rtlog = window.__rtlog || []).push("[rt] PTT start");
    return true;
  }

  /** PTT: visitor ends the turn. Commits the audio (after a short tail so the last syllable
   *  arrives over WebRTC) and requests the reply, unless auto-reply is off (arrival hold).
   *  Returns false when the tap was too short to contain speech (nothing is sent). */
  stopTalking() {
    if (!this.ptt || !this._talking) return false;
    this._talking = false;
    if (this._voiceTimer) { clearInterval(this._voiceTimer); this._voiceTimer = null; }
    const held = Date.now() - this._talkStart;
    this._tm("user_talk_end", { held, sent: held >= 400 });
    if (held >= 400) this._turnPending = true;   // its transcript is on the way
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

  /** While the talk button is open: when did the microphone last pick up a voice? Read from the WebRTC
   *  sender statistics (media-source audioLevel, 0..1), so no extra audio context is opened. `voiceAt` is the
   *  time of the last sample above the speech level (the tap itself counts); `voiceMeter` says whether the
   *  browser gives the level at all. The app uses it so that an open talk button is closed for the visitor
   *  only after real silence, never in the middle of a sentence. */
  _voiceWatch() {
    this._voiceAt = Date.now();
    if (this._voiceTimer) clearInterval(this._voiceTimer);
    this._voiceTimer = setInterval(async () => {
      if (!this._talking || !this.pc) { clearInterval(this._voiceTimer); this._voiceTimer = null; return; }
      try {
        const stats = await this.pc.getStats();
        stats.forEach((r) => {
          if (r.type !== "media-source" || r.kind !== "audio" || typeof r.audioLevel !== "number") return;
          this._voiceMeter = true;
          if (r.audioLevel > 0.02) this._voiceAt = Date.now();
        });
      } catch (_) {}
    }, 250);
  }
  get voiceAt() { return this._voiceAt || 0; }
  get voiceMeter() { return !!this._voiceMeter; }

  /** Generate a reply under a GIVEN instruction (overrides the session for THIS one response).
   *  Resolves when the spoken reply finishes. Used by the manual skip transition. */
  generateWith(instructions, note) {
    return new Promise((resolve) => {
      let done = false;
      // `note`: the same request also placed in the conversation as a system item (deleted when the reply ends).
      // In a session of 2026-12-15 the model ignored the per-response instruction once and answered the
      // visitor's earlier remark again instead of announcing the next stop; a note in the conversation is what
      // made read-aloud lines reliable (_sendRead).
      let noteId = null;
      if (note) {
        noteId = "gn_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
        this._send({ type: "conversation.item.create", item: { id: noteId, type: "message", role: "system",
          content: [{ type: "input_text", text: note }] } });
      }
      const finish = () => { if (!done) { done = true; this._speakResolve = null;
        if (noteId) this._send({ type: "conversation.item.delete", item_id: noteId, event_id: "gndel_" + noteId });
        resolve(); } };
      this._speakResolve = finish;
      this._send({ type: "response.create", response: { output_modalities: ["audio"], instructions } });
      setTimeout(finish, 20000);
    });
  }

  /** Run a web_search tool call server-side (/search), hand the result back to the session, then
   *  trigger the answer. The function_call_output + response.create pair MUST both fire — without
   *  the response.create the model says "let me check" and then hangs. */
  async _handleToolCall(fc) {
    this._toolBusy = true;   // a look-up is running (no response is active meanwhile): not a silence of the visitor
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
    // The turn that led to this search: wait a moment for its transcript. No words in it means the model is
    // acting on audio it could not make out, and it has then looked up and said its previous answer again.
    for (let i = 0; i < 25 && this._turnPending; i++) await new Promise((r) => setTimeout(r, 100));
    if (!this._turnPending && !this._turnHeard) {
      (window.__rtlog = window.__rtlog || []).push("[rt] web_search skipped (the visitor's turn had no words)");
      this._tm("search_skipped", { why: "turn_without_words" });
      this._send({ type: "conversation.item.create", item: { type: "function_call_output", call_id: fc.call_id,
        output: "Nothing was looked up: you could not make out what the visitor just said. Do NOT repeat your earlier " +
                "answer and do NOT state any fact. In one short sentence, say you did not catch that and ask them to say it again." } });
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

  /** Replace finished audio turns by their transcripts (see textHistory). Called at response.done. */
  _flushHistory() {
    if (!this.textHistory || !this._histPending.length) return;
    const items = this._histPending; this._histPending = [];
    let chars = 0;
    for (const it of items) {
      const n = ++this._histN;
      if (it.text) {
        chars += it.text.length;
        this._send({ type: "conversation.item.create", event_id: "hist_c" + n, previous_item_id: it.id,
          item: { type: "message", role: it.role,
                  content: [{ type: it.role === "assistant" ? "output_text" : "input_text", text: it.text }] } });
      }
      this._send({ type: "conversation.item.delete", event_id: "hist_d" + n, item_id: it.id });
    }
    this._tm("history_to_text", { n: items.length, chars });
  }

  /** Timing marker for the session log (app.js stamps the time). */
  /** Token counts of one response (billing check): input split into text/audio and cached part. */
  _usage(u) {
    if (!u) return {};
    const i = u.input_token_details || {}, c = i.cached_tokens_details || {}, o = u.output_token_details || {};
    const r = { in_tok: u.input_tokens, out_tok: u.output_tokens,
                in_text: i.text_tokens, in_audio: i.audio_tokens, in_cached: i.cached_tokens,
                cached_text: c.text_tokens, cached_audio: c.audio_tokens,
                out_text: o.text_tokens, out_audio: o.audio_tokens };
    // The first real voice session (2026-12-15) logged no output split and no cached split: the fields above were
    // missing from what the API sent. When that happens the usage object itself is kept, so the split it does
    // carry (under whatever names) can be read from the log and the cost is not an estimate.
    if (r.out_audio == null || r.out_text == null || (r.in_cached && r.cached_text == null && r.cached_audio == null)) r.usage_raw = u;
    return r;
  }
  _tm(k, d) { try { this.cb.onTiming && this.cb.onTiming(k, d); } catch (_) {} }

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
    // Not cancelled: this is the line itself (or a preamble after the last retry), so give the speaker back.
    // (Only the item event decides: the "audio started" event can come before it, and letting the sound out on
    // that would bring the leak back.)
    if (t === "response.output_item.added" && this._read && this._read.hold && !this._read.redo) {
      const r = this._read; r.hold = false;
      if (this.audioEl && r.muted !== null) { this.audioEl.muted = r.muted; r.muted = null; }
    }

    // A spoken assistant item finished: remember it so its audio can be replaced by text later.
    if (t === "response.output_item.done" && ev.item && ev.item.type === "message" && ev.item.role === "assistant" && ev.item.id) {
      const parts = ev.item.content || [];
      if (parts.some((c) => c && /audio/.test(c.type || "")))
        this._histPending.push({ id: ev.item.id, role: "assistant",
          // a cancelled read-aloud preamble is dropped, not kept as text
          text: (this._read && ev.item.phase === "commentary") ? "" :
                parts.map((c) => (c && (c.transcript || c.text)) || "").join(" ").trim() });
      return;
    }

    // anti-echo mic gating tied to Mimi's actual audio playback
    if (t === "output_audio_buffer.started") { this._tm("robot_audio_start"); this._audioActive = true; this._autoMute = true; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(true); return; }
    if (t === "output_audio_buffer.stopped" || t === "output_audio_buffer.cleared") {
      this._tm("robot_audio_end", { cut: t.endsWith(".cleared"), db: this._lvlTake() });
      this._audioActive = false; this._autoMute = false; this._applyMic(); this.cb.onSpeaking && this.cb.onSpeaking(false);
      // speak() was waiting for the voice to finish playing (see response.done)
      if (this._speakAfterAudio) { this._speakAfterAudio = false; if (this._speakResolve) this._speakResolve(); }
      return;
    }

    // open mic (server VAD): when the visitor started and stopped speaking
    if (t === "input_audio_buffer.speech_started") { this._tm("user_speech_start", { audio_ms: ev.audio_start_ms }); return; }
    if (t === "input_audio_buffer.speech_stopped") { this._turnPending = true; this._tm("user_speech_end", { audio_ms: ev.audio_end_ms }); return; }

    // user speech-to-text (streaming delta + final completed)
    if (t.startsWith("conversation.item.input_audio_transcription")) {
      if (t.endsWith(".delta")) { this._userText += ev.delta || ""; return; }
      if (t.endsWith(".completed")) {
        const txt = (ev.transcript || this._userText || "").trim();
        this._userText = "";
        this._turnPending = false; this._turnHeard = !!txt;
        this._tm("user_transcribed", txt ? { chars: txt.length } : { chars: 0, empty: true });   // empty: a turn with no words
        if (txt && ev.item_id) this._histPending.push({ id: ev.item_id, role: "user", text: txt });
        if (txt && this.cb.onUserText) this.cb.onUserText(txt);
        this.cb.onUserTranscribed && this.cb.onUserTranscribed(txt);
      }
      if (t.endsWith(".failed")) {   // no transcript will come for this turn
        this._userText = ""; this._turnPending = false; this._turnHeard = false;
        this._tm("user_transcribed", { chars: 0, empty: true, failed: true });
      }
      return;
    }

    switch (t) {
      case "response.created": {
        this._tm("robot_response_start");
        this._responseActive = true; this._toolBusy = false;
        if (this._greetAwaitCreate) {
          this._greetAwaitCreate = false;
          if (this._cancelGreet) { this._cancelGreet = false; this._send({ type: "response.cancel" }); this._send({ type: "output_audio_buffer.clear" }); }
        }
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
        this._tm("robot_response_done", Object.assign({ status: (ev.response && ev.response.status) || "" },
                                                     this._usage(ev.response && ev.response.usage)));
        this._responseActive = false;
        if (this._pendingInstr != null) { const p = this._pendingInstr; this.setInstructions(p); }   // held update
        this._flushHistory();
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
        // A read-aloud just finished: did the model say the line it was given? (session log, and the debug log)
        if (this._read) {
          const nz = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9 ]+/g, "").replace(/\s+/g, " ").trim();
          const said = this._asstText.trim(), match = nz(said) === nz(this._read.text);
          this._tm("read_done", { match, words: this._read.text.split(/\s+/).filter(Boolean).length,
                                  said_words: said.split(/\s+/).filter(Boolean).length, said: match ? undefined : said.slice(0, 400) });
          if (!match) (window.__rtlog = window.__rtlog || []).push("[rt] read: NOT the given line -> " + JSON.stringify(said.slice(0, 200)));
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
        // A failed history replacement must not disturb the tour: stop replacing, keep the audio items.
        if (/^hist_/.test((ev.error && ev.error.event_id) || "")) {
          this.textHistory = false; this._histPending = [];
          this._tm("history_to_text_error", { msg: String((ev.error && ev.error.message) || "").slice(0, 160) });
          (window.__rtlog = window.__rtlog || []).push("[rt] history replace failed, turned off");
          break;
        }
        (window.__rtlog = window.__rtlog || []).push("[rt] ERROR " + JSON.stringify(ev.error || ev).slice(0, 260));
        this.cb.onError && this.cb.onError(ev.error || ev);
        break;
    }
  }

  disconnect() {
    try { this.dc && this.dc.close(); } catch {}
    try { this.pc && this.pc.close(); } catch {}
    try { this.micStream && this.micStream.getTracks().forEach((t) => t.stop()); } catch {}
    if (this._lvlTimer) { clearInterval(this._lvlTimer); this._lvlTimer = null; }
    if (this._voiceTimer) { clearInterval(this._voiceTimer); this._voiceTimer = null; }
    if (this._lvlCtx) { try { this._lvlCtx.close(); } catch (_) {} this._lvlCtx = null; }
    if (this.audioEl) { this.audioEl.srcObject = null; this.audioEl = null; }
    this.dc = this.pc = this.micStream = null;
  }
}

window.RealtimeVoice = RealtimeVoice;
