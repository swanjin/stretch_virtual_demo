/*
 * TextChat — a drop-in DRIVER that swaps ONLY the input modality.
 *
 * It implements the exact interface app.js uses on the voice driver
 * (connect / disconnect / setMuted / setMicEnabled / cancelResponse / speak)
 * plus submitUserText, and fires the same callbacks (onUserText,
 * onAssistantText). The visitor TYPES instead of speaking, and Mimi's
 * conversational turns come from the cheap text endpoint (/chat, gpt-4o-mini)
 * instead of the Realtime API.
 *
 * Because every downstream piece (greeting, walking small talk, arrival, A/B,
 * Q&A, proceed, feature extraction, prediction) runs through the SAME app
 * orchestration, passing a flow in text mode double-checks the voice flow — at a
 * tiny fraction of the cost (no audio tokens, no live session).
 */
class TextChat {
  constructor(cb = {}) {
    this.cb = cb;                 // { onUserText, onAssistantText, onError, getMessages, inputEl, debug }
    this.debug = !!cb.debug;
    this._instructions = "";
    this._aborter = null;         // lets cancelResponse() abort an in-flight /chat reply
  }

  async connect({ instructions = "", greet = false, greetText = "" } = {}) {
    this._instructions = instructions;
    if (this.cb.inputEl) this.cb.inputEl.disabled = false;
    if (greet) {
      await this._reply(greetText || "Now greet the visitor warmly and ask if they'd like a tour. 1-2 short sentences.");
    }
    return true;
  }

  /** Called by app.js when the visitor sends a typed message (the equivalent of STT firing). */
  async submitUserText(text) {
    text = (text || "").trim();
    if (!text) return;
    if (this.cb.onUserText) this.cb.onUserText(text);  // app handles the flow (push, check_proceed, ...)
    await this._reply();                                // Mimi's reply (like the realtime model auto-responding)
  }

  async _reply(extra) {
    if (this._aborter) { try { this._aborter.abort(); } catch (_) {} }
    this._aborter = new AbortController();
    const signal = this._aborter.signal;
    const messages = (this.cb.getMessages ? this.cb.getMessages() : []).map((m) => ({ role: m.role, text: m.text }));
    const instruction = (this._instructions || "") + (extra ? "\n" + extra : "");
    // Only the at-location Q&A phase is allowed to web-search (the server routes those to the
    // search-capable model); greeting/walking/transition replies stay on the cheap model.
    const allow_search = !!(this.cb.getPhase && this.cb.getPhase() === "qa");
    this.cb.onPending && this.cb.onPending(true);   // "…" typing indicator (text mode)
    try {
      const d = await fetch("/chat", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal,
        body: JSON.stringify({ messages, instruction, allow_search }),
      }).then((r) => r.json());
      if (signal.aborted) return;
      this._aborter = null;
      if (this.debug) console.log("[text] reply", d);
      if (d && d.ok && d.assistant && this.cb.onAssistantText) this.cb.onAssistantText(d.assistant);
      else if (d && !d.ok && this.cb.onError) this.cb.onError(new Error(d.error || "chat failed"));
    } catch (e) {
      if (e && e.name !== "AbortError" && this.cb.onError) this.cb.onError(e);
    } finally {
      if (!signal.aborted) this.cb.onPending && this.cb.onPending(false);   // (aborted -> a newer reply owns it)
    }
  }

  // ---- same interface as the voice driver (text-mode equivalents / no-ops) ----
  cancelResponse() { if (this._aborter) { try { this._aborter.abort(); } catch (_) {} this._aborter = null; } this.cb.onPending && this.cb.onPending(false); }
  setInstructions(text) { this._instructions = text || ""; }   // used as the system prompt for the next /chat
  setMuted() {}                                          // no audio in text mode
  setAutoRespond() {}                                    // voice-only (server-VAD toggle); no-op in text
  setMicEnabled(on) { if (this.cb.inputEl) this.cb.inputEl.disabled = !on; }  // disable typing during A/B
  speak() { return Promise.resolve(); }                 // chosen A/B line is already shown as a bubble
  /** Generate a reply under a GIVEN full instruction (not the stored phase instruction). */
  async generateWith(instruction) {
    if (this._aborter) { try { this._aborter.abort(); } catch (_) {} }
    this._aborter = new AbortController();
    const signal = this._aborter.signal;
    const messages = (this.cb.getMessages ? this.cb.getMessages() : []).map((m) => ({ role: m.role, text: m.text }));
    this.cb.onPending && this.cb.onPending(true);
    try {
      const d = await fetch("/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal,
        body: JSON.stringify({ messages, instruction }) }).then((r) => r.json());
      if (signal.aborted) return;
      this._aborter = null;
      if (d && d.ok && d.assistant && this.cb.onAssistantText) this.cb.onAssistantText(d.assistant);
      else if (d && !d.ok && this.cb.onError) this.cb.onError(new Error(d.error || "chat failed"));
    } catch (e) { if (e && e.name !== "AbortError" && this.cb.onError) this.cb.onError(e); }
    finally { if (!signal.aborted) this.cb.onPending && this.cb.onPending(false); }
  }
  disconnect() { this.cancelResponse(); if (this.cb.inputEl) this.cb.inputEl.disabled = true; }
}

window.TextChat = TextChat;
