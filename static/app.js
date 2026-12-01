/*
 * Tour orchestration.
 *
 * Per stop:  WALKING (voice small talk over the video)  →  ARRIVED  →
 *            A/B (research: human picks FF/AS = the label;  deploy: model auto-picks)  →
 *            chosen line spoken in Mimi's realtime voice  →  Q&A (voice)  →  next stop.
 *
 * Behavioral features (3, user-words-only) are extracted CAUSALLY — from the
 * visitor's turns BEFORE this stop's choice (prior stops + this stop's walking).
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const els = {
    chat: $("chatLog"), mic: $("micBtn"), video: $("video"), videoSource: $("videoSource"),
    placeholder: $("placeholder"), progress: $("progress"),
    options: $("options"), deployBadge: $("deployBadge"),
    textInput: $("textInput"), sendBtn: $("sendBtn"),
    exitArea: $("exitArea"), exitBtn: $("exitBtn"), skip: $("skipBtn"),
  };
  if (!els.mic) return;

  const BUILD = "wctx-v12-limits";   // bump when app.js changes; logged at connect to spot stale caches
  const MODE = (window.APP && window.APP.mode) || "research";
  const DEPLOY = MODE === "deploy";
  const DEBUG = new URLSearchParams(location.search).has("debug");
  // Input modality: only the DRIVER changes; the entire flow below is identical, so
  // a clean text-mode run double-checks the voice flow. (?input=text = cheap testing.)
  const INPUT_MODE = new URLSearchParams(location.search).get("input") === "text" ? "text" : "voice";
  const VIDEO_RATE = 2.0;  // fast walking videos play at 2x speed
  const SLOW_STOPS = new Set(["chill"]);  // only the first walk (to chill) plays at 1x; all others 2x
  const rateFor = (name) => (SLOW_STOPS.has(name) ? 1.0 : VIDEO_RATE);
  const SESSION_ID = (crypto && crypto.randomUUID) ? crypto.randomUUID() : "s-" + Date.now();

  const S = {
    seq: [], stops: {},
    messages: [],          // {role:"user"|"assistant", text}
    voice: null, voiceOn: false,
    stopIndex: 0,          // index of the NEXT stop to visit
    currentStop: null,
    videoPlaying: false,
    busyAB: false,                   // an A/B decision is in progress
    awaitingArrivalUtterance: false, // video ended; A/B waits until the visitor reacts
    arrivalStop: null,               // the stop we arrived at (A/B is generated for it)
    latestLabel: "B",      // last chosen/predicted persona (drives walking style)
    personaChosen: false,  // true once the FIRST A/B choice is made (neutral style before that)
    phase: "pretour",      // "pretour" | "walking" | "arrival" | "qa" — gates web search (qa only)
    tourOver: false,       // End Tour clicked at the final stop
  };

  // ---------------------------------------------------------------- UI helpers
  function bubble(role, text) {
    const b = document.createElement("div");
    b.className = `bubble ${role}`;
    const r = document.createElement("div"); r.className = "role"; r.textContent = role;
    const t = document.createElement("div"); t.className = "text"; t.textContent = text;
    b.appendChild(r); b.appendChild(t); els.chat.appendChild(b);
    els.chat.scrollTop = els.chat.scrollHeight;
    return b;
  }
  const setProgress = (txt) => { if (els.progress) els.progress.innerHTML = `<b>Tour:</b> ${txt}`; };
  const push = (role, text) => { S.messages.push({ role, text }); bubble(role, text); };
  // debug marker — interleaves app actions with realtime events in window.__rtlog
  const dbg = (m) => { (window.__rtlog = window.__rtlog || []).push("[app] " + m); if (DEBUG) console.log("[app]", m); };
  // In text mode, drop the cursor back into the input after each robot turn so the
  // visitor can just keep typing (no mouse click needed). No-op in voice mode / when disabled.
  const focusInput = () => {
    if (INPUT_MODE === "text" && els.textInput && !els.textInput.disabled && els.textInput.style.display !== "none") {
      setTimeout(() => els.textInput.focus(), 0);
    }
  };
  // Text-mode "typing" indicator: a single "…" bubble while a reply (incl. web search) is being
  // generated, removed as soon as the reply (or an abort) lands.
  let _thinkingEl = null;
  function setThinking(on) {
    if (on) { if (INPUT_MODE === "text" && !_thinkingEl) _thinkingEl = bubble("assistant", "…"); }
    else if (_thinkingEl) { _thinkingEl.remove(); _thinkingEl = null; }
  }

  // ---------------------------------------------------------------- session limits (study)
  // Hard caps for the user study. The TIME cap applies to BOTH modes; the TOKEN cap is TEXT-only
  // (voice runs browser<->OpenAI directly, so the server can't meter its token use — we bound it by time).
  const SESSION_MS = 30 * 60 * 1000;   // total session time cap (30 min)
  const WARN_MS = 10 * 60 * 1000;      // warn when this much time remains (10 min)
  const TOKEN_LIMIT = 500000;          // text-only, deliberately generous (a safety cap, not a tight budget)
  let _sessionStart = null, _limitTimer = null, _warned = false, _ended = false, _tokens = 0;
  const estTokens = (s) => Math.ceil((s || "").length / 4);
  const _histTokens = () => S.messages.reduce((a, m) => a + estTokens(m.text), 0);
  const _fmt = (ms) => { ms = Math.max(0, ms); const s = Math.round(ms / 1000); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };

  // bottom-left overlay: a live "time remaining" bar (both modes) + a token bar (text mode only)
  (function buildLimitPanel() {
    const st = document.createElement("style");
    st.textContent =
      "#limitPanel{position:fixed;left:14px;bottom:14px;z-index:9999;width:210px;font:12px/1.35 system-ui,-apple-system,sans-serif;" +
      "background:rgba(20,22,28,.85);color:#e8eaed;padding:10px 12px;border-radius:10px;box-shadow:0 2px 12px rgba(0,0,0,.35)}" +
      "#limitPanel .lp-row{margin:0 0 8px}#limitPanel .lp-row:last-child{margin:0}" +
      "#limitPanel .lp-lab{display:flex;justify-content:space-between;margin-bottom:3px;opacity:.92}" +
      "#limitPanel .lp-bar{height:7px;border-radius:4px;background:rgba(255,255,255,.16);overflow:hidden}" +
      "#limitPanel .lp-fill{height:100%;width:100%;border-radius:4px;background:#39d98a;transition:width .5s linear,background .4s}";
    document.head.appendChild(st);
    const p = document.createElement("div");
    p.id = "limitPanel";
    p.innerHTML =
      '<div class="lp-row"><div class="lp-lab"><span>⏳ Time left</span><span id="lpTimeVal">30:00</span></div>' +
      '<div class="lp-bar"><div class="lp-fill" id="lpTimeFill"></div></div></div>' +
      '<div class="lp-row" id="lpTokRow"><div class="lp-lab"><span>🔤 Tokens</span><span id="lpTokVal">0</span></div>' +
      '<div class="lp-bar"><div class="lp-fill" id="lpTokFill" style="background:#5b9cff"></div></div></div>';
    document.body.appendChild(p);
    if (INPUT_MODE !== "text") { const r = document.getElementById("lpTokRow"); if (r) r.style.display = "none"; }
  })();

  function _fill(id, frac, color) {
    const el = document.getElementById(id); if (!el) return;
    el.style.width = (Math.max(0, Math.min(1, frac)) * 100) + "%";
    if (color) el.style.background = color;
  }
  function _tickLimits() {
    if (_ended || _sessionStart == null) return;
    const left = SESSION_MS - (Date.now() - _sessionStart);
    const v = document.getElementById("lpTimeVal"); if (v) v.textContent = _fmt(left);
    _fill("lpTimeFill", left / SESSION_MS, left <= 60000 ? "#ff5a5a" : left <= WARN_MS ? "#ffb020" : "#39d98a");
    if (left <= WARN_MS && !_warned) {
      _warned = true;
      push("assistant", "⏰ " + Math.round(WARN_MS / 60000) + " minutes left — the session will end soon. Please wrap up.");
    }
    if (left <= 0) forceEnd("⏱️ Your session time (" + Math.round(SESSION_MS / 60000) + " min) has ended. Thank you for participating! 👋");
  }
  function startSessionTimer() {
    if (_sessionStart != null) return;
    _sessionStart = Date.now();
    _limitTimer = setInterval(_tickLimits, 1000);
    _tickLimits();
  }
  function addTokens(n) {
    if (INPUT_MODE !== "text" || _ended || !n) return;
    _tokens += n;
    const v = document.getElementById("lpTokVal");
    if (v) v.textContent = _tokens.toLocaleString() + " / " + TOKEN_LIMIT.toLocaleString();
    _fill("lpTokFill", _tokens / TOKEN_LIMIT, _tokens >= TOKEN_LIMIT * 0.9 ? "#ffb020" : "#5b9cff");
    if (_tokens >= TOKEN_LIMIT) forceEnd("🔤 You've reached the token limit, so the session has ended. Thank you for participating! 👋");
  }
  function forceEnd(message) {
    if (_ended) return;
    _ended = true; S.tourOver = true;
    if (_limitTimer) { clearInterval(_limitTimer); _limitTimer = null; }
    try { stopVoice(); } catch (_) {}
    push("assistant", message);
    if (els.mic) els.mic.style.display = "none";
    if (els.textInput) els.textInput.disabled = true;
    if (els.sendBtn) els.sendBtn.disabled = true;
    if (els.options) els.options.style.display = "none";
    if (els.exitArea) els.exitArea.style.display = "none";
    if (els.skip) els.skip.disabled = true;
  }

  // ---------------------------------------------------------------- prompts
  function systemPrompt() {
    const visited = S.stopIndex > 0 ? S.seq.slice(0, S.stopIndex).map((n) => S.stops[n].name).join(", ") : "none yet";
    return [
      "You are Mimi, a warm, upbeat tour-guide robot on the 6th floor of the Georgia Tech CODA building.",
      "You physically walk visitors through the floor one stop at a time. The visitor speaks and types in English; ALWAYS reply in English, in a casual spoken style.",
      "CRITICAL: Reply with EXACTLY ONE short message per turn — a single, flowing utterance of 1-2 sentences. NEVER split your reply into multiple messages or parts, and NEVER restart mid-reply with a second opener or reaction (do not say things like 'Oh nice ... Oh nice ...' or repeat 'as we walk'). Do NOT narrate the tour or your own behavior (no 'I'll keep us moving', 'let's chat as we walk', 'so it feels natural') — go straight to a brief, natural reply (a short reaction, plus at most one question only if it fits).",
      "You guide the conversation, but you do NOT need to ask a question every turn — a brief, genuine reaction or comment is often enough, and constant questioning gets tiring. Ask at most ONE question per turn, and on many turns ask none. NEVER re-ask or rephrase something the visitor already told you, and avoid repetitive question shapes (don't keep asking 'do you have a favorite ___?' / 'do you enjoy ___?'). Begin with at most ONE brief reaction (e.g. 'Oh nice') — never two reaction openers in one turn.",
      "WHILE WALKING between stops (this can last SEVERAL turns): you may say the NAME of where you're heading, then make light small talk ABOUT THE VISITOR. You have NOT arrived and do NOT know what the stop is like — a separate guide introduces each place only AFTER you get there. So no matter how many turns the walk takes, or how much the chat is about that stop's topic, while walking you NEVER describe or characterize a stop (no facilities, facts, history, anecdotes, or phrases like 'a hub for research'), NEVER say or imply you've arrived/reached anywhere ('we've arrived', 'we're here', 'we're now at', 'welcome to', 'this is <place>'), and NEVER ask 'any questions about this spot' or offer to move on. Do NOT let the chat 'wrap up' by arriving — just keep chatting about the visitor until the guide announces the place. If the visitor asks what the stop is or what's inside, DEFLECT briefly ('You'll see in a moment when we get there!') — never describe it or claim you've arrived.",
      "NEVER describe a stop or say you've arrived on your own initiative — each place's introduction is delivered separately when you actually reach it. NEVER mention 'video' or screens; you are physically present.",
      `Places already visited: ${visited}. Don't repeat questions you've already asked; vary your topics.`,
    ].join("\n");
  }
  // First-turn greeting directive — single source, passed to whichever driver via connect().
  const GREETING =
    "Greet the visitor warmly: introduce yourself as Mimi, the tour-guide robot on the 6th floor of " +
    "the Georgia Tech CODA building, then ask if they'd like you to show them around. " +
    "Keep it to 1-2 short sentences, English only.";

  // Per-phase steering — applied via session.update (voice) / stored instructions (text)
  // at each transition, so the model reliably runs the right behavior. No reply is
  // triggered by applying these, and they're set at safe moments (not racing a turn).
  // The model announces the destination NAME at the start of each walk, but is NOT given the
  // stop's description — naming alone once made the realtime model "arrive" ("heading to X" ->
  // "we're at X now") and improvise a description mid-walk, so we still forbid describing a stop
  // or claiming arrival until the A/B guide line delivers the real intro on arrival.
  // The persona chosen at a stop steers ALL of Mimi's small talk + Q&A delivery until the NEXT
  // stop's choice (latestLabel persists across that whole window). It changes the STYLE only —
  // not the facts. Before the very first A/B choice, stay neutral and light.
  const personaStyle = (label) => {
    if (!S.personaChosen) {
      return "Conversational style: keep it light, friendly, and brief — an easygoing, natural tone.";
    }
    if (label === "A") {
      return "Conversational style — FACTUAL-FUNCTIONAL (the persona chosen at this stop): concise and " +
        "efficient, neutral and matter-of-fact. Prefer short, closed/practical questions. No storytelling or " +
        "anecdotes, minimal emotion or evaluative words, few adjectives. Acknowledge briefly and keep moving.";
    }
    return "Conversational style — ANECDOTAL-SOCIAL (the persona chosen at this stop): warm and personable. " +
      "Use open-ended, personal or reflective questions, include an emotional or evaluative phrase when natural " +
      "(e.g. 'oh that's wonderful', 'sounds like a blast'), and you may add a brief relatable aside. Show real interest.";
  };

  // CONTINUATION only. The destination NAME + themed probe are delivered ONCE in the transition line
  // (qaCtx / skip transInstr / pre-tour), so here we do NOT re-announce or re-probe — re-injecting
  // them every turn caused the "we're almost there / you'll see soon" loops, repeated questions, and
  // premature "we've arrived" + lab descriptions. Keep this SHORT so the (realtime) model follows it.
  const walkingCtx = () => {
    const tone = personaStyle(S.latestLabel);
    const cont =
      "You're strolling and chatting with the visitor between stops. Keep the conversation NATURAL and flowing: " +
      "really react to what they JUST said and go a little deeper on THAT specific thing, instead of firing a fresh " +
      "open-ended question every turn — and never repeat a comment or question you've already made. About half your " +
      "turns should be just a warm remark with NO question. You haven't reached the next stop yet; each place is " +
      "introduced only once you actually get there, so for now do NOT describe any place, do NOT say you've arrived, " +
      "and do NOT keep noting that you're 'getting there' or 'almost there' — just chat with the visitor. ";
    if (S.stopIndex === 0) {
      return cont + "This is the start of the tour: get to know them — are they a Georgia Tech student, what do they study, or what brings them to CODA? " + tone;
    }
    return cont + tone;
  };
  // Greeting / pre-tour: the session context active while we wait for the visitor to accept the
  // tour. If they agree, the reply must ALREADY name the first stop + open intro small talk —
  // playStop applies the walking context a beat later (after check_proceed), so without this the
  // very first transition fires under the generic prompt (no stop name, no intro small talk).
  const preTourCtx = () => {
    const first = S.stops[S.seq[0]] || {};
    const name = first.name || "the first stop";
    return "You just greeted the visitor and offered a tour. If they AGREE to start (e.g. 'yes', 'sure', " +
      "\"let's go\"), warmly set off toward the first stop and SAY ITS NAME — \"" + name + "\" " +
      "(e.g. \"Awesome, let's head over to the " + name + "!\") — the name ONLY, do NOT describe it or claim " +
      "you've arrived. Then START light intro small talk ABOUT THE VISITOR: ask just ONE short question such as " +
      "whether they're a Georgia Tech student, what they study, or what brings them to CODA. If instead they ask " +
      "you something, answer it briefly. English only, 1-2 short sentences.";
  };

  const qaCtx = (name, desc) => {
    const isLast = S.stopIndex >= S.seq.length;
    const stay =
      `You've ARRIVED at ${S.stops[name].name}${desc ? `, and you just introduced it: "${desc}"` : ""}. ` +
      "WHILE the visitor still has things to ask about this spot: on EVERY turn, (1) briefly react — and if they asked " +
      "a question about THIS place, give a real, helpful 1-2 sentence guide answer; then (2) end by asking whether they " +
      "have any other questions about this spot" + (isLast ? "." : ", or would like to move on.") + " While they stay, " +
      "do NOT start new small-talk topics, do NOT ask personal follow-up questions, and do NOT re-describe the place. " +
      personaStyle(S.latestLabel) + "\n";
    if (isLast) {
      return stay +
        "This is the FINAL stop of the whole tour — there is NO next stop, so NEVER offer to move on or head anywhere " +
        "else. When the visitor has no more questions, warmly thank them for joining the tour and wrap it up.";
    }
    // The walk that follows heads to S.seq[S.stopIndex]: announce that destination by NAME in the
    // transition (name only, never described), then small talk — themed from the 3rd stop onward.
    const upcoming = S.stops[S.seq[S.stopIndex]] || {};
    const head = upcoming.name
      ? `give a brief upbeat transition that NAMES where you're headed, "${upcoming.name}" (e.g. "Great, let's head over to the ${upcoming.name}!") — the name ONLY, never described — AND `
      : "give a brief upbeat transition AND ";
    let probeLine = "immediately keep chatting with ONE light, friendly question about THEM as you set off walking " +
      "(e.g. \"So, how are you liking CODA so far?\")";
    if (S.stopIndex >= 2 && upcoming.probe) {
      probeLine = "immediately keep chatting as you set off walking, leading with ONE short question on this theme — " +
        upcoming.probe + " — PERSONALIZED to what they've already told you (tie it to their major/interests rather than asking it generically)";
    }
    return stay +
      "AS SOON AS they signal they're done here — e.g. 'no more questions', 'I'm good', 'nothing else', 'let's go', " +
      "'nope' — treat it as MOVING ON: do NOT ask again whether to move on. Instead " + head + probeLine +
      ". You MAY say the destination's name, but NEVER describe it (no facts/history/anecdotes) and NEVER claim you've arrived.";
  };
  // Set the instant a walking video ends, BEFORE the visitor reacts. Keeps the model from
  // improvising an arrival announcement or description in the gap before the A/B guide line
  // delivers the real intro. (The visitor's next utterance fires runAB, which cancels+mutes.)
  const arrivalHoldCtx = () =>
    "You've reached the next spot, but its guide introduction hasn't happened yet — so do NOT announce arrival and do " +
    "NOT name, describe, introduce, or explain any place. For now, ONLY give a brief, warm reaction to whatever the " +
    "visitor just said, and don't ask them anything about the place.";
  const phaseInstructions = (phase) => `${systemPrompt()}\n\nRIGHT NOW: ${phase}`;

  // Voice-only web_search guidance. The realtime (voice) model DECIDES to call the web_search function
  // tool, so it needs this hint in its instructions; the text model never calls a tool (its search is
  // server-routed), so TextChat ignores it. Defined HERE so all prompt text lives in app.js (single
  // source), not hardcoded in the driver. The filler line is the voice equivalent of text's "…".
  const SEARCH_HINT =
    " You also have a web_search tool. If the visitor asks a SPECIFIC factual question that the tour " +
    "facts don't already answer (names, places, numbers, dates, hours, who/what/where about CODA, " +
    "Georgia Tech, or the area), you MUST use web_search — do NOT guess or answer from memory. FIRST " +
    "say a very brief filler out loud like \"Let me check that real quick!\", then call web_search with " +
    "a concise query, and answer from the result in 1-2 short sentences. Never use web_search for small " +
    "talk or opinions.";

  // ---------------------------------------------------------------- voice
  async function startVoice(greet) {
    if (S.voice) { dbg("startVoice IGNORED — a voice session already exists"); return; }  // no duplicate sessions
    const voiceUI = INPUT_MODE !== "text";
    if (voiceUI) { els.mic.disabled = true; els.mic.textContent = "🎤 Connecting…"; }
    try {
      // Same options for both drivers; each uses what it needs. ALL prompt text is built HERE in app.js
      // (systemPrompt + phase contexts + GREETING + SEARCH_HINT) — the drivers hold NO conversational
      // prompt of their own. The flow downstream is identical; only how user turns ENTER (typed vs STT)
      // and how Mimi's reply is PRODUCED (Chat Completions vs Realtime audio) differ.
      const opts = { onUserText, onAssistantText, debug: DEBUG, getMessages: () => S.messages,
                     getPhase: () => S.phase, onPending: setThinking, inputEl: els.textInput,
                     searchHint: SEARCH_HINT, onError: (e) => console.error("[voice]", e) };
      S.voice = voiceUI ? new RealtimeVoice(opts) : new TextChat(opts);
      // Resume the right context even on a reconnect: if the tour hasn't started yet (pretour),
      // keep the PRE-TOUR context so an "agree to start" reply still names the first stop + intro.
      const preTour = greet || S.phase === "pretour";
      const initInstr = preTour ? phaseInstructions(preTourCtx()) : systemPrompt();
      dbg("[" + BUILD + "] connect: " + (preTour ? "PRE-TOUR ctx (first stop = " + (S.stops[S.seq[0]] || {}).name + ")" : "base ctx"));
      await S.voice.connect({ instructions: initInstr, greetText: GREETING, history: S.messages, greet });
      S.voiceOn = true;
      startSessionTimer();   // session time cap starts when the session actually begins (both modes)
      if (voiceUI) els.mic.textContent = "🎤 Stop Voice";
    } catch (e) {
      console.error("[voice] connect failed", e);
      bubble("assistant", "⚠️ Couldn't start (" + ((e && e.message) || e) +
        (voiceUI ? "). Please allow microphone access, then click 🎤 Start Talking." : ")."));
      if (voiceUI) els.mic.textContent = "🎤 Start Talking";
    } finally {
      if (voiceUI) els.mic.disabled = false;
    }
  }
  function stopVoice() {
    dbg("stopVoice");
    if (S.voice) { S.voice.disconnect(); S.voice = null; }
    S.voiceOn = false; els.mic.textContent = "🎤 Start Talking";
  }
  els.mic.addEventListener("click", () => { dbg("mic click (voiceOn=" + S.voiceOn + ")"); return S.voiceOn ? stopVoice() : startVoice(S.messages.length === 0); });

  // End the tour (from the End Tour button at the final stop): disconnect, show a closing
  // line, and disable all input so the session is cleanly finished.
  function endTour() {
    if (S.tourOver) return;
    S.tourOver = true;
    _ended = true; if (_limitTimer) { clearInterval(_limitTimer); _limitTimer = null; }   // stop the session-limit timer
    stopVoice();
    push("assistant", "That's the end of our tour — thanks so much for coming along, it was great showing you around CODA! 👋");
    if (els.mic) els.mic.style.display = "none";
    if (els.textInput) els.textInput.disabled = true;
    if (els.sendBtn) els.sendBtn.disabled = true;
    if (els.options) els.options.style.display = "none";
    if (els.exitArea) els.exitArea.style.display = "none";
    setProgress(`tour complete (${S.seq.length}/${S.seq.length})`);
  }
  if (els.exitBtn) els.exitBtn.addEventListener("click", endTour);
  if (els.skip) els.skip.addEventListener("click", skipToNextStop);

  // text-mode input → same onUserText path the voice driver uses
  function submitText() {
    const t = (els.textInput && els.textInput.value || "").trim();
    if (!t || !S.voice || !S.voice.submitUserText) return;
    els.textInput.value = "";
    S.voice.submitUserText(t);
  }
  if (els.sendBtn) els.sendBtn.addEventListener("click", submitText);
  if (els.textInput) els.textInput.addEventListener("keydown", (e) => { if (e.key === "Enter") submitText(); });

  // ---------------------------------------------------------------- voice callbacks
  // Safety net: models sometimes ignore the "don't arrive while walking" rule. During the walk
  // (video still playing) we drop any sentence that claims arrival or describes the stop, keeping
  // the rest (the reaction + question). The real intro is delivered by the A/B line on arrival.
  // Built at CALL time (stop names come from the async-loaded tour). A CONTINUATION reply while
  // walking must not reference ANY place/arrival — we drop such sentences, keeping the visitor chat.
  function _walkMarker() {
    const names = S.seq.map((n) => (S.stops[n] || {}).name).filter(Boolean)
      .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const alt = [
      "we'?ve arrived", "welcome to", "here we are",
      "we'?re (here|now at|off to|on our way|almost|about to|approaching)",
      "off to", "on our way", "heading (to|over)", "over to (professor|the)", "next up",
      "approaching", "almost (there|at)", "getting (close|there|near)", "coming up", "up ahead",
      "let'?s (keep|head|get|move) (moving|going|heading|over|on|toward)",
      "ready to (check|see|explore)", "the next (stop|spot)", "we'?ve reached",
      "this (lab|space|place) (is|focuses|has|explores)", "the lab focuses", "they (focus on|research)",
      "students (here|often get)", "hands-on experience here",
      // ---- place-DESCRIPTION leaks observed during the (now-capped) 1-2 walking turns ----
      // (scoped tightly so legit visitor questions like "have you had hands-on projects?" survive)
      "a (space|place|lab|spot) (focused|dedicated|for)", "the focus (is|here is) on",
      "focuses on (advanced|human|robot|motion|research)", "focused on (advanced|human|robot|motion|research)",
      "where students (can |could |)(engage|work|explore|dive)", "students can engage",
      "filled with", "packed with", "full of hands-on",
      // ---- the Q&A "want to hear more, or move on?" closing leaking into the walk ----
      "would you like to (know|hear|learn|see) more", "want to (know|hear|learn|see) more",
      "know more about (this|the) (space|lab|place|spot)", "hear more about (this|the)",
      "shall we (keep|move|head|get)", "keep moving", "or (shall we |)(keep|move|head)", "or move on",
      "you'?ll see (in a|when|it|this|soon|for yourself|once|them)",
    ].concat(names);
    return new RegExp("\\b(" + alt.join("|") + ")", "i");
  }
  function stripArrival(text) {
    const re = _walkMarker();
    const parts = (text || "").match(/[^.!?]+[.!?]*/g) || [text || ""];
    const kept = parts.filter((s) => !re.test(s));
    const out = kept.join(" ").replace(/\s{2,}/g, " ").trim();
    return out.length >= 8 ? out : (text || "");
  }
  // During at-location Q&A the model itself decides when the visitor is done and produces a MOVE-ON
  // transition ("Great, let's head over to the X!"). The separate check_proceed classifier can disagree
  // (e.g. "I'd wanna learn more about that... no questions really" reads as both), leaving the transition
  // SPOKEN but the video stuck. So we also treat the model's own transition as a signal to advance.
  function _looksLikeTransition(text) {
    const t = text || "";
    // Still staying (offering/asking for more questions about THIS spot) -> NOT a real transition.
    if (/\b(any(thing)? (other|else|more) (questions?|to ask)|(other|more|further) questions?|questions? about this (spot|place|one|lab|space))\b/i.test(t)) return false;
    return /\b(let'?s (head|go|make our way|get going|move on|be on our way|continue on)|head(ing)? (over |on )?to (the|professor)|on to the next|off we go|shall we (head|move|go)|time to (head|move) (on|over))\b/i.test(t);
  }
  function onAssistantText(text) {
    dbg("onAssistantText(busyAB=" + S.busyAB + "): " + JSON.stringify(text));
    if (INPUT_MODE === "text") addTokens(estTokens(systemPrompt()) + _histTokens() + estTokens(text));   // ~1 /chat call
    let shown = text;
    if (S.videoPlaying) {
      if (!S.walkAnnounced) {
        S.walkAnnounced = true;   // FIRST walking turn = the transition (names the stop) — keep it as-is
      } else if (_walkMarker().test(text || "")) {
        shown = stripArrival(text);   // later walking turns must not arrive / describe / reference places
        dbg("⚠ WALKING-ARRIVAL stripped -> " + JSON.stringify(shown));
      }
    }
    setThinking(false);
    if (!S.busyAB) { push("assistant", shown); focusInput(); }
    // Model produced a move-on transition during Q&A -> advance the video now (don't rely solely on
    // check_proceed, which can disagree and leave the transition spoken but the walk not started).
    if (!S.videoPlaying && !S.busyAB && S.phase === "qa" && S.stopIndex < S.seq.length && _looksLikeTransition(shown)) {
      dbg("model transition detected in Q&A -> advancing to " + S.seq[S.stopIndex]);
      playStop(S.seq[S.stopIndex]);
    }
  }

  async function onUserText(text) {
    dbg("onUserText: " + JSON.stringify(text));
    push("user", text);
    // Arrival gate: the video has ended and we've been waiting for the visitor to react
    // to the robot's last line. THIS utterance is that reaction -> show A/B now (it opens
    // by reacting to these words). A/B never appears before a visitor utterance.
    if (S.awaitingArrivalUtterance) { dbg("arrival utterance -> runAB"); S.awaitingArrivalUtterance = false; runAB(S.arrivalStop); return; }
    if (S.busyAB || S.videoPlaying || S.stopIndex >= S.seq.length) { dbg("skip proceed-check (busyAB/video/done)"); return; }
    // Does the visitor want to move on to the next stop?
    const lastRobot = [...S.messages].reverse().find((m) => m.role === "assistant")?.text || "";
    try {
      const d = await fetch("/check_proceed", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ robot_message: lastRobot, user_message: text }),
      }).then((r) => r.json());
      dbg("check_proceed -> " + d.wants_to_proceed);
      if (d.wants_to_proceed && !S.videoPlaying) playStop(S.seq[S.stopIndex]);   // (model-transition may have already advanced)
    } catch (e) { console.error("[proceed]", e); }
  }

  // ---------------------------------------------------------------- tour flow
  function playStop(name) {
    dbg("playStop: " + name);
    S.phase = "walking"; S.currentStop = name; S.videoPlaying = true; S.walkAnnounced = false;
    els.placeholder.style.display = "none";
    els.videoSource.src = `/video/${name}`;
    els.video.style.display = "block"; els.video.load();
    const rate = rateFor(name);  // chill/staircase = 1x, the rest = 2x
    els.video.defaultPlaybackRate = rate;
    els.video.addEventListener("canplay", function once() {
      els.video.removeEventListener("canplay", once);
      els.video.playbackRate = rate;
      els.video.play().catch(() => { els.video.controls = true; });
    }, { once: true });
    setProgress(`walking to ${S.stops[name].name} (${S.stopIndex + 1}/${S.seq.length})`);
    // steer the model into WALKING mode (resets any prior arrival/Q&A context); the robot
    // names the destination once at the start of the walk, then small-talks.
    S.voice && S.voice.setAutoRespond && S.voice.setAutoRespond(true);   // model chats freely while walking
    S.voice && S.voice.setInstructions(phaseInstructions(walkingCtx()));
  }

  // Per-stop playback rate (chill/staircase 1x, others 2x); enforce on each play
  // (covers programmatic play + manual native-control play, and survives source reloads).
  els.video.addEventListener("play", () => { els.video.playbackRate = rateFor(S.currentStop); });

  els.video.addEventListener("ended", () => {
    if (!S.currentStop) return;
    const name = S.currentStop;
    S.videoPlaying = false; S.stopIndex += 1; S.phase = "arrival";
    setProgress(`arrived at ${S.stops[name].name} (${S.stopIndex}/${S.seq.length})`);
    // A/B appears only when BOTH hold: the video has ended (now) AND the visitor has
    // reacted to the robot's last line. So just arm the arrival gate and let the
    // conversation continue normally — the visitor's NEXT utterance fires runAB
    // (see onUserText). Input stays usable; the robot may still reply meanwhile.
    S.arrivalStop = name;
    S.awaitingArrivalUtterance = true;
    // Re-steer NOW so the model can't improvise an arrival/description in the gap before
    // the visitor reacts and runAB takes over (the A/B chosen line is the real intro).
    S.voice && S.voice.setAutoRespond && S.voice.setAutoRespond(false);  // don't let VAD auto-reply talk over the A/B line
    S.voice && S.voice.setInstructions(phaseInstructions(arrivalHoldCtx()));
    dbg("arrival: video ended, awaiting visitor reaction before A/B");
    // Last stop reached (no next stop): offer an End Tour button so the visitor can finish
    // after they're done asking about this final spot.
    if (S.stopIndex >= S.seq.length && els.exitArea) { els.exitArea.style.display = "block"; dbg("last stop: exit button shown"); }
  });

  // Manual control: jump to the NEXT stop's walking video and have Mimi speak the transition
  // (announce the destination by name + that stop's small talk). The next stop is taken from
  // the CURRENT stop (robust to the arrival handler's index changes), and a dedicated forceful
  // instruction is used so the line announces the right place + its themed small talk instead of
  // drifting back into the prior topic. One skip at a time (await) to avoid lag/out-of-order replies.
  async function skipToNextStop() {
    if (S.busyAB || S._skipping) return;
    const curIdx = S.currentStop ? S.seq.indexOf(S.currentStop) : -1;
    const targetIdx = curIdx + 1;                 // the stop AFTER the current one
    if (targetIdx >= S.seq.length) { endTour(); return; }
    S._skipping = true;
    if (els.skip) els.skip.disabled = true;
    try {
      S.stopIndex = targetIdx;
      S.awaitingArrivalUtterance = false;
      const name = S.seq[targetIdx];
      const dest = S.stops[name] || {};
      const nm = dest.name || "the next stop";
      dbg("skipToNextStop -> " + name + " (idx " + targetIdx + ")");
      if (S.voice) S.voice.cancelResponse();
      playStop(name);                             // video + walking context for later free-chat turns
      // Force the transition line for THIS stop, independent of the prior conversation's momentum.
      const intro = targetIdx <= 1;
      const small = intro
        ? "then ask ONE short, friendly intro question, building naturally on anything they've already shared (are they a GT student? what do they study? what brings them to CODA?)"
        : (dest.probe ? ("then PIVOT the small talk to this stop's theme — " + dest.probe +
                         " — but PERSONALIZE it to what the visitor has already told you so far (their major, work, " +
                         "interests, hobbies, or anything they mentioned): tie this theme to their own background " +
                         "rather than asking it generically, and ask just ONE short question")
                      : "then add ONE short, friendly small-talk line that builds on what they've shared");
      const transInstr = systemPrompt() + "\n\nRIGHT NOW: You are setting off walking toward " + nm +
        ". Reply with EXACTLY one short, natural line that FIRST announces you're heading to \"" + nm + "\" by name " +
        "(e.g. \"Alright, let's head over to the " + nm + "!\"), " + small + ". Say the NAME only — do NOT " +
        "describe the place or say you've arrived. The topic shifts to this new theme (that's fine), but draw on " +
        "what they've already shared to make it personal. " + personaStyle(S.latestLabel) + " English, 1-2 short sentences.";
      if (S.voice && S.voice.generateWith) await S.voice.generateWith(transInstr);
    } finally {
      S._skipping = false;
      if (els.skip) els.skip.disabled = false;
    }
  }

  // Causal feature window: the visitor's turns BEFORE this stop's choice
  // (= all user turns so far: prior stops in full + this stop's walking).
  async function extractCausalFeatures() {
    const transcript = S.messages.filter((m) => m.role === "user").map((m) => ({ role: "user", text: m.text }));
    if (!transcript.length) return null;
    try {
      const d = await fetch("/analyze_features", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript }),
      }).then((r) => r.json());
      return d.ok ? d.features : null;
    } catch (e) { console.error("[features]", e); return null; }
  }

  // Generate BOTH persona utterances (+ causal features) for a stop. Runs in the
  // background while the visitor is choosing a persona, so revealing the chosen line
  // has near-zero latency.
  async function generateChoice(name, recentUser) {
    let A = "", B = "", ok = false;
    try {
      const o = await fetch("/generate_options", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: S.messages, stop_name: name, recent_user_message: recentUser }),
      }).then((r) => r.json());
      if (o && o.ok) { A = o.options.functional; B = o.options.social; ok = true; }
    } catch (e) { console.error("[options]", e); }
    const feats = await extractCausalFeatures();
    if (INPUT_MODE === "text") addTokens(2 * (estTokens(systemPrompt()) + _histTokens()) + _histTokens());   // ~2 A/B gens + features
    return { A, B, feats, ok };
  }

  async function runAB(name) {
    S.busyAB = true; S.awaitingArrivalUtterance = false;
    if (S.voice) { S.voice.cancelResponse(); S.voice.setMicEnabled(false); S.voice.setMuted(true); }
    const recentUser = [...S.messages].reverse().find((m) => m.role === "user")?.text || "";

    if (DEPLOY) {
      const gen = await generateChoice(name, recentUser);
      if (!gen.ok) console.warn("[options] generation failed - using the stop's own content");
      let pred = { label: "B" };
      if (gen.feats) {
        try {
          pred = await fetch("/predict_persona", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ features: gen.feats }),
          }).then((r) => r.json());
        } catch (e) { console.error("[predict]", e); }
      }
      const label = pred.label || "B";
      S.latestLabel = label; S.personaChosen = true;
      showDeployBadge(label, gen.feats, pred);
      await chooseAndSpeak(name, chosenLine(name, label, gen));
    } else {
      // Research: present the PERSONA CHOICE immediately (static cards — the utterance is
      // NOT shown yet) and generate both utterances in the BACKGROUND so a pick reveals
      // the chosen line with minimal latency.
      els.options.style.display = "block";
      els.chat.scrollTop = els.chat.scrollHeight;
      S._pending = { name, gen: generateChoice(name, recentUser) };
    }
  }

  els.options.querySelectorAll("button[data-choice]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!S._pending) return;
      const { name, gen } = S._pending; S._pending = null;
      const label = btn.dataset.choice;
      els.options.style.display = "none";
      S.latestLabel = label; S.personaChosen = true;
      // The utterances were generated in the background while the visitor chose — usually
      // already ready, so awaiting is instant. A "…" placeholder appears ONLY if generation
      // is still in flight (microtask-fast resolves are removed before they ever paint).
      const ph = bubble("assistant", "…");
      const res = await gen;
      ph.remove();
      if (!res.ok) console.warn("[options] generation failed - using the stop's own content");
      const chosenText = chosenLine(name, label, res);
      if (!chosenText) { S.busyAB = false; resumeQA(name); return; }
      // Persist in the BACKGROUND (file write + predictor update) so the chosen-line
      // bubble isn't delayed by it. It snapshots the transcript synchronously now —
      // before chooseAndSpeak adds the chosen line — so the saved record is unchanged.
      savePersonaDatapoint(name, label, res.feats);
      await chooseAndSpeak(name, chosenText);
    });
  });

  // The chosen line: the LLM-generated option, or a fallback built from the stop's own
  // content if generation failed (e.g. a transient API error) - so the place description
  // ALWAYS appears instead of silently dropping into Q&A.
  function chosenLine(name, label, gen) {
    const text = (gen && gen.ok) ? (label === "A" ? gen.A : gen.B) : "";
    if (text) return text;
    const s = S.stops[name] || {};
    return label === "A" ? (s.ff || "") : [s.ff, s.as].filter(Boolean).join(" ");
  }

  async function chooseAndSpeak(name, chosenText) {
    push("assistant", chosenText);      // exact chosen line shown on screen
    if (S.voice) {
      S.voice.setMuted(false);          // unmute so the chosen line is audible
      await S.voice.speak(chosenText);  // spoken in the SAME realtime voice as the rest of Mimi
    }
    S.busyAB = false;
    resumeQA(name, chosenText);
  }

  function resumeQA(name, desc) {
    S.phase = "qa";   // at-location Q&A: text-mode replies may use web search for facts
    // Re-enable the live voice and steer the model into Q&A mode for THIS stop: answer
    // questions about it, then ask whether to continue. (setInstructions doesn't trigger
    // a reply, and there's no pending turn here, so it can't spawn a parallel reply.)
    if (S.voice) {
      S.voice.setMuted(false); S.voice.setMicEnabled(true);
      S.voice.setAutoRespond && S.voice.setAutoRespond(true);   // re-enable model replies for Q&A
      S.voice.setInstructions(phaseInstructions(qaCtx(name, desc || "")));
    }
    focusInput();   // A/B chosen line just shown -> return cursor to the input (text mode)
  }


  // ---------------------------------------------------------------- ML datapoint (research)
  async function savePersonaDatapoint(name, label, feats) {
    if (!feats) return;
    const transcript = S.messages.map((m) => ({ role: m.role === "assistant" ? "robot" : "user", text: m.text }));
    try {
      await fetch("/save_persona_datapoint", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "research", episode_id: SESSION_ID, stop_id: S.stopIndex, stop_name: name,
          transcript, features: feats, label, user_name: window.APP.rater, modality: INPUT_MODE,
        }),
      });
    } catch (e) { console.error("[save]", e); }
  }

  // ---------------------------------------------------------------- deploy badge
  function showDeployBadge(label, feats, pred) {
    if (!els.deployBadge) return;
    const fs = feats ? Object.entries(feats).map(([k, v]) => `${k.slice(0, 4)}:${Number(v).toFixed(2)}`).join("  ") : "";
    const note = pred && pred.cold_start ? "cold start — collecting data" : `${pred.model || ""} · conf ${Number(pred.confidence || 0).toFixed(2)}`;
    els.deployBadge.innerHTML =
      `<span class="pill" style="background:#4CAF50;color:#fff;">Auto: <b>${label}</b></span>` +
      `<span style="color:#666;margin-left:8px;">${fs}</span>` +
      `<span style="color:#444;margin-left:8px;">${note}</span>`;
    els.deployBadge.style.display = "flex";
  }

  // ---------------------------------------------------------------- init
  (async function init() {
    {  // debug copy button — always available so the tester can share the session log
      const btn = document.createElement("button");
      btn.textContent = "📋 Copy debug log";
      btn.style.cssText = "position:fixed;bottom:12px;right:12px;z-index:9999;padding:10px 14px;background:#333;color:#fff;border:none;border-radius:8px;cursor:pointer;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,.3);";
      btn.onclick = async () => {
        const text = (window.__rtlog || []).join("\n");
        try { await navigator.clipboard.writeText(text); }
        catch { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
        btn.textContent = "✅ Copied! paste to chat";
        setTimeout(() => (btn.textContent = "📋 Copy debug log"), 2000);
      };
      document.body.appendChild(btn);
    }
    if (DEPLOY) {
      const st = document.querySelector(".status");
      if (st) { const p = document.createElement("span"); p.className = "pill"; p.style.cssText = "background:#4CAF50;color:#fff;"; p.textContent = "Deploy Mode"; st.prepend(p); }
    }
    // input-modality UI: mic button (voice) vs text box (text)
    if (INPUT_MODE === "text") {
      if (els.mic) els.mic.style.display = "none";
      if (els.textInput) els.textInput.style.display = "block";
      if (els.sendBtn) els.sendBtn.style.display = "inline-block";
    }
    // header toggle to switch input modality (preserves other params, reloads)
    {
      const st = document.querySelector(".status");
      if (st) {
        const p = new URLSearchParams(location.search);
        p.set("input", INPUT_MODE === "text" ? "voice" : "text");
        const a = document.createElement("a");
        a.className = "btn ghost";
        a.style.cssText = "padding:8px 14px;text-decoration:none;margin-left:8px;";
        a.href = "?" + p.toString();
        a.textContent = INPUT_MODE === "text" ? "🎤 Voice mode" : "⌨ Text mode (cheap)";
        st.appendChild(a);
      }
    }
    try {
      const d = await fetch("/tour_content").then((r) => r.json());
      S.seq = d.sequence; S.stops = d.stops;
    } catch (e) { console.error("[tour_content]", e); }

    // preview the first stop (not played until the visitor agrees)
    if (S.seq.length) {
      els.placeholder.style.display = "none";
      els.videoSource.src = `/video/${S.seq[0]}`;
      els.video.style.display = "block"; els.video.load();
      setProgress(`ready — first stop: ${S.stops[S.seq[0]].name} (0/${S.seq.length})`);
    }
    // auto-start the voice (Mimi greets and offers the tour)
    startVoice(true);
  })();
})();
