/*
 * Tour orchestration.
 *
 * Per stop:  WALKING (voice small talk over the video)  →  ARRIVED  →
 *            A/B (research: human picks FF/AS = the label;  deploy: model auto-picks)  →
 *            chosen line spoken in Mimi's realtime voice  →  Q&A (voice)  →  next stop.
 *
 * The model input is CAUSAL: only the visitor's turns BEFORE this stop's choice
 * (prior stops + this stop's walking). Research mode saves them with the chosen label.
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

  const BUILD = "wctx-v36-consent-res";   // bump when app.js changes; logged at connect to spot stale caches
  const MODE = (window.APP && window.APP.mode) || "research";
  const DEPLOY = MODE === "deploy";
  const DEBUG = new URLSearchParams(location.search).has("debug");
  // Input modality: only the DRIVER changes; the entire flow below is identical, so
  // a clean text-mode run double-checks the voice flow. (?input=text = cheap testing.)
  const INPUT_MODE = new URLSearchParams(location.search).get("input") === "text" ? "text" : "voice";
  // Turn-taking: push-to-talk (tap to talk / tap to send) on phones, server VAD on desktop.
  // Override with ?ptt=1 or ?ptt=0.
  const IS_M = document.body.classList.contains("m");   // phone layout (see index.html)
  const _pttQ = new URLSearchParams(location.search).get("ptt");
  const PTT = INPUT_MODE === "voice" && (_pttQ === "1" ? true : _pttQ === "0" ? false : IS_M);
  const VIDEO_RATE = 1.0;  // the v2 walk segments are already sped up 2x in the file, so play them as-is
  const SLOW_STOPS = new Set();
  const rateFor = (name) => (SLOW_STOPS.has(name) ? 1.0 : VIDEO_RATE);
  const SESSION_ID = (crypto && crypto.randomUUID) ? crypto.randomUUID() : "s-" + Date.now();

  const S = {
    seq: [], stops: {},
    practice: new Set(),   // stops that are a PRACTICE round: the visitor hears A then B, nothing is saved
    farewell: null,        // video id played after End Tour
    messages: [],          // {role:"user"|"assistant", text}
    voice: null, voiceOn: false,
    stopIndex: 0,          // index of the NEXT stop to visit
    currentStop: null,
    videoPlaying: false,
    busyAB: false,                   // an A/B decision is in progress
    awaitingArrivalUtterance: false, // video ended; A/B waits until the visitor reacts
    arrivalStop: null,               // the stop we arrived at (A/B is generated for it)
    latestLabel: "B",      // last chosen/predicted persona (drives walking style)
    ratings: {},           // stop name -> { interest, fatigue } (1-7), asked before each persona box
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
  // Practice stops are not counted: progress and saved stop_id number only the real tour stops.
  const isPractice = (n) => S.practice.has(n);
  const realTotal = () => S.seq.filter((n) => !isPractice(n)).length;
  const realNo = (n) => S.seq.slice(0, S.seq.indexOf(n) + 1).filter((x) => !isPractice(x)).length;
  const stopNo = (n) => (isPractice(n) ? "practice" : `${realNo(n)}/${realTotal()}`);
  // Status line text: the place only. Practice: "Chill Space". Main tour: "Shuffleboard Table (1/8)".
  const stopLabel = (n) => (isPractice(n) ? S.stops[n].name : `${S.stops[n].name} (${realNo(n)}/${realTotal()})`);
  const vidOf = (n) => (S.stops[n] && S.stops[n].video) || n;
  // Every status line starts with the stage chip, so the current stage is always on screen.
  const stageChip = () => {
    const n = S.currentStop || S.seq[0];
    if (!S.tourOver && n && isPractice(n)) return '<span class="stage-chip practice">Practice session</span>';
    return '<span class="stage-chip tour">Main tour</span>';
  };
  const setProgress = (txt) => { if (els.progress) els.progress.innerHTML = `${stageChip()}${txt}`; };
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
    _fill("lpTimeFill", left / SESSION_MS, left <= 60000 ? "#E5564A" : left <= WARN_MS ? "#D97757" : "#D4A27F");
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
    try { stopVoice(); hideDock(); } catch (_) {}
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
      "Do NOT use a preamble: never say a line about what you are about to do, think about, or look up before your reply (no 'let me think', 'let me put on my tour guide voice', 'I'm thinking about what you might want to notice'). Your reply IS the answer, from its first word. The only exception is the short filler right before a web search.",
      "You guide the conversation, but you do NOT need to ask a question every turn — a brief, genuine reaction or comment is often enough, and constant questioning gets tiring. Ask at most ONE question per turn, and on many turns ask none. NEVER re-ask or rephrase something the visitor already told you, and avoid repetitive question shapes (don't keep asking 'do you have a favorite ___?' / 'do you enjoy ___?'). Begin with at most ONE brief reaction (e.g. 'Oh nice') — never two reaction openers in one turn.",
      "WHILE WALKING between stops (this can last SEVERAL turns): you say the NAME of where you're heading ONCE, at the start of the walk, then make light small talk ABOUT THE VISITOR without naming it again. You have NOT arrived and do NOT know what the stop is like — a separate guide introduces each place only AFTER you get there. So no matter how many turns the walk takes, or how much the chat is about that stop's topic, while walking you NEVER describe or characterize a stop (no facilities, facts, history, anecdotes, or phrases like 'a hub for research'), NEVER say or imply you've arrived/reached anywhere ('we've arrived', 'we're here', 'we're now at', 'welcome to', 'this is <place>'), and NEVER ask 'any questions about this spot' or offer to move on. Do NOT let the chat 'wrap up' by arriving — just keep chatting about the visitor until the guide announces the place. If the visitor asks what the stop is or what's inside, DEFLECT briefly ('You'll see in a moment when we get there!') — never describe it or claim you've arrived.",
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
      "introduced only once you actually get there, so for now do NOT describe any place and do NOT say you've arrived. " +
      "The destination has ALREADY been announced: do NOT say its name again, and do NOT mention walking, heading " +
      "there, or being on the way ('heading to', 'cruising toward', 'getting there', 'almost there') unless the " +
      "visitor asks where you are going — just chat with the visitor. " +
      "If the visitor asks you to repeat or says they did not catch you, ask your LAST QUESTION again in shorter, " +
      "simpler words — the question only, nothing about the destination. ";
    if (S.stopIndex === 0) {
      return cont + "This is the start of the tour: get to know them — are they a Georgia Tech student or do they work somewhere, what do they study or do, and is this their first time in the CODA building? " + tone;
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
      "whether they're a Georgia Tech student or working somewhere, what they study or do, or whether this is their first time in the CODA building. If instead they ask " +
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
    // Practice stop: the Stage 2 card comes up next, so the move-on line only closes the practice.
    // The line that names the first main-tour stop is spoken after the card is passed (skipToNextStop).
    if (needStage2(S.seq[S.stopIndex])) {
      return stay +
        "AS SOON AS they signal they're done here — e.g. 'no more questions', 'I'm good', 'nothing else', 'let's go', " +
        "'nope' — do NOT ask again whether to move on. Reply with ONE short line saying that this was the end of the " +
        "practice and the main tour comes next (e.g. \"Great, that wraps up the practice. The main tour is next!\"). " +
        "Do NOT name or describe the next place, do NOT say you are heading anywhere, and do NOT ask a question.";
    }
    const head = upcoming.name
      ? `give a brief upbeat transition that NAMES where you're headed, "${upcoming.name}" (e.g. "Great, let's head over to the ${upcoming.name}!") — the name ONLY, never described — AND `
      : "give a brief upbeat transition AND ";
    let probeLine = "immediately keep chatting with ONE light, friendly question about THEM as you set off walking " +
      "(e.g. \"So, how are you liking CODA so far?\")";
    if (upcoming.probe) {
      probeLine = "immediately keep chatting as you set off walking, leading with ONE short question on this theme — " +
        upcoming.probe + " — PERSONALIZED to what they've already told you (tie it to their major, job, or interests rather than asking it generically). If they have told you nothing about themselves yet, ask it plainly — NEVER invent facts about them";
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

  // ---------------------------------------------------------------- talk dock (PTT)
  // Voice-assistant style control: one round mic button + a status line.
  // States: off | connecting | greeting | idle | listening | thinking | speaking | locked | waiting
  // "greeting": Mimi speaks FIRST. The button stays locked until her welcome has finished
  // (no talking first, no interrupting the welcome); then a one-time "Your turn" cue.
  const MIC_SVG = '<svg viewBox="0 0 24 24" width="30" height="30" aria-hidden="true"><path fill="currentColor" d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2Z"/></svg>';
  const STOP_SVG = '<svg viewBox="0 0 24 24" width="26" height="26" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="3" fill="currentColor"/></svg>';
  const DOCK_LABEL = {
    off: "Tap to start voice", connecting: "Connecting…", idle: "Tap to talk",
    listening: "Listening… tap to send", thinking: "Thinking…",
    speaking: "Mimi is speaking · tap to interrupt", locked: "Mimi is speaking…",
    greeting: "Mimi is saying hello…",
    waiting: "",   // persona box is open: the visitor answers in the box, not with the talk button
  };
  const dock = { el: null, btn: null, label: null, state: "off", speaking: false, thinkTimer: null, raf: 0, an: null,
                 greeting: false, greetHeard: false, greetTimers: [], yourTurn: false };
  if (PTT) {
    document.body.classList.add("ptt");
    const d = document.createElement("div");
    d.id = "voiceDock";
    d.innerHTML =
      '<div class="vd-label" id="vdLabel"></div>' +
      '<button type="button" class="vd-btn" id="vdBtn" aria-label="Talk">' +
      '<span class="vd-ring"></span><span class="vd-icon"></span>' +
      '<span class="vd-bars"><i></i><i></i><i></i><i></i></span></button>';
    document.body.appendChild(d);
    dock.el = d; dock.btn = d.querySelector("#vdBtn"); dock.label = d.querySelector("#vdLabel");
    dock.btn.addEventListener("click", onDockTap);
    setDock("off");
  }
  function setDock(state) {
    if (!dock.el) return;
    dock.state = state;
    dock.el.dataset.state = state;
    const turnCue = state === "idle" && dock.yourTurn;
    dock.el.classList.toggle("your-turn", turnCue);
    dock.label.textContent = turnCue ? "Your turn — tap to talk" : (DOCK_LABEL[state] || "");
    dock.el.querySelector(".vd-icon").innerHTML = state === "listening" ? STOP_SVG : MIC_SVG;
    dock.btn.disabled = state === "connecting" || state === "locked" || state === "greeting" || state === "waiting";
    if (state !== "thinking" && dock.thinkTimer) { clearTimeout(dock.thinkTimer); dock.thinkTimer = null; }
    if (state === "listening") startLevel(); else stopLevel();
  }
  // Resting state when nothing else is going on.
  function settleDock() {
    if (!dock.el || dock.state === "off" || dock.state === "connecting" || dock.state === "listening") return;
    if (dock.greeting) return setDock("greeting");   // welcome still playing (or about to start)
    // talk button off: "locked" while the A/B line plays (no barge-in), "waiting" while the persona box is open
    if (S.voice && S.voice.micAllowed === false) return setDock(dock.speaking ? "locked" : "waiting");
    if (dock.speaking) return setDock("speaking");
    if (dock.state === "thinking") return;   // wait for the reply (or the timeout)
    setDock("idle");
  }
  // Lock the button for Mimi's welcome. Unlocks when her greeting audio has played and stopped.
  // Safety: if no greeting audio starts within 8 s (e.g. audio blocked), unlock anyway; and never
  // keep it locked longer than 40 s in total.
  function beginGreetingLock() {
    if (!dock.el) return;
    dock.greeting = true; dock.greetHeard = false; dock.yourTurn = false;
    dock.greetTimers.forEach(clearTimeout);
    dock.greetTimers = [
      setTimeout(() => { if (dock.greeting && !dock.greetHeard) endGreetingLock("no greeting audio within 8s"); }, 8000),
      setTimeout(() => { if (dock.greeting) endGreetingLock("40s cap"); }, 40000),
    ];
    dbg("dock: greeting lock ON");
  }
  function endGreetingLock(why) {
    if (!dock.greeting) return;
    dock.greeting = false; dock.greetTimers.forEach(clearTimeout); dock.greetTimers = [];
    dock.yourTurn = true;   // one-time cue until the visitor's first tap
    dbg("dock: greeting lock OFF (" + why + ")");
    settleDock();
  }
  function onDockTap() {
    dbg("dock tap (state=" + dock.state + ")");
    if (dock.greeting) return;   // button is disabled anyway; belt and braces
    if (!S.voiceOn || !S.voice) { startVoice(S.messages.length === 0); return; }
    if (dock.state === "listening") {
      const sent = S.voice.stopTalking();
      if (sent) {
        setDock("thinking");
        dock.thinkTimer = setTimeout(() => { if (dock.state === "thinking") { dock.state = "idle"; settleDock(); } }, 12000);
      } else setDock("idle");
      return;
    }
    if (S.voice.startTalking()) { dock.speaking = false; dock.yourTurn = false; setDock("listening"); }
  }
  // Live mic level -> CSS var --lvl (0..1) so the ring breathes with the voice.
  function startLevel() {
    try {
      const ms = S.voice && S.voice.micStream; if (!ms) return;
      if (!dock.an) {
        const AC = window.AudioContext || window.webkitAudioContext;
        const ctx = new AC();
        const an = ctx.createAnalyser(); an.fftSize = 512;
        ctx.createMediaStreamSource(ms).connect(an);
        dock.an = { ctx, an, buf: new Uint8Array(an.fftSize) };
      }
      if (dock.an.ctx.state === "suspended") dock.an.ctx.resume();
      const loop = () => {
        const { an, buf } = dock.an; an.getByteTimeDomainData(buf);
        let sum = 0; for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
        const lvl = Math.min(1, Math.sqrt(sum / buf.length) * 6);
        dock.btn.style.setProperty("--lvl", lvl.toFixed(3));
        dock.raf = requestAnimationFrame(loop);
      };
      cancelAnimationFrame(dock.raf); loop();
    } catch (e) { dbg("level meter unavailable: " + e); }
  }
  function stopLevel() { cancelAnimationFrame(dock.raf); dock.raf = 0; if (dock.btn) dock.btn.style.setProperty("--lvl", "0"); }
  function hideDock() { if (dock.el) { stopLevel(); dock.el.style.display = "none"; } }

  // ---------------------------------------------------------------- voice
  async function startVoice(greet) {
    if (S.voice) { dbg("startVoice IGNORED — a voice session already exists"); return; }  // no duplicate sessions
    const voiceUI = INPUT_MODE !== "text";
    if (voiceUI) { els.mic.disabled = true; els.mic.textContent = "🎤 Connecting…"; }
    setDock("connecting");
    try {
      // Same options for both drivers; each uses what it needs. ALL prompt text is built HERE in app.js
      // (systemPrompt + phase contexts + GREETING + SEARCH_HINT) — the drivers hold NO conversational
      // prompt of their own. The flow downstream is identical; only how user turns ENTER (typed vs STT)
      // and how Mimi's reply is PRODUCED (Chat Completions vs Realtime audio) differ.
      const opts = { onUserText, onAssistantText, debug: DEBUG, getMessages: () => S.messages,
                     getPhase: () => S.phase, onPending: setThinking, inputEl: els.textInput,
                     searchHint: SEARCH_HINT, onError: (e) => console.error("[voice]", e),
                     pushToTalk: PTT,
                     onSpeaking: (on) => {
                       dock.speaking = on;
                       if (dock.greeting) { if (on) dock.greetHeard = true; else if (dock.greetHeard) { endGreetingLock("welcome finished"); return; } }
                       if (on && dock.state === "thinking") dock.state = "idle";
                       settleDock();
                     },
                     onMicAllowed: () => settleDock(),
                     onUserTranscribed: () => { if (dock.state === "thinking" && S.voice && S.voice._autoRespond === false) { dock.state = "idle"; settleDock(); } } };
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
      if (PTT && greet) beginGreetingLock();   // Mimi speaks first: lock until her welcome ends
      setDock("idle"); settleDock();
    } catch (e) {
      console.error("[voice] connect failed", e);
      bubble("assistant", "⚠️ Couldn't start (" + ((e && e.message) || e) +
        (voiceUI ? "). Please allow microphone access, then click 🎤 Start Talking." : ")."));
      if (voiceUI) els.mic.textContent = "🎤 Start Talking";
      setDock("off");
    } finally {
      if (voiceUI) els.mic.disabled = false;
    }
  }
  function stopVoice() {
    dbg("stopVoice");
    if (S.voice) { S.voice.disconnect(); S.voice = null; }
    S.voiceOn = false; els.mic.textContent = "🎤 Start Talking";
    dock.speaking = false; setDock("off");
  }
  els.mic.addEventListener("click", () => { dbg("mic click (voiceOn=" + S.voiceOn + ")"); return S.voiceOn ? stopVoice() : startVoice(S.messages.length === 0); });

  // End the tour (from the End Tour button at the final stop): disconnect, show a closing
  // line, and disable all input so the session is cleanly finished.
  function endTour() {
    if (S.tourOver) return;
    S.tourOver = true;
    _ended = true; if (_limitTimer) { clearInterval(_limitTimer); _limitTimer = null; }   // stop the session-limit timer
    stopVoice(); hideDock();
    push("assistant", "That's the end of our tour — thanks so much for coming along, it was great showing you around CODA! 👋");
    if (els.mic) els.mic.style.display = "none";
    if (els.textInput) els.textInput.disabled = true;
    if (els.sendBtn) els.sendBtn.disabled = true;
    if (els.options) els.options.style.display = "none";
    if (els.exitArea) els.exitArea.style.display = "none";
    setProgress("Tour complete");
    if (els.skip) els.skip.disabled = true;   // nothing left to skip to
    if ($("backBtn")) $("backBtn").disabled = true;
    if (S.farewell) {   // closing clip (no arrival handling: currentStop is cleared)
      S.currentStop = null; S.videoPlaying = false;
      els.videoSource.src = `/video/${S.farewell}`;
      els.video.load(); els.video.muted = true;
      const p = els.video.play(); if (p && p.catch) p.catch(() => {});
    }
  }
  if (els.exitBtn) els.exitBtn.addEventListener("click", endTour);
  if (els.skip) els.skip.addEventListener("click", nextStep);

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

  // Phones (video-only view): the native play bar is hidden by default — at each walk start
  // and on arrival — and appears only when the visitor taps the video.
  const IS_PHONE = IS_M;
  if (IS_PHONE) {
    els.video.controls = false;
    els.video.addEventListener("click", () => { if (!els.video.controls) els.video.controls = true; });
  }

  // ---------------------------------------------------------------- tour flow
  function playStop(name) {
    // first main-tour stop: the Stage 2 card comes first, the walk starts when it is passed
    // (skipToNextStop also speaks the line that names the stop: it was held back while the card was up)
    if (needStage2(name)) { stage2Gate(name).then((ok) => { if (ok) skipToNextStop(); }); return; }
    dbg("playStop: " + name);
    if (dock.yourTurn) { dock.yourTurn = false; settleDock(); }   // the Q&A cue ends when the walk starts (Skip)
    S.phase = "walking"; S.currentStop = name; S.videoPlaying = true; S.walkAnnounced = false;
    els.placeholder.style.display = "none";
    els.videoSource.src = `/video/${vidOf(name)}`;
    els.video.style.display = "block"; els.video.load();
    const rate = rateFor(name);  // chill/staircase = 1x, the rest = 2x
    els.video.defaultPlaybackRate = rate;
    // Call play() right away instead of waiting for "canplay": iOS Safari does not buffer
    // after load() until play() is called, so "canplay" never fired there and the walk
    // (and its "ended" -> arrival) never started on phones. The "play" listener below sets the rate.
    els.video.playbackRate = rate;
    if (IS_PHONE) els.video.controls = false;   // new walk: no play bar until the visitor taps
    startWalkVideo();
    setProgress(stopLabel(name));
    // steer the model into WALKING mode (resets any prior arrival/Q&A context); the robot
    // names the destination once at the start of the walk, then small-talks.
    S.voice && S.voice.setAutoRespond && S.voice.setAutoRespond(true);   // model chats freely while walking
    S.voice && S.voice.setInstructions(phaseInstructions(walkingCtx()));
  }

  // Start (or resume) the walk video. If the browser refuses autoplay (e.g. iOS Low Power
  // Mode), show the native controls and ask the visitor to tap play so the tour can continue.
  function startWalkVideo() {
    els.video.muted = true;
    const p = els.video.play();
    if (p && p.catch) p.catch((e) => {
      dbg("video.play() rejected: " + (e && e.name));
      if (!S.videoPlaying) return;   // Skip/Back already moved on to the arrival: the walk is not waiting for a tap
      els.video.controls = true;
      setProgress(`▶ Tap play on the video to start walking to ${S.stops[S.currentStop].name}`);
    });
  }
  // Phones pause media when the tab goes to the background; resume the walk on return.
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && S.videoPlaying && els.video.paused && !els.video.ended) {
      dbg("page visible again during walk -> resume video"); startWalkVideo();
    }
  });

  // Per-stop playback rate (chill/staircase 1x, others 2x); enforce on each play
  // (covers programmatic play + manual native-control play, and survives source reloads).
  els.video.addEventListener("play", () => {
    els.video.playbackRate = rateFor(S.currentStop);
    if (S.videoPlaying && S.currentStop) setProgress(stopLabel(S.currentStop));
  });

  function onVideoEnded() {
    if (IS_PHONE) els.video.controls = false;   // arrival: freeze on the last frame, no play bar
    // Only a walk in progress can arrive: replaying the finished video (play bar) is not a second arrival.
    if (!S.currentStop || !S.videoPlaying) return;
    const name = S.currentStop;
    S.videoPlaying = false; S.stopIndex += 1; S.phase = "arrival";
    setProgress(stopLabel(name));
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
    if (S.stopIndex >= S.seq.length && els.exitArea) {
      els.exitArea.style.display = "block"; dbg("last stop: exit button shown");
    }
  }
  els.video.addEventListener("ended", onVideoEnded);

  // Next button: jump to the next checkpoint without waiting.
  //   walking            -> arrive now and open the persona box
  //   arrived, box not open yet -> open the persona box
  //   persona box open   -> nothing (a persona must be clicked)
  //   at the stop (Q&A)  -> start the walk to the next stop (after the last stop: end the tour)
  // ---------------------------------------------------------------- Skip / Back (admin)
  // Checkpoints, in order: overview pages, mic check, talk practice, then for every stop
  // "walk starts" and "persona box". Skip goes to the next one, Back to the previous one.
  // Both first stop whatever Mimi is saying, so they also work while her voice is playing.
  async function settle() {
    if (S.voice) { if (S.voice.interrupt) S.voice.interrupt(); else S.voice.cancelResponse(); }
    for (let i = 0; i < 60 && S._skipping; i++) await new Promise((r) => setTimeout(r, 50));   // transition line being cut
    await new Promise((r) => setTimeout(r, 0));   // let the interrupted step finish its own bookkeeping
  }
  const gateVis = (id) => $(id) && $(id).style.display !== "none";
  const gateOpen = () => { const g = $("startGate"); return !!(g && g.classList.contains("show")); };
  const boxOpen = () => els.options.style.display === "block";
  function closeBox() { els.options.style.display = "none"; S._pending = null; setOptionsUI(null); S.busyAB = false; }
  // Show stop idx as "arrived" (last frame of its walk video) with the persona box open.
  function goBox(idx) {
    const name = S.seq[idx];
    closeBox(); S.awaitingArrivalUtterance = false;
    if (els.exitArea) els.exitArea.style.display = "none";
    S.stopIndex = idx;
    playStop(name);
    const toEnd = () => { if (S.currentStop === name && !S.videoPlaying) { try { els.video.pause(); els.video.currentTime = els.video.duration; } catch (e) {} } };
    els.video.addEventListener("loadedmetadata", toEnd, { once: true });
    try { els.video.pause(); } catch (e) {}
    onVideoEnded();                 // a later native "ended" is ignored (videoPlaying is already false)
    toEnd();
    runAB(name);
  }
  // Start the walk to stop idx (video from the beginning + Mimi's transition line).
  function goWalk(idx) {
    closeBox(); S.awaitingArrivalUtterance = false;
    if (els.exitArea) els.exitArea.style.display = "none";
    S.currentStop = idx > 0 ? S.seq[idx - 1] : null;
    skipToNextStop();
  }
  async function nextStep() {
    if (consentOpen()) { if (CN.skip) CN.skip(); return; }
    if (S.tourOver || S._navBusy) return;
    S._navBusy = true;
    try {
      if (gateOpen()) {
        if (gateVis("gateStage2")) { $("s2Go").click(); return; }
        if (gateVis("gateChill")) { $("chillGo").click(); return; }
        if (gateVis("gateOverview")) { $("ovGo").click(); return; }
        if (gateVis("gatePractice")) { dbg("skip: talk practice"); $("prGo").disabled = false; $("prGo").click(); return; }
        // mic check: the browser's permission prompt cannot be skipped, so press the pending button
        if (!$("gateGo").disabled) $("gateGo").click(); else if (gateVis("gateMic")) $("gateMicBtn").click();
        return;
      }
      const speaking = S.busyAB && !boxOpen();   // a persona line is being spoken
      await settle();
      if (speaking) { dbg("skip: persona line cut short"); return; }   // its own flow goes on (B box / Q&A)
      if (boxOpen() && S._pending) {
        const P = S._pending;
        if (P.survey) { dbg("skip: ratings skipped (" + P.name + ")"); openPersonaBox(); return; }
        if (P.practice && P.next === "A") { dbg("skip: practice A -> B"); P.next = "B"; setOptionsUI("B"); return; }
        dbg("skip: persona box closed without a choice (" + P.name + ")");
        closeBox(); skipToNextStop();
        return;
      }
      if (boxOpen()) return;
      if (S.videoPlaying && S.currentStop) {
        dbg("skip: walk -> persona box (" + S.currentStop + ")");
        goBox(S.seq.indexOf(S.currentStop));
        return;
      }
      if (S.awaitingArrivalUtterance && S.arrivalStop) { dbg("skip: arrived -> persona box"); runAB(S.arrivalStop); return; }
      dbg("skip: stop -> next walk");
      skipToNextStop();
    } finally { S._navBusy = false; }
  }
  async function prevStep() {
    if (consentOpen()) { if (CN.back) CN.back(); return; }
    if (S.tourOver || S._navBusy) return;
    S._navBusy = true;
    try {
      if (gateOpen()) {
        if (gateVis("gateStage2")) { if (S2.cancel) S2.cancel(); return; }   // back to the practice stop
        if (gateVis("gateChill")) {      // back to the mic check (phones) or to the overview (desktop)
          $("gateChill").style.display = "none";
          if (IS_M) $("gateCheck").style.display = ""; else if (OV.reopen) OV.reopen();
          return;
        }
        if (gateVis("gateOverview")) { if (OV.back) OV.back(); return; }
        if (gateVis("gatePractice")) { try { stopPractice(); } catch (e) {} $("gatePractice").style.display = "none"; $("gateCheck").style.display = ""; return; }
        if (gateVis("gateCheck") && OV.reopen) OV.reopen();
        return;
      }
      await settle();
      const idx = S.currentStop ? S.seq.indexOf(S.currentStop) : -1;
      if (idx < 0) {                                         // before the first walk: back to the card shown just before it
        dbg("back: ready -> practice intro card");
        chillIntro(() => { $("startGate").classList.remove("show"); });
        return;
      }
      if (S.videoPlaying) {                                  // walking -> the previous stop's persona box
        if (idx > 0) { dbg("back: walk -> previous persona box"); goBox(idx - 1); }
        return;
      }
      if (boxOpen()) {
        const P = S._pending;
        if (P && P.practice && P.next === "B" && !P.busy) { dbg("back: practice B -> A"); P.next = "A"; setOptionsUI("A"); return; }
        dbg("back: persona box -> start of this walk"); goWalk(idx);
        return;
      }
      dbg("back: stop -> its persona box"); goBox(idx);       // after the description / in Q&A
    } finally { S._navBusy = false; }
  }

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
    try {
      if (!(await stage2Gate(S.seq[targetIdx]))) return;   // Stage 2 card (before the first main-tour stop); Back closes it
      S.stopIndex = targetIdx;
      S.awaitingArrivalUtterance = false;
      const name = S.seq[targetIdx];
      const dest = S.stops[name] || {};
      const nm = dest.name || "the next stop";
      dbg("skipToNextStop -> " + name + " (idx " + targetIdx + ")");
      if (S.voice) S.voice.cancelResponse();
      playStop(name);                             // video + walking context for later free-chat turns
      // Force the transition line for THIS stop, independent of the prior conversation's momentum.
      const intro = targetIdx === 0;
      const small = intro
        ? "then ask ONE short, friendly intro question, building naturally on anything they've already shared (are they a GT student? what do they study? is this their first time in the CODA building?)"
        : (dest.probe ? ("then PIVOT the small talk to this stop's theme — " + dest.probe +
                         " — but PERSONALIZE it to what the visitor has already told you so far (their major, work, " +
                         "interests, hobbies, or anything they mentioned): tie this theme to their own background " +
                         "rather than asking it generically, and ask just ONE short question. If they have told you " +
                         "nothing about themselves yet, ask it plainly — NEVER invent facts about them")
                      : "then add ONE short, friendly small-talk line that builds on what they've shared");
      const transInstr = systemPrompt() + "\n\nRIGHT NOW: You are setting off walking toward " + nm +
        ". Reply with EXACTLY one short, natural line that FIRST announces you're heading to \"" + nm + "\" by name " +
        "(e.g. \"Alright, let's head over to the " + nm + "!\"), " + small + ". Say the NAME only — do NOT " +
        "describe the place or say you've arrived. The topic shifts to this new theme (that's fine), but draw on " +
        "what they've already shared to make it personal. " + personaStyle(S.latestLabel) + " English, 1-2 short sentences.";
      if (S.voice && S.voice.generateWith) await S.voice.generateWith(transInstr);
    } finally {
      S._skipping = false;
    }
  }

  // Generate BOTH persona utterances for a stop. Runs in the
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
    if (INPUT_MODE === "text") addTokens(2 * (estTokens(systemPrompt()) + _histTokens()));   // ~2 A/B gens
    return { A, B, ok };
  }

  async function runAB(name) {
    S.busyAB = true; S.awaitingArrivalUtterance = false;
    if (S.voice) { S.voice.cancelResponse(); S.voice.setMicEnabled(false); S.voice.setMuted(true); }
    const recentUser = [...S.messages].reverse().find((m) => m.role === "user")?.text || "";

    if (DEPLOY) {
      // "ours": the visitor's turns so far (same causal window: everything before this choice) go
      // straight to the server-side embedding predictor, in parallel with generating the two lines.
      const userTurns = S.messages.filter((m) => m.role === "user").map((m) => ({ role: "user", text: m.text }));
      const [gen, predRes] = await Promise.all([
        generateChoice(name, recentUser),
        fetch("/predict_persona", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ transcript: userTurns }),
        }).then((r) => r.json()).catch((e) => { console.error("[predict]", e); return null; }),
      ]);
      if (!gen.ok) console.warn("[options] generation failed - using the stop's own content");
      const pred = predRes && predRes.ok ? predRes : { label: "B", cold_start: true };
      dbg("deploy predict -> " + JSON.stringify(pred));
      const label = pred.label || "B";
      S.latestLabel = label; S.personaChosen = true;
      showDeployBadge(label, pred);
      await chooseAndSpeak(name, chosenLine(name, label, gen));
    } else {
      // Research: present the PERSONA CHOICE immediately (static cards — the utterance is
      // NOT shown yet) and generate both utterances in the BACKGROUND so a pick reveals
      // the chosen line with minimal latency.
      // First the two ratings (interest in this spot, tiredness), then the persona box. Both lines are
      // generated in the background meanwhile.
      const practice = isPractice(name);
      S._pending = { name, gen: generateChoice(name, recentUser), practice, next: "A", busy: false, survey: true };
      showSurvey();
      els.options.style.display = "block";
      els.chat.scrollTop = els.chat.scrollHeight;
    }
  }

  // ---------------------------------------------------------------- per-stop ratings (before the persona box)
  // Two 7-point items in the same box as the persona choice: interest in this spot and tiredness right now.
  // Asked at the practice stop too. Saved at once (/save_stop_rating) and again with the stop's label.
  const SV = { vals: {} };
  (function initSurvey() {
    const box = $("stopSurvey"); if (!box) return;
    box.querySelectorAll(".sv-q").forEach((q) => {
      const scale = q.querySelector(".sv-scale");
      for (let v = 1; v <= 7; v++) {
        const b = document.createElement("button");
        b.type = "button"; b.className = "sv-b"; b.textContent = String(v);
        b.setAttribute("role", "radio"); b.setAttribute("aria-checked", "false");
        b.onclick = () => {
          SV.vals[q.dataset.key] = v;
          scale.querySelectorAll(".sv-b").forEach((x) => { const on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-checked", String(on)); });
          $("svGo").disabled = !(SV.vals.interest && SV.vals.fatigue);
        };
        scale.appendChild(b);
      }
    });
    $("svGo").onclick = () => {
      const P = S._pending;
      if (!P || !P.survey || !(SV.vals.interest && SV.vals.fatigue)) return;
      const r = { interest: SV.vals.interest, fatigue: SV.vals.fatigue };
      S.ratings[P.name] = r;
      dbg("ratings " + P.name + ": interest " + r.interest + ", tired " + r.fatigue);
      saveStopRating(P.name, r, P.practice);
      openPersonaBox();
    };
  })();
  function showSurvey() {
    SV.vals = {};
    const box = $("stopSurvey");
    if (box) { box.querySelectorAll(".sv-b").forEach((x) => { x.classList.remove("on"); x.setAttribute("aria-checked", "false"); }); $("svGo").disabled = true; }
    els.options.classList.remove("compact");
    els.options.dataset.step = "";
    els.options.dataset.view = "survey";
    const title = els.options.querySelector(".panel-title");
    if (title) title.textContent = "Two quick questions before the robot personas";
  }
  // Ratings answered (or skipped with the Skip button): show the persona box itself.
  function openPersonaBox() {
    const P = S._pending; if (!P) return;
    P.survey = false;
    setOptionsUI(P.practice ? "A" : null);
  }
  async function saveStopRating(name, r, practice) {
    try {
      await fetch("/save_stop_rating", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "research", episode_id: SESSION_ID, stop_id: realNo(name), stop_name: name,
          practice: !!practice, interest: r.interest, fatigue: r.fatigue, user_name: window.APP.rater, modality: INPUT_MODE }),
      });
    } catch (e) { console.error("[rating]", e); }
  }

  // A/B box modes. null = normal choice. "A"/"B" = practice round: only that guide can be played
  // (A first, then B), so the visitor hears both styles once before the real tour starts.
  const OPT_TITLE = "Choose the robot's persona for this stop";
  // Main tour: one line under each persona name, built from the four rows of the practice table.
  const AB_DESC = { A: "Short and direct, with key facts only", B: "Longer and warm, with a story and a light joke" };
  function setOptionsUI(step) {
    const title = els.options.querySelector(".panel-title");
    const btn = { A: els.options.querySelector('button[data-choice="A"]'), B: els.options.querySelector('button[data-choice="B"]') };
    // The comparison table (length, content, tone, humor) is shown in the practice round only.
    // In the main tour the box is just the title and the two buttons.
    els.options.dataset.view = "";            // leave the ratings view
    els.options.classList.toggle("compact", !step);
    els.options.dataset.step = step || "";   // practice: the column whose turn it is gets a frame (style.css)
    if (!step) {
      if (title) title.textContent = OPT_TITLE;
      ["A", "B"].forEach((k) => { btn[k].disabled = false; btn[k].style.opacity = ""; btn[k].innerHTML = `<i class="ab-badge">${k}</i>${k === "A" ? "Functional" : "Social"}<span class="ab-desc">${AB_DESC[k]}</span>`; });
      return;
    }
    if (title) title.textContent = step === "A"
      ? "Practice (1/2): listen to robot persona A first."
      : "Practice (2/2): now listen to robot persona B at the same spot.";
    ["A", "B"].forEach((k) => {
      const on = k === step;
      btn[k].disabled = !on; btn[k].style.opacity = "";
      btn[k].textContent = "Listen to " + k;
    });
  }
  // Practice round: play the clicked guide's line; after A show the box again for B; after B go to Q&A.
  // No label is saved and the persona style stays neutral (personaChosen is not set).
  async function practiceStep(label) {
    const P = S._pending;
    if (!P || P.busy || label !== P.next) return;
    P.busy = true;
    els.options.style.display = "none";
    const res = await P.gen;
    const text = chosenLine(P.name, label, res);
    dbg("practice: guide " + label);
    if (text) {
      push("assistant", text);
      if (S.voice) { S.voice.setMuted(false); await S.voice.speak(text); }
    }
    if (label === "A") {
      P.next = "B"; P.busy = false;
      setOptionsUI("B"); els.options.style.display = "block";
      return;
    }
    S._pending = null; setOptionsUI(null);
    S.busyAB = false;
    resumeQA(P.name, text);
  }

  els.options.querySelectorAll("button[data-choice]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!S._pending) return;
      if (S._pending.practice) { practiceStep(btn.dataset.choice); return; }
      const { name, gen } = S._pending; S._pending = null;
      const label = btn.dataset.choice;
      const snapshot = S.messages.slice();   // conversation at the moment of the choice (saved with the label)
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
      savePersonaDatapoint(name, label, snapshot);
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
    if (s.a || s.b) return label === "A" ? (s.a || "") : (s.b || "");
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
    dock.yourTurn = true;   // talk button: "Your turn" cue until the visitor taps (to ask, or to move on)
    // Re-enable the live voice and steer the model into Q&A mode for THIS stop: answer
    // questions about it, then ask whether to continue. (setInstructions doesn't trigger
    // a reply, and there's no pending turn here, so it can't spawn a parallel reply.)
    if (S.voice) {
      S.voice.setMuted(false); S.voice.setMicEnabled(true);
      S.voice.setAutoRespond && S.voice.setAutoRespond(true);   // re-enable model replies for Q&A
      S.voice.setInstructions(phaseInstructions(qaCtx(name, desc || "")));
    }
    settleDock();
    focusInput();   // A/B chosen line just shown -> return cursor to the input (text mode)
  }


  // ---------------------------------------------------------------- ML datapoint (research)
  // snapshot = the conversation at the moment of the choice (taken before the chosen line is added).
  async function savePersonaDatapoint(name, label, snapshot) {
    const transcript = snapshot.map((m) => ({ role: m.role === "assistant" ? "robot" : "user", text: m.text }));
    const visitor_turns = snapshot.filter((m) => m.role === "user").map((m) => m.text);   // = model input
    try {
      await fetch("/save_persona_datapoint", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "research", episode_id: SESSION_ID, stop_id: realNo(name), stop_name: name,
          transcript, visitor_turns, label, user_name: window.APP.rater, modality: INPUT_MODE,
          interest: (S.ratings[name] || {}).interest, fatigue: (S.ratings[name] || {}).fatigue,
        }),
      });
    } catch (e) { console.error("[save]", e); }
  }

  // ---------------------------------------------------------------- deploy badge
  function showDeployBadge(label, pred) {
    if (!els.deployBadge) return;
    const note = pred && pred.cold_start ? "cold start (" + (pred.reason || "no model") + ")"
      : `ours · P(B) ${Number(pred.prob_B).toFixed(2)} · n=${pred.n_train}`;
    els.deployBadge.innerHTML =
      `<span class="pill" style="background:#4CAF50;color:#fff;">Auto: <b>${label}</b></span>` +
      `<span style="color:#444;margin-left:8px;">${note}</span>`;
    els.deployBadge.style.display = "flex";
  }

  // ---------------------------------------------------------------- init
  (async function init() {
    // Skip (admin): one fixed button in the top-right corner, there from the first screen to the last.
    // ?skip=0 hides it.
    if (els.skip) {
      const nav = document.createElement("div"); nav.id = "adminNav";
      const back = document.createElement("button");
      back.id = "backBtn"; back.type = "button"; back.className = "btn ghost"; back.textContent = "⏮ Back";
      back.addEventListener("click", prevStep);
      nav.appendChild(back); nav.appendChild(els.skip);
      document.body.appendChild(nav);
      if (new URLSearchParams(location.search).get("skip") === "0") nav.style.display = "none";
    }
    {  // debug copy button — always available so the tester can share the session log
      const btn = document.createElement("button");
      btn.id = "debugBtn";
      btn.textContent = "📋 Copy debug log";
      btn.style.cssText = "position:fixed;bottom:12px;right:12px;z-index:9999;padding:10px 14px;background:#333;color:#fff;border:none;border-radius:8px;cursor:pointer;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,.3);";
      btn.onclick = async () => {
        const text = (window.__rtlog || []).join("\n");
        try { await navigator.clipboard.writeText(text); }
        catch { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
        btn.textContent = "✅ Copied! paste to chat";
        setTimeout(() => (btn.textContent = "📋 Copy debug log"), 2000);
      };
      // phones (video-only view): put it in the top-right corner of the video instead of over the input
      const left = document.querySelector(".left");
      if (left && IS_M) left.appendChild(btn); else document.body.appendChild(btn);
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
      // the practice round exists only in research mode (deploy has no choice to practice)
      S.practice = new Set(DEPLOY ? [] : (d.practice || []));
      S.farewell = d.farewell_video || null;
    } catch (e) { console.error("[tour_content]", e); }

    // preview the first stop (not played until the visitor agrees)
    if (S.seq.length) {
      els.placeholder.style.display = "none";
      els.videoSource.src = `/video/${vidOf(S.seq[0])}`;
      els.video.style.display = "block"; els.video.load();
      setProgress(stopLabel(S.seq[0]));
    }
    // Desktop: auto-start the voice (Mimi greets and offers the tour).
    // Phones: first pass the start gate (mic allowed + landscape), then start on that tap.
    consentGate(() => showOverview(() => { if (IS_M) runStartGate(); else chillIntro(() => { $("startGate").classList.remove("show"); if (!S._voiceStarted) { S._voiceStarted = true; startVoice(true); } }); }));
  })();

  // ---------------------------------------------------------------- consent (before the first screen)
  // Research mode only. Key information -> full form (read to the end) -> signature drawn with mouse or finger.
  // The name is the rater name, the date is today's (mm/dd/yyyy, kept current while the screen is open).
  // The server writes them onto the form's last page (/save_consent). ?consent=0 skips it (testing).
  const consentOpen = () => { const g = $("consentGate"); return !!(g && g.classList.contains("show")); };
  const CN = { skip: null, back: null };   // what the admin Skip / Back buttons do while consent is open
  function consentGate(next) {
    const g = $("consentGate");
    const name = (window.APP && window.APP.rater) || "";
    // Shown on every page load, also after a reload of a signed session (each load is a new session id).
    if (!g || DEPLOY || new URLSearchParams(location.search).get("consent") === "0") { next(); return; }

    const cards = ["cnKey", "cnFull", "cnSign", "cnDone", "cnDeclined"];
    const show = (id) => { cards.forEach((c) => { $(c).style.display = c === id ? "" : "none"; }); g.scrollTop = 0; if (id === "cnSign") fitPad(); };
    const today = () => { const d = new Date(), p = (n) => String(n).padStart(2, "0"); return p(d.getMonth() + 1) + "/" + p(d.getDate()) + "/" + d.getFullYear(); };
    $("cnName").textContent = name;
    const setDate = (d) => { $("cnDate").textContent = d; if ($("cnDate2")) $("cnDate2").textContent = d; };   // participant and researcher lines
    setDate(today());
    const dateTimer = setInterval(() => setDate(today()), 20000);

    // step 2: the button turns on once the end of the form has been on screen
    const doc = $("cnDoc");
    const readCheck = () => {
      if (doc.scrollTop + doc.clientHeight >= doc.scrollHeight - 24) { $("cnFullGo").disabled = false; $("cnFullGo").textContent = "Next: sign"; }
    };
    doc.addEventListener("scroll", readCheck, { passive: true });
    $("cnKeyGo").onclick = () => { show("cnFull"); readCheck(); };
    $("cnFullBack").onclick = () => show("cnKey");
    $("cnFullGo").onclick = () => show("cnSign");
    $("cnSignBack").onclick = () => show("cnFull");
    $("cnDecline").onclick = () => show("cnDeclined");
    $("cnDeclinedBack").onclick = () => show("cnSign");

    // step 3: signature pad. Strokes are kept in units of the pad's width, so a resize redraws them.
    const pad = $("cnPad"), ctx = pad.getContext("2d");
    let strokes = [], cur = null;
    const count = () => strokes.reduce((n, st) => n + st.length, 0);
    const redraw = () => {
      const w = pad.clientWidth, h = pad.clientHeight;
      ctx.setTransform(pad.width / w, 0, 0, pad.height / h, 0, 0);
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#B8B5A9"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(14, h - 26); ctx.lineTo(w - 14, h - 26); ctx.stroke();
      ctx.strokeStyle = "#111"; ctx.lineWidth = 2.2; ctx.lineCap = "round"; ctx.lineJoin = "round";
      strokes.forEach((st) => {
        ctx.beginPath(); ctx.moveTo(st[0][0] * w, st[0][1] * w);
        if (st.length === 1) ctx.lineTo(st[0][0] * w + 0.1, st[0][1] * w);
        for (let i = 1; i < st.length; i++) ctx.lineTo(st[i][0] * w, st[i][1] * w);
        ctx.stroke();
      });
      $("cnSignGo").disabled = count() < 8;
    };
    function fitPad() {
      const r = window.devicePixelRatio || 1, w = pad.clientWidth, h = pad.clientHeight;
      if (!w || !h) return;
      pad.width = Math.round(w * r); pad.height = Math.round(h * r);
      redraw();
    }
    const at = (e) => { const b = pad.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.width]; };
    pad.addEventListener("pointerdown", (e) => { e.preventDefault(); try { pad.setPointerCapture(e.pointerId); } catch (x) {} cur = [at(e)]; strokes.push(cur); redraw(); });
    pad.addEventListener("pointermove", (e) => { if (!cur) return; e.preventDefault(); cur.push(at(e)); redraw(); });
    const end = () => { cur = null; };
    pad.addEventListener("pointerup", end); pad.addEventListener("pointercancel", end);
    window.addEventListener("resize", () => { if ($("cnSign").style.display !== "none" && consentOpen()) fitPad(); });
    $("cnClear").onclick = () => { strokes = []; cur = null; $("cnErr").textContent = ""; redraw(); };

    // A name the PDF's built-in font cannot write (e.g. Korean) goes along as a small picture.
    const nameImage = () => {
      if (!/[^\u0000-ÿ]/.test(name)) return null;
      const c = document.createElement("canvas"), x = c.getContext("2d");
      x.font = "48px sans-serif"; c.width = Math.ceil(x.measureText(name).width) + 16; c.height = 64;
      x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
      x.fillStyle = "#000"; x.font = "48px sans-serif"; x.textBaseline = "middle"; x.fillText(name, 8, 34);
      return c.toDataURL("image/jpeg", 0.92);
    };

    $("cnSignGo").onclick = async () => {
      const btn = $("cnSignGo");
      if (btn.disabled) return;
      btn.disabled = true; btn.textContent = "Saving…"; $("cnErr").textContent = "";
      const date = today(); setDate(date);
      try {
        const r = await fetch("/save_consent", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ episode_id: SESSION_ID, name, date, strokes, name_image: nameImage() }),
        }).then((x) => x.json());
        if (!r || !r.ok) throw new Error((r && r.error) || "save failed");
        clearInterval(dateTimer);
        $("cnCopy").href = r.copy_url;
        dbg("consent signed (" + date + ")");
        show("cnDone");
      } catch (e) {
        console.error("[consent]", e);
        $("cnErr").textContent = "Could not save the signed form. Please try again.";
        btn.textContent = "I agree and sign"; btn.disabled = count() < 8;
      }
    };
    $("cnDoneGo").onclick = () => { g.classList.remove("show"); next(); };

    // Admin Skip / Back: one consent screen at a time. Skip on the sign screen leaves consent unsigned (testing).
    const cur_ = () => cards.find((c) => $(c).style.display !== "none");
    CN.skip = () => {
      const c = cur_();
      if (c === "cnKey") { show("cnFull"); readCheck(); }
      else if (c === "cnFull") show("cnSign");
      else if (c === "cnDone") $("cnDoneGo").click();
      else { dbg("skip: consent left unsigned"); clearInterval(dateTimer); g.classList.remove("show"); next(); }
    };
    CN.back = () => {
      const c = cur_();
      if (c === "cnFull") show("cnKey");
      else if (c === "cnSign" || c === "cnDeclined") show(c === "cnSign" ? "cnFull" : "cnSign");
      else if (c === "cnDone") show("cnSign");
    };

    show("cnKey");
    g.classList.add("show");
  }

  // ---------------------------------------------------------------- overview (first screen)
  // Shows the two stages before anything starts: the practice session (talk button + both robot
  // personas at the practice spot) and the main tour. ?overview=0 skips it.
  const OV = { back: null, reopen: null };
  // Card shown once, right before the first main-tour stop: the order of every stop
  // (walk + small talk, choose a persona, listen, Q&A).
  // Resolves true when "Start main tour" is pressed, false when Back closes it.
  const S2 = { pending: null, cancel: null };
  const needStage2 = (name) => !S._stage2Seen && S.practice.size > 0 && !isPractice(name) && !!$("gateStage2") &&
    new URLSearchParams(location.search).get("overview") !== "0";
  function stage2Gate(name) {
    if (!needStage2(name)) return Promise.resolve(true);
    if (S2.pending) return S2.pending;
    const g = $("startGate"), card = $("gateStage2");
    S2.pending = new Promise((resolve) => {
      ["gateOverview", "gateCheck", "gatePractice", "gateChill"].forEach((id) => { if ($(id)) $(id).style.display = "none"; });
      card.style.display = ""; card.scrollTop = 0;
      g.classList.add("show");
      dbg("stage 2 card shown");
      if (S.voice && S.voice.setMicEnabled) S.voice.setMicEnabled(false);   // no conversation while the card is read
      const close = (ok) => {
        card.style.display = "none"; g.classList.remove("show");
        S2.pending = null; S2.cancel = null;
        if (ok) S._stage2Seen = true;
        if (S.voice && S.voice.setMicEnabled) S.voice.setMicEnabled(true);
        dbg("stage 2 card " + (ok ? "passed" : "closed by Back"));
        resolve(ok);
      };
      $("s2Go").onclick = () => close(true);
      S2.cancel = () => close(false);
    });
    return S2.pending;
  }
  // Card shown right before the Chill Space practice (after the overview and, on phones, after the
  // talk-button practice): small talk on the walk, then both personas at the spot. No practice stop -> no card.
  function chillIntro(go) {
    const g = $("startGate"), card = $("gateChill");
    if (!g || !card || !S.practice.size || new URLSearchParams(location.search).get("overview") === "0") { go(); return; }
    ["gateOverview", "gateCheck", "gatePractice"].forEach((id) => { if ($(id)) $(id).style.display = "none"; });
    card.style.display = ""; card.scrollTop = 0;
    g.classList.add("show");
    $("chillGo").onclick = () => { card.style.display = "none"; dbg("practice intro passed"); go(); };
  }
  function showOverview(next) {
    const g = $("startGate"), card = $("gateOverview");
    if (!g || !card || !S.seq.length || new URLSearchParams(location.search).get("overview") === "0") { next(); return; }
    $("ovCount").textContent = "· " + realTotal() + " stops";
    $("s2Count").textContent = realTotal() + " stops";
    if (INPUT_MODE !== "voice" || !IS_M) $("ovMic").style.display = "none";   // no talk-button practice there
    else $("chillStep").textContent = "Practice 2 of 2";            // 1 of 2 is the talk-button practice
    if (!S.practice.size) $("ovSec1").style.display = "none";                  // deploy mode: no practice session
    // Two pages: 1 = practice session, 2 = main tour. Deploy mode has no practice session: page 2 only.
    const pages = [card];   // one page: both stages
    let i = 0, passed = false, started = false;
    const show = () => {
      card.scrollTop = 0;
    };
    $("gateCheck").style.display = "none";
    card.style.display = "";
    g.classList.add("show");
    show();
    $("ovGo").addEventListener("click", () => {
      if (passed) return;
      if (i < pages.length - 1) { i += 1; show(); return; }
      passed = true;
      card.style.display = "none";
      dbg("overview passed");
      if (IS_M) $("gateCheck").style.display = ""; else g.classList.remove("show");
      if (!started || !IS_M) { started = true; next(); }   // phone set-up (runStartGate) runs once, also after a Back
    });
    OV.back = () => { if (i > 0) { i -= 1; show(); } };
    OV.reopen = () => {            // Back from the mic check
      passed = false; i = pages.length - 1;
      $("gateCheck").style.display = "none"; card.style.display = ""; show();
    };
  }

  // ---------------------------------------------------------------- phone gates
  // Start gate: like a pre-flight check — microphone permission AND landscape orientation
  // must both be OK before "Start tour" unlocks. After the start, turning the phone back
  // to portrait covers the screen (and pauses the walk video) until it is landscape again.
  function isLandscape() { return window.matchMedia("(orientation: landscape)").matches; }

  // ---------------------------------------------------------------- practice (local, nothing sent)
  // Same button look and the same two taps as the tour. Success = the mic picked up speech
  // for a moment between the taps. The recording can be played back to check the mic.
  const PR = { stream: null, ctx: null, an: null, buf: null, raf: 0, rec: null, chunks: [], url: null,
               on: false, t0: 0, last: 0, voicedMs: 0, timer: 0 };
  function stopPractice() {
    cancelAnimationFrame(PR.raf); clearTimeout(PR.timer);
    try { PR.rec && PR.rec.state !== "inactive" && PR.rec.stop(); } catch (_) {}
    try { PR.stream && PR.stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { PR.ctx && PR.ctx.close(); } catch (_) {}
    PR.stream = PR.ctx = PR.an = null; PR.on = false;
  }
  function setupPractice(onSuccess) {
    const btn = $("prBtn"), label = $("prLabel"), result = $("prResult"), play = $("prPlay"), stage = btn.closest(".pr-stage");
    const steps = [$("prS1"), $("prS2"), $("prS3")];
    const mark = (n) => steps.forEach((li, i) => { li.classList.toggle("pr-done", i < n); li.classList.toggle("pr-now", i === n); });
    const view = (state, text) => { stage.dataset.state = state; label.textContent = text;
      $("prIcon").innerHTML = state === "listening" ? STOP_SVG : MIC_SVG; };
    view("idle", "Tap to talk"); mark(0);

    async function start() {
      result.textContent = ""; result.className = "pr-result"; play.style.display = "none";
      try {
        PR.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      } catch (e) { result.textContent = "Microphone is blocked. Allow it in your browser settings."; result.className = "pr-result bad"; return; }
      const AC = window.AudioContext || window.webkitAudioContext;
      PR.ctx = new AC(); PR.an = PR.ctx.createAnalyser(); PR.an.fftSize = 512;
      PR.ctx.createMediaStreamSource(PR.stream).connect(PR.an); PR.buf = new Uint8Array(PR.an.fftSize);
      PR.chunks = [];
      try {
        PR.rec = new MediaRecorder(PR.stream);
        PR.rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) PR.chunks.push(ev.data); };
        PR.rec.onstop = () => {
          if (!PR.chunks.length) return;
          if (PR.url) URL.revokeObjectURL(PR.url);
          PR.url = URL.createObjectURL(new Blob(PR.chunks, { type: PR.rec.mimeType || "audio/webm" }));
          play.style.display = "";
        };
        PR.rec.start();
      } catch (_) { PR.rec = null; }   // playback is optional
      PR.on = true; PR.t0 = PR.last = performance.now(); PR.voicedMs = 0;
      view("listening", "Listening… tap to send"); mark(1);
      const loop = () => {
        PR.an.getByteTimeDomainData(PR.buf);
        let sum = 0; for (let i = 0; i < PR.buf.length; i++) { const v = (PR.buf[i] - 128) / 128; sum += v * v; }
        const lvl = Math.min(1, Math.sqrt(sum / PR.buf.length) * 6);
        const now = performance.now();
        if (lvl > 0.12) PR.voicedMs += now - PR.last;
        PR.last = now;
        btn.style.setProperty("--lvl", lvl.toFixed(3));
        if (PR.voicedMs > 300) mark(2);
        PR.raf = requestAnimationFrame(loop);
      };
      loop();
      PR.timer = setTimeout(() => { if (PR.on) finish(true); }, 15000);   // forgot the second tap
    }
    function finish(timedOut) {
      const held = performance.now() - PR.t0, voiced = PR.voicedMs;
      stopPractice(); btn.style.setProperty("--lvl", "0");
      dbg("practice: held " + Math.round(held) + "ms, voiced " + Math.round(voiced) + "ms" + (timedOut ? " (timeout)" : ""));
      if (held < 600) {
        view("idle", "Tap to talk"); mark(0);
        result.textContent = "That was very quick. Tap once, speak, then tap again."; result.className = "pr-result bad";
      } else if (voiced < 400) {
        view("idle", "Tap to try again"); mark(0);
        result.textContent = "We couldn't hear you. Speak a little louder and closer to the mic."; result.className = "pr-result bad";
      } else {
        view("done", "Nice! Tap to practice again"); mark(3);
        result.textContent = timedOut
          ? "We heard you. Next time, tap the button again when you finish speaking."
          : "✓ We heard you. That's exactly how to talk with Mimi.";
        result.className = "pr-result ok";
        onSuccess();
      }
    }
    btn.addEventListener("click", () => { if (PR.on) finish(false); else start(); });
    play.addEventListener("click", () => { if (PR.url) new Audio(PR.url).play().catch(() => {}); });
  }
  function runStartGate() {
    const g = $("startGate"), rot = $("rotateGate");
    if (!g) { startVoice(true); return; }
    const needMic = INPUT_MODE === "voice";
    // Practice step (voice mode): learn tap-to-talk / tap-to-send before the tour. ?practice=0 skips it.
    const needPractice = needMic && new URLSearchParams(location.search).get("practice") !== "0";
    let micOK = !needMic, started = false, pausedByRotate = false, practiceOK = false;
    if (!needMic) $("gateMic").style.display = "none";
    if (!needPractice) $("gateStep1").style.display = "none";
    $("gateGo").textContent = needPractice ? "Next: practice →" : "Start tour";

    const render = () => {
      const land = isLandscape();
      $("gateRot").classList.toggle("ok", land);
      $("gateRotSt").textContent = land ? "✓ Ready" : "Rotate";
      $("gateRotTxt").textContent = land ? "Screen is in landscape" : "Turn your phone sideways (or widen the window)";
      if (needMic) {
        $("gateMic").classList.toggle("ok", micOK);
        if (micOK) {
          const st = $("gateMicBtn"); st.textContent = "✓ Allowed"; st.disabled = true;
          st.classList.remove("bad"); $("gateMicTxt").textContent = "Mimi can hear you";
        }
      }
      $("gateGo").disabled = !(micOK && land);
      if ($("prGo")) $("prGo").disabled = !(practiceOK && land);
    };
    const onOrient = () => {
      render();
      if (!started) return;
      const land = isLandscape();
      rot.classList.toggle("show", !land);
      if (!land && S.videoPlaying && !els.video.paused) { els.video.pause(); pausedByRotate = true; dbg("portrait -> walk video paused"); }
      if (land && pausedByRotate) { pausedByRotate = false; startWalkVideo(); dbg("landscape again -> walk video resumed"); }
    };
    window.matchMedia("(orientation: landscape)").addEventListener("change", onOrient);
    window.addEventListener("resize", onOrient);

    if (needMic) {
      // already granted on an earlier visit? then no tap is needed
      if (navigator.permissions && navigator.permissions.query) {
        navigator.permissions.query({ name: "microphone" }).then((p) => {
          if (p.state === "granted") { micOK = true; render(); }
          if (p.state === "denied") micBlocked();
          p.onchange = () => { micOK = p.state === "granted"; if (p.state === "denied") micBlocked(); render(); };
        }).catch(() => {});
      }
      $("gateMicBtn").addEventListener("click", async () => {
        try {
          const ms = await navigator.mediaDevices.getUserMedia({ audio: true });
          ms.getTracks().forEach((t) => t.stop());
          micOK = true; dbg("gate: mic allowed");
        } catch (e) { dbg("gate: mic refused " + (e && e.name)); micBlocked(); }
        render();
      });
    }
    function micBlocked() {
      $("gateMic").classList.add("bad");
      $("gateMicBtn").textContent = "Try again";
      $("gateMicTxt").textContent = "Blocked — allow the microphone in your browser settings";
    }

    $("gateGo").addEventListener("click", () => {
      if ($("gateGo").disabled) return;
      if (needPractice) {
        $("gateCheck").style.display = "none";
        $("gatePractice").style.display = "";
        dbg("gate: checks passed -> practice");
        return;
      }
      chillIntro(beginTour);
    });
    if (needPractice) setupPractice(() => { practiceOK = true; render(); });
    $("prGo").addEventListener("click", () => { if (!$("prGo").disabled) { stopPractice(); chillIntro(beginTour); } });

    function beginTour() {
      if (started) { g.classList.remove("show"); return; }   // came back here with Back: the tour is already set up
      started = true;
      // Touch devices (Android Chrome): go full screen and lock to landscape. Desktop stays windowed;
      // iOS ignores both (the rotate cover still applies).
      // Fire-and-forget: never let a pending/refused fullscreen request block the start.
      try {
        const el = document.documentElement;
        const touch = window.matchMedia("(pointer: coarse)").matches;   // phones/tablets only; never on desktop
        if (touch && el.requestFullscreen) {
          el.requestFullscreen({ navigationUI: "hide" })
            .then(() => (screen.orientation && screen.orientation.lock) ? screen.orientation.lock("landscape") : null)
            .catch((e) => dbg("fullscreen/lock not available: " + (e && e.name)));
        }
      } catch (e) { dbg("fullscreen not available: " + (e && e.name)); }
      g.classList.remove("show");
      dbg("gate passed -> start");
      startVoice(true);   // inside the tap, so iOS also lets Mimi's audio play
    }

    render();
    g.classList.add("show");
  }
})();
