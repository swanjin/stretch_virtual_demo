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

  const BUILD = "wctx-v116-overview-no-repeat";   // bump when app.js changes; logged at connect to spot stale caches
  const MODE = (window.APP && window.APP.mode) || "collection";   // "collection" (Data Collection Study; "research" until v106), "evaluation", "deploy"
  const DEPLOY = MODE === "deploy";
  // Evaluation Study (?mode=evaluation, chosen on the start page): the same session as the Data Collection Study
  // (surveys, consent, practice, ratings, logging), but there is no persona box: after the two ratings the robot
  // describes the stop in the persona the model predicts from the walking talk (evalAssign). Its data is kept apart
  // on the server (app.py STUDIES, data/evaluation, IDs E001...). MODE "collection" = the Data Collection Study.
  const EVAL = MODE === "evaluation";
  // Order of the two personas on the screen, counterbalanced between participants (set by the server, app.py
  // _ab_swap). In the code and in the data "A" is always Functional and "B" always Social. With AB_SWAP the
  // participant SEES them the other way round: left "A" = Social, right "B" = Functional, in the practice and in
  // the main tour alike. shownAs() gives the letter on the screen; it is its own inverse, so it also turns a
  // letter on the screen back into the label.
  const AB_SWAP = !DEPLOY && !!(window.APP && window.APP.abSwap);
  const shownAs = (k) => (AB_SWAP ? (k === "A" ? "B" : k === "B" ? "A" : k) : k);
  const FIRST = shownAs("A"), SECOND = shownAs("B");   // the labels shown as "A" (left, heard first in practice) and "B"
  if (AB_SWAP) (function () {
    const sw = (x, y, how) => { if (x && y) { const t = x[how]; x[how] = y[how]; y[how] = t; } };
    const tb = document.querySelector("#options table.ab");
    if (tb) {
      sw(tb.querySelector("thead .a .ab-name"), tb.querySelector("thead .b .ab-name"), "textContent");
      tb.querySelectorAll("tbody tr").forEach((r) => sw(r.querySelector("td.a"), r.querySelector("td.b"), "innerHTML"));
      const l = tb.querySelector("tfoot .a button"), r = tb.querySelector("tfoot .b button");
      if (l && r) { l.dataset.choice = "B"; r.dataset.choice = "A"; }   // the left button now picks Social
    }
    const ps = document.querySelectorAll(".ps-personas .ps-p");
    if (ps.length === 2) { sw(ps[0].querySelector(".ps-ph b"), ps[1].querySelector(".ps-ph b"), "textContent"); sw(ps[0].querySelector("ul"), ps[1].querySelector("ul"), "innerHTML"); }
  })();
  const DEBUG = new URLSearchParams(location.search).has("debug");
  // Two ways to open the page. Participant mode (default): none of the admin controls. Admin mode (?admin=1):
  // the Jump / Back / Skip buttons and the "Copy debug log" button. The mode is saved with the session log
  // (log.client.query holds "admin=1"), so an admin session can be told apart from a participant's.
  const ADMIN = new URLSearchParams(location.search).get("admin") === "1";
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
  // The id of this session. It is changed once, before anything is saved, when the visitor goes on with an earlier
  // session (resumeOffer -> adopt): every request reads it when it is made.
  let SESSION_ID = (crypto && crypto.randomUUID) ? crypto.randomUUID() : "s-" + Date.now();
  // Every request to this server carries the session id (research sessions), so the server can file what each
  // OpenAI call used under this session (app.py _note_usage -> the dashboard's Tokens tab).
  if (!DEPLOY && window.APP && window.APP.rater) {
    const plain = window.fetch.bind(window);
    window.fetch = (u, o) => {
      if (typeof u === "string" && u.startsWith("/")) { o = Object.assign({}, o); o.headers = Object.assign({}, o.headers, { "X-Episode": SESSION_ID }, EVAL ? { "X-Study": "evaluation" } : {}); }
      return plain(u, o);
    };
  }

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
    choices: {},           // stop name -> "A" | "B": the persona chosen at each main-tour stop (shown in the post-survey)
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
    // Robot lines: a stop's full name, where it appears word for word, gets the place look (chat log = text mode).
    if (role === "assistant" && S.seq && S.seq.length) {
      const names = S.seq.map((n) => (S.stops[n] || {}).name).filter(Boolean).sort((a, b) => b.length - a.length);
      const re = new RegExp("(" + names.map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "g");
      const parts = String(text).split(re);
      if (parts.length > 1) {
        t.textContent = "";
        parts.forEach((p, i) => { if (!p) return; if (i % 2) { const s = document.createElement("span"); s.className = "place"; s.textContent = p; t.appendChild(s); } else t.appendChild(document.createTextNode(p)); });
      }
    }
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
  // (HTML, for setProgress.) Place names look the same everywhere the app itself writes one: placeTag().
  const escHTML = (t) => String(t == null ? "" : t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const placeTag = (n) => `<span class="place">${escHTML((S.stops[n] || {}).name || n)}</span>`;
  const stopLabel = (n) => (isPractice(n) ? placeTag(n) : `${placeTag(n)} <span class="stop-no">(${realNo(n)}/${realTotal()})</span>`);
  const vidOf = (n) => (S.stops[n] && S.stops[n].video) || n;
  // Every status line starts with the stage chip, so the current stage is always on screen.
  const stageChip = () => {
    const n = S.currentStop || S.seq[0];
    if (!S.tourOver && n && isPractice(n)) return '<span class="stage-chip practice">Practice session</span>';
    return '<span class="stage-chip tour">Main tour</span>';
  };
  const setProgress = (txt) => { if (els.progress) els.progress.innerHTML = `${stageChip()}${txt}`; };
  // t / at = when the line was added (voice mode: when its transcript was complete); stop / phase = where the tour was.
  // A line the APP shows in the chat log (time warning, session ended, end of tour). It is not something the
  // robot said, so it is kept out of the conversation (S.messages -> "conversation" in the session file, and
  // the model's history) and saved as an event of its own.
  const notice = (text) => { bubble("assistant", text); logEv("notice", { text: String(text).slice(0, 300) }); };
  const push = (role, text) => {
    const t = Date.now();
    S.messages.push({ role, text, t, at: new Date(t).toISOString(), stop: S.currentStop || null, phase: S.tourOver ? "ended" : S.phase });
    bubble(role, text);
  };
  // debug marker — interleaves app actions with realtime events in window.__rtlog
  const dbg = (m) => { (window.__rtlog = window.__rtlog || []).push("[app] " + m); logEv("app", { msg: String(m).slice(0, 300) }); if (DEBUG) console.log("[app]", m); };

  // ---------------------------------------------------------------- session log
  // Every chat line (push) and every screen change, click and app marker (dbg) gets a timestamp and is
  // saved in the session file under "conversation" and "events". Sent every 5 s and when the page is
  // hidden or closed. Only new entries are sent each time; the server appends them by index.
  // baseM / baseE: how many lines and events the server already has for this session when it is a continued one
  // (they are kept, the new ones are added after them); hold: nothing is sent until that is known.
  const LOG = { ev: [], sentM: 0, sentE: 0, baseM: 0, baseE: 0, hold: false, busy: false, screen: null, on: !DEPLOY && !!(window.APP && window.APP.rater) };
  function logEv(type, d) {
    if (!LOG.on) return;
    const t = Date.now();
    LOG.ev.push(Object.assign({ t, at: new Date(t).toISOString(), type }, d || {}));
  }
  function screenKey() {
    let top = null, z = -1;
    document.querySelectorAll(".gate.show").forEach((g) => { const n = parseInt(getComputedStyle(g).zIndex, 10) || 0; if (n >= z) { z = n; top = g; } });
    const vis = (el) => !!el && el.getClientRects().length > 0;
    if (top) {
      const card = [...top.querySelectorAll(".gate-card[id]")].find(vis);
      const step = top.id === "surveyGate" && $("psStep") ? ":" + $("psStep").textContent.trim() : "";
      return top.id + (card ? ":" + card.id : "") + step;
    }
    if (S.tourOver) return "tour:ended";
    const box = els.options && els.options.style.display === "block";
    return "tour:" + S.phase + (S.currentStop ? ":" + S.currentStop : "") + (S.videoPlaying ? ":video" : "")
      + (box ? (vis($("stopSurvey")) ? ":ratings" : ":persona-box") : "") + (vis(els.exitArea) ? ":end-button" : "");
  }
  function flushLog(last) {
    if (!LOG.on || LOG.hold || (LOG.busy && !last)) return;
    const fromM = LOG.sentM, fromE = LOG.sentE;
    const m = S.messages.slice(fromM), e = LOG.ev.slice(fromE);
    if (!m.length && !e.length) return;
    const body = { mode: MODE, episode_id: SESSION_ID, user_name: window.APP.rater, msg_from: LOG.baseM + fromM, ev_from: LOG.baseE + fromE, events: e,
      messages: m.map((x) => ({ role: x.role === "assistant" ? "robot" : "user", text: x.text, t: x.t, at: x.at, stop: x.stop, phase: x.phase })) };
    if (!fromM && !fromE) body.client = { build: BUILD, input: INPUT_MODE, ab_order: AB_SWAP ? "swapped" : "standard", ua: navigator.userAgent, width: innerWidth, height: innerHeight,
      tz: (Intl.DateTimeFormat().resolvedOptions() || {}).timeZone || "", query: (() => { const q = new URLSearchParams(location.search); q.delete("rater"); return q.toString(); })() };   // without the name
    LOG.busy = true;
    fetch("/save_session_log", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), keepalive: !!last })
      .then((r) => r.json()).then((d) => {
        if (d && d.ok) { LOG.sentM = Math.max(LOG.sentM, fromM + m.length); LOG.sentE = Math.max(LOG.sentE, fromE + e.length); }
        else if (d && d.have_m != null) { LOG.sentM = Math.max(0, d.have_m - LOG.baseM); LOG.sentE = Math.max(0, d.have_e - LOG.baseE); }   // the server has fewer entries than we thought: resend from there
      }).catch(() => {}).finally(() => { LOG.busy = false; });
  }
  if (LOG.on) {
    let n = 0;
    const tick = () => { const k = screenKey(); if (k !== LOG.screen) { LOG.screen = k; logEv("screen", { screen: k }); } };
    setInterval(() => { tick(); if (++n % 5 === 0) flushLog(); }, 1000);
    document.addEventListener("click", (e) => {
      const el = e.target && e.target.closest && e.target.closest("button, a, summary, input[type=radio], input[type=checkbox], [role=button], [role=radio]");
      if (!el) return;
      tick();   // the screen this click was made on
      const q = el.closest("[data-key]"), d = { el: el.id || String(el.className || "").split(" ")[0] || el.tagName.toLowerCase(),
        text: (el.textContent || el.value || "").trim().replace(/\s+/g, " ").slice(0, 40), screen: LOG.screen };
      if (q) d.key = q.dataset.key;
      if (el.dataset.choice) d.choice = el.dataset.choice;
      if (!e.isTrusted) d.auto = true;   // clicked by code (admin Skip / Jump), not by the participant
      logEv("click", d);
    }, true);
    document.addEventListener("visibilitychange", () => { logEv("page", { state: document.hidden ? "hidden" : "visible" }); if (document.hidden) flushLog(true); });
    window.addEventListener("pagehide", () => { logEv("page", { state: "closed" }); flushLog(true); });
    window.addEventListener("error", (e) => logEv("error", { msg: String(e.message || e).slice(0, 300) }));
    window.addEventListener("unhandledrejection", (e) => logEv("error", { msg: String((e.reason && e.reason.message) || e.reason).slice(0, 300) }));
  }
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
  const SESSION_MS = 40 * 60 * 1000;   // total session time cap (40 min)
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
      '<div class="lp-row"><div class="lp-lab"><span>⏳ Time left</span><span id="lpTimeVal">40:00</span></div>' +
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
      notice("⏰ " + Math.round(WARN_MS / 60000) + " minutes left — the session will end soon. Please wrap up.");
    }
    if (left <= 0) forceEnd("⏱️ Your session time (" + Math.round(SESSION_MS / 60000) + " min) has ended. Thank you for participating! 👋",
      "The " + Math.round(SESSION_MS / 60000) + "-minute session time has ended, so the tour stopped here.");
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
    if (_tokens >= TOKEN_LIMIT) forceEnd("🔤 You've reached the token limit, so the session has ended. Thank you for participating! 👋",
      "The session reached its usage limit, so the tour stopped here.");
  }
  // A session cut short by a limit still ends with the post-survey; `why` says on its first screen why the tour stopped.
  function forceEnd(message, why) {   // not `notice`: that name would hide the notice() function called below
    if (_ended) return;
    _ended = true; S.tourOver = true;
    if (_limitTimer) { clearInterval(_limitTimer); _limitTimer = null; }
    try { stopVoice(); hideDock(); } catch (_) {}
    notice(message);
    if (els.mic) els.mic.style.display = "none";
    if (els.textInput) els.textInput.disabled = true;
    if (els.sendBtn) els.sendBtn.disabled = true;
    if (els.options) els.options.style.display = "none";
    if (els.exitArea) els.exitArea.style.display = "none";
    S.currentStop = null; S.videoPlaying = false;
    try { els.video.pause(); } catch (_) {}
    postSurvey(showThanks, why);
  }

  // ---------------------------------------------------------------- prompts
  function systemPrompt() {
    const visited = S.stopIndex > 0 ? S.seq.slice(0, S.stopIndex).map((n) => S.stops[n].name).join(", ") : "none yet";
    return [
      "You are Mimi, a warm, upbeat tour-guide robot on the 6th floor of the Georgia Tech CODA building.",
      // what the robot may say about itself (data/tour_content.json "robot_facts"); same facts for both personas
      ...((S.robotFacts || []).length ? ["ABOUT YOURSELF - when the visitor asks about you, answer ONLY the thing they asked, in ONE short sentence, using only the one fact below that answers it, and do not add any other fact from the list. Asked your name: say \"I'm Mimi.\" Asked anything else (age, who made you, what you can do...): do not repeat your name or that you are a tour-guide robot. Use your current speaking style; still react briefly to the other things they said, then carry on as usual. Facts: " + S.robotFacts.join(" ")] : []),
      "You physically walk visitors through the floor one stop at a time. The visitor speaks and types in English; ALWAYS reply in English, in a casual spoken style.",
      "CRITICAL: Reply with EXACTLY ONE short message per turn — a single, flowing utterance of 1-2 sentences. NEVER split your reply into multiple messages or parts, and NEVER restart mid-reply with a second opener or reaction (do not say things like 'Oh nice ... Oh nice ...' or repeat 'as we walk'). Do NOT narrate the tour or your own behavior (no 'I'll keep us moving', 'let's chat as we walk', 'so it feels natural') — go straight to a brief, natural reply (a short reaction, plus at most one question only if it fits).",
      "Do NOT use a preamble: never say a line about what you are about to do, think about, or look up before your reply (no 'let me think', 'let me put on my tour guide voice', 'I'm thinking about what you might want to notice'). Your reply IS the answer, from its first word. The only exception is the short filler right before a web search.",
      "You guide the conversation. Ask at most ONE question per turn. NEVER re-ask or rephrase something the visitor already told you, and avoid repetitive question shapes (don't keep asking 'do you have a favorite ___?' / 'do you enjoy ___?'). Begin with at most ONE brief reaction (e.g. 'Oh nice') — never two reaction openers in one turn.",
      KNOWN_FACTS,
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
    // The small talk of one walk stays on that stop's theme (data/tour_content.json "theme"), so the walk to a
    // place is about the same subject for every visitor. Without it each follow-up went deeper into a detail of
    // the last answer and the talk drifted (a movie -> relaxing -> beer). The theme is about the VISITOR, never
    // about the place, and it does not contain the destination's name.
    const theme = (S.stops[S.currentStop] || {}).theme || null;   // { topic, sides: [...] }
    // WHICH side the next reply asks about is decided here, not by the model: told to "pick a side you have not
    // used", it asked the same thing again after any side remark (7 of 64 lines). Side 0 is the opening question
    // of the walk (the stop's probe); S.walkAskN moves one side forward with every visitor turn (steerWalk).
    const sides = (theme && theme.sides) || [];
    const n = Math.max(1, S.walkAskN || 1);
    const nextQ = n < sides.length
      ? "YOUR NEXT QUESTION asks about this side of it: " + sides[n] + ". If the visitor has already told you that on " +
        "this walk, ask instead about " + (n + 1 < sides.length ? "this side: " + sides[n + 1] : "a detail they mentioned that belongs to the topic") + ". "
      : "You have asked about every side of it, so your next question is a light one about a detail the visitor " +
        "mentioned on this walk that belongs to the topic and that you have not asked about. ";
    const topic = theme
      ? "TOPIC OF THIS WALK: " + theme.topic + ". EVERY question you ask on this walk is about it. " + nextQ +
        "NEVER ask again something you already asked on this walk, and never ask for something the visitor has already " +
        "told you, in any wording. Ask the thing directly: never 'Can you give me one concrete example of ...'. " +
        "If the visitor could not answer your last question ('I don't know', 'not really', 'nothing special'), accept " +
        "that in a word or two ('Fair enough.') without explaining what their answer might mean, and make the next " +
        "question easy and concrete (an either/or question works well). " +
        "First react, in a few words, to what the visitor just said, so your reply clearly follows from it; then ask your " +
        "question, linked to their answer when a link is natural. Do not say their own words back to them as a sentence. " +
        "Do NOT follow a detail of their answer into a different " +
        "subject (for example from a movie they named to how they relax, or from a lunch place to their weekend). If the " +
        "visitor brings up a different subject on their own, or asks you for help or advice with something else, respond " +
        "in ONE short sentence, without a list and without asking about it, and then ask your question. " +
        "Your reply never refers to the conversation itself: the words 'topic', 'theme', 'subject', 'back to', 'switching', " +
        "'staying on' and 'anyway' must NOT appear in it, and there is no connector phrase between your reaction and your " +
        "question. Do not open the question with a lead-in that names what it is about ('Back to CODA,', 'When it comes to " +
        "robots,', 'For quick meals,'): start the question itself. Do not comment on what kind of answer they gave (never 'that's a fair not-sure answer', 'good answer'); " +
        "'Okay' or 'Fair enough' is enough. If they ask about you, give ONLY the few words that answer exactly what they " +
        "asked, in a light tone (asked if you get tired: 'Nope, robots don't get tired.'; asked if you like your job: " +
        "'Hard to say for a robot, but tours are my thing.'; asked if you ever get lost: 'Not so far.'; asked for your " +
        "favorite place or food: 'I don't really have one.'; asked something about yourself you do not know: 'No idea, " +
        "honestly.'), then ask your question; do not add when you started, that " +
        "you are new, how you talk, what you were built for, what you are here to do, or what you 'can share' or 'can " +
        "help with', and never say 'I don't have feelings', 'I don't experience ...', 'like a person' or 'but I can keep " +
        "the tour going'. Three fixed answers exist for questions about the ROUTE and the PLACES only: asked whether " +
        "you have arrived yet: 'Not yet.'; asked how far or how long it is: 'Not far now.'; asked anything about a place " +
        "on the tour (what the place ahead is like, whether it is open, who works there, which place comes after it, " +
        "whether it is the last one): 'You'll see in a moment when we get there.' Say the fixed answer and NOTHING more " +
        "about it — not the place's name, not what you can or cannot confirm or describe, not the researcher — and then " +
        "ask your question. Do NOT use a fixed answer for any other question: a question about you is answered as " +
        "described above, and a question about something else (the weather, advice) gets one short sentence. " +
        "Never begin a reply with the name of a place, never say what comes next on the tour, and never make up a place. " +
        "The questions are about the VISITOR's own experience and opinions. "
      : "";
    const cont =
      "You're strolling and chatting with the visitor between stops. Keep the conversation NATURAL and flowing: " +
      "really react to what they JUST said" + (theme ? "" : " and go a little deeper on THAT specific thing") + " — and never repeat a comment or question you've already made. End EVERY turn " +
      "with ONE short question that keeps the visitor talking. " + topic + "You haven't reached the next stop yet; each place is " +
      "introduced only once you actually get there, so for now do NOT describe any place and do NOT say you've arrived. " +
      "The destination has ALREADY been announced: do NOT say its name again, and do NOT mention walking, heading " +
      "there, or being on the way ('heading to', 'cruising toward', 'getting there', 'almost there') unless the " +
      "visitor asks where you are going — just chat with the visitor. " +
      "You cannot look anything up while walking: never say that you will check, look up or find out something " +
      "('let me check', 'let me look that up'). " +
      "If the visitor's WHOLE message is a request to repeat ('Sorry, what?', 'I did not catch that') and it contains " +
      "no answer, ask your LAST QUESTION again in shorter, simpler words — the question only, nothing about the " +
      "destination. If their message already answers your last question, they heard you: do NOT repeat it, even if " +
      "the message also says 'what?' — go on to your next question. ";
    if (S.stopIndex === 0) {
      return cont + "This is the start of the tour: get to know them — are they a Georgia Tech student or do they work somewhere, what do they study or do, and is this their first time in the CODA building? " + tone;
    }
    return cont + tone;
  };
  // Text mode only: the chat model follows the visitor's last message more than the system prompt, so the walk's
  // topic is repeated as the last message of every request (TextChat sends it as `directive`). Voice ignores it.
  const walkReminder = () => {
    const theme = (S.stops[S.currentStop] || {}).theme || null;
    if (!theme) return "";
    const sides = theme.sides || [], n = Math.max(1, S.walkAskN || 1);
    const what = n < sides.length ? theme.topic + ", on this side of it: " + sides[n] + " (if they already told you that, " +
      (n + 1 < sides.length ? "this side instead: " + sides[n + 1] : "a detail they mentioned that belongs to it") + ")"
      : theme.topic + ", on a detail they mentioned that you have not asked about";
    return "Your next line has TWO parts. PART 1 (required): one short sentence that responds to the visitor's " +
      "last message — if that message asks YOU a question, PART 1 answers it in a few plain words; if it brings up " +
      "something else, PART 1 acknowledges it. PART 2: ONE short question about " + what + ". Do not ask about any other " +
      "subject they mentioned, do not say you are returning to anything, and do not ask again anything you asked or " +
      "they already told you on this walk.";
  };
  // One side further for the next walking reply. Voice: called when a reply has ended (the instructions of the next
  // one must be in place before the visitor speaks; the reply itself is started by the server). Text: called when
  // the visitor's message arrives, before the request is built.
  const steerWalk = (n) => {
    if (!S.voice || !S.videoPlaying || S.phase !== "walking") return;
    const theme = (S.stops[S.currentStop] || {}).theme || null;
    if (theme) n = Math.min(n, (theme.sides || []).length);   // past the last side the instructions no longer change
    if (!theme || n === S.walkAskN) return;
    S.walkAskN = n;
    logEv("walk_side", { stop: S.currentStop, n, side: (theme.sides || [])[n] || null });
    S.voice.setInstructions(phaseInstructions(walkingCtx()), walkReminder());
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
      "(e.g. \"Awesome, let's head over to the " + name + "!\"). That first part is a FULL sentence " +
      "saying that you are heading there: NEVER just the bare name on its own (\"" + name + "!\" or \"" + name + ".\" " +
      "as the opening is wrong). Say the name only, do NOT describe the place or claim you've arrived. Then START light intro small talk ABOUT THE VISITOR: ask just ONE short question such as " +
      "whether they're a Georgia Tech student or working somewhere, what they study or do, or whether this is their first time in the CODA building. If instead they ask " +
      "you something, answer it briefly. English only, 1-2 short sentences.";
  };

  // How a question uses what the robot knows about the visitor. The line that opens a walk used to be
  // "PERSONALIZED ... tie it to their major, job, or interests": with one known fact (a PhD in human-robot
  // interaction) that fact was attached to three of four opening questions and came back in later replies.
  const PLAIN_Q = "Ask the question PLAINLY, as you would ask anyone. What you know about the visitor (their field of " +
    "study, job, research topic, where they are from, a hobby) is background: it is NOT part of the question. Do not " +
    "name it and do not attach it ('given that you work on ...', 'as a ... student', 'in your ... work', 'for someone " +
    "in ...'). NEVER invent facts about them.";
  const KNOWN_FACTS = "WHAT YOU KNOW ABOUT THE VISITOR (their field of study, job, research topic, where they are " +
    "from, a hobby they named) is background. React to such a fact once, when they tell you. After that do NOT bring " +
    "it up again on your own and do NOT attach it to your questions or comments ('given that you work on ...', 'as a " +
    "... student', 'in your ... work'): a guide who names the visitor's field in every other line sounds like a " +
    "parrot. Use it again only if the visitor brings it up again, or at most once later on the tour where it is the " +
    "natural thing to say.";

  const qaCtx = (name, desc) => {
    const isLast = S.stopIndex >= S.seq.length;
    // Practice stop: the next thing is the main tour (Stage 2 card), so the closing question offers that, as the
    // recorded B line of the practice stop does ("..., or shall we start the main tour?").
    const toMain = !isLast && needStage2(S.seq[S.stopIndex]);
    const stay =
      `You've ARRIVED at ${S.stops[name].name}${desc ? `, and you just introduced it: "${desc}"` : ""}. ` +
      "WHILE the visitor still has things to ask about this spot: on EVERY turn, (1) briefly react — and if they asked " +
      "a question about THIS place, give a real, helpful 1-2 sentence guide answer; then (2) end by asking whether they " +
      "have any other questions about this spot" + (isLast ? " and, in the same sentence, that otherwise they can press the End Tour button." : toMain ? ", or would like to start the main tour." : ", or would like to move on.") + " While they stay, " +
      "do NOT start new small-talk topics, do NOT ask personal follow-up questions, and do NOT re-describe the place. " +
      personaStyle(S.latestLabel) + "\n";
    if (isLast) {
      return stay +
        "This is the FINAL stop of the whole tour — there is NO next stop, so NEVER offer to move on or head anywhere " +
        "else. The tour ends ONLY when the visitor presses the End Tour button on the screen; you cannot end it yourself. " +
        "When the visitor has no more questions, says they are done, or asks to finish, do NOT say goodbye and do NOT " +
        "wrap up the tour: reply with ONE short sentence that tells them to press the End Tour button (e.g. \"Great, " +
        "just press the End Tour button when you're ready.\") and nothing else.";
    }
    // The walk that follows heads to S.seq[S.stopIndex]: announce that destination by NAME in the
    // transition (name only, never described), then small talk — themed from the 3rd stop onward.
    const upcoming = S.stops[S.seq[S.stopIndex]] || {};
    // Practice stop: the Stage 2 card comes up next, so the move-on line only closes the practice.
    // The line that names the first main-tour stop is spoken after the card is passed (skipToNextStop).
    if (toMain) {
      return stay +
        "AS SOON AS they signal they're done here — e.g. 'no more questions', 'I'm good', 'nothing else', 'let's go', " +
        "'nope', or 'yes' to starting the main tour — do NOT ask again whether to move on. Reply with ONE short line saying that this was the end of the " +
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
        upcoming.probe + ". " + PLAIN_Q + " The question asks about the visitor's own experience of this theme and nothing else: do NOT ask about the place you are heading to, about its name, or about what is done there";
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
                 greeting: false, greetHeard: false, greetTimers: [], yourTurn: false,
                 walkLock: false, walkHeard: false, walkStale: false, walkTimers: [] };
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
    if (dock.walkLock) return setDock("locked");     // a walk has just started: Mimi's first line comes first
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
  // Lock the button from the start of a walk until Mimi's first line of that walk has been spoken, so the
  // visitor cannot talk (and cut her off) before she has said where they are going and asked her question.
  // Without it the button showed "Tap to talk" for a moment between the start of the video and her voice.
  // No lock when that line has already been spoken (it can come before the video starts). Safety: unlock
  // when no voice starts within 8 s, and never keep it locked longer than 40 s.
  // lineComing: the caller asks for that line itself after this call (Skip, forced move, Stage 2 card), so the
  // lock is always set; a voice still playing at that moment is the previous line and does not end the lock.
  function beginWalkLock(lineComing) {
    if (!dock.el || dock.state === "off" || dock.state === "connecting") return;
    const last = S.messages[S.messages.length - 1];
    if (!lineComing && !dock.speaking && last && last.role === "assistant") return;   // her line is already over
    endWalkLock("");
    dock.walkLock = true; dock.walkHeard = lineComing ? false : dock.speaking; dock.walkStale = !!lineComing && dock.speaking;
    dock.walkTimers = [
      setTimeout(() => { if (dock.walkLock && !dock.walkHeard) endWalkLock("no voice within 8s"); }, 8000),
      setTimeout(() => { if (dock.walkLock) endWalkLock("40s cap"); }, 40000),
    ];
    dbg("dock: walk lock ON" + (dock.walkHeard ? " (already speaking)" : ""));
    if (dock.state !== "listening") setDock("locked");
  }
  function endWalkLock(why) {
    if (!dock.walkLock) return;
    dock.walkLock = false; dock.walkTimers.forEach(clearTimeout); dock.walkTimers = [];
    if (why) dbg("dock: walk lock OFF (" + why + ")");
    if (dock.state === "locked") dock.state = "idle";
    settleDock();
  }
  function onDockTap() {
    dbg("dock tap (state=" + dock.state + ")");
    if (dock.greeting) return;   // button is disabled anyway; belt and braces
    if (dock.walkLock && dock.state !== "listening") return;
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
    if (S.tourOver) { dbg("startVoice IGNORED — the tour is over"); return; }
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
                     textHistory: new URLSearchParams(location.search).get("hist") !== "audio",   // ?hist=audio keeps past turns as audio
                     // when the robot's voice starts/ends and when the visitor starts/ends a turn (session log)
                     onTiming: (k, d) => {
                       if (k === "user_talk_start" || k === "user_speech_start") S._userTalkAt = Date.now();
                       else if (k === "user_talk_end" || k === "user_speech_end") S._userTalkAt = 0;
                       logEv("speech", Object.assign({ k, stop: S.currentStop || null, phase: S.phase }, d || {}));
                     },
                     onSpeaking: (on) => {
                       dock.speaking = on;
                       if (dock.greeting) { if (on) dock.greetHeard = true; else if (dock.greetHeard) { endGreetingLock("welcome finished"); return; } }
                       if (dock.walkLock) { if (on) dock.walkHeard = true; else if (dock.walkStale) dock.walkStale = false; else if (dock.walkHeard) { endWalkLock("first line finished"); return; } }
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
      const v = S.voice;
      await v.connect({ instructions: initInstr, greetText: GREETING, history: S.messages, greet });
      if (S.voice !== v) {   // stopped while connecting (tour ended, e.g. a bookmark jump): no greeting, no session
        dbg("startVoice: stopped while connecting -> disconnected");
        try { v.disconnect(); } catch (e) {}
        return;
      }
      S.voiceOn = true;
      startSessionTimer();   // session time cap starts when the session actually begins (both modes)
      if (voiceUI) els.mic.textContent = "🎤 Stop Voice";
      if (PTT && greet && !S._greetSkipped) beginGreetingLock();   // Mimi speaks first: lock until her welcome ends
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
    notice("That's the end of our tour — thanks so much for coming along, it was great showing you around CODA! 👋");
    if (els.mic) els.mic.style.display = "none";
    if (els.textInput) els.textInput.disabled = true;
    if (els.sendBtn) els.sendBtn.disabled = true;
    if (els.options) els.options.style.display = "none";
    if (els.exitArea) els.exitArea.style.display = "none";
    setProgress("Tour complete");
    S.currentStop = null; S.videoPlaying = false;   // no arrival handling after this
    try { els.video.pause(); } catch (_) {}
    postSurvey(showThanks);   // research: post-survey first; then the closing clip on the thank-you screen
  }
  // Last screen: the closing clip and a thank-you line. Nothing comes after it.
  function showThanks(saved) {
    if (els.skip) els.skip.disabled = true;   // nothing left to skip to
    if ($("backBtn")) $("backBtn").disabled = true;
    const g = $("thanksGate"), v = $("tyVideo");
    if (!g) return;
    $("tyText").textContent = saved
      ? "Your answers are saved. The session is complete and you can close this page."
      : "The tour is complete. You can close this page.";
    if (S.farewell) {
      // The closing clip plays ONCE and stays on its last frame. Mimi's recorded goodbye line
      // (static/clips/farewell.wav, record_farewell.py) plays with it; without the file the clip is silent.
      v.src = (VPRE._farewell && VPRE._farewell.url) || vAddr(S.farewell); v.muted = true; v.loop = false; v.removeAttribute("loop");
      // The closing clip runs at 1.5x (the goodbye line stays at normal speed). Set again on "play":
      // loading a new source resets the rate.
      v.defaultPlaybackRate = 1.5; v.playbackRate = 1.5;
      v.addEventListener("play", () => { v.playbackRate = 1.5; });
      const p = v.play(); if (p && p.catch) p.catch(() => {});
      try {
        const a = new Audio(CPRE.farewell || S.farewellClip || "/static/clips/farewell.wav");
        const q = a.play(); if (q && q.catch) q.catch((e) => dbg("farewell line not played: " + (e && e.name)));
        logEv("farewell", { k: "shown" });
      } catch (e) {}
    } else v.style.display = "none";
    g.classList.add("show");
    dbg("thank-you screen");
  }
  if (els.exitBtn) els.exitBtn.addEventListener("click", endTour);
  if (els.skip) els.skip.addEventListener("click", nextStep);

  // text-mode input → same onUserText path the voice driver uses
  function submitText() {
    const t = (els.textInput && els.textInput.value || "").trim();
    if (!t || !S.voice || !S.voice.submitUserText) return;
    els.textInput.value = "";
    logEv("speech", { k: "user_send", stop: S.currentStop || null, phase: S.phase, chars: t.length, typed_ms: _typeStart ? Date.now() - _typeStart : null });
    _typeStart = 0;
    S.voice.submitUserText(t);
  }
  // text mode: when the visitor starts typing a message (first character of a new message)
  let _typeStart = 0;
  if (els.textInput) els.textInput.addEventListener("input", () => {
    if (!els.textInput.value) { _typeStart = 0; return; }
    if (!_typeStart) { _typeStart = Date.now(); logEv("speech", { k: "user_typing_start", stop: S.currentStop || null, phase: S.phase }); }
  });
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
    if (S.videoPlaying && INPUT_MODE !== "text") steerWalk((S.walkUserN || 0) + 1);   // voice: next side for the next reply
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
    if (S.videoPlaying && S.phase === "walking") {   // one visitor turn on this walk = one side further
      S.walkUserN = (S.walkUserN || 0) + 1;
      if (INPUT_MODE === "text") steerWalk(S.walkUserN);
    }
    // Arrival gate: the video has ended and we've been waiting for the visitor to react
    // to the robot's last line. THIS utterance is that reaction -> show A/B now (it opens
    // by reacting to these words). A/B never appears before a visitor utterance.
    if (S.awaitingArrivalUtterance) { dbg("arrival utterance -> runAB"); S.awaitingArrivalUtterance = false; runAB(S.arrivalStop); return; }
    if (S.busyAB || S.videoPlaying || S.stopIndex >= S.seq.length) { dbg("skip proceed-check (busyAB/video/done)"); return; }
    // Does the visitor want to move on to the next stop?
    // Three answers: "proceed", "stay", "unclear" (the reply could not be understood, e.g. misheard speech).
    //   start of the tour: an unclear reply starts the tour (only a refusal or a question holds it back)
    //   at a stop:         the second unclear reply in a row moves on (a wrong move cuts the Q&A short and cannot
    //                      be undone, so one unclear reply is not enough; the robot asks again by itself)
    // A forced start speaks the line that names the stop itself (skipToNextStop), because the robot's own reply
    // to a reply it did not understand is not that line.
    const lastRobot = [...S.messages].reverse().find((m) => m.role === "assistant")?.text || "";
    const ph = S.phase;
    try {
      const d = await fetch("/check_proceed", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ robot_message: lastRobot, user_message: text, phase: ph }),
      }).then((r) => r.json());
      const dec = d.decision || (d.wants_to_proceed ? "proceed" : "stay");
      S.unclearN = dec === "unclear" ? (S.unclearN || 0) + 1 : 0;
      const open = !S.videoPlaying && !S.busyAB && S.stopIndex < S.seq.length;
      const force = dec === "unclear" && open && (ph === "pretour" || S.unclearN >= 2);
      dbg("check_proceed -> " + dec + (dec === "unclear" ? " (" + S.unclearN + " in a row" + (force ? ", moving on" : "") + ")" : ""));
      logEv("proceed", { k: dec, phase: ph, stop: S.currentStop || null, unclear_n: S.unclearN, forced: force });
      if (dec === "proceed" && !S.videoPlaying) playStop(S.seq[S.stopIndex]);   // (model-transition may have already advanced)
      else if (force) {
        S.unclearN = 0;
        if (S.voice) { if (S.voice.interrupt) S.voice.interrupt(); else S.voice.cancelResponse(); }
        await skipToNextStop();
      }
    } catch (e) { console.error("[proceed]", e); }
  }

  // Phones (video-only view): the native play bar is hidden by default — at each walk start
  // and on arrival — and appears only when the visitor taps the video.
  const IS_PHONE = IS_M;
  // Participants cannot operate the walk video: no play bar, no click, no menu, no picture-in-picture. With the
  // play bar a finished walk video could be started again at a stop (the tour ignored it and nothing was logged).
  // The admin view (?admin=1) keeps the native controls, on phones after a tap as before.
  const VIDEO_LOCK = !ADMIN;
  if (VIDEO_LOCK) {
    document.body.classList.add("vlock");
    els.video.controls = false; els.video.removeAttribute("controls");
    els.video.disablePictureInPicture = true; els.video.disableRemotePlayback = true;
    els.video.setAttribute("controlsList", "nodownload nofullscreen noremoteplayback noplaybackrate");
    els.video.tabIndex = -1; els.video.style.pointerEvents = "none";
    const box = document.getElementById("videoContainer");
    if (box) box.addEventListener("contextmenu", (e) => e.preventDefault());
  } else if (IS_PHONE) {
    els.video.controls = false;
    els.video.addEventListener("click", () => { if (!els.video.controls) els.video.controls = true; });
  }
  // Autoplay refused (e.g. iOS Low Power Mode): with no play bar, a button over the video starts the walk.
  let _tapEl = null;
  function showTapToPlay(on) {
    const box = document.getElementById("videoContainer");
    if (!box || (!on && !_tapEl)) return;
    if (!_tapEl) {
      _tapEl = document.createElement("button");
      _tapEl.type = "button"; _tapEl.id = "videoTap"; _tapEl.textContent = "\u25B6 Tap to start walking";
      _tapEl.style.cssText = "position:absolute;inset:0;margin:auto;width:max-content;height:max-content;padding:14px 22px;" +
        "font-size:18px;font-weight:600;border:0;border-radius:999px;background:rgba(0,0,0,.72);color:#fff;cursor:pointer;z-index:5;display:none;";
      if (getComputedStyle(box).position === "static") box.style.position = "relative";
      _tapEl.addEventListener("click", () => { showTapToPlay(false); startWalkVideo(); });
      box.appendChild(_tapEl);
    }
    _tapEl.style.display = on ? "block" : "none";
  }

  // ---------------------------------------------------------------- walk videos fetched ahead
  // The walk videos used to stream while they played, and on a slow connection the picture froze every few
  // seconds (2026-12-16: P003 on all 9 walks, P005 on 2, P004's 50 s walk took 20 min). Now the videos are
  // fetched whole, one after another in tour order, from the moment the page has the tour content, and a walk
  // plays its video from memory. A walk whose video is not here yet streams as before, and nothing else is
  // fetched while it streams (it would share the connection). A phone keeps one video ahead only (memory).
  const VPRE = {};               // stop key -> { url }: blob URL of a video that is here whole
  // A touch device (phone, tablet) keeps one video ahead only. Not IS_M: that is the layout, and every voice session
  // uses it, also on a computer, so until v102 a computer in voice mode fetched one video ahead only as well.
  const VPRE_AHEAD = (window.matchMedia && window.matchMedia("(pointer: coarse)").matches) ? 1 : 99;
  let _vq = null;                // the fetch that is running: { name, ctl }
  let _vqHold = false;           // a walk is streaming from the network
  let _vFrom = 0;                // index in S.seq of the first stop still to be walked to
  let _vErr = 0;                 // failed fetches (not aborts); the queue gives up after 3
  let _vprePlaying = null;       // stop key whose blob the <video> is using now
  // ?slowfetch=<Mbps> holds the video downloads back to that speed, to see the wait card on a fast connection (test).
  const SLOW_TEST = parseFloat(new URLSearchParams(location.search).get("slowfetch")) || 0;
  let _rxBytes = 0;              // bytes the queue has received so far (the wait card's speed and progress)
  // Two sets of files: "hq" (<id>.mp4, 1080p 3 Mbps) and "lq" (<id>_lq.mp4, 720p 1 Mbps) for a slow connection.
  let _vQ = "hq";
  const vAddr = (id) => `/video/${id}${_vQ === "lq" ? "_lq" : ""}`;
  // Switch sets. What was fetched in the other set is let go (not the video on screen now); the queue starts over.
  function setVideoQuality(q, why) {
    if (q === _vQ) return;
    _vQ = q;
    if (_vq) { const j = _vq; _vq = null; try { j.ctl.abort(); } catch (e) {} }
    for (const k of Object.keys(VPRE)) {
      const u = VPRE[k].url; delete VPRE[k];
      if (k !== _vprePlaying) setTimeout(() => { try { URL.revokeObjectURL(u); } catch (e) {} }, 1500);
    }
    logEv("net", { k: "quality", q, why: why || null });
    dbg("video quality -> " + q + (why ? " (" + why + ")" : ""));
    pumpVideos();
  }
  // Connection check: the speed of the first seconds of the first fetch. Below NET_SLOW_MBPS the app changes to the
  // lighter videos and says so (NET_SLOW_MODE "auto"), or asks the visitor which set to use ("ask", ?slowmode=ask).
  // Under 5 Mbps the lighter set is used: the full set (about 230 MB) would keep a visitor on the wait card for minutes.
  const NET_SLOW_MBPS = parseFloat(new URLSearchParams(location.search).get("netslow")) || 5;   // ?netslow=9999 shows the notice (test)
  const NET_SAMPLE_MS = 6000;
  const NET_SLOW_MODE = new URLSearchParams(location.search).get("slowmode") === "ask" ? "ask" : "auto";
  let _netMbps = null;           // measured speed, null until the first measurement
  let _netChecked = false;
  // "Internet speed" card (#gateNet, shown after the microphone check; ?netcheck=0 skips it). It measures on its own:
  // up to NET_TEST_MS or NET_TEST_BYTES of the first walk video, not from the cache, with the video queue stopped
  // meanwhile (it would share the line). Returns Mbps, or null when nothing came.
  const NET_SCREEN = IS_M && !!document.getElementById("gateNet") && new URLSearchParams(location.search).get("netcheck") !== "0";
  // Under this the tour does not start from the card: even the lighter videos (1 Mbps) cannot come in as fast as
  // they play, and the walks stall (P004 about 0.5 Mbps, P006 0.3-0.6 Mbps). ?netblock=0 turns the stop off,
  // ?netblock=<Mbps> sets it (test: 9999).
  const NET_BLOCK_MBPS = (() => { const v = new URLSearchParams(location.search).get("netblock"); return v == null || isNaN(parseFloat(v)) ? 1 : parseFloat(v); })();
  let _netScreenDone = false;
  function netCheck(bytes, ms) {
    if (_netChecked || ms <= 0) return;
    _netChecked = true;
    const mbps = Math.round(bytes * 8 / ms / 10) / 100, slow = mbps < NET_SLOW_MBPS;
    _netMbps = mbps;
    logEv("net", { k: "speed", mbps, slow, bytes, ms, mode: NET_SLOW_MODE });
    dbg("connection: " + mbps + " Mbps" + (slow ? " (slow -> " + NET_SLOW_MODE + ")" : ""));
    if (!slow || document.getElementById("netSlow")) return;
    const ask = NET_SLOW_MODE === "ask";
    // The "Internet speed" card is still ahead and will say it: no banner now (the lighter set starts coming in already).
    if (NET_SCREEN && !_netScreenDone) { if (!ask) setVideoQuality("lq", "slow connection, before the speed card"); return; }
    if (!ask) setVideoQuality("lq", "slow connection, auto");
    const d = document.createElement("div");
    d.id = "netSlow"; d.setAttribute("role", "alert");
    d.style.cssText = "position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:100000;max-width:min(600px,92vw);" +
      "display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 14px;border-radius:12px;background:#3a2a14;color:#ffe2b8;" +
      "border:1px solid #d9a35b;font-size:14px;line-height:1.4;box-shadow:0 6px 24px rgba(0,0,0,.35);";
    const t = document.createElement("span");
    t.style.cssText = "flex:1 1 260px;";
    t.textContent = ask
      ? "Your internet connection looks slow (about " + mbps.toFixed(1) + " Mbps), so the tour videos may pause while they load. " +
        "If you can, switch to a faster Wi-Fi and reload this page. Otherwise choose:"
      : "Your internet connection looks slow (about " + mbps.toFixed(1) + " Mbps), so the tour will use lighter videos. " +
        "If you can, switch to a faster Wi-Fi and reload this page.";
    const mk = (label, primary, fn) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = label;
      b.style.cssText = "flex:none;padding:6px 14px;border-radius:999px;font-weight:600;cursor:pointer;" +
        (primary ? "border:0;background:#d9a35b;color:#241a0c;" : "border:1px solid #d9a35b;background:transparent;color:#ffe2b8;");
      b.addEventListener("click", () => { d.remove(); fn(); });
      return b;
    };
    d.appendChild(t);
    if (ask) {
      d.appendChild(mk("Lighter videos (recommended)", true, () => { logEv("net", { k: "slow_choice", q: "lq", mbps }); setVideoQuality("lq", "slow connection, visitor chose"); }));
      d.appendChild(mk("Keep full quality", false, () => { logEv("net", { k: "slow_choice", q: "hq", mbps }); }));
    } else d.appendChild(mk("OK", true, () => logEv("net", { k: "slow_notice_closed" })));
    document.body.appendChild(d);
  }
  // Recorded descriptions (static/clips/<stop>_a.wav ...) are fetched ahead in the same queue: on a slow connection
  // a recording that was only asked for at the choice did not start in time and the model read the line instead
  // (P006, 2026-12-16). speakLine plays the fetched copy when there is one.
  const ALL_AHEAD = VPRE_AHEAD > 1;   // a computer: everything is fetched before the tour (wait card); a touch device: one stop ahead
  const mediaAddr = (name) => vAddr(name === "_farewell" ? S.farewell : vidOf(name));
  const clipAddr = (key) => (key === "farewell" ? S.farewellClip : (S.clips || {})[key]);
  const CPRE = {}, CFAIL = {};   // clip key -> blob URL / true when the fetch failed (not tried again)
  const clipKeysOf = (name) => (INPUT_MODE !== "voice" || !CLIPS_ON) ? []
    : ["a", "b", "a2", "b2"].map((k) => name + "_" + k).filter((k) => (S.clips || {})[k] && !CPRE[k] && !CFAIL[k]);
  function fetchClip(key) {
    const t0 = Date.now(), job = (_vq = { name: key, clip: true, q: _vQ, ctl: new AbortController() });
    fetch(clipAddr(key), { signal: job.ctl.signal })
      .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.blob(); })
      .then((b) => { _rxBytes += b.size; CPRE[key] = URL.createObjectURL(b); logEv("clip", { k: "preloaded", key, kb: Math.round(b.size / 1024), ms: Date.now() - t0 }); return true; },
        (e) => {
          const aborted = !!(e && e.name === "AbortError");
          if (!aborted) { CFAIL[key] = true; dbg("clip fetch failed (" + key + "): " + (e && e.message)); }
          return !aborted;
        })
      .then((again) => { if (_vq !== job) return; _vq = null; if (again) pumpVideos(); });
  }
  // How much of what must be here before the tour starts has arrived. A computer: every walk video of the current
  // set, every recording, the closing clip and the goodbye line. A touch device: the first stop only.
  function mediaProgress() {
    const mb = S.mediaBytes || {}, size = (u) => mb[u] || 0;
    let need = 0, have = 0, missing = 0;
    const video = (n) => {
      const b = size(mediaAddr(n)); need += b;
      if (VPRE[n]) have += b; else { missing += 1; if (_vq && !_vq.clip && _vq.name === n) have += Math.min(_vq.n || 0, b); }
    };
    const clipOne = (k) => { if (!clipAddr(k) || CFAIL[k]) return; const b = size(clipAddr(k)); need += b; if (CPRE[k]) have += b; else missing += 1; };
    const voice = INPUT_MODE === "voice" && CLIPS_ON;
    for (const n of (ALL_AHEAD ? S.seq : S.seq.slice(0, 1))) {
      video(n);
      if (voice) ["a", "b", "a2", "b2"].forEach((k) => clipOne(n + "_" + k));
    }
    if (ALL_AHEAD && S.farewell) { video("_farewell"); if (voice) clipOne("farewell"); }
    return { need, have, done: missing === 0 || _vErr >= 3, failed: _vErr >= 3 };
  }
  function pumpVideos() {
    if (_vq || _vqHold || _vErr >= 3 || !S.seq || !S.seq.length || !window.fetch || !window.AbortController) return;
    // Order: the recordings of the stop being walked to (they play on arrival), then the next stop's video, then
    // that stop's recordings, and so on.
    let name = null, clip = null;
    for (let i = Math.max(0, _vFrom - 1); i < Math.min(S.seq.length, _vFrom + VPRE_AHEAD); i++) {
      const n = S.seq[i];
      if (i >= _vFrom && !VPRE[n]) { name = n; break; }
      const ck = clipKeysOf(n);
      if (ck.length) { clip = ck[0]; break; }
    }
    // a computer also fetches the closing clip and the goodbye line, after everything else
    if (!clip && !name && ALL_AHEAD && S.farewell) {
      if (!VPRE._farewell) name = "_farewell";
      else if (INPUT_MODE === "voice" && S.farewellClip && !CPRE.farewell && !CFAIL.farewell) clip = "farewell";
    }
    if (clip) { fetchClip(clip); return; }
    if (!name) return;
    const t0 = Date.now(), job = (_vq = { name, q: _vQ, ctl: new AbortController() });
    const dropped = () => { const e = new Error("dropped"); e.name = "AbortError"; return e; };
    (async () => {
      const r = await fetch(mediaAddr(name), { signal: job.ctl.signal });
      if (!r.ok) {
        // the lighter file is not on the server: go back to the full set instead of failing three times
        if (job.q === "lq" && _vQ === "lq") { setVideoQuality("hq", "lighter file missing (HTTP " + r.status + ")"); throw dropped(); }
        throw new Error("HTTP " + r.status);
      }
      let blob, n = 0;
      if (r.body && r.body.getReader) {
        const rd = r.body.getReader(), parts = [];
        for (;;) {
          const { done, value } = await rd.read();
          if (done) break;
          parts.push(value); n += value.length; job.n = n; _rxBytes += value.length;
          if (SLOW_TEST > 0) await new Promise((r) => setTimeout(r, value.length * 8 / (SLOW_TEST * 1e6) * 1000));   // ?slowfetch=<Mbps>
          if (!_netChecked && Date.now() - t0 >= NET_SAMPLE_MS) netCheck(n, Date.now() - t0);
        }
        blob = new Blob(parts, { type: "video/mp4" });
      } else { blob = await r.blob(); n = blob.size; }
      const ms = Date.now() - t0;
      netCheck(n, ms);   // a file that came in under NET_SAMPLE_MS is measured over the whole of it
      if (job.q !== _vQ || _vq !== job) throw dropped();   // the set changed while this one came in
      VPRE[name] = { url: URL.createObjectURL(blob) };
      logEv("walk", { k: "video_preloaded", stop: name, q: job.q, mb: Math.round(n / 1e5) / 10, ms, mbps: Math.round(n * 8 / Math.max(ms, 1) / 10) / 100 });
    })().then(() => true, (e) => {
      const aborted = !!(e && e.name === "AbortError");
      if (!aborted) { _vErr += 1; dbg("video fetch failed (" + name + "): " + (e && e.message)); }
      return !aborted;
    }).then((again) => { if (_vq !== job) return; _vq = null; if (again) pumpVideos(); });
  }
  // The address the walk to `name` plays from. Videos of stops already passed are let go.
  function walkVideoSrc(name) {
    const i = S.seq.indexOf(name);
    for (const k of Object.keys(VPRE)) {
      if (i < 0 || S.seq.indexOf(k) < 0 || S.seq.indexOf(k) >= i) continue;   // not the closing clip ("_farewell")
      const u = VPRE[k].url; delete VPRE[k];
      setTimeout(() => { try { URL.revokeObjectURL(u); } catch (e) {} }, 1500);   // after the <video> has left it
    }
    if (i >= 0) _vFrom = i + 1;
    const hit = !!VPRE[name];
    _vprePlaying = hit ? name : null;
    _vqHold = !hit;
    if (hit) pumpVideos(); else if (_vq) { try { _vq.ctl.abort(); } catch (e) {} }
    logEv("walk", { k: hit ? "video_from_preload" : "video_from_network", stop: name, q: _vQ });
    return hit ? VPRE[name].url : vAddr(vidOf(name));
  }

  // ---------------------------------------------------------------- tour flow
  function playStop(name, lineComing) {
    // first main-tour stop: the Stage 2 card comes first, the walk starts when it is passed
    // (skipToNextStop also speaks the line that names the stop: it was held back while the card was up)
    if (needStage2(name)) { stage2Gate(name).then((ok) => { if (ok) skipToNextStop(); }); return; }
    dbg("playStop: " + name);
    logEv("walk", { k: "start", stop: name, practice: isPractice(name) });
    if (dock.yourTurn) { dock.yourTurn = false; settleDock(); }   // the Q&A cue ends when the walk starts (Skip)
    S.phase = "walking"; S.currentStop = name; S.videoPlaying = true; S.walkAnnounced = false; S.unclearN = 0;
    S.walkUserN = 0; S.walkAskN = 1;   // side 0 = the opening question of the walk
    els.placeholder.style.display = "none";
    els.videoSource.src = walkVideoSrc(name);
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
    // A persona box closed without a choice (Skip / Back) leaves the voice muted and the mic off
    // (runAB set both); every walk starts with both back on.
    if (S.voice) { S.voice.setMuted(false); S.voice.setMicEnabled(true); }
    beginWalkLock(lineComing);
    S.voice && S.voice.setAutoRespond && S.voice.setAutoRespond(true);   // model chats freely while walking
    S.voice && S.voice.setInstructions(phaseInstructions(walkingCtx()), walkReminder());
  }

  // Start (or resume) the walk video. If the browser refuses autoplay (e.g. iOS Low Power
  // Mode), show the native controls and ask the visitor to tap play so the tour can continue.
  function startWalkVideo() {
    els.video.muted = true;
    S._walkPlayAt = Date.now();
    const p = els.video.play();
    if (p && p.catch) p.catch((e) => {
      dbg("video.play() rejected: " + (e && e.name));
      if (!S.videoPlaying) return;   // Skip/Back already moved on to the arrival: the walk is not waiting for a tap
      if (VIDEO_LOCK) showTapToPlay(true); else els.video.controls = true;
      setProgress(`▶ Tap play on the video to start walking to ${placeTag(S.currentStop)}`);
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
    // No walk is in progress, so this is the finished video started again (media key, remote control): stop it on
    // its last frame and record it. A play() the app itself just made (Back / Jump) is not counted.
    if (VIDEO_LOCK && !S.videoPlaying && Date.now() - (S._walkPlayAt || 0) > 1500) {
      logEv("walk", { k: "video_replay_blocked", stop: S.currentStop || null });
      try { els.video.pause(); if (isFinite(els.video.duration)) els.video.currentTime = els.video.duration; } catch (e) {}
      return;
    }
    els.video.playbackRate = rateFor(S.currentStop);
    if (S.videoPlaying && S.currentStop) setProgress(stopLabel(S.currentStop));
  });

  // Arrival without a visitor reply. The A/B step normally opens on the visitor's next utterance after the
  // video ended. Two cases would leave the tour waiting for ever, so they open it too:
  //   - the visitor's reply to the robot's last walking line is already the latest message  -> at once
  //   - nobody says anything for ARRIVAL_WAIT_MS after the robot has stopped talking         -> after the wait
  // The wait does not run while the robot is speaking or answering, while the visitor is talking or typing,
  // or while the page is hidden. Both cases are logged (event "arrival": already_replied / timeout).
  const ARRIVAL_WAIT_MS = 20000;
  // 2026-12-15: both waits are OFF. The tour moves on only when the visitor says something (arrival) or asks to
  // move on (Q&A); nothing opens A/B or starts the next video on a timer, and an open talk button is never closed
  // for the visitor. In the session of 2026-12-15 the 8 s wait cut visitors off in the middle of a sentence.
  // Set to true to bring the waits back (they then also need the microphone level from realtime-voice.js).
  const AUTO_ADVANCE = false;
  let _arrTimer = null;
  function arrivalWatch(name) {
    clearInterval(_arrTimer);
    if (!AUTO_ADVANCE) return;
    let idleSince = Date.now();
    _arrTimer = setInterval(() => {
      if (!S.awaitingArrivalUtterance || S.arrivalStop !== name || S.busyAB) { clearInterval(_arrTimer); _arrTimer = null; return; }
      const v = S.voice;
      const talking = !!S._userTalkAt && Date.now() - S._userTalkAt < 60000;
      // Talk button held open (tapped to talk, not tapped again): the same wait runs, and when it is over the
      // turn is sent for the visitor, so a forgotten button cannot hold the tour at this stop.
      const held = dock.state === "listening" && !!(v && v.stopTalking);
      // An open talk button counts as "the visitor is talking" while the microphone still hears a voice, and for
      // ARRIVAL_WAIT_MS after the last voice (or after the tap). Only then is the turn sent for the visitor.
      // A browser that gives no microphone level: 60 s after the tap.
      const heldBusy = held && Date.now() - Math.max(S._userTalkAt || 0, v.voiceAt || 0) < (v.voiceMeter ? ARRIVAL_WAIT_MS : 60000);
      const busy = heldBusy || dock.speaking || (!held && (dock.state === "listening" || talking)) || document.hidden ||
        !!(v && (v._responseActive || v._aborter)) || !!(els.textInput && els.textInput.value);
      if (busy) { idleSince = Date.now(); return; }
      if (Date.now() - idleSince < ARRIVAL_WAIT_MS) return;
      clearInterval(_arrTimer); _arrTimer = null;
      if (held) {
        dbg("arrival: talk button still open after " + ARRIVAL_WAIT_MS / 1000 + "s -> turn sent for the visitor");
        logEv("arrival", { k: "auto_send", stop: name, wait_ms: ARRIVAL_WAIT_MS });
        const sent = v.stopTalking();
        setDock(sent ? "thinking" : "idle");
        if (sent) dock.thinkTimer = setTimeout(() => { if (dock.state === "thinking") { dock.state = "idle"; settleDock(); } }, 12000);
        // Its transcript opens the ratings (onUserText). No transcript (nothing was said): open them anyway.
        setTimeout(() => {
          if (S.awaitingArrivalUtterance && S.arrivalStop === name && !S.busyAB) { dbg("arrival: no transcript after the sent turn -> runAB"); S.awaitingArrivalUtterance = false; runAB(name); }
        }, 4000);
        return;
      }
      dbg("arrival: no visitor reply for " + ARRIVAL_WAIT_MS / 1000 + "s -> runAB");
      logEv("arrival", { k: "timeout", stop: name, wait_ms: ARRIVAL_WAIT_MS });
      S.awaitingArrivalUtterance = false; runAB(name);
    }, 500);
  }

  // The same wait after the description (Q&A): the robot has asked "any questions, or shall we move on?" and nobody
  // says anything for ARRIVAL_WAIT_MS -> the tour moves on to the next stop by itself (skipToNextStop speaks the line
  // that names it). Without it a visitor who did not tap the talk button stayed at the stop until the session limit.
  // A talk button left open is sent for the visitor first, as on arrival; what they said then decides (check_proceed).
  // Not at the last stop: the tour ends only with the End Tour button. Logged as event "qa": timeout / auto_send.
  let _qaTimer = null;
  function qaWatch(name) {
    clearInterval(_qaTimer); _qaTimer = null;
    if (!AUTO_ADVANCE) return;
    if (name === S.seq[S.seq.length - 1]) return;
    let idleSince = Date.now();
    _qaTimer = setInterval(() => {
      if (S.phase !== "qa" || S.currentStop !== name || S.videoPlaying || S.busyAB || S._skipping || S.tourOver) { clearInterval(_qaTimer); _qaTimer = null; return; }
      const v = S.voice;
      const talking = !!S._userTalkAt && Date.now() - S._userTalkAt < 60000;
      const held = dock.state === "listening" && !!(v && v.stopTalking);
      // An open talk button counts as "the visitor is talking" while the microphone still hears a voice, and for
      // ARRIVAL_WAIT_MS after the last voice (or after the tap). Only then is the turn sent for the visitor.
      // A browser that gives no microphone level: 60 s after the tap.
      const heldBusy = held && Date.now() - Math.max(S._userTalkAt || 0, v.voiceAt || 0) < (v.voiceMeter ? ARRIVAL_WAIT_MS : 60000);
      const busy = heldBusy || dock.speaking || dock.state === "thinking" || (!held && (dock.state === "listening" || talking)) || document.hidden ||
        !!(v && (v._responseActive || v._aborter || v._toolBusy)) || !!(els.textInput && els.textInput.value) || S._navBusy;
      if (busy) { idleSince = Date.now(); return; }
      // Text mode has no speech to wait for: allow reading time for the robot's last line (~250 wpm).
      let readMs = 0;
      if (INPUT_MODE === "text") {
        const last = S.messages[S.messages.length - 1];
        if (last && last.role === "assistant") {
          readMs = String(last.text || "").split(/\s+/).length * 240;
          if (last.t > idleSince) idleSince = last.t;
        }
      }
      if (Date.now() - idleSince < ARRIVAL_WAIT_MS + readMs) return;
      if (held) {                                 // the watch keeps running: the reply to that turn decides
        idleSince = Date.now();
        dbg("qa: talk button still open after " + ARRIVAL_WAIT_MS / 1000 + "s -> turn sent for the visitor");
        logEv("qa", { k: "auto_send", stop: name, wait_ms: ARRIVAL_WAIT_MS });
        const sent = v.stopTalking();
        setDock(sent ? "thinking" : "idle");
        if (sent) dock.thinkTimer = setTimeout(() => { if (dock.state === "thinking") { dock.state = "idle"; settleDock(); } }, 12000);
        return;
      }
      clearInterval(_qaTimer); _qaTimer = null;
      dbg("qa: no visitor reply for " + ARRIVAL_WAIT_MS / 1000 + "s -> moving on");
      logEv("qa", { k: "timeout", stop: name, wait_ms: ARRIVAL_WAIT_MS });
      skipToNextStop();
    }, 500);
  }

  function onVideoEnded(fromNav) {
    if (IS_PHONE) els.video.controls = false;   // arrival: freeze on the last frame, no play bar
    // Only a walk in progress can arrive: replaying the finished video (play bar) is not a second arrival.
    if (!S.currentStop || !S.videoPlaying) return;
    const name = S.currentStop;
    S.videoPlaying = false; S.stopIndex += 1; S.phase = "arrival";
    _vqHold = false; pumpVideos();   // the walk is over: go on fetching the videos of the stops ahead
    endWalkLock("arrived");
    logEv("walk", { k: "end", stop: name, practice: isPractice(name) });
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
    // The End Tour button of the last stop is shown later, once the persona is chosen (resumeQA).
    if (fromNav === true) return;                 // Skip / Back / Jump opens the persona box itself
    const last = S.messages[S.messages.length - 1];
    if (last && last.role === "user" && last.phase === "walking" && last.stop === name && !dock.speaking) {
      dbg("arrival: the visitor already replied to the last walking line -> runAB");
      logEv("arrival", { k: "already_replied", stop: name });
      S.awaitingArrivalUtterance = false; runAB(name);
      return;
    }
    arrivalWatch(name);
  }
  els.video.addEventListener("ended", () => onVideoEnded());
  // walk video actually moving / stopped (autoplay refusal, background tab, rotation): for walk-time accounting
  els.video.addEventListener("playing", () => { showTapToPlay(false); if (S.videoPlaying) logEv("walk", { k: "video_play", stop: S.currentStop, pos: Math.round(els.video.currentTime * 10) / 10 }); });
  // The picture froze waiting for data (no pause): where it stopped and how many seconds were buffered ahead.
  els.video.addEventListener("waiting", () => {
    if (!S.videoPlaying) return;
    const v = els.video, t = v.currentTime; let ahead = 0;
    if (t < 0.05) return;   // the wait before the first frame of every walk is not a freeze
    try { for (let i = 0; i < v.buffered.length; i++) if (v.buffered.start(i) <= t + 0.1 && v.buffered.end(i) > t) ahead = v.buffered.end(i) - t; } catch (e) {}
    logEv("walk", { k: "video_wait", stop: S.currentStop, pos: Math.round(t * 10) / 10, ahead: Math.round(ahead * 10) / 10, preloaded: _vprePlaying === S.currentStop });
  });
  els.video.addEventListener("pause", () => { if (S.videoPlaying && !els.video.ended) logEv("walk", { k: "video_pause", stop: S.currentStop, pos: Math.round(els.video.currentTime * 10) / 10 }); });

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
    S._greetSkipped = true;                       // Skip / Back: the welcome (if still to come) is dropped
    S._navSeq = (S._navSeq || 0) + 1;             // a transition line still held back (skipToNextStop lazy) is dropped
    endWalkLock("skip / back");
    if (dock.greeting) endGreetingLock("skipped");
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
    onVideoEnded(true);             // a later native "ended" is ignored (videoPlaying is already false)
    toEnd();
    runAB(name);
  }
  // Start the walk to stop idx (video from the beginning + Mimi's transition line).
  function goWalk(idx) {
    closeBox(); S.awaitingArrivalUtterance = false;
    if (els.exitArea) els.exitArea.style.display = "none";
    S.currentStop = idx > 0 ? S.seq[idx - 1] : null;
    skipToNextStop(true);
  }
  // Jump to the first walk of the session: the tour does not start inside that walk but at Mimi's welcome
  // ("... would you like me to show you around?"), so go back to the state before the tour — first video
  // loaded and not playing — and have her say the welcome again. The walk starts when the visitor agrees.
  async function goStart() {
    closeBox(); S.awaitingArrivalUtterance = false;
    if (els.exitArea) els.exitArea.style.display = "none";
    try { els.video.pause(); } catch (e) {}
    endWalkLock("jump to the start");
    S.videoPlaying = false; S.currentStop = null; S.stopIndex = 0; S.phase = "pretour"; S.unclearN = 0;
    S.walkUserN = 0; S.walkAskN = 1;
    els.placeholder.style.display = "none";
    els.videoSource.src = vAddr(vidOf(S.seq[0]));
    els.video.style.display = "block"; els.video.load();
    setProgress(stopLabel(S.seq[0]));
    dbg("jump: start of the tour (welcome)");
    const v = S.voice; if (!v) return;
    // Same as at the real start: Mimi speaks first, so the talk button is locked ("Mimi is saying hello…")
    // until her welcome has played, instead of offering "Tap to talk" before she has said anything.
    if (PTT) beginGreetingLock();
    if (v.setMuted) v.setMuted(false);
    if (v.setMicEnabled) v.setMicEnabled(true);
    if (v.setAutoRespond) v.setAutoRespond(true);
    // A jump from a screen before the tour gets here while the voice is still connecting, and the Skips on the
    // way have already dropped Mimi's own welcome. A line requested before the connection is open is lost, so
    // wait for it (voice only; the text driver has no connection to wait for).
    if ("dc" in v) {
      for (let i = 0; i < 150 && S.voice === v && !(v.dc && v.dc.readyState === "open"); i++) await pause(100);
      if (S.voice !== v || !(v.dc && v.dc.readyState === "open")) { dbg("jump: welcome not requested (voice not connected)"); return; }
      await pause(300);   // the session set-up sent on open goes first
    }
    if (S.phase !== "pretour" || S.videoPlaying) return;   // moved on meanwhile (another Skip / Jump)
    v.setInstructions(phaseInstructions(preTourCtx()));
    if (PTT) beginGreetingLock();   // again from now: the 8 s "no audio" safety counts from the request
    dbg("jump: welcome requested");
    if (v.generateWith) await v.generateWith(systemPrompt() + "\n\nRIGHT NOW: " + GREETING);
  }
  async function nextStep() {
    if (introOpen()) { if (IN.skip) IN.skip(); return; }
    if (consentOpen()) { if (CN.skip) CN.skip(); return; }
    if (surveyOpen()) { if (PS.skip) PS.skip(); return; }
    if (S.tourOver || S._navBusy) return;
    S._navBusy = true;
    try {
      if (gateOpen()) {
        if (gateVis("gateNotes")) { $("ntGo").click(); return; }
        if (gateVis("gateStage2")) { $("s2Go").click(); return; }
        if (gateVis("gateChill")) { $("chillGo").click(); return; }
        if (gateVis("gateOverview")) { $("ovGo").click(); return; }
        if (gateVis("gateNet")) { dbg("skip: speed card"); $("netGo").disabled = false; $("netGo").style.display = ""; $("netGo").click(); return; }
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
        if (P.survey) { dbg("skip: ratings skipped (" + P.name + ")"); afterRatings(); return; }
        if (P.practice && P.next === FIRST) { dbg("skip: practice first -> second"); P.next = SECOND; setOptionsUI(SECOND); return; }
        dbg("skip: persona box closed without a choice (" + P.name + ")");
        closeBox(); skipToNextStop(true);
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
      skipToNextStop(true);
    } finally { S._navBusy = false; }
  }
  async function prevStep() {
    if (introOpen()) { if (IN.back) IN.back(); return; }
    if (consentOpen()) { if (CN.back) CN.back(); return; }
    if (surveyOpen()) { if (PS.back) PS.back(); return; }
    if (S.tourOver || S._navBusy) return;
    S._navBusy = true;
    try {
      if (gateOpen()) {
        if (gateVis("gateStage2")) { if (S2.cancel) S2.cancel(); return; }   // back to the practice stop
        if (gateVis("gateNotes")) { $("gateNotes").style.display = "none"; $("gateChill").style.display = ""; return; }   // back to the practice intro card
        // Order of the cards: device check -> download -> (talk practice) -> "How the tour works" -> practice intro.
        const toConsent = () => {        // the first card of this gate: back to the consent screens, else to the pre-survey
          const sg = $("startGate"), again = () => sg.classList.add("show");
          if (CN.reopen) { sg.classList.remove("show"); CN.reopen(again); }
          else if (IN.reopen) { sg.classList.remove("show"); IN.reopen(again); }
        };
        if (gateVis("gateChill")) { $("gateChill").style.display = "none"; $("gateOverview").style.display = ""; return; }   // back to "How the tour works"
        if (gateVis("gateOverview")) {   // back to the device check (phones); on a desktop it is the first card
          $("gateOverview").style.display = "none";
          if (IS_M) $("gateCheck").style.display = ""; else toConsent();
          return;
        }
        if (gateVis("gateNet")) { $("gateNet").style.display = "none"; $("gateCheck").style.display = ""; return; }
        if (gateVis("gatePractice")) { try { stopPractice(); } catch (e) {} $("gatePractice").style.display = "none"; $("gateCheck").style.display = ""; return; }
        if (gateVis("gateCheck")) toConsent();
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
        if (P && P.practice && P.next === SECOND && !P.busy) { dbg("back: practice second -> first"); P.next = FIRST; setOptionsUI(FIRST); return; }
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
  const LAZY_LINE_MS = 1500;
  async function skipToNextStop(lazy) {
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
      playStop(name, true);                       // video + walking context for later free-chat turns
      // Force the transition line for THIS stop, independent of the prior conversation's momentum.
      const intro = targetIdx === 0;
      const small = intro
        ? "then ask ONE short, friendly intro question, building naturally on anything they've already shared (are they a GT student? what do they study? is this their first time in the CODA building?)"
        : (dest.probe ? ("then PIVOT the small talk to this stop's theme — " + dest.probe +
                         ". Ask just ONE short question. " + PLAIN_Q + " The question asks about the visitor's own experience of this theme and nothing else: do NOT ask about the place you are heading to, about its name, or about what is done there")
                      : "then add ONE short, friendly small-talk line that builds on what they've shared");
      const transInstr = systemPrompt() + "\n\nRIGHT NOW: You are setting off walking toward " + nm +
        ". Reply with EXACTLY one short, natural line that FIRST announces you're heading to \"" + nm + "\" by name " +
        "(e.g. \"Alright, let's head over to the " + nm + "!\"), " + small + ". Say the NAME only — do NOT " +
        "describe the place or say you've arrived. The topic shifts to this new theme (that's fine). " + personaStyle(S.latestLabel) + " English, 1-2 short sentences.";
      if (lazy) {
        // Admin Skip / Jump: hold the line back for a moment. Another Skip / Back / Jump inside that time
        // (settle() bumps S._navSeq) means this walk is only being passed through, so no reply is requested.
        const seq = S._navSeq || 0;
        for (let i = 0; i < LAZY_LINE_MS / 50 && (S._navSeq || 0) === seq; i++) await new Promise((r) => setTimeout(r, 50));
        if ((S._navSeq || 0) !== seq || S.currentStop !== name || !S.videoPlaying) {
          dbg("skip: transition line not requested (moved on from " + name + ")");
          return;
        }
      }
      const transNote = "The visit to the previous stop is over; the visitor's earlier remarks have been answered. You and the " +
        "visitor are now setting off walking toward " + nm + ". Your next line announces that you are heading to \"" + nm +
        "\" by name" + (intro ? "" : " and then asks ONE short question on the new theme") + ". Do not reply to the earlier remarks again.";
      if (S.voice && S.voice.generateWith) await S.voice.generateWith(transInstr, transNote);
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
      // "ours": the visitor's walking talk so far goes straight to the server-side embedding predictor,
      // in parallel with generating the two lines.
      const [gen, predRes] = await Promise.all([
        generateChoice(name, recentUser),
        fetch("/predict_persona", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ walk: walkTurns(S.messages, name) }),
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
      // Data collection: the prediction is not used or shown here, and it can be made afterwards from the saved
      // walking talk, so the embedding call is skipped. ?predict=1 turns it back on (deploy mode always predicts).
      if (LIVE_PREDICT || EVAL) predictLive(name);   // Evaluation Study: the prediction decides the persona (evalAssign)
      S._pending = { name, gen: generateChoice(name, recentUser), practice, next: FIRST, busy: false, survey: true };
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
      afterRatings();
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
    if (title) title.textContent = EVAL ? "Two quick questions about this stop" : "Two quick questions before the robot personas";
    // The interest question names the place itself; the tiredness question is about the tour so far (not the
    // moment). The wording is set here, so the page template stays as it is. (Until v96: "You just arrived at X.",
    // "How interested are you in this place?", "How tired are you right now?", ends "Not at all" / "Very tired".)
    const lead = $("svLead"), P = S._pending;
    if (lead) { lead.innerHTML = ""; lead.style.display = "none"; }
    if (box) {
      const qi = box.querySelector('.sv-q[data-key="interest"] .sv-text'), qf = box.querySelector('.sv-q[data-key="fatigue"]');
      if (qi) qi.innerHTML = "How interested are you in " + (P && S.stops[P.name] ? placeTag(P.name) : "this place") + "?";
      if (qf) {
        const t = qf.querySelector(".sv-text"), e = qf.querySelector(".sv-ends span");
        if (t) t.textContent = "How tired do you feel from the tour so far?";
        if (e) e.textContent = "Not tired at all";
      }
    }
  }
  // Ratings answered (or skipped with the Skip button): the persona box (Data Collection Study), or the predicted
  // persona at once (Evaluation Study).
  function afterRatings() { if (EVAL) evalAssign(); else openPersonaBox(); }
  // Evaluation Study: no box. The persona is the model's prediction for this stop (asked when the ratings opened,
  // PRED[name]); "B" when it did not come within 8 s. The practice stop works the same way but saves no datapoint.
  async function evalAssign() {
    const P = S._pending; if (!P) return;
    const { name, gen, practice } = P; S._pending = null;
    const snapshot = S.messages.slice();   // conversation before the description (saved with the label)
    els.options.style.display = "none";
    const ph = bubble("assistant", "…");
    const pred = PRED[name] ? await Promise.race([PRED[name], new Promise((r) => setTimeout(() => r(null), 8000))]) : null;
    const label = pred && (pred.label === "A" || pred.label === "B") ? pred.label : "B";
    S.latestLabel = label; S.personaChosen = true; S.choices[name] = label;
    logEv("assigned", { stop: name, label, prob_B: pred ? pred.prob_B : null, cold_start: pred ? !!pred.cold_start : null, fallback: !pred, practice: !!practice });
    dbg("evaluation: persona " + label + " for " + name + (pred ? " (prob_B " + pred.prob_B + (pred.cold_start ? ", cold start" : "") + ")" : " (no prediction -> B)"));
    const res = await gen;
    ph.remove();
    if (!res.ok) console.warn("[options] generation failed - using the stop's own content");
    const text = chosenLine(name, label, res);
    if (!text) { S.busyAB = false; resumeQA(name); return; }
    if (!practice) savePersonaDatapoint(name, label, snapshot);
    await chooseAndSpeak(name, text);
  }
  function openPersonaBox() {
    const P = S._pending; if (!P) return;
    P.survey = false;
    setOptionsUI(P.practice ? FIRST : null);
  }
  async function saveStopRating(name, r, practice) {
    try {
      await fetch("/save_stop_rating", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: MODE, episode_id: SESSION_ID, stop_id: realNo(name), stop_name: name,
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
    els.options.dataset.step = step ? shownAs(step) : "";   // practice: the column whose turn it is gets a frame (style.css)
    if (!step) {
      const P0 = S._pending;
      if (title) { if (P0 && S.stops[P0.name]) title.innerHTML = "Choose the robot's persona for " + placeTag(P0.name); else title.textContent = OPT_TITLE; }
      ["A", "B"].forEach((k) => { btn[k].disabled = false; btn[k].style.opacity = ""; btn[k].innerHTML = `<i class="ab-badge">${shownAs(k)}</i>${k === "A" ? "Functional" : "Social"}<span class="ab-desc">${AB_DESC[k]}</span>`; });
      return;
    }
    if (title) title.textContent = step === FIRST
      ? "Practice (1/2): listen to robot persona A first."
      : "Practice (2/2): now listen to robot persona B at the same spot.";
    ["A", "B"].forEach((k) => {
      const on = k === step;
      btn[k].disabled = !on; btn[k].style.opacity = "";
      btn[k].textContent = "Listen to " + shownAs(k);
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
    let text = chosenLine(P.name, label, res), variant = "";
    // Swapped order: Social is heard first and Functional last, so the closing question ("... or shall we start the
    // main tour?") belongs to the Functional line. The stop has its own scripts for that (a2 / b2, recorded too).
    if (AB_SWAP) {
      const st = S.stops[P.name] || {}, k = label === "A" ? "a" : "b";
      const base = String(st[k] || "").trim(), alt = String(st[k + "2"] || "").trim();
      if (alt && base && text.endsWith(base)) { text = (text.slice(0, text.length - base.length).trim() + " " + alt).trim(); variant = "2"; }
    }
    dbg("practice: guide " + label + (variant ? " (script " + (label === "A" ? "a" : "b") + "2)" : ""));
    if (text) {
      push("assistant", text);
      if (S.voice) { S.voice.setMuted(false); await speakLine(P.name, label, text, variant); }
    }
    if (label === FIRST) {
      P.next = SECOND; P.busy = false;
      setOptionsUI(SECOND); els.options.style.display = "block";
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
      S.choices[name] = label;
      logEv("choice", { stop: name, label });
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

  // Speak a persona line (voice). The fixed description of a stop is played from a recording made once in
  // the same voice (static/clips, record_clips.py); only the generated opening line is spoken live. The
  // recorded text is added to the model's conversation (playClip), so it knows what it said. The whole line
  // is read by the model, as before, when: the stop has no valid recording (S.clips lists the valid ones),
  // the line does not end with the stop's script, the session is in text mode, or the page has ?clip=0.
  const CLIPS_ON = new URLSearchParams(location.search).get("clip") !== "0";
  const CLIP_GAP_MS = 500;
  async function speakLine(name, label, text, variant) {
    const k = (label === "A" ? "a" : "b") + (variant || "");
    const script = String((S.stops[name] || {})[k] || "").trim();
    const url = CLIPS_ON && (S.clips || {})[name + "_" + k];
    if (!(url && S.voice.playClip && script && text.endsWith(script))) { await S.voice.speak(text); return; }
    const ahead = CPRE[name + "_" + k];                              // fetched ahead (pumpVideos): plays at once
    const pre = new Audio(ahead || url); pre.preload = "auto"; pre.load();   // else: buffer it while the opening line is spoken
    const nod = text.slice(0, text.length - script.length).trim();
    const seq = S._navSeq || 0;
    dbg("clip: opening line live " + JSON.stringify(nod) + ", description from the recording " + name + "_" + k);
    logEv("clip", { stop: name, label, opening_words: nod.split(/\s+/).filter(Boolean).length, ahead: !!ahead });
    if (nod) {
      await S.voice.speak(nod);
      // The "audio stopped" event comes when the server has sent the last sound; the browser is still playing
      // its tail for a moment, and a short line ("Okay.") then overlapped the recording. Leave a short pause.
      await new Promise((r) => setTimeout(r, CLIP_GAP_MS));
    }
    if ((S._navSeq || 0) !== seq) return;                           // Skip / Back during the opening line
    if (await S.voice.playClip(pre, script)) {
      dbg("clip: recorded description played and added to the conversation: " + JSON.stringify(script));
    } else {                                                        // the recording could not be played: read it live
      dbg("clip: recording did not play -> the model reads the description");
      logEv("clip", { stop: name, label, k: "fallback_live" });
      await S.voice.speak(script);
    }
  }
  async function chooseAndSpeak(name, chosenText) {
    push("assistant", chosenText);      // exact chosen line shown on screen
    if (S.voice) {
      S.voice.setMuted(false);          // unmute so the chosen line is audible
      await speakLine(name, S.latestLabel, chosenText);   // SAME realtime voice as the rest of Mimi (live or recorded)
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
    // Last stop: End Tour appears only now, after the ratings and the persona choice, so the last stop
    // cannot be left without them. The visitor presses it when done asking about this final spot.
    if (name === S.seq[S.seq.length - 1] && els.exitArea && !S.tourOver) {
      els.exitArea.style.display = "block"; dbg("last stop: exit button shown");
    }
    settleDock();
    focusInput();   // A/B chosen line just shown -> return cursor to the input (text mode)
    qaWatch(name);  // nobody answers the closing question for ARRIVAL_WAIT_MS -> on to the next stop
  }


  // Model input = WALKING TALK ONLY: what the visitor said before the tour and while walking (phase "pretour" /
  // "walking"), plus the reply to the robot's last walking line after the video ended (phase "arrival": the persona
  // box opens only after that reply, so it comes before the choice). past = on earlier walks, current = on the walk
  // to this stop. The Q&A after the persona line (phase "qa") is not an input.
  function walkTurns(msgs, stop) {
    const u = msgs.filter((m) => m.role === "user" && (m.phase === "pretour" || m.phase === "walking" || m.phase === "arrival"));
    return { past: u.filter((m) => m.stop !== stop).map((m) => m.text), current: u.filter((m) => m.stop === stop).map((m) => m.text) };
  }

  // ---------------------------------------------------------------- ML datapoint (research)
  // snapshot = the conversation at the moment of the choice (taken before the chosen line is added).
  // Research mode: ask the predictor what it WOULD have chosen at this stop, from the visitor's turns so far.
  // Logged only (saved with the stop as "predicted_label"); nothing on screen depends on it.
  const PRED = {};
  const LIVE_PREDICT = new URLSearchParams(location.search).get("predict") === "1";
  function predictLive(name) {
    const walk = walkTurns(S.messages, name);
    PRED[name] = fetch("/predict_persona", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ walk }) }).then((r) => r.json())
      .then((d) => { if (!d || !d.ok) return null;
        logEv("predict", { stop: name, label: d.label, prob_B: d.prob_B, cold_start: !!d.cold_start, turns: walk.past.length + walk.current.length });
        return d; })
      .catch(() => null);
  }
  async function savePersonaDatapoint(name, label, snapshot) {
    const pred = PRED[name] ? await Promise.race([PRED[name], new Promise((r) => setTimeout(() => r(null), 5000))]) : null;
    const transcript = snapshot.map((m) => ({ role: m.role === "assistant" ? "robot" : "user", text: m.text }));
    const visitor_turns = snapshot.filter((m) => m.role === "user").map((m) => m.text);   // every visitor line before the choice
    const walk_turns = walkTurns(snapshot, name);                                         // = model input (walking talk only)
    try {
      await fetch("/save_persona_datapoint", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: MODE, episode_id: SESSION_ID, stop_id: realNo(name), stop_name: name,
          transcript, visitor_turns, walk_turns, label, user_name: window.APP.rater, modality: INPUT_MODE,
          interest: (S.ratings[name] || {}).interest, fatigue: (S.ratings[name] || {}).fatigue,
          predicted_label: pred ? pred.label : null,
          predicted: pred ? { prob_A: pred.prob_A, prob_B: pred.prob_B, confidence: pred.confidence, cold_start: !!pred.cold_start, model: pred.model || "", n_train: pred.n_train } : null,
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

  // ---------------------------------------------------------------- bookmarks (admin)
  // A list of every screen, opened with the Jump button next to Back / Skip, to go straight to one
  // (for checking the UI). Screens before the tour are reached by pressing Skip as often as needed;
  // a screen that lies behind the current one, or anything after the tour has ended, reloads the page
  // with ?goto=<key> and goes there from the start (a new session). Stops are opened directly.
  const BM = { busy: false, panel: null };
  // 0 consent · 1 device check (and download) · 2 talk practice · 3 "How the tour works" · 4 practice intro · 5 the tour itself
  const navRank = () => introOpen() ? (IN.at() === 0 ? -3 : IN.at() === 1 ? -2 : -1) : consentOpen() ? 0 : !gateOpen() ? 5 : gateVis("gateOverview") ? 3 : gateVis("gateChill") ? 4
    : gateVis("gateNotes") ? 4 : gateVis("gateStage2") ? 5 : gateVis("gatePractice") ? 2 : 1;
  const pause = (ms) => new Promise((r) => setTimeout(r, ms));
  async function skipUntil(ok) {
    for (let i = 0; i < 24 && !ok(); i++) { await nextStep(); await pause(250); }
    return ok();
  }
  function bmTargets() {
    const intro = !!$("introGate") && !DEPLOY && new URLSearchParams(location.search).get("intro") !== "0";
    const pre = [{ key: "study", label: "Study overview", rank: -3, on: intro },
      { key: "pre1", label: "Pre-survey 1: About you", rank: -2, on: intro },
      { key: "pre2", label: "Pre-survey 2: I see myself as…", rank: -1, on: intro },
      { key: "consent", label: "Consent", rank: 0, on: !!$("consentGate") && !DEPLOY },
      { key: "check", label: "Device check", rank: 1, on: IS_M },
      { key: "overview", label: "How the tour works", rank: 3, on: true },
      { key: "intro", label: "Practice intro card", rank: 4, on: S.practice.size > 0 }].filter((t) => t.on);
    const firstMain = S.seq.findIndex((n) => !isPractice(n));
    let no = 0;
    const stops = S.seq.map((n, i) => ({ idx: i, name: (S.stops[n] || {}).name || n,
      tag: isPractice(n) ? "P" : String(++no), card: i === firstMain && S.practice.size > 0 }));
    const post = DEPLOY || !$("surveyGate") ? [] : Array.from($("surveyGate").querySelectorAll(".ps-part")).map((p, i) => (
      { key: "survey" + (i + 1), label: "Post-survey " + (i + 1) + ": " + p.dataset.title, survey: i }));
    post.push({ key: "thanks", label: "Thank-you screen", thanks: true });
    return { pre, stops, post };
  }
  function bmFind(key) {
    const T = bmTargets();
    const m = /^(walk|box|card)(\d+)$/.exec(key || "");
    if (m && T.stops[+m[2]]) return { key, kind: m[1], idx: +m[2] };
    return T.pre.concat(T.post).find((t) => t.key === key) || null;
  }
  async function jumpTo(t) {
    if (!t || BM.busy) return;
    BM.busy = true; bmToggle(false);
    const reload = () => { const p = new URLSearchParams(location.search); p.set("goto", t.key); location.search = "?" + p.toString(); };
    const thanksOpen = $("thanksGate") && $("thanksGate").classList.contains("show");
    const leaveCard = () => { if (gateOpen() && gateVis("gateStage2") && S2.cancel) S2.cancel(); };   // main-tour card open: close it first
    // End the tour for a jump to the post-survey or the thank-you screen. Before the tour has started, its
    // screens are closed directly and the tour is never started, so Mimi's welcome is not spoken.
    const pastTour = async () => {
      if (navRank() < 5 || !S.voice) {
        ["introGate", "consentGate", "startGate", "rotateGate"].forEach((id) => { if ($(id)) $(id).classList.remove("show"); });
        try { stopPractice(); } catch (e) {}
        S._voiceStarted = true;
      } else { leaveCard(); await settle(); }
      endTour();
    };
    try {
      dbg("jump -> " + t.key);
      if (t.rank !== undefined) {                       // a screen before the tour
        if (S.tourOver || navRank() > t.rank) { reload(); return; }
        await skipUntil(() => navRank() >= t.rank);
        return;
      }
      if (t.thanks) {
        if (thanksOpen) return;
        if (!S.tourOver) { await pastTour(); }
        if ($("surveyGate")) $("surveyGate").classList.remove("show");
        showThanks(false);
        return;
      }
      if (t.survey !== undefined) {
        if (thanksOpen) { reload(); return; }
        if (!surveyOpen()) { await pastTour(); }
        if (PS.show) PS.show(t.survey);
        return;
      }
      // a stop: its walk, its persona box, or the main-tour card shown before the first main stop
      if (S.tourOver) { reload(); return; }
      if (!(await skipUntil(() => navRank() === 5))) return;
      leaveCard();
      for (let i = 0; i < 30 && !S.voice; i++) await pause(100);   // the tour has just started
      for (let i = 0; i < 40 && (S._navBusy || S.busyAB && !boxOpen()); i++) await pause(100);
      await settle();
      if (t.kind === "box") { if (!isPractice(S.seq[t.idx])) S._stage2Seen = true; goBox(t.idx); }
      else if (t.kind === "walk" && t.idx === 0) await goStart();   // the first walk begins with the welcome
      else { S._stage2Seen = t.kind === "card" ? false : S._stage2Seen || !isPractice(S.seq[t.idx]) && t.idx !== S.seq.findIndex((n) => !isPractice(n)); goWalk(t.idx); }
    } finally { BM.busy = false; }
  }
  function bmToggle(open) {
    let p = BM.panel;
    if (!p) {
      p = BM.panel = document.createElement("div"); p.id = "bmPanel";
      document.body.appendChild(p);
      document.addEventListener("keydown", (e) => { if (e.key === "Escape") bmToggle(false); });
      document.addEventListener("pointerdown", (e) => { if (p.classList.contains("show") && !p.contains(e.target) && e.target.id !== "bmBtn") bmToggle(false); });
    }
    const on = open === undefined ? !p.classList.contains("show") : open;
    p.classList.toggle("show", on);
    if ($("bmBtn")) $("bmBtn").setAttribute("aria-expanded", on ? "true" : "false");
    if (!on) return;
    const T = bmTargets();
    p.textContent = "";
    const head = (txt) => { const h = document.createElement("div"); h.className = "bm-h"; h.textContent = txt; p.appendChild(h); };
    const item = (label, t, cls) => { const b = document.createElement("button"); b.type = "button"; b.className = cls || "bm-i"; b.textContent = label;
      b.onclick = () => jumpTo(t); return b; };
    head("Before the tour");
    T.pre.forEach((t) => p.appendChild(item(t.label, t)));
    head("Tour");
    T.stops.forEach((s) => {
      if (s.card) p.appendChild(item("Main-tour card", { key: "card" + s.idx, kind: "card", idx: s.idx }));
      const row = document.createElement("div"); row.className = "bm-row";
      const tag = document.createElement("span"); tag.className = "bm-tag"; tag.textContent = s.tag;
      const nm = document.createElement("span"); nm.className = "bm-nm"; nm.textContent = s.name;
      row.append(tag, nm, item("Walk", { key: "walk" + s.idx, kind: "walk", idx: s.idx }, "bm-s"),
        item("Persona", { key: "box" + s.idx, kind: "box", idx: s.idx }, "bm-s"));
      p.appendChild(row);
    });
    head("After the tour");
    T.post.forEach((t) => p.appendChild(item(t.label, t)));
  }

  // ---------------------------------------------------------------- init
  (async function init() {
    // Jump / Back / Skip (admin mode only): fixed buttons in the top-right corner, there from the first screen
    // to the last. ?skip=0 hides them in admin mode too.
    if (els.skip && !ADMIN) {
      const wrap = els.skip.parentElement;
      (wrap && wrap.children.length === 1 ? wrap : els.skip).style.setProperty("display", "none", "important");
    }
    if (els.skip && ADMIN) {
      const nav = document.createElement("div"); nav.id = "adminNav";
      const back = document.createElement("button");
      back.id = "backBtn"; back.type = "button"; back.className = "btn ghost"; back.textContent = "⏮ Back";
      back.addEventListener("click", prevStep);
      const bm = document.createElement("button");
      bm.id = "bmBtn"; bm.type = "button"; bm.className = "btn ghost"; bm.textContent = "☰ Jump";
      bm.setAttribute("aria-haspopup", "true"); bm.setAttribute("aria-expanded", "false");
      bm.addEventListener("click", () => bmToggle());
      nav.appendChild(bm); nav.appendChild(back); nav.appendChild(els.skip);
      document.body.appendChild(nav);
      if (new URLSearchParams(location.search).get("skip") === "0") nav.style.display = "none";
    }
    if (ADMIN) {  // debug copy button (admin mode only), so the tester can share the session log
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
      pumpVideos();   // the walk videos start coming in while the intro screens are read
      // the practice round exists only in research mode (deploy has no choice to practice)
      S.practice = new Set(DEPLOY ? [] : (d.practice || []));
      S.farewell = d.farewell_video || null;
      S.robotFacts = d.robot_facts || [];
      S.clips = d.clips || {};
      S.farewellClip = d.farewell_clip || ""; S.mediaBytes = d.media_bytes || {};
    } catch (e) { console.error("[tour_content]", e); }

    // preview the first stop (not played until the visitor agrees)
    if (S.seq.length) {
      els.placeholder.style.display = "none";
      els.videoSource.src = vAddr(vidOf(S.seq[0]));
      els.video.style.display = "block"; els.video.load();
      setProgress(stopLabel(S.seq[0]));
    }
    // Desktop: auto-start the voice (Mimi greets and offers the tour).
    // Phones: first pass the start gate (mic allowed + landscape), then start on that tap.
    {  // ?goto=<key>: a bookmark that needed a reload; go there once the first screen is up
      const q = new URLSearchParams(location.search), key = q.get("goto");
      if (key) {
        q.delete("goto");
        try { history.replaceState(null, "", location.pathname + (q.toString() ? "?" + q.toString() : "")); } catch (e) {}
        setTimeout(() => jumpTo(bmFind(key)), 600);
      }
    }
    resumeInit(); introGate(() => consentGate(() => showOverview(() => { if (IS_M) runStartGate(); else chillIntro(() => { $("startGate").classList.remove("show"); if (!S._voiceStarted) { S._voiceStarted = true; startVoice(true); } }); })));
  })();

  // ---------------------------------------------------------------- study overview + pre-survey (first screens)
  // Research mode only. Screen 1 lists the five steps of the study. Then the pre-survey in two parts:
  // about you (name, email, age, gender, robot experience, familiarity with the place, guide preference)
  // and the ten TIPI items. Every question is required (admin Skip passes without answers).
  // Saved on each part (/save_pre_survey). ?intro=0 skips both screens (testing).
  const introOpen = () => { const g = $("introGate"); return !!(g && g.classList.contains("show")); };
  const IN = { skip: null, back: null, at: () => 0, reopen: null, resume: null };   // what the admin Skip / Back buttons do while these screens are open
  // ---------------------------------------------------------------- coming back under the same name
  // The server tells what the visitor's last session was (app.py /resume_check); after the study overview and the
  // microphone check one card offers what fits (resumeOffer, called by introGate):
  //   stopped before the practice stop  -> "continue where you left off": this page takes over that session's id
  //                                        (adopt) and does not ask again what is saved (pre-survey, consent);
  //   stopped in the practice or tour   -> "start again from the practice session": this (new) session takes over
  //                                        the old one's pre-survey and consent (/resume_restart); the tour is new;
  //   tour done, post-survey not        -> "continue the post-survey": that session's id, straight to the survey
  //                                        with the answers saved so far.
  // "Start over" on any of them = a new session from the first card, as before. Nothing is sent to the server
  // under the new id until the visitor has decided (LOG.hold).
  const RES = { state: null, pending: null };
  function resumeInit() {
    const q = new URLSearchParams(location.search);
    if (!LOG.on || DEPLOY || !$("introGate") || q.get("intro") === "0" || q.get("goto") || q.get("resume") === "0") return;
    LOG.hold = true;
    RES.pending = Promise.race([
      fetch("/resume_check", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: MODE, user_name: window.APP.rater, episode_id: SESSION_ID }) })
        .then((r) => r.json()).then((d) => (d && d.ok && d.resume) || null).catch(() => null),
      new Promise((r) => setTimeout(() => r(null), 5000)),
    ]);
  }
  function adopt(st) {   // go on in the earlier session: its id, and the log continues after what is saved
    SESSION_ID = st.episode_id; LOG.baseE = st.n_events; LOG.baseM = st.n_messages;
    RES.state = st; if (st.full_name) S.fullName = st.full_name;
  }
  // then(skipPre): skipPre = the pre-survey is already saved for the session that goes on.
  async function resumeOffer(then) {
    const st = RES.pending ? await RES.pending : null;
    RES.pending = null;
    const fresh = () => { LOG.hold = false; then(false); };
    if (!st) { fresh(); return; }
    const TEXT = {
      before_practice: ["You started this session earlier (last activity " + st.last_at + ") and stopped before the practice. " +
        (st.consent_done ? "Your pre-survey and consent form are saved." : "Your pre-survey is saved.") + " Do you want to continue where you left off?",
        "Continue where I left off"],
      tour: ["You started the tour earlier (last activity " + st.last_at + ") and it stopped part-way. Do you want to start again from the practice session? " +
        "Your pre-survey and consent form are saved, so you will not fill them in again.", "Start again from the practice"],
      post_survey: ["You finished the tour earlier (last activity " + st.last_at + ") but not the post-survey. Do you want to continue the post-survey?",
        "Continue the post-survey"],
    }[st.kind];
    if (!TEXT) { fresh(); return; }
    const g = document.createElement("div"); g.id = "resumeGate"; g.className = "gate show"; g.style.zIndex = "60000"; g.setAttribute("role", "dialog"); g.setAttribute("aria-modal", "true");
    const card = document.createElement("div"); card.className = "gate-card";
    const title = document.createElement("div"); title.className = "gate-title"; title.textContent = "Welcome back";
    const sub = document.createElement("div"); sub.className = "gate-sub"; sub.style.marginBottom = "18px"; sub.textContent = TEXT[0];
    const yes = document.createElement("button"); yes.type = "button"; yes.className = "gate-go"; yes.id = "rsGo"; yes.textContent = TEXT[1];
    const no = document.createElement("button"); no.type = "button"; no.className = "cn-back"; no.id = "rsNew"; no.textContent = "Start over from the beginning";
    no.style.cssText = "width:100%;margin-top:10px;padding:12px 18px";
    const err = document.createElement("div"); err.className = "cn-err"; err.setAttribute("role", "alert");
    card.append(title, sub, yes, no, err); g.appendChild(card); document.body.appendChild(g);
    logEv("resume", { k: "offered", kind: st.kind, from: st.episode_id, from_screen: st.last_screen });
    no.onclick = () => { g.remove(); logEv("resume", { k: "declined", kind: st.kind }); dbg("resume: declined (" + st.kind + ")"); fresh(); };
    yes.onclick = async () => {
      yes.disabled = no.disabled = true; err.textContent = "";
      if (st.kind === "tour") {
        const r = await fetch("/resume_restart", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: MODE, user_name: window.APP.rater, episode_id: SESSION_ID, from: st.episode_id }) })
          .then((x) => x.json()).catch(() => null);
        if (!r || !r.ok) { err.textContent = "Could not load your earlier session. Please try again, or start over."; yes.disabled = no.disabled = false; return; }
        RES.state = { kind: "tour", pre_done: !!r.pre_done, consent_done: !!r.consent_done };
        if (r.full_name) S.fullName = r.full_name;
        LOG.hold = false; g.remove();
        logEv("resume", { k: "restart_from_practice", from: st.episode_id, pre_done: !!r.pre_done, consent_done: !!r.consent_done });
        dbg("resume: new session from the practice, pre-survey and consent taken over from " + st.episode_id.slice(0, 8));
        then(!!r.pre_done);
        return;
      }
      adopt(st); LOG.hold = false; g.remove();
      logEv("resume", { k: st.kind === "post_survey" ? "post_survey" : "continued", pre_done: st.pre_done, consent_done: st.consent_done, from_screen: st.last_screen });
      dbg("resume: going on in session " + st.episode_id.slice(0, 8) + " (" + st.kind + ")");
      if (st.kind !== "post_survey") { then(!!st.pre_done); return; }
      // straight to the post-survey of that session: its choices fill the persona table, the saved answers the boxes
      ["introGate", "consentGate", "startGate", "rotateGate"].forEach((id) => { if ($(id)) $(id).classList.remove("show"); });
      S.choices = Object.assign({}, st.choices || {}); S.tourOver = true; _ended = true;
      if (_limitTimer) { clearInterval(_limitTimer); _limitTimer = null; }
      postSurvey(showThanks, st.ended_early ? "The tour stopped before the last stop." : undefined);
      (st.post_answers || []).forEach((a) => {
        const q = document.querySelector('#surveyGate .ps-q[data-key="' + String(a.key || "").replace(/[^A-Za-z0-9_]/g, "") + '"]');
        const ta = q && q.querySelector("textarea");
        if (ta && a.answer) { ta.value = a.answer; ta.dispatchEvent(new Event("input", { bubbles: true })); }
      });
      if (PS.show && st.post_part > 1) PS.show(st.post_part - 1);
    };
  }
  // The talk-button practice, moved to right after the study overview (card #inMic; 2026-12-16: a visitor's
  // microphone was allowed but gave no sound, and that was only found at the practice, after the surveys).
  // Same card, steps and check as before (setupPractice). It is the only talk-button practice of the session: the
  // old card after the download is not shown any more (runStartGate). Links without the study overview (?intro=0)
  // get this card too (introGate).
  // Blocked or silent -> the list of things to check (#mcHelp).
  function micCard(onNext) {
    setupPractice(() => { S._talkPracticed = true; $("mcGo").disabled = false; $("mcHelp").style.display = "none"; logEv("mic", { k: "ok" }); },
      { btn: "mcBtn", label: "mcLabel", result: "mcResult", play: "mcPlay", icon: "mcIcon", steps: ["mcS1", "mcS2", "mcS3"] },
      (why, voiced) => { if (why !== "quick") $("mcHelp").style.display = ""; logEv("mic", { k: why, voiced_ms: Math.round(voiced || 0) }); });
    $("mcGo").onclick = () => { if (!$("mcGo").disabled) { try { stopPractice(); } catch (e) {} onNext(); } };
    return { enter: () => {}, leave: () => { try { stopPractice(); } catch (e) {} } };
  }
  function introGate(next) {
    const g = $("introGate");
    if (!g || DEPLOY) { next(); return; }
    if (new URLSearchParams(location.search).get("intro") === "0") {
      // A link that leaves out the study overview and the pre-survey: a voice session still starts with the
      // talk-button practice (there is no other one), unless ?miccheck=0.
      if (INPUT_MODE !== "voice" || !$("inMic") || new URLSearchParams(location.search).get("miccheck") === "0") { next(); return; }
      ["inOverview", "inPre1", "inPre2"].forEach((c) => { $(c).style.display = "none"; });
      $("inMic").style.display = ""; $("mcBack").style.display = "none";
      const m = micCard(() => { g.classList.remove("show"); next(); });
      IN.skip = () => { m.leave(); g.classList.remove("show"); next(); };
      IN.back = () => {}; IN.at = () => 0;
      g.classList.add("show");
      return;
    }
    // Voice sessions: the microphone check comes right after the study overview (micCard). ?miccheck=0 leaves it out.
    const withMic = INPUT_MODE === "voice" && !!$("inMic") && new URLSearchParams(location.search).get("miccheck") !== "0";
    const cards = withMic ? ["inOverview", "inMic", "inPre1", "inPre2"] : ["inOverview", "inPre1", "inPre2"];
    const off = cards.length - 3, ix = (id) => cards.indexOf(id);   // off = cards before the pre-survey beyond the overview
    let at = 0;
    // After the overview (and the microphone check): a visitor who comes back is asked how to go on (resumeOffer).
    const afterMic = () => resumeOffer((skipPre) => {
      if (!skipPre) { show(ix("inPre1")); return; }
      dbg("resume: pre-survey already saved -> skipped");
      if (mic) mic.leave();
      g.classList.remove("show"); next();
    });
    const mic = withMic ? micCard(afterMic) : null;
    if (!withMic && $("inMic")) $("inMic").style.display = "none";
    const show = (i) => {
      at = i; cards.forEach((c, j) => { $(c).style.display = j === i ? "" : "none"; }); g.scrollTop = 0;
      if (mic) { if (cards[i] === "inMic") mic.enter(); else mic.leave(); }
    };
    if (realTotal()) $("inTourD").textContent = "Visit " + realTotal() + " stops with the robot";
    $("pqName").value = (window.APP && window.APP.rater) || "";   // already given on the start page; can be corrected here
    const vals = {};
    g.querySelectorAll("[data-kind]").forEach((q) => {
      const key = q.dataset.key, kind = q.dataset.kind;
      const pick = (box, b, v) => {
        vals[key] = v; q.classList.remove("miss");
        box.querySelectorAll("button").forEach((x) => { const on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-checked", String(on)); });
      };
      if (kind === "scale") {
        const box = q.querySelector(".pq-scale");
        for (let v = 1; v <= 7; v++) {
          const b = document.createElement("button"); b.type = "button"; b.textContent = String(v);
          b.setAttribute("role", "radio"); b.setAttribute("aria-checked", "false");
          b.onclick = () => pick(box, b, v); box.appendChild(b);
        }
      } else if (kind === "choice") {
        const box = q.querySelector(".pq-opts");
        box.querySelectorAll("button").forEach((b) => { b.setAttribute("role", "radio"); b.setAttribute("aria-checked", "false"); b.onclick = () => pick(box, b, b.dataset.v); });
      } else q.querySelector("input").addEventListener("input", () => q.classList.remove("miss"));
    });
    const read = (q) => {
      const kind = q.dataset.kind;
      if (kind === "scale" || kind === "choice") return vals[q.dataset.key];
      const v = q.querySelector("input").value.trim();
      if (kind === "email") return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v) ? v : "";
      if (kind === "age") { const n = parseInt(v, 10); return n >= 1 && n <= 120 ? n : ""; }
      return v;
    };
    // true when every question of the card is answered; otherwise marks the open ones and says why
    const check = (cardId, errId) => {
      const qs = Array.from($(cardId).querySelectorAll("[data-kind]"));
      const open = qs.filter((q) => { const bad = read(q) === undefined || read(q) === ""; q.classList.toggle("miss", bad); return bad; });
      const ageQ = $(cardId).querySelector('[data-key="age"]'), age = ageQ ? read(ageQ) : null;
      let msg = "";
      if (open.length) { msg = "Please answer every question."; open[0].scrollIntoView({ block: "center", behavior: "smooth" }); }
      else if (typeof age === "number" && age < 18) { msg = "You must be 18 or older to take part in this study."; }
      $(errId).textContent = msg;
      return !msg;
    };
    const answers = () => {
      const a = {}, tipi = [];
      g.querySelectorAll("[data-kind]").forEach((q) => {
        const v = read(q), m = /^tipi_(\d+)$/.exec(q.dataset.key);
        if (m) tipi[+m[1] - 1] = v === undefined ? null : v; else a[q.dataset.key] = v === undefined || v === "" ? null : v;
      });
      a.tipi = tipi;
      return a;
    };
    let queue = Promise.resolve();
    const save = (completed) => (queue = queue.catch(() => {}).then(() => fetch("/save_pre_survey", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: MODE, episode_id: SESSION_ID, user_name: window.APP.rater, completed, answers: answers() }),
    }).then((x) => x.json()).then((r) => { if (!r || !r.ok) throw new Error((r && r.error) || "save failed"); })));
    let busy = false;
    const finish = async (force) => {
      if (busy) return;
      busy = true; $("in2Go").disabled = true; $("in2Err").textContent = "";
      try {
        await save(!force);
        S.fullName = read($("inPre1").querySelector('[data-key="full_name"]')) || "";
        g.classList.remove("show");
        dbg("pre-survey " + (force ? "skipped (admin)" : "saved"));
        const cb = IN.resume || next; IN.resume = null;   // came back here from the consent form: return to it
        cb();
      } catch (e) {
        console.error("[pre-survey]", e);
        $("in2Err").textContent = "Could not save your answers. Please try again.";
      } finally { busy = false; $("in2Go").disabled = false; }
    };
    $("inGo").onclick = () => { if (withMic) show(1); else afterMic(); };
    $("in1Back").onclick = () => show(ix("inPre1") - 1);
    $("in1Go").onclick = () => { if (check("inPre1", "in1Err")) { save(false).catch((e) => console.error("[pre-survey]", e)); show(ix("inPre2")); } };
    $("in2Back").onclick = () => show(ix("inPre1"));
    $("in2Go").onclick = () => { if (check("inPre2", "in2Err")) finish(false); };
    if ($("mcBack")) $("mcBack").onclick = () => show(0);
    IN.skip = () => { if (at < cards.length - 1) show(at + 1); else finish(true); };
    IN.back = () => { if (at > 0) show(at - 1); };
    IN.at = () => (at <= off ? 0 : at - off);   // 0 overview (and the microphone check), 1 and 2 the two pre-survey cards
    IN.reopen = (then) => { IN.resume = then; show(ix("inPre2")); g.classList.add("show"); };   // Back on the first consent screen
    show(0);
    g.classList.add("show");
    dbg("study overview shown");
  }

  // ---------------------------------------------------------------- consent (after the pre-survey)
  // Research mode only. Key information -> full form (read to the end) -> signature drawn with mouse or finger.
  // The name is the rater name, the date is today's (mm/dd/yyyy, kept current while the screen is open).
  // The server writes them onto the form's last page (/save_consent). ?consent=0 skips it (testing).
  const consentOpen = () => { const g = $("consentGate"); return !!(g && g.classList.contains("show")); };
  const CN = { skip: null, back: null, reopen: null };   // what the admin Skip / Back buttons do while consent is open
  function consentGate(next) {
    if (RES.state && RES.state.consent_done) { dbg("resume: consent already signed -> skipped"); next(); return; }
    const g = $("consentGate");
    const name = S.fullName || (window.APP && window.APP.rater) || "";   // the full name confirmed in the pre-survey, else the start-page name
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
    // Back on the session card (admin) opens the consent screens again; leaving them a second time only closes
    // them, because everything after consent is already set up.
    let reDone = null;
    const leave = () => { g.classList.remove("show"); if (reDone) { const f = reDone; reDone = null; f(); } else next(); };
    CN.reopen = (then) => { reDone = then; g.classList.add("show"); };
    $("cnDoneGo").onclick = leave;

    // Admin Skip / Back: one consent screen at a time. Skip on the sign screen leaves consent unsigned (testing).
    const cur_ = () => cards.find((c) => $(c).style.display !== "none");
    CN.skip = () => {
      const c = cur_();
      if (c === "cnKey") { show("cnFull"); readCheck(); }
      else if (c === "cnFull") show("cnSign");
      else if (c === "cnDone") $("cnDoneGo").click();
      else { dbg("skip: consent left unsigned"); clearInterval(dateTimer); leave(); }
    };
    CN.back = () => {
      const c = cur_();
      if (c === "cnKey" && IN.reopen) { g.classList.remove("show"); IN.reopen(() => g.classList.add("show")); }   // back to the pre-survey
      else if (c === "cnFull") show("cnKey");
      else if (c === "cnSign" || c === "cnDeclined") show(c === "cnSign" ? "cnFull" : "cnSign");
      else if (c === "cnDone") show("cnSign");
    };

    show("cnKey");
    g.classList.add("show");
  }

  // ---------------------------------------------------------------- post-survey (after End Tour)
  // Research mode only. Four parts, one screen each: the tour, small talk, robot personas, improvement.
  // The persona part shows the participant's own choices (stop by stop, and the totals); the question
  // about the preferred persona is worded from them, and the question about switching is shown only if
  // the choice changed at least once. Every answer is optional. Saved on each Next and on Submit
  // (/save_post_survey). ?survey=0 skips it (testing).
  const surveyOpen = () => { const g = $("surveyGate"); return !!(g && g.classList.contains("show")); };
  const PS = { skip: null, back: null, show: null };   // what the admin Skip / Back buttons do while the survey is open
  // Voice answers of the post-survey. Each question gets Record / Stop, a player and "Type instead".
  // The microphone is captured as PCM, resampled to 16 kHz mono and uploaded as a WAV file
  // (/save_survey_audio); the server stores the file and has it transcribed. Without a microphone
  // API (old browser, page not on https) the questions keep their text boxes only.
  function surveyRecorder(g, allQ) {
    const AC = window.AudioContext || window.webkitAudioContext;
    const none = { stop: () => Promise.resolve(), settle: () => Promise.resolve(), close: () => {} };
    if (!AC || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { if ($("psHint")) $("psHint").style.display = "none"; return none; }
    const MAX_S = 300;   // a recording stops by itself after 5 minutes
    let stream = null, ctx = null, cur = null;   // cur: the recording in progress
    const mmss = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
    const wavBlob = (pcm, rate) => {
      const v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
      const str = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
      str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
      v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
      v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, pcm.length * 2, true);
      for (let i = 0; i < pcm.length; i++) { const x = Math.max(-1, Math.min(1, pcm[i])); v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7FFF, true); }
      return new Blob([v], { type: "audio/wav" });
    };
    const to16k = async (pcm, rate) => {
      if (rate === 16000) return pcm;
      const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
      const off = new OAC(1, Math.ceil(pcm.length * 16000 / rate), 16000);
      const buf = off.createBuffer(1, pcm.length, rate); buf.getChannelData(0).set(pcm);
      const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
      return (await off.startRendering()).getChannelData(0);
    };
    const upload = (q) => {
      const r = q._rec;
      const fd = new FormData();
      fd.append("mode", MODE); fd.append("episode_id", SESSION_ID); fd.append("user_name", window.APP.rater || "");
      fd.append("key", q.dataset.key); fd.append("seconds", r.seconds.toFixed(2)); fd.append("file", r.blob, q.dataset.key + ".wav");
      r.state = "uploading"; paint(q);
      r.job = fetch("/save_survey_audio", { method: "POST", body: fd }).then((x) => x.json())
        .then((res) => { if (!res || !res.ok) throw new Error((res && res.error) || "upload failed"); r.state = "saved"; })
        .catch((e) => { console.error("[survey audio]", e); r.state = "failed"; })
        .then(() => paint(q));
      return r.job;
    };
    const paint = (q) => {
      const r = q._rec, btn = q.querySelector(".ps-recbtn"), st = q.querySelector(".ps-recst");
      const on = cur && cur.q === q;
      btn.classList.toggle("on", !!on);
      btn.dataset.mode = on ? "rec" : r.blob ? "redo" : "idle";   // the icon and colour come from the mode (style.css)
      btn.textContent = on ? "Stop" : r.blob ? "Record again" : "Record answer";
      q.querySelector(".ps-lvl").hidden = !on;
      btn.disabled = r.state === "busy";
      st.classList.toggle("ok", !on && r.state === "saved");
      st.classList.toggle("err", r.state === "failed" || r.state === "nomic" || r.state === "short" || r.state === "silent" || !!(on && !cur.live && performance.now() - cur.t0 > 2500));
      st.textContent = on && !cur.live && performance.now() - cur.t0 > 2500 ? "No sound from the microphone yet. Keep speaking, or check the microphone."
        : on ? "Recording " + mmss((performance.now() - cur.t0) / 1000)
        : r.state === "silent" ? "No sound was recorded. Check the microphone and record again, or type instead."
        : r.state === "busy" ? "Saving…" : r.state === "uploading" ? "Saving… " + mmss(r.seconds)
        : r.state === "saved" ? "✓ Saved"
        : r.state === "failed" ? "Not saved yet. It will be sent again when you continue."
        : r.state === "short" ? "That was too short. Please record again."
        : r.state === "nomic" ? "The microphone is not available. You can type your answer instead." : "";
    };
    const stop = async () => {
      if (!cur) return;
      const c = cur, q = c.q, r = q._rec; cur = null;
      clearInterval(c.tick);
      try { c.node.disconnect(); c.src.disconnect(); c.mute.disconnect(); } catch (e) {}
      c.node.onaudioprocess = null;
      const n = c.chunks.reduce((a, b) => a + b.length, 0);
      if (n < ctx.sampleRate * 0.5) { r.state = r.blob ? "saved" : "short"; paint(q); return; }
      let pcm = new Float32Array(n); let o = 0; c.chunks.forEach((b) => { pcm.set(b, o); o += b.length; });
      // Some microphones (driver noise gates) send pure zeros until they hear a voice: a recording that is
      // all silence is not saved as an answer, and silence at both ends is cut.
      let a = 0, z = n, peak = 0;
      for (let i = 0; i < n; i++) { const v = Math.abs(pcm[i]); if (v > peak) peak = v; }
      dbg("survey recording: " + (n / ctx.sampleRate).toFixed(1) + " s, peak " + peak.toFixed(3));
      if (peak < 0.003) { r.state = r.blob ? "saved" : "silent"; if (!r.blob) q.classList.add("typing"); paint(q); return; }
      while (a < n && pcm[a] === 0) a++;
      while (z > a && pcm[z - 1] === 0) z--;
      pcm = pcm.subarray(Math.max(0, a - 1600), Math.min(n, z + 1600));
      r.state = "busy"; paint(q);
      let out = pcm, rate = ctx.sampleRate;
      try { out = await to16k(pcm, rate); rate = 16000; } catch (e) { console.warn("[survey audio] kept at " + rate + " Hz", e); }
      r.blob = wavBlob(out, rate); r.seconds = out.length / rate;
      const player = q.querySelector(".ps-play");
      if (player.src) URL.revokeObjectURL(player.src);
      player.src = URL.createObjectURL(r.blob); player.hidden = false;
      await upload(q);
    };
    const start = async (q) => {
      await stop();
      const r = q._rec;
      try {
        if (!stream) stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });   // nothing plays while recording; the raw voice is what gets transcribed
        if (!ctx) ctx = new AC();
        if (ctx.state === "suspended") await ctx.resume();
      } catch (e) {
        console.error("[survey audio] microphone", e);
        r.state = "nomic"; q.classList.add("typing"); paint(q); return;
      }
      g.querySelectorAll("audio.ps-play").forEach((a) => a.pause());
      try { const t = stream.getAudioTracks()[0]; dbg("survey mic: " + t.label + " muted=" + t.muted + " state=" + t.readyState + " " + JSON.stringify(t.getSettings())); } catch (e) {}
      const c = { q, chunks: [], t0: performance.now(), src: ctx.createMediaStreamSource(stream),
        node: ctx.createScriptProcessor(4096, 1, 1), mute: ctx.createGain() };
      c.mute.gain.value = 0;   // the node only runs when connected to the output; nothing is played back
      // Everything is kept from the first sample; the bar next to the button shows the input level,
      // so the participant can see that the microphone hears them.
      const bar = q.querySelector(".ps-lvl i");
      c.node.onaudioprocess = (e) => {
        const d = e.inputBuffer.getChannelData(0);
        let sum = 0;
        for (let i = 0; i < d.length; i++) sum += d[i] * d[i];
        const rms = Math.sqrt(sum / d.length);
        if (rms > 0) c.live = true;
        bar.style.width = Math.min(100, Math.round(Math.sqrt(rms) * 220)) + "%";
        c.chunks.push(new Float32Array(d));
      };
      c.src.connect(c.node); c.node.connect(c.mute); c.mute.connect(ctx.destination);
      c.tick = setInterval(() => { if ((performance.now() - c.t0) / 1000 >= MAX_S) stop(); else paint(q); }, 500);
      cur = c; r.state = "rec"; paint(q);
    };
    allQ.forEach((q) => {
      const ta = q.querySelector("textarea");
      q._rec = { state: "", blob: null, seconds: 0, job: null };
      const row = document.createElement("div"); row.className = "ps-rec";
      const btn = document.createElement("button"); btn.type = "button"; btn.className = "ps-recbtn";
      const st = document.createElement("span"); st.className = "ps-recst"; st.setAttribute("role", "status");
      const player = document.createElement("audio"); player.className = "ps-play"; player.controls = true; player.hidden = true;
      const type = document.createElement("button"); type.type = "button"; type.className = "ps-type"; type.textContent = "Type instead";
      const lvl = document.createElement("span"); lvl.className = "ps-lvl"; lvl.hidden = true; lvl.title = "Microphone level"; lvl.appendChild(document.createElement("i"));
      row.append(btn, lvl, st, player, type);
      q.insertBefore(row, ta); q.classList.add("voice");
      btn.onclick = () => { if (cur && cur.q === q) stop(); else start(q); };
      type.onclick = () => { const t = q.classList.toggle("typing"); type.textContent = t ? "Hide typing" : "Type instead"; type.classList.toggle("open", t); if (t) ta.focus(); };
      paint(q);
    });
    return {
      stop,   // ends the recording in progress and uploads it
      // every recording is on the server (failed uploads are sent once more); rejects if one still is not
      settle: async () => {
        await stop();
        await Promise.all(allQ.map((q) => q._rec.job));
        const again = allQ.filter((q) => q._rec.state === "failed");
        await Promise.all(again.map(upload));
        if (allQ.some((q) => q._rec.state === "failed")) throw new Error("a recording could not be saved");
      },
      close: () => { try { if (stream) stream.getTracks().forEach((t) => t.stop()); if (ctx) ctx.close(); } catch (e) {} },
    };
  }
  // Evaluation Study: the cards and the post-survey do not speak of choosing a persona (the visitor never does).
  // Done once, on the page as it is, so the Data Collection Study's page stays exactly as written in index.html.
  (function evalTexts() {
    if (!EVAL) return;
    const set = (el, html) => { if (el) el.innerHTML = html; };
    const flowItem = (card, word) => Array.from(document.querySelectorAll("#" + card + " .ov-list.flow li")).find((li) => (li.querySelector("b") || {}).textContent === word);
    document.querySelectorAll(".st-flow .st-d").forEach((d) => { if (/two personas/.test(d.textContent)) d.textContent = "Try talking with the robot"; });
    document.querySelectorAll("#gateOverview .ov-list li").forEach((li) => { if (/Robot personas/.test(li.textContent)) set(li, "<b>Practice stop</b>"); });
    set(document.querySelector("#gateChill .gate-title"), "Practice stop");
    const l1 = flowItem("gateChill", "Listen"); if (l1) set(l1.querySelector("span"), "Then the robot describes the spot.");
    const c2 = flowItem("gateStage2", "Choose"); if (c2) c2.remove();
    const l2 = flowItem("gateStage2", "Listen"); if (l2) set(l2.querySelector("span"), "Then the robot describes the spot.");
    const g = $("surveyGate");
    if (g) {
      g.querySelectorAll(".ps-part").forEach((p) => {
        if (p.dataset.title === "Robot personas") p.remove();   // the persona table and the three questions about the choices
        const sub = p.querySelector(".cn-sub");
        if (sub && /persona you chose/.test(sub.textContent)) sub.textContent = sub.textContent.replace(" in the robot persona you chose (A or B)", "");
      });
    }
  })();
  function postSurvey(next, notice) {
    const g = $("surveyGate");
    if (!g || DEPLOY || new URLSearchParams(location.search).get("survey") === "0") { next(false); return; }
    // typing is easier upright: phones may turn back to portrait here
    try { if (screen.orientation && screen.orientation.unlock) screen.orientation.unlock(); } catch (e) {}

    const rows = S.seq.filter((n) => !isPractice(n)).map((n, i) => (
      { stop_id: i + 1, stop_name: n, name: S.stops[n].name, label: S.choices[n] || null }));
    const picked = rows.filter((r) => r.label);
    const nA = picked.filter((r) => r.label === "A").length, nB = picked.length - nA;
    const switched = picked.some((r, i) => i > 0 && r.label !== picked[i - 1].label);

    $("psNote").textContent = notice || "";   // set when a limit ended the session early
    ["startGate", "rotateGate"].forEach((id) => { if ($(id)) $(id).classList.remove("show"); });   // a card may be open when a limit hits
    const log = $("psLog"); if (log) log.textContent = "";   // the persona table is not there in the Evaluation Study
    if (log) rows.forEach((r) => {
      const li = document.createElement("li");
      const no = document.createElement("span"); no.className = "ps-no"; no.textContent = r.stop_id;
      const nm = document.createElement("span"); nm.className = "ps-name";
      const pl = document.createElement("span"); pl.className = "place"; pl.textContent = r.name; nm.appendChild(pl);
      const b = document.createElement("i");
      b.className = "ps-badge" + (shownAs(r.label) === "B" ? " b" : r.label ? "" : " none"); b.textContent = r.label ? shownAs(r.label) : "–";
      li.append(no, nm, b); log.appendChild(li);
    });
    const st = (k) => k + (k === 1 ? " stop" : " stops");
    // On the screen the letters are the ones the participant saw (AB_SWAP): sA / sB count by shown letter.
    const sA = AB_SWAP ? nB : nA, sB = AB_SWAP ? nA : nB;
    if ($("psTally")) $("psTally").textContent = "Persona A: " + st(sA) + " · Persona B: " + st(sB);

    const top = sA >= sB ? "A" : "B", k = Math.max(nA, nB);
    let q6 = "What made you prefer the persona you chose most often?";   // no choice on record
    if (picked.length && nA === nB) q6 = "You chose persona A and persona B equally often. What made you choose each one?";
    else if (picked.length && Math.min(nA, nB) === 0) q6 = "You chose persona " + top + (picked.length === rows.length ? " at every stop"
      : picked.length === 1 ? " at the stop you visited" : " at all " + picked.length + " stops you visited") + ". What made you prefer it?";   // fewer stops: the tour ended early
    else if (picked.length) q6 = "You chose persona " + top + " at " + k + " of " + picked.length + " stops. What made you prefer it?";
    if ($("psQ6")) $("psQ6").textContent = q6;   // not there in the Evaluation Study (evalTexts)
    if ($("psQ7wrap")) $("psQ7wrap").style.display = switched ? "" : "none";

    const parts = Array.from(g.querySelectorAll(".ps-part"));
    const allQ = Array.from(g.querySelectorAll(".ps-q"));
    allQ.filter((q) => q.style.display !== "none").forEach((q, i) => { q.querySelector(".ps-n").textContent = (i + 1) + "."; });
    const rec = surveyRecorder(g, allQ);
    let at = 0, busy = false;
    const show = (i) => {
      at = i;
      parts.forEach((p, j) => p.classList.toggle("on", j === i));
      $("psStep").textContent = "Part " + (i + 1) + " of " + parts.length;
      $("psTitle").textContent = parts[i].dataset.title;
      $("psBack").style.display = i === 0 ? "none" : "";
      $("psGo").textContent = i === parts.length - 1 ? "Submit" : "Next";
      $("psNote").style.display = i === 0 && notice ? "" : "none";
      $("psErr").textContent = ""; g.scrollTop = 0;
    };
    let queue = Promise.resolve();   // saves go out one after another, so a later one never lands first
    const save = (completed) => (queue = queue.catch(() => {}).then(() => post(completed)));
    const post = (completed) => fetch("/save_post_survey", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: MODE, episode_id: SESSION_ID, user_name: window.APP.rater, modality: INPUT_MODE,
        completed, part: at + 1, count_A: nA, count_B: nB, switched, ended_early: !!notice,
        choices: rows.map((r) => ({ stop_id: r.stop_id, stop_name: r.stop_name, label: r.label })),
        answers: allQ.map((q) => ({ key: q.dataset.key, shown: q.style.display !== "none",
          question: q.querySelector(".ps-qt").textContent, answer: q.querySelector("textarea").value.trim(),
          has_audio: !!(q._rec && q._rec.blob) })),
      }),
    }).then((x) => x.json()).then((r) => { if (!r || !r.ok) throw new Error((r && r.error) || "save failed"); });
    const go = async () => {
      if (busy) return;
      if (at < parts.length - 1) {   // keep what is answered so far, then the next part
        rec.stop().then(() => save(false)).catch((e) => console.error("[survey]", e));
        show(at + 1); return;
      }
      busy = true; $("psGo").disabled = true; $("psGo").textContent = "Saving…"; $("psErr").textContent = "";
      try {
        await rec.settle();
        await save(true);
        dbg("post-survey saved");
        rec.close();
        g.classList.remove("show"); next(true);
      } catch (e) {
        console.error("[survey]", e);
        $("psErr").textContent = "Could not save your answers. Please try again.";
        $("psGo").textContent = "Submit";
      } finally { busy = false; $("psGo").disabled = false; }
    };
    const back = () => { if (!busy && at > 0) { rec.stop(); show(at - 1); } };
    $("psGo").onclick = go; $("psBack").onclick = back;
    PS.skip = go; PS.back = back;
    PS.show = (i) => { if (!busy) { rec.stop(); show(Math.max(0, Math.min(i, parts.length - 1))); } };   // bookmarks

    show(0);
    g.classList.add("show");
    dbg("post-survey shown (A " + nA + ", B " + nB + ", switched " + switched + ")");
  }

  // ---------------------------------------------------------------- overview (first screen)
  // Shows the two stages before anything starts: the practice session (talk button + both robot
  // personas at the practice spot) and the main tour. ?overview=0 skips it.
  const OV = { back: null, reopen: null, toChill: null };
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
      ["gateOverview", "gateCheck", "gateNet", "gatePractice", "gateChill", "gateNotes"].forEach((id) => { if ($(id)) $(id).style.display = "none"; });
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
    ["gateOverview", "gateCheck", "gateNet", "gatePractice"].forEach((id) => { if ($(id)) $(id).style.display = "none"; });
    // First the two-stage outline ("How the tour works", #gateOverview), then this practice intro card.
    const ov = $("gateOverview"), showChill = () => { card.style.display = ""; card.scrollTop = 0; };
    OV.toChill = () => { ov.style.display = "none"; dbg("overview passed"); showChill(); };
    if (ov && S.seq.length) { card.style.display = "none"; ov.style.display = ""; ov.scrollTop = 0; $("ovGo").onclick = OV.toChill; }
    else showChill();
    g.classList.add("show");
    // After the practice intro card comes "Before we start" (#gateNotes): how to take the conversation, and the
    // time limit of the session (the number is SESSION_MS, so the card cannot disagree with the timer).
    const notes = $("gateNotes");
    if ($("ntLimit")) $("ntLimit").textContent = String(Math.round(SESSION_MS / 60000));
    $("chillGo").onclick = () => {
      card.style.display = "none"; dbg("practice intro passed");
      if (!notes) { go(); return; }
      notes.style.display = ""; notes.scrollTop = 0; dbg("before-we-start card shown");
    };
    if (notes) { notes.style.display = "none"; $("ntGo").onclick = () => { notes.style.display = "none"; dbg("before-we-start card passed"); go(); }; }
  }
  function showOverview(next) {
    const g = $("startGate"), card = $("gateOverview");
    if (!g || !card || !S.seq.length || new URLSearchParams(location.search).get("overview") === "0") { next(); return; }
    const nStops = (k) => "· " + k + (k === 1 ? " stop" : " stops");   // the count is in the title line only; the line under it says what the stage is for
    $("ovCount").textContent = nStops(realTotal());
    if ($("ovCount1")) $("ovCount1").textContent = nStops(S.seq.filter(isPractice).length);
    $("s2Count").textContent = realTotal() + " stops";
    // Pictures of the stops (static/thumbs/<video id>.jpg, the last frame of each walk video): the practice spot
    // on the practice card, every main-tour stop on the Stage 2 card. A missing picture just leaves its name.
    const fig = (n, label) => {
      const f = document.createElement("figure");
      const img = document.createElement("img"); img.alt = S.stops[n].name; img.loading = "lazy";
      img.src = "/static/thumbs/" + vidOf(n) + ".jpg"; img.onerror = () => { img.style.display = "none"; };
      const c = document.createElement("figcaption");
      const b = document.createElement("b"); b.textContent = label;
      const p = document.createElement("span"); p.className = "place"; p.textContent = S.stops[n].name;
      c.appendChild(b); c.appendChild(p); f.appendChild(img); f.appendChild(c); return f;
    };
    if ($("ovTour") && !$("ovTour").children.length) S.seq.filter((n) => !isPractice(n)).forEach((n) => $("ovTour").appendChild(fig(n, String(realNo(n)))));
    if ($("chillThumb") && !$("chillThumb").children.length) S.seq.filter(isPractice).slice(0, 1).forEach((n) => {
      $("chillThumb").appendChild(fig(n, "Practice"));
      if ($("chillNote")) $("chillNote").innerHTML = "The practice at " + placeTag(n) + " goes in this order.";
    });
    $("ovMic").style.display = "none";   // the talk-button practice is not part of Stage 1 any more (it comes first, micCard)
    if (!S.practice.size) $("ovSec1").style.display = "none";                  // deploy mode: no practice session
    // 2026-12-16: the card itself ("How the tour works") is shown later, right before the practice intro card
    // (chillIntro). Here only its contents are set up, and the device check follows at once.
    card.style.display = "none";
    if (IS_M) { $("gateCheck").style.display = ""; g.classList.add("show"); }
    dbg("overview: set up (shown before the practice intro)");
    next();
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
  // ids: the elements of the card it runs on (default: the talk-button practice #gatePractice; the microphone check
  // card #inMic passes its own). onFail(why, voicedMs): "blocked", "quick" (tapped twice at once) or "silent".
  function setupPractice(onSuccess, ids, onFail) {
    ids = ids || { btn: "prBtn", label: "prLabel", result: "prResult", play: "prPlay", icon: "prIcon", steps: ["prS1", "prS2", "prS3"] };
    const fail = onFail || (() => {});
    const btn = $(ids.btn), label = $(ids.label), result = $(ids.result), play = $(ids.play), stage = btn.closest(".pr-stage");
    const steps = ids.steps.map((x) => $(x));
    const mark = (n) => steps.forEach((li, i) => { li.classList.toggle("pr-done", i < n); li.classList.toggle("pr-now", i === n); });
    const view = (state, text) => { stage.dataset.state = state; label.textContent = text;
      $(ids.icon).innerHTML = state === "listening" ? STOP_SVG : MIC_SVG; };
    view("idle", "Tap to talk"); mark(0);

    async function start() {
      result.textContent = ""; result.className = "pr-result"; play.style.display = "none";
      try {
        PR.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      } catch (e) { result.textContent = "Microphone is blocked. Allow it in your browser settings."; result.className = "pr-result bad"; fail("blocked", 0); return; }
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
        result.textContent = "That was very quick. Tap once, speak, then tap again."; result.className = "pr-result bad"; fail("quick", voiced);
      } else if (voiced < 400) {
        view("idle", "Tap to try again"); mark(0);
        result.textContent = "We couldn't hear you. Speak a little louder and closer to the mic."; result.className = "pr-result bad"; fail("silent", voiced);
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
    // The talk-button practice is the card right after the study overview (#inMic, micCard), also on links that
    // leave the overview out (introGate). The old card after the download (#gatePractice, "Stage 1 - Practice
    // 1 of 2") is no longer shown, so Stage 1 is the practice stop alone.
    const needPractice = false;
    let micOK = !needMic, started = false, pausedByRotate = false, practiceOK = false;
    if (!needMic) $("gateMic").style.display = "none";
    $("gateGo").textContent = NET_SCREEN ? "Next →" : needPractice ? "Next: practice →" : "Start tour";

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
      showNet(() => {
        if (needPractice) {
          $("gateCheck").style.display = "none";
          $("gatePractice").style.display = "";
          dbg("gate: checks passed -> practice");
          return;
        }
        chillIntro(beginTour);
      });
    });
    // Wait card between the microphone check and the talk practice: the tour starts when the videos and recordings
    // are here (mediaProgress), so nothing has to load during a walk. They have been coming in since the first
    // screen, so on a fast connection the card opens as "Ready" at once. It is shown to everyone.
    function showNet(next) {
      const card = $("gateNet");
      if (!NET_SCREEN || !card) { next(); return; }
      const old = document.getElementById("netSlow"); if (old) old.remove();
      const t0 = Date.now(), row = $("netRow"), samples = [];
      let tick = null, ready = false;
      const pass = (how) => {
        clearInterval(tick); card.style.display = "none"; _netScreenDone = true;
        const p = mediaProgress();
        logEv("net", { k: "wait_card", how, waited_ms: Date.now() - t0, q: _vQ, mbps: _netMbps, mb: Math.round(p.need / 1e5) / 10, failed: p.failed });
        dbg("wait card passed (" + how + ", " + Math.round((Date.now() - t0) / 1000) + " s)");
        next();
      };
      _vqHold = false; pumpVideos();
      const early = mediaProgress().done;   // all here already: the card still shows, as "Ready", so every visitor sees the same screens
      $("gateCheck").style.display = "none"; card.style.display = "";
      $("netAgain").style.display = "none"; $("netChoice").style.display = "none";
      $("netGo").style.display = ""; $("netGo").disabled = true;
      $("netGo").textContent = needPractice ? "Next: practice →" : "Next →";
      $("netGo").onclick = () => { if (!$("netGo").disabled) pass(!ready ? "skipped" : early ? "ready on arrival" : "waited"); };
      const mins = (s) => (s < 50 ? "less than a minute" : "about " + Math.max(1, Math.round(s / 60)) + " min");
      const update = () => {
        if (card.style.display === "none") { clearInterval(tick); return; }   // Back left the card
        const p = mediaProgress(), now = Date.now();
        samples.push([now, _rxBytes]); while (samples.length > 1 && now - samples[0][0] > 10000) samples.shift();
        const span = now - samples[0][0];
        const mbps = span >= 3000 ? (_rxBytes - samples[0][1]) * 8 / span / 1000 : null;
        if (mbps != null) _netMbps = Math.round(mbps * 100) / 100;
        const frac = p.need ? Math.min(1, p.have / p.need) : 0;
        $("netBar").style.width = (frac * 100).toFixed(1) + "%";
        if (p.done) {
          ready = true; clearInterval(tick);
          $("netBar").style.width = "100%"; row.classList.remove("bad"); row.classList.add("ok");
          $("netVal").textContent = "Ready";
          const sp = _netMbps != null ? "Connection about " + (_netMbps >= 100 ? Math.round(_netMbps) : _netMbps.toFixed(1)) + " Mbps" + (_vQ === "lq" ? ", lighter videos" : "") + ". " : "";
          $("netTxt").textContent = sp + (p.failed ? "Some files could not be downloaded; they will load during the tour."
            : ALL_AHEAD ? "Everything is downloaded." : "The first stop is downloaded; the rest loads as you go.");
          $("netGo").disabled = false;
          logEv("net", { k: "wait_ready", waited_ms: now - t0, early, q: _vQ, mbps: _netMbps, failed: p.failed });
          return;
        }
        $("netVal").textContent = "Downloading… " + Math.floor(frac * 100) + "%";
        const eta = mbps ? (p.need - p.have) * 8 / (mbps * 1e6) : null;
        const slow = mbps != null && NET_BLOCK_MBPS > 0 && mbps < NET_BLOCK_MBPS && eta > 120;
        row.classList.toggle("bad", slow);
        $("netTxt").textContent = eta == null ? "Checking your connection…"
          : slow ? "Your connection is slow (" + mbps.toFixed(1) + " Mbps): " + mins(eta) + " left. If you can, switch to a faster Wi-Fi or network. The download continues here."
          : mins(eta).replace(/^./, (c) => c.toUpperCase()) + " left (" + (mbps >= 100 ? Math.round(mbps) : mbps.toFixed(1)) + " Mbps)";
      };
      tick = setInterval(update, 500); update();
    }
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
