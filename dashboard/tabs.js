"use strict";
// Time / Tokens / Pre-survey tabs. The numbers come from dash_extra.py (S.extra in /api/state), read straight from
// the session files. Uses the helpers of index.html ($, el, svg, hit, empty, bar, yAxis, table, css).
const m1 = (d, k = "M") => (!d || !d.n || d[k] == null ? "n/a" : Number(d[k]).toFixed(1));
const msd = (d) => (!d || !d.n ? "n/a" : `${Number(d.M).toFixed(1)}${d.SD != null ? " (SD " + Number(d.SD).toFixed(1) + ")" : ""}, n ${d.n}`);
const usd = (v, d = 3) => (v == null ? "n/a" : "$" + Number(v).toFixed(d));
const num = (v) => (v == null ? "n/a" : Number(v).toLocaleString("en-US"));
const STEP_COLORS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"];

function tilesInto(host, items) {   // [[value, label, small line]]
  host.replaceChildren();
  items.forEach(([v, l, s]) => {
    const t = document.createElement("div"); t.className = "tile";
    [["v", v], ["l", l], ["s", s]].forEach(([c, x]) => { if (x == null) return; const d = document.createElement("div"); d.className = c; d.textContent = x; t.appendChild(d); });
    host.appendChild(t);
  });
}
function legendInto(host, items) {   // [[label, cssVar]]
  host.replaceChildren();
  items.forEach(([l, c]) => { const sp = document.createElement("span"), ic = document.createElement("i"); ic.style.background = `var(${c})`; sp.appendChild(ic); sp.appendChild(document.createTextNode(l)); host.appendChild(sp); });
}
// horizontal bars with an optional reference line per row: rows [{label, value, ref, tip}]
function refBars(host, rows, unit) {
  rows = rows.filter((r) => r.value != null || r.ref != null);
  if (!rows.length) return empty(host);
  const W = 420, rh = 34, L = 128, R = 66, s = svg(host, W, rows.length * rh + 8);
  const mx = Math.max(...rows.map((r) => Math.max(r.value || 0, r.ref || 0)), 0.01) * 1.08;
  rows.forEach((r, i) => {
    const y = 6 + i * rh, w = (W - L - R) * (r.value || 0) / mx, rr = Math.min(4, w), xr = r.ref != null ? L + (W - L - R) * r.ref / mx : 0;
    el("text", { x: L - 8, y: y + 15, "text-anchor": "end" }, s, r.label);
    if (r.value != null) hit(el("path", { d: `M${L},${y} H${L + w - rr} Q${L + w},${y} ${L + w},${y + rr} V${y + 22 - rr} Q${L + w},${y + 22} ${L + w - rr},${y + 22} H${L} Z`, fill: css("--s1") }, s), r.tip || [`${r.value} ${unit}`, r.label]);
    if (r.ref != null) hit(el("line", { x1: xr, x2: xr, y1: y - 3, y2: y + 25, stroke: css("--ink"), "stroke-width": 2 }, s), [`${r.ref} ${unit}`, "Shown on the first screen", r.label]);
    el("text", { x: Math.max(L + w, xr) + 7, y: y + 15, class: "val" }, s, r.value == null ? "n/a" : `${Number(r.value).toFixed(1)}${unit ? " " + unit : ""}`);
  });
  el("line", { x1: L, x2: L, y1: 2, y2: rows.length * rh + 4, stroke: css("--axis") }, s);
}
// stacked horizontal bars: rows [{label, parts: [{name, value, color}]}]; unit "s" or "$"
function stackBars(host, rows, unit, W = 860, L = 190) {
  rows = rows.filter((r) => r.parts.some((p) => p.value));
  if (!rows.length) return empty(host);
  const rh = 30, R = 70, s = svg(host, W, rows.length * rh + 8);
  const mx = Math.max(...rows.map((r) => r.parts.reduce((a, p) => a + (p.value || 0), 0)), 0.0001) * 1.02;
  rows.forEach((r, i) => {
    const y = 5 + i * rh, tot = r.parts.reduce((a, p) => a + (p.value || 0), 0); let x = L;
    el("text", { x: L - 8, y: y + 14, "text-anchor": "end" }, s, r.label);
    r.parts.forEach((p) => {
      const w = (W - L - R) * (p.value || 0) / mx;
      if (w > 0.5) hit(el("rect", { x: x + 1, y, width: Math.max(0.5, w - 2), height: 20, rx: 2, fill: css(p.color) }, s), [unit === "$" ? usd(p.value) : `${Number(p.value).toFixed(1)} ${unit}`, p.name, r.label]);
      x += w;
    });
    el("text", { x: x + 7, y: y + 14, class: "val" }, s, unit === "$" ? usd(tot) : `${tot.toFixed(0)} ${unit}`);
  });
  el("line", { x1: L, x2: L, y1: 2, y2: rows.length * rh + 4, stroke: css("--axis") }, s);
}
// vertical count bars for a 1-7 item
function countBars(host, dist) {
  if (!dist || !dist.some((v) => v)) return empty(host);
  const W = 420, H = 170, L = 30, B = 26, s = svg(host, W, H), mx = Math.max(...dist, 1), bw = (W - L - 10) / dist.length;
  const sc = (v) => H - B - (H - B - 14) * v / mx;
  yAxis(s, L, W - 6, H - B, 10, Array.from(new Set([0, Math.ceil(mx / 2), mx])), (t) => t, sc);
  dist.forEach((v, i) => {
    const x = L + i * bw + 6;
    if (v) hit(bar(s, x, sc(v), bw - 12, H - B - sc(v), css("--s1")), [`${v} participant${v === 1 ? "" : "s"}`, `answer ${i + 1}`]);
    el("text", { x: x + (bw - 12) / 2, y: H - 9, "text-anchor": "middle" }, s, i + 1);
  });
}

function timeTab(X) {
  const T = X.time, names = T.names, st = T.stages, f1 = (v) => (v == null ? "n/a" : Number(v).toFixed(1));
  const range = (d) => (d.n ? `${d.min}-${d.max}` : "n/a");
  tilesInto($("tTiles"), [[T.n_complete, "Complete sessions", `${T.sessions.length} with a participant ID`],
    [m1(st.total) + " min", "Whole session, mean", st.total.n ? `${range(st.total)} min` : null],
    [m1(st.main) + " min", "Main tour, mean", `shown: ${T.planned.main} min`],
    [m1(st.post_survey) + " min", "Post-survey, mean", `shown: ${T.planned.post_survey} min`]]);
  $("tStageN").textContent = `${T.n_complete} complete session(s)`;
  refBars($("cStage"), T.stage_names.map(([k, l]) => ({ label: l, value: st[k].n ? st[k].M : null, ref: T.planned[k], tip: [`${m1(st[k])} min`, l, msd(st[k])] })), "min");
  table($("tStageTab"), T.stage_names.map(([k, l]) => [l, m1(st[k]), st[k].SD ?? "n/a", range(st[k]), T.planned[k]])
    .concat([["Whole session", m1(st.total), st.total.SD ?? "n/a", range(st.total), Object.values(T.planned).reduce((a, b) => a + b, 0)]]),
    ["Stage", "#Mean", "#SD", "#Range", "#Shown"]);
  table($("tSessTab"), T.sessions.slice().reverse().map((x) => [x.participant_id, x.episode, x.input, x.ab_order, x.complete ? "yes" : "no", ...T.stage_names.map(([k]) => f1(x.stages[k])), f1(x.stages.total)]),
    ["ID", "Session", "Input", "Persona order", "Complete", ...T.stage_names.map(([, l]) => "#" + l), "#Total"]);
  legendInto($("lgSteps"), T.step_names.map(([, l], i) => [l, STEP_COLORS[i]]));
  stackBars($("cSteps"), T.by_stop.map((b, i) => ({ label: `${i + 1}  ${b.name}`, parts: T.step_names.map(([k, l], j) => ({ name: l, value: b[k].n ? b[k].M : 0, color: STEP_COLORS[j] })) })), "s");
  table($("tStopTab"), T.by_stop.map((b, i) => [`${i + 1} ${b.name}`, ...T.step_names.map(([k]) => m1(b[k])), m1(b.at_stop), b.n]),
    ["Stop", ...T.step_names.map(([, l]) => "#" + l), "#At the stop", "#n"]);
  table($("tLabelTab"), ["A", "B"].map((k) => [k === "A" ? "A Functional" : "B Social", T.by_label[k].n, msd(T.by_label[k].listen), msd(T.by_label[k].qa)]),
    ["Chosen", "#Stops", "Description (s)", "Q&A (s)"]);
  const rows = [];
  T.sessions.slice().reverse().forEach((x) => x.stops.forEach((r) => rows.push([x.participant_id, (r.practice ? "practice: " : "") + (names[r.stop] || r.stop), r.label || "", ...T.step_names.map(([k]) => f1(r[k])), f1(r.at_stop)])));
  table($("tAllTab"), rows, ["ID", "Stop", "Chosen", ...T.step_names.map(([, l]) => "#" + l), "#At the stop"]);
}

function tokensTab(X) {
  const U = X.usage, P = U.prices;
  tilesInto($("uTiles"), [[U.n_full, "Sessions with every cost recorded", "complete sessions only"],
    [U.cost_full.n ? usd(U.cost_full.M, 2) : "n/a", "Cost per session, mean", U.cost_full.n ? `${usd(U.cost_full.min, 2)}-${usd(U.cost_full.max, 2)}` : "no fully recorded session yet"],
    [usd(U.sum_recorded, 2), "Recorded cost, all sessions", "sum of what was logged"], [P.date, "Prices as of", "see \"Prices used\" below"]]);
  $("uNote").textContent = `${U.sessions.length} session(s) with a participant ID`;
  table($("uSessTab"), U.sessions.slice().reverse().map((x) => [x.participant_id, x.episode, x.input, x.build.replace("wctx-", ""), x.complete ? "yes" : "no",
    !x.is_voice ? "text session" : x.voice.recorded ? usd(x.voice.cost) : "not recorded", x.is_voice ? `${x.stt.minutes} min` : "", x.is_voice ? usd(x.stt.cost) : "",
    x.server.recorded ? x.server.calls : "not recorded", x.server.recorded ? x.server.searches : "", x.server.recorded ? usd(x.server.cost) : "", usd(x.total), x.all_recorded ? "" : "partial"]),
    ["ID", "Session", "Input", "Build", "Complete", "#Voice", "#Talk time", "#Transcription", "#Server calls", "#Web searches", "#Server", "#Total", "Note"]);

  const ph = {};
  U.sessions.forEach((x) => Object.entries(x.voice.by_phase).forEach(([k, v]) => { const a = (ph[k] = ph[k] || { responses: 0, in: 0, out: 0, cost: 0 }); a.responses += v.responses; a.in += v.in; a.out += v.out; a.cost += v.cost; }));
  const order = ["pretour", "walking", "arrival", "qa", "ended", "?"].filter((k) => ph[k]);
  if (!order.length) { empty($("cPhase"), "No voice use recorded yet (sessions from build v70 on)."); $("uPhaseTab").replaceChildren(); }
  else {
    stackBars($("cPhase"), [{ label: "All sessions", parts: order.map((k, i) => ({ name: k, value: ph[k].cost, color: STEP_COLORS[i % 6] })) }], "$", 420, 84);
    table($("uPhaseTab"), order.map((k) => [k, ph[k].responses, num(ph[k].in), num(ph[k].out), usd(ph[k].cost)]), ["Phase", "#Replies", "#Input tokens", "#Output tokens", "#Cost"]);
  }

  const by = {};
  U.sessions.forEach((x) => Object.entries(x.server.by).forEach(([k, v]) => { const a = (by[k] = by[k] || { calls: 0, input: 0, output: 0, searches: 0, cost: 0, priced: v.priced }); a.calls += v.calls; a.input += v.input; a.output += v.output; a.searches += v.searches; a.cost += v.cost; }));
  const keys = Object.keys(by).sort((a, b) => by[b].cost - by[a].cost);
  if (!keys.length) { const t = $("uRouteTab"); t.replaceChildren(); const c = t.insertRow().insertCell(); c.className = "na"; c.textContent = "No server calls recorded yet (sessions from build v93 on)."; }
  else table($("uRouteTab"), keys.map((k) => [k, by[k].calls, num(by[k].input), num(by[k].output), by[k].searches, by[k].priced ? usd(by[k].cost) : "no price"]),
    ["Route · model", "#Calls", "#Input tokens", "#Output tokens", "#Web searches", "#Cost"]);

  table($("uVoiceTab"), U.sessions.slice().reverse().filter((x) => x.is_voice).map((x) => x.voice.recorded
    ? [x.participant_id, x.episode, x.voice.model + (x.voice.model_recorded ? "" : " (assumed)") + (x.voice.estimated ? " · output split estimated" : ""), x.voice.responses, num(x.voice.in_audio), num(x.voice.in_text), num(x.voice.cached_audio + x.voice.cached_text), num(x.voice.out_audio), num(x.voice.out_text), usd(x.voice.cost)]
    : [x.participant_id, x.episode, "not recorded", "", "", "", "", "", "", ""]),
    ["ID", "Session", "Model", "#Replies", "#Audio in", "#Text in", "#Cached in", "#Audio out", "#Text out", "#Cost"]);

  const rt = Object.entries(P.realtime).map(([k, v]) => `${k}: audio in $${v.in_audio}, cached $${v.cached_audio}, audio out $${v.out_audio}, text in $${v.in_text}, cached $${v.cached_text}, text out $${v.out_text}`).join("; ");
  const ch = Object.entries(P.chat).map(([k, v]) => `${k}: in $${v.input}, cached $${v.cached}, out $${v.output}`).join("; ");
  $("uPrices").textContent = `USD per 1M tokens, read from the OpenAI pricing page on ${P.date}. Realtime - ${rt}. Chat and search models - ${ch}. ` +
    `Transcription per minute - ${Object.entries(P.transcribe_per_min).map(([k, v]) => `${k} $${v}`).join(", ")}. Web search tool: $${P.search_call} per call, plus the search content as input tokens of the model. ` +
    `Voice sessions without a recorded model name are priced as ${P.default_voice}.`;
}

function preTab(X) {
  const P = X.presurvey, kv = (o) => Object.entries(o || {}).map(([k, v]) => `${k} ${v}`).join(", ") || "n/a", f = (v) => (v == null ? "n/a" : v);
  tilesInto($("pTiles"), [[P.n, "Participants with a pre-survey", null],
    [P.age.n ? P.age.M : "n/a", "Age, mean", P.age.n ? `${P.age.min}-${P.age.max}` + (P.age.SD != null ? `, SD ${P.age.SD}` : "") : null],
    [kv(P.gender), "Gender", null], [kv(P.robot_experience), "Talked with a robot in person before", null]]);
  $("pNote").textContent = `${P.n} participant(s)`;
  const sub = (d) => `1 = ${d.ends[0]}, 7 = ${d.ends[1]}.` + (d.n ? ` Mean ${d.M}${d.SD != null ? ", SD " + d.SD : ""} (n ${d.n}).` : "");
  $("pFamSub").textContent = sub(P.coda_familiarity); countBars($("cFam"), P.coda_familiarity.dist);
  $("pPrefSub").textContent = sub(P.guide_preference); countBars($("cPref"), P.guide_preference.dist);
  const tr = [["extraversion", "Extraversion"], ["agreeableness", "Agreeableness"], ["conscientiousness", "Conscientiousness"], ["emotional_stability", "Emotional stability"], ["openness", "Openness"]];
  refBars($("cBig5"), tr.map(([k, l]) => ({ label: l, value: P.big5[k].n ? P.big5[k].M : null, tip: [`${m1(P.big5[k])} of 7`, l, P.big5[k].n ? `range ${P.big5[k].min}-${P.big5[k].max}, n ${P.big5[k].n}` : ""] })), "");
  table($("pCountTab"), [["Gender", kv(P.gender)], ["Talked with a robot before", kv(P.robot_experience)], ["Input", kv(P.input)], ["Persona order", kv(P.ab_order)],
    ["Age", P.age.n ? `M ${P.age.M}, SD ${P.age.SD ?? "n/a"}, ${P.age.min}-${P.age.max} (n ${P.age.n})` : "n/a"]]);
  table($("pPeopleTab"), P.people.map((p) => [p.participant_id, f(p.age), p.gender, p.robot_experience, f(p.coda_familiarity), f(p.guide_preference), ...tr.map(([k]) => f(p.big5[k])), p.input, p.ab_order, p.complete ? "yes" : "no"]),
    ["ID", "#Age", "Gender", "Robot before", "#Familiarity", "#Guide preference", ...tr.map(([, l]) => "#" + l), "Input", "Persona order", "Session complete"]);
}

function extraTabs(S) {
  const X = S.extra;
  if (!X || X.error) {
    ["tTiles", "uTiles", "pTiles"].forEach((i) => empty($(i), X && X.error ? "Could not be computed: " + X.error : "No data yet."));
    return;
  }
  for (const fn of [timeTab, tokensTab, preTab]) { try { fn(X); } catch (e) { console.error(fn.name, e); } }
}
function showView(v) {
  if (!$("v-" + v)) v = "overview";
  document.querySelectorAll(".view").forEach((n) => n.classList.toggle("on", n.id === "v-" + v));
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  if (location.hash.slice(1) !== v) history.replaceState(null, "", "#" + v);
}
$("tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-view]"); if (b) showView(b.dataset.view); });
showView(location.hash.slice(1) || "overview");
window.addEventListener("hashchange", () => showView(location.hash.slice(1) || "overview"));
