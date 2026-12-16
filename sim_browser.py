"""Fake participant driven through the REAL page (headless browser), text mode only.

One background process per participant keeps a browser page open; short commands talk to it:

  python sim_browser.py launch 1-4 --out DIR          start participants 1..4 (stays running)
  python sim_browser.py 3 obs                         what is on screen now
  python sim_browser.py 3 pre @answers.json           fill the pre-survey
  python sim_browser.py 3 consent                     read and sign the consent form
  python sim_browser.py 3 next                        press the main button of the current card
  python sim_browser.py 3 say "text"                  type a message to the robot and send it
  python sim_browser.py 3 wait 30                     say nothing for up to 30 s (walk goes on)
  python sim_browser.py 3 rate 5 2                    interest, tiredness (1-7)
  python sim_browser.py 3 choose B                    pick a persona (practice: listen to A, then B)
  python sim_browser.py 3 end                         End Tour button (last stop)
  python sim_browser.py 3 post @answers.json          fill and submit the post-survey
  python sim_browser.py 3 reload | goback | shot FILE | click ID | quit

Every command and every save request the page sends is written to DIR/truth_<n>.jsonl and
DIR/net_<n>.jsonl, so the stored data can be checked against what the participant did.
Names start with "zz", so the server gives no participant ID.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT0 = 57300
URL = "https://mimi-tour.northcentralus.cloudapp.azure.com"

JS_OBS = r"""() => {
  const vis = (el) => !!el && el.getClientRects().length > 0;
  const $ = (id) => document.getElementById(id);
  let top = null, z = -1;
  document.querySelectorAll('.gate.show').forEach((g) => { const n = parseInt(getComputedStyle(g).zIndex, 10) || 0; if (n >= z) { z = n; top = g; } });
  const o = {};
  if (top) {
    const card = [...top.querySelectorAll('.gate-card')].find(vis);
    const tx = (sel) => card && card.querySelector(sel) ? card.querySelector(sel).textContent.trim() : '';
    o.gate = top.id; o.card = card ? card.id : '';
    o.title = tx('.gate-title'); o.step = tx('.stage-sub');
    o.error = card ? [...card.querySelectorAll('.cn-err')].map((e) => e.textContent.trim()).filter(Boolean).join(' ') : '';
    o.buttons = card ? [...card.querySelectorAll('button[id]')].filter(vis).filter((b) => !b.disabled).map((b) => b.id + ' = ' + b.textContent.trim()) : [];
    if (top.id === 'surveyGate') {
      o.questions = [...top.querySelectorAll('.ps-q')].filter(vis).map((q) => ({ key: q.dataset.key, q: q.querySelector('.ps-qt').textContent.trim() }));
      o.note = ($('psNote') && vis($('psNote'))) ? $('psNote').textContent.trim() : '';
      o.choices_shown = [...top.querySelectorAll('#psLog li')].filter(vis).map((li) => li.textContent.trim().replace(/\s+/g, ' '));
    }
    if (top.id === 'thanksGate') o.text = tx('#tyText');
  }
  const v = $('video');
  o.progress = ($('progress') ? $('progress').textContent : '').trim();
  o.video = v && v.style.display !== 'none' && v.currentSrc ? { playing: !v.paused && !v.ended, ended: v.ended, t: Math.round(v.currentTime), dur: Math.round(v.duration || 0), rate: v.playbackRate } : null;
  const opt = $('options'), open = !!opt && opt.style.display === 'block';
  o.box = !open ? null : (vis($('stopSurvey')) ? 'ratings' : 'persona');
  if (open) {
    o.box_title = opt.querySelector('.panel-title') ? opt.querySelector('.panel-title').textContent.trim() : '';
    o.box_buttons = [...opt.querySelectorAll('button[data-choice]')].filter(vis).filter((b) => !b.disabled).map((b) => b.dataset.choice);
  }
  o.end_button = vis($('exitBtn'));
  const ti = $('textInput');
  o.can_type = vis(ti) && !ti.disabled && !top;
  o.time_left = $('lpTimeVal') ? $('lpTimeVal').textContent.trim() : '';
  o.bubbles = [...document.querySelectorAll('#chatLog .bubble')].map((b) => ({ role: b.classList.contains('user') ? 'user' : 'assistant', text: b.querySelector('.text') ? b.querySelector('.text').textContent : '' }));
  return o;
}"""


# ----------------------------------------------------------------------------- the participant process
class Participant:
    def __init__(self, n, out, url, headless=True):
        from playwright.sync_api import sync_playwright
        self.n, self.out = n, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.name = f"zz_agent{n:02d}"
        self.seen = 0            # chat bubbles already reported
        self.qa = False          # a persona was chosen at this stop (the walk to the next one has not started)
        self.episode = None
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(channel="msedge", headless=headless,
                                               args=["--autoplay-policy=no-user-gesture-required"])
        self.ctx = self.browser.new_context(viewport={"width": 1366, "height": 800})
        self.page = self.ctx.new_page()
        self.page.on("request", self._on_request)
        self.page.on("console", lambda m: m.type == "error" and self._log("net", {"console_error": m.text[:400]}))
        self.page.on("pageerror", lambda e: self._log("net", {"page_error": str(e)[:400]}))
        self.page.on("response", lambda r: r.status >= 400 and self._log("net", {"http_error": r.status, "url": r.url.split("?")[0]}))
        self.page.goto(f"{url}/?rater={self.name}&input=text", wait_until="load")
        self.page.wait_for_timeout(800)

    def _log(self, kind, d):
        d = dict(d, at=time.strftime("%Y-%m-%dT%H:%M:%S"), ts=round(time.time(), 2))
        with open(self.out / f"{kind}_{self.n:02d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    def _on_request(self, r):
        if r.method != "POST":
            return
        path = "/" + r.url.split("/", 3)[-1].split("?")[0]
        rec = {"route": path}
        if path.startswith("/save_"):
            try:
                body = json.loads(r.post_data or "{}")
            except Exception:
                body = {}
            self.episode = body.get("episode_id") or self.episode
            rec["episode_id"] = body.get("episode_id")
            for k in ("stop_id", "stop_name", "label", "interest", "fatigue", "practice", "completed", "part",
                      "predicted_label", "visitor_turns", "count_A", "count_B", "ended_early"):
                if k in body:
                    rec[k] = body[k]
            if path == "/save_session_log":
                rec["n_keys"] = {k: (len(v) if isinstance(v, list) else v) for k, v in body.items()
                                 if k not in ("episode_id", "user_name", "mode", "client")}
            if path == "/save_pre_survey":
                rec["answers"] = body.get("answers")
            if path == "/save_post_survey":
                rec["answers"] = [{"key": a.get("key"), "shown": a.get("shown"), "answer": a.get("answer")} for a in body.get("answers", [])]
                rec["choices"] = body.get("choices")
        self._log("net", rec)

    # ---- reading the screen
    def raw(self):
        return self.page.evaluate(JS_OBS)

    def obs(self, note=""):
        o = self.raw()
        real = [b for b in o["bubbles"] if b["text"].strip() not in ("…", "...", "")]
        new, self.seen = real[self.seen:], len(real)
        L = []
        if note:
            L.append(note)
        if o.get("gate"):
            L.append(f"SCREEN: {o['gate']} / {o['card']} — \"{o['title']}\" {o['step']}".rstrip())
            if o.get("error"):
                L.append("ERROR SHOWN: " + o["error"])
            if o.get("note"):
                L.append("NOTE SHOWN: " + o["note"])
            if o.get("choices_shown"):
                L.append("YOUR CHOICES (as the page lists them): " + " | ".join(o["choices_shown"]))
            if o.get("questions"):
                L.append("QUESTIONS ON THIS PART:")
                L += [f"  {q['key']}: {q['q']}" for q in o["questions"]]
            if o.get("text"):
                L.append("TEXT: " + o["text"])
            L.append("BUTTONS: " + ("; ".join(o["buttons"]) or "(none enabled)"))
        else:
            L.append("SCREEN: tour — " + (o["progress"] or "(not started)"))
            v = o["video"]
            if v:
                L.append("WALK: " + (f"walking, video {v['t']}/{v['dur']} s (x{v['rate']})" if v["playing"]
                                     else "ARRIVED (video ended)" if v["ended"] else f"video stopped at {v['t']}/{v['dur']} s"))
            if o["time_left"]:
                L.append("SESSION TIME LEFT: " + o["time_left"])
        if new:
            L.append("NEW CHAT LINES:")
            L += [f"  {'MIMI' if b['role'] == 'assistant' else 'YOU '}: {b['text']}" for b in new]
        if o["box"] == "ratings":
            L.append("BOX OPEN: two ratings. Now use: rate <interest 1-7> <tiredness 1-7>")
        elif o["box"] == "persona":
            L.append(f"BOX OPEN: \"{o.get('box_title', '')}\". Enabled: {', '.join(o.get('box_buttons', []))}. Now use: choose A|B")
        elif not o.get("gate"):
            if o["end_button"]:
                L.append("END TOUR button is visible (use: end) — you can still type first.")
            if o["video"] and o["video"]["playing"]:
                self.qa = False
            arrived = bool(o["video"] and o["video"]["ended"]) and not self.qa
            L.append(("You have arrived and the robot is waiting: your next message (say ...) opens the ratings."
                      if arrived else "You can type now (say ...).") if o["can_type"] else "Typing is disabled right now.")
        return "\n".join(L)

    def _stop(self):
        return re.sub(r"^(Practice session|Main tour)", "", self.raw()["progress"]).strip()

    def _wait(self, cond, timeout):
        """Poll the page until cond(raw) is true."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            o = self.raw()
            if cond(o):
                return True
            self.page.wait_for_timeout(400)
        return False

    @staticmethod
    def _n_robot(o):
        return sum(1 for b in o["bubbles"] if b["role"] == "assistant" and b["text"].strip() not in ("…", "...", ""))

    # ---- commands
    def cmd(self, name, args):
        fn = getattr(self, "c_" + name, None)
        if not fn:
            return "Unknown command: " + name
        self._log("truth", {"cmd": name, "args": args, "stop": self._stop(), "episode_id": self.episode})
        try:
            return fn(*args)
        except Exception as e:
            self._log("truth", {"cmd_error": name, "error": str(e)[:300]})
            return f"COMMAND FAILED ({name}): {str(e)[:300]}\n" + self.obs()

    def c_obs(self):
        return self.obs()

    def c_click(self, ident):
        self.page.click("#" + ident, timeout=8000)
        self.page.wait_for_timeout(700)
        return self.obs()

    def c_next(self):
        o = self.raw()
        if not o.get("gate"):
            return self.obs("No card is open; nothing to press.")
        self.page.locator(f"#{o['gate']} .gate-card:visible .gate-go:visible").first.click(timeout=8000)
        self.page.wait_for_timeout(1500)
        self._wait(lambda r: True, 1)
        return self.obs()

    def c_pre(self, a):
        a = _load(a)
        p = self.page
        if self.raw().get("card") == "inOverview":
            p.click("#inGo")
        p.wait_for_selector("#inPre1", state="visible", timeout=8000)
        p.fill("#pqName", str(a["full_name"]))
        p.fill("#pqEmail", str(a["email"]))
        p.fill("#pqAge", str(a["age"]))
        p.click(f'.pq[data-key="gender"] button[data-v="{a["gender"]}"]')
        p.click(f'.pq[data-key="robot_experience"] button[data-v="{a["robot_experience"]}"]')
        for k in ("coda_familiarity", "guide_preference"):
            p.locator(f'.pq[data-key="{k}"] .pq-scale button').nth(int(a[k]) - 1).click()
        p.click("#in1Go")
        p.wait_for_selector("#inPre2", state="visible", timeout=8000)
        for i, v in enumerate(a["tipi"], 1):
            p.locator(f'.pq-t[data-key="tipi_{i}"] .pq-scale button').nth(int(v) - 1).click()
        p.click("#in2Go")
        p.wait_for_timeout(1500)
        self._log("truth", {"pre": a})
        return self.obs()

    def c_consent(self):
        p = self.page
        p.wait_for_selector("#cnKey", state="visible", timeout=8000)
        p.click("#cnKeyGo")
        p.wait_for_selector("#cnDoc", state="visible")
        for _ in range(40):                       # scroll like a reader, step by step
            p.evaluate("() => { const d = document.getElementById('cnDoc'); d.scrollTop += 400; }")
            p.wait_for_timeout(60)
            if p.is_enabled("#cnFullGo"):
                break
        p.click("#cnFullGo")
        p.wait_for_selector("#cnPad", state="visible")
        p.wait_for_timeout(400)
        b = p.locator("#cnPad").bounding_box()
        x, y, w, h = b["x"], b["y"], b["width"], b["height"]
        pts = [(0.15, 0.6), (0.25, 0.3), (0.35, 0.7), (0.45, 0.35), (0.55, 0.65), (0.7, 0.4), (0.85, 0.55)]
        p.mouse.move(x + w * pts[0][0], y + h * pts[0][1])
        p.mouse.down()
        for fx, fy in pts[1:]:
            p.mouse.move(x + w * fx, y + h * fy, steps=6)
        p.mouse.up()
        p.wait_for_timeout(300)
        p.click("#cnSignGo", timeout=8000)
        p.wait_for_selector("#cnDone", state="visible", timeout=20000)
        p.click("#cnDoneGo")
        p.wait_for_timeout(1500)
        return self.obs()

    def c_say(self, *words):
        text = " ".join(words).strip()
        o = self.raw()
        if not o["can_type"]:
            return self.obs("Typing is not possible on this screen. Nothing was sent.")
        before = self._n_robot(o)
        self.page.click("#textInput")
        self.page.keyboard.type(text, delay=25)       # real key presses, so the typing-start log fires
        self.page.keyboard.press("Enter")
        self._log("truth", {"said": text, "stop": self._stop()})
        self._wait(lambda r: self._n_robot(r) > before or r["box"] or r.get("gate"), 45)
        self.page.wait_for_timeout(2500)              # a second line (e.g. the walk announcement) may follow
        return self.obs()

    def c_wait(self, secs="20"):
        secs = max(1, min(60, int(float(secs))))
        before = self._n_robot(self.raw())
        self._wait(lambda r: (r["video"] and r["video"]["ended"]) or self._n_robot(r) > before or r["box"] or r.get("gate"), secs)
        return self.obs()

    def c_rate(self, interest, fatigue):
        i, f = int(interest), int(fatigue)
        p = self.page
        if self.raw()["box"] != "ratings":
            return self.obs("The ratings box is not open. Nothing was rated.")
        stop = self._stop()
        p.locator('#stopSurvey .sv-q[data-key="interest"] .sv-b').nth(i - 1).click()
        p.locator('#stopSurvey .sv-q[data-key="fatigue"] .sv-b').nth(f - 1).click()
        p.click("#svGo")
        self._log("truth", {"rated": {"interest": i, "fatigue": f}, "stop": stop})
        p.wait_for_timeout(800)
        return self.obs()

    def c_choose(self, label):
        label = label.upper()[:1]
        o = self.raw()
        if o["box"] != "persona":
            return self.obs("The persona box is not open. Nothing was chosen.")
        if label not in o.get("box_buttons", []):
            return self.obs(f"{label} is not enabled now (enabled: {o.get('box_buttons')}).")
        before, stop, practice = self._n_robot(o), self._stop(), "Practice" in o.get("box_title", "")
        self.page.click(f'#options button[data-choice="{label}"]')
        self._log("truth", {"chose": label, "stop": stop, "practice": practice})
        self.qa = True
        self._wait(lambda r: self._n_robot(r) > before, 45)
        self.page.wait_for_timeout(1200)
        return self.obs()

    def c_end(self):
        if not self.raw()["end_button"]:
            return self.obs("The End Tour button is not visible yet.")
        self.page.click("#exitBtn")
        self._log("truth", {"ended": True})
        self._wait(lambda r: r.get("gate") == "surveyGate", 60)
        self.page.wait_for_timeout(800)
        return self.obs()

    def c_post(self, a):
        a = _load(a)
        p = self.page
        for _ in range(8):
            o = self.raw()
            if o.get("gate") != "surveyGate":
                break
            for q in o.get("questions", []):
                ans = str(a.get(q["key"], "")).strip()
                if not ans:
                    continue
                ta = p.locator(f'#surveyGate .ps-q[data-key="{q["key"]}"] textarea')
                if not ta.is_visible():
                    p.locator(f'#surveyGate .ps-q[data-key="{q["key"]}"] .ps-type').click()
                ta.fill(ans)
            step = o.get("step")
            p.click("#psGo")
            self._wait(lambda r: r.get("gate") != "surveyGate" or r.get("step") != step or r.get("error"), 30)
            p.wait_for_timeout(500)
        self._log("truth", {"post": a})
        p.wait_for_timeout(6000)      # let the last log flush leave the page
        return self.obs()

    def c_reload(self):
        self.page.reload(wait_until="load")
        self.page.wait_for_timeout(1500)
        self.seen = 0
        return self.obs("Page reloaded.")

    def c_goback(self):
        self.page.go_back(wait_until="load")
        self.page.wait_for_timeout(1500)
        self.seen = 0
        return self.obs("Browser Back pressed. URL: " + self.page.url.split("?")[0])

    def c_shot(self, path):
        self.page.screenshot(path=path)
        return "saved " + path

    def c_eval(self, *js):
        return json.dumps(self.page.evaluate(" ".join(js)), ensure_ascii=False)[:4000]

    def close(self):
        try:
            self.page.wait_for_timeout(6000)   # last log flush
            self.browser.close()
            self.pw.stop()
        except Exception:
            pass


def _load(a):
    if isinstance(a, dict):
        return a
    if a.startswith("@"):
        return json.loads(Path(a[1:]).read_text(encoding="utf-8"))
    return json.loads(a)


def serve(n, out, url, headless=True):
    P = Participant(n, out, url, headless)
    state = {"quit": False}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if body.get("cmd") == "quit":
                res, state["quit"] = "bye", True
            else:
                res = P.cmd(body.get("cmd", "obs"), body.get("args", []))
            data = res.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", PORT0 + n), H)
    srv.timeout = 2
    print(f"participant {n} ready on port {PORT0 + n}", flush=True)
    while not state["quit"]:
        srv.handle_request()
        try:
            P.page.wait_for_timeout(50)     # lets queued browser events (request log) be delivered
        except Exception:
            break
    P.close()


def call(n, cmd, args, timeout=150):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT0 + n}/", data=json.dumps({"cmd": cmd, "args": args}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return
    opt = lambda k, d: (a[a.index(k) + 1] if k in a else d)
    if a[0] in ("launch", "serve"):
        out, url = opt("--out", "sim_browser_out"), opt("--url", URL)
        if a[0] == "serve":
            serve(int(a[1]), out, url, headless="--show" not in a)
            return
        lo, _, hi = a[1].partition("-")
        ids = range(int(lo), int(hi or lo) + 1)
        extra = [x for x in ("--show",) if x in a]
        procs = [subprocess.Popen([sys.executable, "-X", "utf8", __file__, "serve", str(i), "--out", out, "--url", url] + extra) for i in ids]
        for p in procs:
            p.wait()
        return
    sys.stdout.reconfigure(encoding="utf-8")
    args = [Path(x[1:]).read_text(encoding="utf-8") if x.startswith("@") and Path(x[1:]).is_file() else x for x in a[2:]]
    print(call(int(a[0]), a[1], args))


if __name__ == "__main__":
    main()
