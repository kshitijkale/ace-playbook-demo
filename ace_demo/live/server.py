"""Web server for the ACE demo: serves the replay site and runs ACE live with the visitor's OpenAI key.

Each live run is a separate process (run_one.py) that gets the key in its environment only; the key is never
written to disk or logged. The server reads ACE's call logs as they appear, converts them with the same code
as the recorded replays (build_data.convert) and streams them to the page as server-sent events.

Environment (all optional):
  OPENAI_API_KEY      the owner's key, used only for visitors who enter ACE_DEMO_PASSWORD
  ACE_DEMO_PASSWORD   password that unlocks the owner's key (both must be set)
  ACE_MAX_EXAMPLES    most training examples per run (default 20)
  ACE_MAX_RUNS        most runs at the same time (default 2)
  ACE_RUN_CAP         dollars after which a run is stopped (default 0.50)
  ACE_MAX_MINUTES     minutes after which a run is stopped (default 20)
  ACE_MODELS          comma-separated models offered (default gpt-5.6-luna)
  ACE_SERVICE_TIER    OpenAI service tier for runs ("" = standard; "flex" is half price but slower)

usage: uvicorn ace_demo.live.server:app --port 7860
"""
import asyncio, glob, hmac, json, os, secrets, shutil, subprocess, sys, tempfile, time
from collections import Counter
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
ROOT = os.path.dirname(SITE)
sys.path.insert(0, ROOT)
from ace_demo.build_data import load_calls, convert, NAMES, INPUT, PENDING
from ltpo.study import Task

OWNER_KEY = os.environ.pop("OPENAI_API_KEY", "")            # kept out of every child's environment
PASSWORD = os.environ.pop("ACE_DEMO_PASSWORD", "")
MAX_N = int(os.environ.get("ACE_MAX_EXAMPLES", 20))
MAX_RUNS = int(os.environ.get("ACE_MAX_RUNS", 2))
CAP = float(os.environ.get("ACE_RUN_CAP", 0.5))
MAX_MIN = float(os.environ.get("ACE_MAX_MINUTES", 20))
MODELS = [m.strip() for m in os.environ.get("ACE_MODELS", "gpt-5.6-luna").split(",") if m.strip()]
TASKS = [t for t in ["goemotions", "ctibench", "ledgar", "finer"] if os.path.exists(os.path.join(ROOT, "data", t, "splits.json"))]
LABELS = {"goemotions": "emotions", "ledgar": "provision types", "finer": "XBRL tags"}

app = FastAPI(docs_url=None, redoc_url=None)
RUNS = {}
TASK_CACHE = {}


def task(name):
    if name not in TASK_CACHE:
        T = Task(name)
        TASK_CACHE[name] = (T, Counter(r["y"] for r in T.train))
    return TASK_CACHE[name]


class Start(BaseModel):
    task: str
    n: int = 10
    model: str = ""
    api_key: str = ""
    password: str = ""


@app.get("/api/config")
def config():
    return dict(owner_key=bool(OWNER_KEY and PASSWORD), models=MODELS, max_examples=MAX_N, cap=CAP,
                tasks=[dict(id=t, name=NAMES[t]) for t in TASKS])


@app.post("/api/runs")
def start(req: Start):
    if req.task not in TASKS:
        raise HTTPException(400, "Unknown dataset.")
    if not 1 <= req.n <= MAX_N:
        raise HTTPException(400, f"Choose between 1 and {MAX_N} examples.")
    model = req.model or MODELS[0]
    if model not in MODELS:
        raise HTTPException(400, "That model is not offered here.")
    key = req.api_key.strip()
    if not key:
        if not (OWNER_KEY and PASSWORD):
            raise HTTPException(400, "Paste your OpenAI API key.")
        if not hmac.compare_digest(req.password.encode(), PASSWORD.encode()):
            raise HTTPException(403, "Wrong password.")
        key = OWNER_KEY
    if sum(r["proc"].poll() is None for r in RUNS.values()) >= MAX_RUNS:
        raise HTTPException(429, "Too many runs at the moment. Try again in a few minutes.")
    rid = secrets.token_urlsafe(9)
    d = tempfile.mkdtemp(prefix="ace-run-")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI", "ACE_DEMO", "HF_"))}
    env["OPENAI_API_KEY"] = key
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "run_one.py"), "--task", req.task, "--n", str(req.n),
                             "--out", d, "--model", model, "--cap", str(CAP)],
                            env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(d, "stderr.log"), "w"))
    del key, env
    T, _ = task(req.task)
    RUNS[rid] = dict(proc=proc, dir=d, task=req.task, n=req.n, model=model, born=time.time(), cache={}, done_at=None)
    return {"id": rid}


@app.post("/api/runs/{rid}/stop")
def stop(rid: str):
    r = RUNS.get(rid)
    if not r:
        raise HTTPException(404, "No such run.")
    if r["proc"].poll() is None:
        r["proc"].terminate()
        r["stopped"] = "Stopped by you."
    return {"ok": True}


def snapshot(r):
    """The run as the page's data: the same shape as data/<task>.js, plus status and the server's clock."""
    T, counts = task(r["task"])
    out = dict(task=r["task"], name=NAMES[r["task"]], input=INPUT[r["task"]], question=f"{T.instruction} {T.answer}",
               n_labels=len(T.labels), n_train=r["n"], n_val=0, model=r["model"], live=True, start_acc=None,
               end_acc=None, val=[], sections=[], bullets=[], counters=[], steps=[], now=0.0)
    mp = os.path.join(r["dir"], "manifest.json")
    status = {}
    try:
        status = json.load(open(os.path.join(r["dir"], "status.json")))
    except (OSError, json.JSONDecodeError):
        pass
    running = r["proc"].poll() is None
    state = status.get("state", "starting")
    if not running and state in ("running", "starting"):
        state, status["message"] = ("stopped", r["stopped"]) if r.get("stopped") else ("error", "The run stopped unexpectedly.")
    out["status"] = dict(state=state, dollars=status.get("dollars", 0), message=status.get("message", ""))
    if not os.path.exists(mp):
        return out
    m = json.load(open(mp))
    t0 = datetime.fromisoformat(m["started"])
    out["now"] = round((datetime.now() - t0).total_seconds(), 2)
    logs = glob.glob(os.path.join(r["dir"], "ace", "ace_run_*", "detailed_llm_logs"))
    sig = (len(os.listdir(logs[0])) if logs else 0, running, state, out["status"]["dollars"])
    if r.get("sig") == sig:                                  # nothing new on disk: reuse the last conversion
        return dict(r["snap"], now=out["now"], status=out["status"])
    calls = load_calls(logs[0], r["cache"])[0] if logs else {}
    sm = {s["n"]: s for s in m["samples"]}
    steps, bullets, sections, counters = convert(calls, {n: s["y"] for n, s in sm.items()}, T, t0, counts, live=True,
                                                 inputs={n: s["x"] for n, s in sm.items()})
    done_n = {s["n"] for s in steps}
    last_end = max((s["e"] for s in steps if s["e"] < PENDING), default=0.0)
    for n, s in sorted(sm.items()):                          # placeholders: the next example is pending, later ones wait
        if n in done_n:
            continue
        nxt = running and n == (max(done_n) + 1 if done_n else 1) and all(st["e"] < PENDING for st in steps)
        ev = [dict(k="gen", s=last_end, e=PENDING, pending=True)] if nxt else []
        steps.append(dict(n=n, x=s["x"], y=s["y"], yc=s["yc"], o=None, s=last_end if nxt else PENDING, e=PENDING, ev=ev))
    if not running:                                          # nothing is pending once the process has ended
        for s in steps:
            s["ev"] = [e for e in s["ev"] if not e.get("pending")]
            if s["e"] >= PENDING and s["ev"]:
                s["e"] = max(e["e"] for e in s["ev"])
    out.update(sections=sections, bullets=bullets, counters=counters, steps=sorted(steps, key=lambda s: s["n"]))
    r["sig"], r["snap"] = sig, out
    return out


@app.get("/api/runs/{rid}/events")
async def events(rid: str, request: Request):
    r = RUNS.get(rid)
    if not r:
        raise HTTPException(404, "No such run.")

    async def stream():
        sent, quiet = None, 0
        while not await request.is_disconnected():
            snap = await asyncio.to_thread(snapshot, r)
            key = json.dumps(dict(snap, now=None), ensure_ascii=False, separators=(",", ":"))
            if key != sent or quiet >= 10:                    # send on change, and every 10 s to resync the clock
                sent, quiet = key, 0
                yield f"data: {json.dumps(snap, ensure_ascii=False, separators=(',', ':'))}\n\n"
            else:
                quiet += 1
            if snap["status"]["state"] in ("done", "error", "stopped"):
                yield "event: end\ndata: {}\n\n"
                return
            await asyncio.sleep(1)
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def janitor():
    """Stop runs that go on too long; delete finished runs' files after an hour."""
    while True:
        now = time.time()
        for rid, r in list(RUNS.items()):
            if r["proc"].poll() is None and now - r["born"] > MAX_MIN * 60:
                r["proc"].terminate()
                r["stopped"] = f"Stopped after the {MAX_MIN:g}-minute limit."
            if r["proc"].poll() is not None:
                r["done_at"] = r["done_at"] or now
                if now - r["done_at"] > 3600:
                    shutil.rmtree(r["dir"], ignore_errors=True)
                    RUNS.pop(rid, None)
        await asyncio.sleep(30)


@app.on_event("startup")
async def _start():
    asyncio.create_task(janitor())


class Site(StaticFiles):
    """The replay site; only the files the page needs are served."""
    ALLOWED = ("index.html", "app.js", "style.css", "fonts/", "data/")

    async def get_response(self, path, scope):
        if path in ("", ".") or path.startswith(self.ALLOWED):
            return await super().get_response(path, scope)
        raise HTTPException(404)


app.mount("/", Site(directory=SITE, html=True), name="site")
