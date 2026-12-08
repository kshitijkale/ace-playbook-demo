"""Run ACE live on the first N training examples of one task. server.py starts one such process per run.

The OpenAI key is read from this process's environment (OPENAI_API_KEY) and is never written to disk.
Settings follow the paper's ACE runs (ltpo.study.run_ace: official ACE, offline mode, 3 reflection rounds, curator
every step, generator with reasoning "none" at temperature 0, reflector and curator with reasoning "medium") with
three changes for a live demo: no validation checks (ACE runs them every 100 steps; live runs are shorter), the
service tier is configurable (the study used "flex": half price but slower), and a dollar cap stops the run.

usage: python ace_demo/live/run_one.py --task goemotions --n 10 --out /tmp/run1 [--model gpt-5.6-luna] [--cap 0.5]
writes: <out>/manifest.json   the examples, their true labels and the start time
        <out>/ace/ace_run_*/   ACE's own logs (one JSON file per LLM call, read live by the server)
        <out>/status.json     running / done / error, dollars so far
"""
import argparse, contextlib, json, os, re, sys, threading, time
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vendor", "ace"))
from ltpo.study import Task, AceProcessor, ace_samples, PRICE, MODEL, OPT_EFFORT   # same scorer and prompts as the paper

KEY = re.compile(r"sk-[A-Za-z0-9_\-]{6,}")


def redact(s):
    return KEY.sub("sk-…", str(s))


class Run:
    def __init__(self, out, cap, tier):
        self.out, self.cap, self.lock = out, cap, threading.Lock()
        self.dollars, self.calls = 0.0, 0
        self.mult = 0.5 if tier == "flex" else 1.0          # flex processing is billed at half price

    def status(self, state, **extra):
        tmp = os.path.join(self.out, "status.json.tmp")
        json.dump(dict(state=state, dollars=round(self.dollars, 4), calls=self.calls, cap=self.cap,
                       time=datetime.now().isoformat(), **extra), open(tmp, "w"))
        os.replace(tmp, os.path.join(self.out, "status.json"))

    def charge(self, u):
        p, o = u.prompt_tokens or 0, u.completion_tokens or 0
        d = getattr(u, "prompt_tokens_details", None)
        c = (getattr(d, "cached_tokens", 0) or 0) if d else 0
        with self.lock:
            self.calls += 1
            self.dollars += ((p - c) * PRICE[0] + c * PRICE[1] + o * PRICE[2]) / 1e6 * self.mult
            over = self.dollars >= self.cap
        self.status("running")
        if over:
            self.status("stopped", message=f"Stopped at the ${self.cap:.2f} spending cap for one run.")
            os._exit(4)

    def fail(self, e):
        self.status("error", message=redact(f"{type(e).__name__}: {e}")[:600])
        os._exit(3)                                           # ACE would otherwise keep retrying


def clients(run, model, tier):
    """OpenAI clients for ACE's three roles, with the study's per-role settings and our spend tracking."""
    import openai
    fatal = (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError, openai.BadRequestError)

    class Completions:
        def __init__(self, role):
            self.role, self.client = role, openai.OpenAI(timeout=900)

        def create(self, **params):
            params["model"] = model
            if self.role == "generator":
                params["reasoning_effort"] = "none"           # temperature 0 is accepted without reasoning
            else:
                params["reasoning_effort"] = OPT_EFFORT
                params.pop("temperature", None)               # only the default (1) is allowed with reasoning
            if tier:
                params["service_tier"] = tier
            params["prompt_cache_key"] = f"ace-live-{self.role}"
            try:
                r = self.client.chat.completions.create(**params)
            except fatal as e:
                run.fail(e)
            except openai.RateLimitError as e:
                if "insufficient_quota" in str(e):
                    run.fail(e)
                raise                                         # ordinary rate limit: ACE retries
            run.charge(r.usage)
            return r

    def client(role):
        c = type("Client", (), {})()
        c.chat = type("Chat", (), {})()
        c.chat.completions = Completions(role)
        return c
    return client("generator"), client("reflector"), client("curator")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", required=True)
    a.add_argument("--n", type=int, default=10)
    a.add_argument("--out", required=True)
    a.add_argument("--model", default=MODEL)
    a.add_argument("--cap", type=float, default=0.5, help="stop the run once it has cost this many dollars")
    a.add_argument("--tier", default=os.environ.get("ACE_SERVICE_TIER", ""), help="OpenAI service tier, e.g. flex")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run = Run(args.out, args.cap, args.tier)
    if not os.environ.get("OPENAI_API_KEY"):
        run.status("error", message="No OpenAI API key was given.")
        sys.exit(2)

    T = Task(args.task)
    rows = T.train[:args.n]                                   # same order as the paper's run: step 1 = its step 1
    counts = Counter(r["y"] for r in T.train)
    json.dump(dict(task=args.task, n=len(rows), model=args.model, started=datetime.now().isoformat(),
                   samples=[dict(n=i + 1, x=r["x"], y=r["y"], yc=counts[r["y"]]) for i, r in enumerate(rows)]),
              open(os.path.join(args.out, "manifest.json"), "w"))
    run.status("running")

    import ace.ace as ace_mod
    ace_mod.initialize_clients = lambda provider: clients(run, args.model, args.tier)
    system = ace_mod.ACE(api_provider="openai", generator_model=args.model, reflector_model=args.model,
                         curator_model=args.model, max_tokens=16000)
    config = {"task_name": args.task, "save_dir": os.path.join(args.out, "ace"), "num_epochs": 1, "max_num_rounds": 3,
              "curator_frequency": 1, "eval_steps": 10 ** 9, "save_steps": 10 ** 9, "playbook_token_budget": 80000,
              "test_workers": 4, "json_mode": False, "no_ground_truth": False, "use_bulletpoint_analyzer": False}
    try:
        with open(os.path.join(args.out, "ace_stdout.log"), "w") as log, contextlib.redirect_stdout(log):
            system.run(mode="offline", train_samples=ace_samples(T, rows), val_samples=[], test_samples=None,
                       data_processor=AceProcessor(T), config=config)
    except Exception as e:                                    # noqa: BLE001 - report anything to the page
        run.fail(e)
    run.status("done", bullets=system.playbook.count("\n["))


if __name__ == "__main__":
    main()
