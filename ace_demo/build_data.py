"""Turn the paper's ACE runs (results5/runs/<task>__ace__s0) into data files for the ACE demo website.

For every training step it records what happened and when: the input, the generator's answer, each reflection,
each retry, the bullets the curator added and the answer after curation. Times are seconds since the first
training call, taken from the call logs (start = logged time - call duration), so the site can replay the run
in real time. Correctness uses the study's pre-registered scorer (ltpo.study.Task.parse).

usage: .venv/bin/python3 ace_demo/build_data.py            -> ace_demo/data/<task>.js
"""
import glob, json, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ltpo.study import Task

OUT = os.path.join(ROOT, "ace_demo", "data")
TASKS = ["goemotions", "ledgar", "finer", "ctibench"]
NAMES = {"goemotions": "GoEmotions", "ledgar": "LEDGAR", "finer": "FiNER", "ctibench": "CTIBench"}
INPUT = {"goemotions": "Reddit comment", "ledgar": "Contract provision", "finer": "Financial filing sentence",
         "ctibench": "CVE description"}
BULLET = re.compile(r"^\[([a-z]+-\d+)\] helpful=(\d+) harmful=(\d+) :: (.*)$")
CALL = re.compile(r"^train_e_1_s_(\d+)(?:_(.*))?$")


def paper_numbers():
    """ACE start-prompt and optimized test accuracy per task, from the paper's main table."""
    out = {}
    for line in open(os.path.join(ROOT, "paper_ieee", "sections", "tables", "tab_main.tex")):
        cells = [c.strip() for c in line.split("&")]
        for t, name in NAMES.items():
            if cells and cells[0] == name:
                out[t] = (float(cells[4]), float(cells[5]))
    return out


def js(text):
    """Parse a JSON object out of an LLM response (tolerates code fences and surrounding text)."""
    if not text:
        return {}
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        return {}
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        m = re.search(r'"final_answer"\s*:\s*"([^"]*)"', text)
        return {"final_answer": m.group(1)} if m else {}


def between(text, a, b):
    i = text.find(a)
    if i < 0:
        return ""
    i += len(a)
    j = text.find(b, i)
    return text[i:j if j >= 0 else None]


def playbook(prompt):
    """Bullets in a generator prompt's playbook: id -> (section, helpful, harmful, text)."""
    pb, sec, out = between(prompt, "**Playbook:**\n", "\n**Reflection:**"), "", {}
    for line in pb.splitlines():
        if line.startswith("## "):
            sec = line[3:].strip()
        m = BULLET.match(line.strip())
        if m:
            out[m.group(1)] = (sec, int(m.group(2)), int(m.group(3)), m.group(4))
    return out


def load_calls(log_dir, cache=None):
    """ACE call logs in log_dir, grouped by training step and call kind; plus the validation-eval calls.
    cache (dict path -> parsed log) avoids re-reading files when a live run is polled."""
    calls, evals = defaultdict(dict), []
    for p in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        d = cache.get(p) if cache is not None else None
        if d is None:
            try:
                d = json.load(open(p))
            except (json.JSONDecodeError, OSError):          # a live run may be mid-write; read it next time
                continue
            end = datetime.fromisoformat(d["datetime"])
            d["_end"], d["_start"] = end, end - timedelta(seconds=float(d.get("total_time") or 0))
            if cache is not None:
                cache[p] = d
        if "test_eval" in d["call_id"]:
            evals.append(d)
            continue
        m = CALL.match(d["call_id"])
        if not m:
            continue
        kind = (d["role"] if not m.group(2) else m.group(2)) if d["role"] != "reflector" else \
            ("reflect_correct" if m.group(2) == "reflect_on_correct" else "reflect_" + m.group(2).split("_")[-1])
        calls[int(m.group(1))][kind] = d
    return calls, evals


PENDING = 1e12                                               # end time of a call that has not finished yet


def next_call(ev):
    """The call ACE makes after the last finished one (ACE's offline loop: reflect up to 3 rounds, curate, re-answer)."""
    last = ev[-1]
    if last["k"] == "gen":
        return dict(k="ref", r=-1 if last["ok"] else 0)
    if last["k"] == "ref":
        return dict(k="cur") if last["r"] < 0 else dict(k="retry", r=last["r"])
    if last["k"] == "retry":
        return dict(k="cur") if last["ok"] or last["r"] >= 2 else dict(k="ref", r=last["r"] + 1)
    return dict(k="post")


def convert(calls, target, T, t0, train_count, live=False, inputs=None):
    """Turn grouped call logs into the site's steps, bullets, sections and counter changes.
    target: step -> true label. live=True accepts unfinished steps: the curator's bullets appear once the
    post-curation answer is logged (that prompt holds the updated playbook), and an unfinished step ends with
    a pending event for the call ACE is making now."""
    sec = lambda dt: round((dt - t0).total_seconds(), 2)
    ok = lambda ans, y: T.parse(ans) == y
    sections, bullets, steps, counter_events = [], [], [], []
    for n in sorted(calls):
        c = calls[n]
        if "gen_initial" not in c:
            continue
        y = target[n]
        g0 = c["gen_initial"]
        x = between(g0["prompt"], "**Context:**\n", "\n\n**Answer in this exact JSON format").strip() or (inputs or {}).get(n, "")
        before = playbook(g0["prompt"])
        r0 = js(g0["response"])
        ev = [dict(k="gen", s=sec(g0["_start"]), e=sec(g0["_end"]), ans=str(r0.get("final_answer", "")).strip(),
                   ok=ok(r0.get("final_answer"), y), cite=[b for b in r0.get("bullet_ids", []) if b in before])]
        rounds = sorted(int(k.split("_")[1]) for k in c if k.startswith("reflect_") and k != "reflect_correct")
        refl_keys = ["reflect_correct"] if "reflect_correct" in c else [f"reflect_{r}" for r in rounds]
        outcome = 0 if ev[0]["ok"] else 2
        for rk in refl_keys:
            rd = c[rk]
            rj = js(rd["response"])
            ev.append(dict(k="ref", r=-1 if rk == "reflect_correct" else int(rk.split("_")[1]),
                           s=sec(rd["_start"]), e=sec(rd["_end"]), ki=rj.get("key_insight", ""),
                           ei=rj.get("error_identification", ""), rc=rj.get("root_cause_analysis", ""),
                           ca=rj.get("correct_approach", ""), tags=rj.get("bullet_tags", []) or []))
            if rk != "reflect_correct":
                gk = f"post_reflect_round_{rk.split('_')[1]}"
                if gk in c:
                    gr = c[gk]
                    rr = js(gr["response"])
                    good = ok(rr.get("final_answer"), y)
                    ev.append(dict(k="retry", r=int(rk.split("_")[1]), s=sec(gr["_start"]), e=sec(gr["_end"]),
                                   ans=str(rr.get("final_answer", "")).strip(), ok=good,
                                   cite=[b for b in rr.get("bullet_ids", []) if b in before]))
                    if good:
                        outcome = 1
        after = before
        if "curator" in c and ("post_curate" in c or not live):
            cd = c["curator"]
            pc = c.get("post_curate")
            after = playbook(pc["prompt"]) if pc else before
            added = [b for b in after if b not in before]
            for b in added:
                s_name = after[b][0]
                if s_name not in sections:
                    sections.append(s_name)
                bullets.append(dict(id=b, s=sections.index(s_name), x=after[b][3], a=n, t=sec(cd["_end"])))
            cj = js(cd["response"])
            ev.append(dict(k="cur", s=sec(cd["_start"]), e=sec(cd["_end"]), add=added,
                           why=(cj.get("reasoning") or "")[:900]))
            for b, v in after.items():                     # helpful/harmful counter changes during this step
                if b in before and (v[1], v[2]) != (before[b][1], before[b][2]):
                    first_ref = next((e for e in ev if e["k"] == "ref"), ev[-1])
                    counter_events.append(dict(id=b, t=first_ref["e"], h=v[1], x=v[2], a=n))
        if "post_curate" in c:
            pc = c["post_curate"]
            pj = js(pc["response"])
            ev.append(dict(k="post", s=sec(pc["_start"]), e=sec(pc["_end"]), ans=str(pj.get("final_answer", "")).strip(),
                           ok=ok(pj.get("final_answer"), y)))
        finished = "post_curate" in c
        if live and not finished:
            ev.append(dict(next_call(ev), s=ev[-1]["e"], e=PENDING, pending=True))
        steps.append(dict(n=n, x=x, y=y, yc=train_count.get(y, 0), o=outcome if finished or not live else None,
                          s=ev[0]["s"], e=max(e["e"] for e in ev), ev=ev))
    return steps, bullets, sections, counter_events


def build(task):
    run = glob.glob(os.path.join(ROOT, "results5", "runs", f"{task}__ace__s0", "ace", "ace_run_*"))[0]
    T = Task(task)
    train_count = Counter(r["y"] for r in T.train)
    calls, evals = load_calls(os.path.join(run, "detailed_llm_logs"))
    prepost = {r["step"]: r for r in json.load(open(os.path.join(run, "pre_train_post_train_results.json")))}
    t0 = calls[1]["gen_initial"]["_start"]
    sec = lambda dt: round((dt - t0).total_seconds(), 2)
    steps, bullets, sections, counter_events = convert(calls, {n: r["target"] for n, r in prepost.items()}, T, t0,
                                                       train_count)
    for st in steps:                                        # our scorer agrees with ACE's own log on every step
        assert st["ev"][0]["ok"] == prepost[st["n"]]["pre_train_result"]["is_correct"], (task, st["n"])

    # validation checks every 100 steps: the window between that step's end and the next step's start
    tr = json.load(open(os.path.join(run, "train_results.json")))["results"]
    ev_end = max((sec(d["_end"]) for d in evals), default=None)
    by_n = {s["n"]: s for s in steps}
    val = []
    for r in tr:
        k = r["step"]
        if k not in by_n:
            continue
        a = by_n[k]["e"]
        b = by_n[k + 1]["s"] if k + 1 in by_n else max(a, ev_end or a)
        val.append(dict(step=k, acc=round(100 * r["val_result"]["accuracy"], 1), s=a, e=b))
    start, end = paper_numbers()[task]
    return dict(task=task, name=NAMES[task], input=INPUT[task], question=f"{T.instruction} {T.answer}",
                n_labels=len(T.labels), n_train=len(T.train), n_val=len(T.val), started=t0.isoformat(timespec="seconds"),
                duration=max(max(s["e"] for s in steps), max((v["e"] for v in val), default=0)),
                start_acc=start, end_acc=end, sections=sections, bullets=bullets, counters=counter_events,
                val=val, steps=steps)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for t in sys.argv[1:] or TASKS:
        d = build(t)
        with open(os.path.join(OUT, f"{t}.js"), "w") as f:
            f.write("window.ACE_RUNS = window.ACE_RUNS || {};\n")
            f.write(f"window.ACE_RUNS[{json.dumps(t)}] = {json.dumps(d, ensure_ascii=False, separators=(',', ':'))};\n")
        o = Counter(s["o"] for s in d["steps"])
        print(f"{t}: {len(d['steps'])} steps, {len(d['bullets'])} bullets, {len(d['counters'])} counter changes, "
              f"outcomes {dict(o)}, {d['duration'] / 60:.1f} min, sections {d['sections']}, "
              f"{os.path.getsize(os.path.join(OUT, t + '.js')) / 1e6:.2f} MB")
