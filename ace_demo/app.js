/* ACE playbook replay: plays back a real ACE run from its call logs (data/<task>.js, built by build_data.py).
   Every frame is a pure function of the run time r (seconds since the first training call), so the same page
   drives the interactive player and the video renderer (render_video.py calls window.demo.frame(p)). */
(() => {
  'use strict';
  const P = new URLSearchParams(location.search);
  const VIDEO = P.get('video');                         // 'realtime' | 'fast' | null (interactive)
  const ORDER = ['goemotions', 'ctibench', 'ledgar', 'finer'];
  const LABELS = { goemotions: 'emotions', ledgar: 'provision types', finer: 'XBRL tags' };
  const VIDEO_LEN = 180, VIDEO_IN = 5;
  const VIDEO_OUT = { realtime: 5, fast: 8 };
  const NEW = '#f5b400', TILE = '#8396b1', NEWBG = '#ffe9a3';

  const $ = (s, el = document) => el.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s);
  const secName = s => s.charAt(0) + s.slice(1).toLowerCase();
  const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  const fmt = s => {
    s = Math.max(0, Math.floor(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
    return `${h}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}`;
  };
  const dur = s => { const m = Math.round(s / 60); return m >= 60 ? `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ''}` : `${m} min`; };
  const countLE = (arr, key, r) => {                     // number of leading items with key <= r
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (key(arr[m]) <= r) lo = m + 1; else hi = m; }
    return lo;
  };
  const chip = (ok, fixed) => ok ? '<span class="chip ok">✓ right</span>'
    : fixed ? '<span class="chip fix">↻ fixed</span>' : '<span class="chip bad">✗ wrong</span>';
  const SHORT = ['<span class="chip ok">✓ right</span>', '<span class="chip fix">↻ fixed</span>', '<span class="chip bad">✗ wrong</span>'];
  const OUTCOME = ['<span class="chip ok">✓ right first try</span>', '<span class="chip fix">↻ fixed after reflection</span>',
                   '<span class="chip bad">✗ still wrong</span>'];

  let D = null;
  const S = { r: 0, playing: false, speed: 1, follow: true, view: 'auto', last: 0 };
  const ui = {};

  // ------------------------------------------------------------------ data
  function prepare() {
    if (D._ready) return;
    D.byId = {};
    D.bullets.forEach((b, i) => { b.i = i; b.cnt = []; D.byId[b.id] = b; });
    D.counters.forEach(c => D.byId[c.id] && D.byId[c.id].cnt.push(c));
    D.withCnt = D.bullets.filter(b => b.cnt.length);
    D.cumFirst = [0];
    D.steps.forEach(s => {
      D.cumFirst.push(D.cumFirst[D.cumFirst.length - 1] + (s.o === 0 ? 1 : 0));
      s.cur = s.ev.find(e => e.k === 'cur');
      s.nadd = s.cur ? s.cur.add.length : 0;
    });
    D.fit = D.duration / (VIDEO_LEN - VIDEO_IN - VIDEO_OUT.fast);
    D.taskLine = D.task === 'ctibench' ? 'Task: map the CVE description to a CWE weakness ID (any CWE ID counts as an answer).'
      : `Task: ${D.question.split('. ')[0]}. One of ${D.n_labels} ${LABELS[D.task]}.`;
    D._ready = true;
  }

  // ------------------------------------------------------------------ build the DOM for one run
  function build() {
    $('#sub').innerHTML = D.live ? `<b>Live</b> ACE run on <b>${D.name}</b> · ${esc(D.input)} → ${D.task === 'ctibench' ? 'CWE ID' : 'one of ' + D.n_labels + ' ' + LABELS[D.task]}`
      + ` · first ${D.steps.length} training examples · ${esc(D.model)}` : `Replay of our real ACE run on <b>${D.name}</b> · ${esc(D.input)} → ${D.task === 'ctibench' ? 'CWE ID' : 'one of ' + D.n_labels + ' ' + LABELS[D.task]}`
      + ` · ${D.steps.length} training examples · <code>results5/runs/${D.task}__ace__s0</code>`;
    $('#striplast').textContent = `Training example ${D.steps.length}`;

    // tiles: one block per playbook section, every bullet has a fixed slot (hidden until added)
    const tiles = $('#tiles');
    const per = D.sections.map((_, k) => D.bullets.filter(b => b.s === k));
    const W = tiles.clientWidth || 1036, H = 246, gap = 3, lab = 26;
    let ts = 30;
    for (; ts > 6; ts--) {
      const row = Math.floor((W + gap) / (ts + gap));
      const rows = per.reduce((a, l) => a + Math.max(1, Math.ceil(l.length / row)), 0);
      if (rows * (ts + gap) + D.sections.length * (lab + 8) <= H) break;
    }
    tiles.style.setProperty('--ts', ts + 'px');
    tiles.innerHTML = D.sections.map((s, k) => `<div class="tsec"><div class="sectionlbl">${esc(secName(s))} · <b data-sc="${k}">0</b></div>`
      + `<div class="tgrid">${per[k].map(b => `<div class="t" data-i="${b.i}" title="${esc(b.id + ': ' + b.x)}"></div>`).join('')}</div></div>`).join('');
    ui.tiles = []; tiles.querySelectorAll('.t').forEach(t => { ui.tiles[+t.dataset.i] = t; });
    ui.secCounts = [...tiles.querySelectorAll('[data-sc]')];

    // full playbook text, grouped by section in insertion order (how ACE stores it)
    const list = $('#list');
    list.innerHTML = '<div class="empty" id="pbempty">The playbook starts empty. ACE adds bullets as it learns from mistakes.</div>'
      + D.sections.map((s, k) => `<div class="lsec"><h3>${esc(secName(s))}</h3>${per[k].map(b =>
        `<div class="b" data-i="${b.i}"><span class="id">${b.id}</span>${esc(b.x)}<span class="cn">helpful 0 · harmful 0</span></div>`).join('')}</div>`).join('');
    ui.items = []; list.querySelectorAll('.b').forEach(b => { ui.items[+b.dataset.i] = b; });
    ui.secHeads = [...list.querySelectorAll('.lsec')];

    // outcome strip and validation marks
    $('#strip').innerHTML = D.steps.map((_, i) => `<div class="cell" data-i="${i}"></div>`).join('') + '<div id="playhead"></div>';
    ui.cells = [...$('#strip').querySelectorAll('.cell')];
    $('#valmarks').innerHTML = D.val.map(v => `<div class="vm pending" style="left:${(100 * (v.step - 0.5) / D.steps.length).toFixed(2)}%">`
      + `validation <b>${Math.round(v.acc)}%</b></div>`).join('');
    ui.vms = [...$('#valmarks').querySelectorAll('.vm')];

    Object.assign(ui, { vis: 0, fresh: new Map(), cite: new Set(), done: 0, curCell: -1, sig: '', feedSig: '', scrolled: -1, harm: '' });
    S.r = 0;
  }

  // ------------------------------------------------------------------ render one frame
  function render(r) {
    r = Math.max(0, Math.min(r, D.live && !(S.live && S.live.done) ? 1e9 : D.duration));
    S.r = r;
    if (!D.steps.length) {                                // live run whose examples have not been listed yet
      $('#detail').innerHTML = '<div class="empty">Starting ACE…</div>';
      $('#clock').textContent = fmt(r);
      return;
    }
    const si = Math.max(0, countLE(D.steps, s => s.s, r) - 1);
    const done = countLE(D.steps, s => s.e, r);
    const fast = S.view === 'feed' || (S.view === 'auto' && S.speed > 8);
    header(r, done);
    left(r, si, fast);
    playbook(r, si, fast);
    strip(r, si, done);
    $('#clock').textContent = fmt(r);
    $('#speedlabel').textContent = S.live && !S.live.done ? 'live · real time'
      : `of ${fmt(D.duration)} · ${S.speed === 1 ? 'real time (1×)' : `${Math.round(S.speed)}× speed`}`;
  }

  function header(r, done) {
    $('#st-done').innerHTML = `${done}<small> / ${D.steps.length}</small>`;
    $('#st-first').innerHTML = done ? `${Math.round(100 * D.cumFirst[done] / done)}%<small> · ${D.cumFirst[done]} of ${done}</small>` : '–';
    $('#st-bullets').textContent = countLE(D.bullets, b => b.t, r);
  }

  function evRow(step, e, r, isLatestRef) {
    const done = r >= e.e, live = !done;
    const wait = '<span class="dots"></span>';
    let role = 'gen', who = 'Generator', what = '', body = '';
    if (e.k === 'gen') {
      what = 'answers using the current playbook';
      body = done ? `<div class="res">Answer: <b>${esc(e.ans) || '(none)'}</b> ${chip(e.ok)}`
        + `<span class="truth">True label: <b>${esc(step.y)}</b> · ${plural(step.yc, 'training example')} with this label</span></div>`
        + (e.cite.length ? `<div class="cites">cited: ${e.cite.slice(0, 5).join('  ')}${e.cite.length > 5 ? '  …' : ''}</div>` : '') : wait;
    } else if (e.k === 'ref') {
      role = 'ref'; who = 'Reflector';
      what = e.r < 0 ? 'looks back at the correct answer' : `explains the mistake using the true label · round ${e.r + 1} of 3`;
      body = done ? `<div class="ki ${isLatestRef ? '' : 'one'}">${esc(e.ki || e.ca || '(no insight)')}</div>` : wait;
    } else if (e.k === 'retry') {
      what = 'tries again with the reflection';
      body = done ? `<div class="res">Answer: <b>${esc(e.ans) || '(none)'}</b> ${chip(e.ok)}</div>` : wait;
    } else if (e.k === 'cur') {
      role = 'cur'; who = 'Curator';
      what = 'decides what to write into the playbook';
      if (done) {
        const add = e.add.map(id => D.byId[id]).filter(Boolean);
        body = add.length ? `<div class="res">Added <b>${plural(add.length, 'bullet')}</b></div><ul class="added">`
          + add.slice(0, 3).map(b => `<li><span class="sec">${esc(secName(D.sections[b.s]))}</span>${esc(b.x)}</li>`).join('')
          + `</ul>${add.length > 3 ? `<div class="more">+ ${add.length - 3} more</div>` : ''}`
          : '<div class="res">No new bullets this time</div>';
      } else body = wait;
    } else if (e.k === 'post') {
      what = 'answers again with the updated playbook';
      body = done ? `<div class="res">Answer: <b>${esc(e.ans) || '(none)'}</b> ${chip(e.ok)}</div>` : wait;
    }
    return `<div class="ev ${live ? 'live' : ''}"><div class="role ${role}">${who}</div><div><div class="what">${what}</div>${body}</div></div>`;
  }

  function left(r, si, fast) {
    const step = D.steps[si];
    $('#detail').style.display = fast ? 'none' : 'flex';
    $('#ticker').style.display = fast ? 'flex' : 'none';
    const vis = step.ev.filter(e => e.s <= r);
    const nDone = vis.filter(e => r >= e.e).length;
    const sig = `${fast}|${si}|${vis.length}|${nDone}|${fast ? countLE(D.steps, s => s.e, r) : ''}`;
    if (sig !== ui.sig) {
      ui.sig = sig;
      if (!fast) {
        const refs = vis.filter(e => e.k === 'ref');
        const latestRef = refs[refs.length - 1];
        const finished = r >= step.e;
        $('#detail').innerHTML = `<div class="stephead"><span>Training example <b>${step.n}</b> <span class="of">of ${D.steps.length}</span></span>`
          + `${finished ? OUTCOME[step.o] : (vis.length && r >= step.ev[0].e ? chip(step.ev[0].ok) : '')}</div>`
          + `<div class="input"><div class="lbl">${esc(D.input)}</div><div class="txt">${esc(step.x)}</div></div>`
          + `<div class="taskline">${esc(D.taskLine)}</div>`
          + `<div class="flow"><div class="scroller">${vis.map(e => evRow(step, e, r, e === latestRef)).join('')}</div></div>`;
        const fl = $('#detail .flow'), sc = $('#detail .scroller');
        sc.style.marginTop = Math.min(0, fl.clientHeight - sc.offsetHeight - 10) + 'px';   // keep the newest event in view
      } else {
        const rows = [];
        for (let i = si; i >= 0 && rows.length < 13; i--) {
          const s = D.steps[i], g = s.ev[0], fin = r >= s.e, gd = r >= g.e;
          const ch = fin ? SHORT[s.o] : '<span class="chip wait">…</span>';
          const pa = gd ? `answered <b>${esc(clip(g.ans || '(none)', 40))}</b>${g.ok ? '' : ` · true <b>${esc(clip(s.y, 40))}</b>`}`
            + (fin ? ` · ${s.nadd ? `<b>+${s.nadd}</b> bullet${s.nadd === 1 ? '' : 's'}` : 'no new bullets'}` : '') : 'generator answering…';
          rows.push(`<div class="tr ${i === si ? 'cur' : ''}" data-step="${i}"><span class="n">#${s.n}</span><span class="tx">${ch}${esc(clip(s.x, 140))}</span><span class="pa">${pa}</span></div>`);
        }
        const cur = step.ev.filter(e => e.s <= r && r < e.e)[0];
        const now = cur ? { gen: 'Generator answering', ref: 'Reflector reflecting', retry: 'Generator retrying', cur: 'Curator writing', post: 'Generator re-answering' }[cur.k] : '';
        $('#ticker').innerHTML = `<div class="tickhead"><span>Training example <b>${step.n}</b> <span class="now">of ${D.steps.length}</span></span><span class="now">${now}</span></div>` + rows.join('');
      }
    }
    const t = r / S.speed;                                // playback seconds: dots animate at the same pace at any speed
    document.querySelectorAll('.dots').forEach(d => { d.textContent = '•'.repeat(1 + (Math.floor(t * 2.5) % 3)); });

    const v = D.val.find(v => r >= v.s && r <= v.e + 6 * S.speed);
    const vb = $('#valbanner');
    vb.classList.toggle('on', !!v);
    if (v) vb.innerHTML = r < v.e ? `Pausing training to check the playbook on ${D.n_val} validation examples <span class="dots">${'•'.repeat(1 + (Math.floor(t * 2.5) % 3))}</span>`
      : `Validation check after ${v.step} examples: <b>${Math.round(v.acc)}%</b> correct on ${D.n_val} held-out examples`;
  }

  function playbook(r, si, fast) {
    const vis = countLE(D.bullets, b => b.t, r);
    if (vis !== ui.vis) {
      for (let i = Math.min(vis, ui.vis); i < Math.max(vis, ui.vis); i++) {
        const on = i < vis;
        ui.tiles[i].classList.toggle('on', on);
        ui.items[i].classList.toggle('on', on);
      }
      ui.vis = vis;
      const per = D.sections.map(() => 0);
      for (let i = 0; i < vis; i++) per[D.bullets[i].s]++;
      ui.secCounts.forEach((el, k) => { el.textContent = per[k]; el.closest('.tsec').style.display = per[k] ? '' : 'none'; });
      ui.secHeads.forEach((el, k) => { el.style.display = per[k] ? '' : 'none'; });
      $('#pbempty').style.display = vis ? 'none' : '';
      $('#pbcount').textContent = vis ? `${plural(vis, 'bullet')} in ${plural(per.filter(Boolean).length, 'section')}` : 'empty';
    }
    // newly added bullets glow yellow and fade over 7 s of playback
    const hl = (fast ? 2.5 : 7) * S.speed, fresh = new Map();
    for (let i = vis - 1; i >= 0 && r - D.bullets[i].t < hl; i--) fresh.set(i, 1 - (r - D.bullets[i].t) / hl);
    for (const i of ui.fresh.keys()) if (!fresh.has(i)) { ui.tiles[i].style.background = ''; ui.items[i].style.background = ''; }
    for (const [i, k] of fresh) {
      const p = Math.round(100 * Math.min(1, k * 1.5));
      ui.tiles[i].style.background = `color-mix(in srgb, ${NEW} ${p}%, ${TILE})`;
      ui.items[i].style.background = `color-mix(in srgb, ${NEWBG} ${p}%, white)`;
    }
    ui.fresh = fresh;
    // bullets the generator cited in its latest answer for the current example
    const step = D.steps[si];
    let cite = [];
    if (r <= step.e) for (const e of step.ev) if ((e.k === 'gen' || e.k === 'retry') && r >= e.e) cite = e.cite;
    const cs = new Set(cite.map(id => D.byId[id] && D.byId[id].i).filter(i => i !== undefined && i < vis));
    for (const i of ui.cite) if (!cs.has(i)) { ui.tiles[i].classList.remove('cite'); ui.items[i].classList.remove('cite'); }
    for (const i of cs) { ui.tiles[i].classList.add('cite'); ui.items[i].classList.add('cite'); }
    ui.cite = cs;
    // helpful / harmful counters (the reflector's bullet tags)
    let hs = '';
    for (const b of D.withCnt) {
      const c = b.cnt.filter(c => c.t <= r).pop();
      const h = c ? c.h : 0, x = c ? c.x : 0;
      hs += `${b.i}:${h}:${x}|`;
      ui.tiles[b.i].classList.toggle('harm', x > 0);
      const cn = ui.items[b.i].querySelector('.cn');
      cn.textContent = `helpful ${h} · harmful ${x}`;
      cn.classList.toggle('harm', x > 0);
    }
    // text view
    $('#list').style.display = fast ? 'none' : '';
    $('#feed').style.display = fast ? 'block' : 'none';
    $('#listtitle').textContent = fast ? 'Latest additions, newest first' : 'Full playbook text';
    document.querySelectorAll('.ctl [data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === (fast ? 'feed' : 'full')));
    $('#follow').classList.toggle('on', S.follow);
    if (fast) {
      const sig = `${vis}`;
      if (sig !== ui.feedSig) {
        ui.feedSig = sig;
        const rows = [];
        for (let i = vis - 1; i >= 0 && rows.length < 9; i--) {
          const b = D.bullets[i];
          rows.push(`<div class="f" data-i="${i}"><div class="meta">${esc(secName(D.sections[b.s]))} · added at example ${b.a}</div><div class="x">${esc(b.x)}</div></div>`);
        }
        $('#feed').innerHTML = rows.length ? rows.join('') : '<div class="empty">No bullets yet.</div>';
        ui.feedRows = [...$('#feed').querySelectorAll('.f')];
      }
      ui.feedRows.forEach(el => {
        const i = +el.dataset.i;
        el.style.background = fresh.has(i) ? `color-mix(in srgb, ${NEWBG} ${Math.round(100 * Math.min(1, fresh.get(i) * 1.5))}%, white)` : '';
      });
    } else if (S.follow && vis && ui.scrolled !== vis) {
      ui.scrolled = vis;
      const el = ui.items[vis - 1], list = $('#list');
      list.scrollTop = Math.max(0, el.offsetTop - list.clientHeight * 0.45);
    }
  }

  function strip(r, si, done) {
    if (done !== ui.done) {
      for (let i = Math.min(done, ui.done); i < Math.max(done, ui.done); i++) {
        ui.cells[i].className = 'cell' + (i < done ? ' o' + D.steps[i].o : '');
      }
      ui.done = done;
    }
    if (ui.curCell >= 0 && ui.curCell !== si) ui.cells[ui.curCell].classList.remove('now');
    ui.curCell = si;
    ui.cells[si].classList.toggle('now', si >= done);
    const ph = $('#playhead');
    const step = D.steps[si], f = Math.min(1, Math.max(0, (r - step.s) / Math.max(1e-6, step.e - step.s)));
    ph.style.left = `${(100 * (si + f) / D.steps.length).toFixed(3)}%`;
    ui.vms.forEach((el, k) => el.classList.toggle('pending', r < D.val[k].e));
  }

  // ------------------------------------------------------------------ overlay cards (intro / outro / about)
  const roles = () => `<div class="roles">
      <div><span class="role gen">Generator</span><p>Answers each training example, reading the playbook.</p></div>
      <div><span class="role ref">Reflector</span><p>Sees the true label and explains what went wrong (or why the answer was right). If wrong, the generator retries, up to 3 rounds.</p></div>
      <div><span class="role cur">Curator</span><p>Turns the reflection into new bullets and adds them to the playbook.</p></div></div>`;
  const keys = `<div class="keys"><span><i class="sq o0"></i>right on first try</span><span><i class="sq o1"></i>fixed after reflection</span><span><i class="sq o2"></i>still wrong after 3 reflections</span></div>`;

  function card(kind) {
    const n = D.steps.length, B = D.bullets.length;
    if (kind === 'intro-realtime') return `<div class="card"><h1>ACE on ${D.name}: the first 3 minutes, in real time</h1>
      <div class="lead">Nothing here is sped up. Each step appears at the moment it happened in our run, starting from an empty playbook.</div>${roles()}${keys}
      <div class="src">Replayed from the run's own call logs: results5/runs/${D.task}__ace__s0</div></div>`;
    if (kind === 'intro-fast') return `<div class="card"><h1>ACE on ${D.name}: the whole run in 3 minutes</h1>
      <div class="lead">${n} training examples and ${dur(D.duration)} of real time, shown at ${Math.round(D.fit)}× speed. Watch the playbook grow from empty to ${B} bullets.</div>${roles()}${keys}
      <div class="src">Replayed from the run's own call logs: results5/runs/${D.task}__ace__s0</div></div>`;
    if (kind === 'outro-realtime') {
      const r = VIDEO_LEN - VIDEO_IN - VIDEO_OUT.realtime, k = countLE(D.steps, s => s.e, r), b = countLE(D.bullets, x => x.t, r);
      return `<div class="card"><h1>That was ${plural(k, 'example')} in 3 minutes</h1>
        <div class="lead">At this pace the full run took ${dur(D.duration)} for ${n} training examples. The playbook went from empty to ${b} bullets in these 3 minutes, and to ${B} by the end of the run.</div></div>`;
    }
    if (kind === 'outro-fast') {
      const first = D.cumFirst[n];
      return `<div class="card"><h1>The finished playbook: ${B} bullets</h1>
        <div class="lead">Built from ${n} training examples in ${dur(D.duration)}.</div>
        <div class="bigs">
          <div><div class="k">Right on first try during training</div><div class="v">${Math.round(100 * first / n)}%</div><div class="s">${first} of ${n} examples, answered with the playbook as it was at the time</div></div>
          <div><div class="k">Validation accuracy</div><div class="v">${D.val.map(v => Math.round(v.acc) + '%').join(' · ')}</div><div class="s">after ${D.val.map(v => v.step).join(', ')} examples (${D.n_val} held-out examples)</div></div>
          <div><div class="k">Test accuracy (paper)</div><div class="v">${D.start_acc.toFixed(1)}% → ${D.end_acc.toFixed(1)}%</div><div class="s">start prompt → with the final ACE playbook</div></div>
        </div></div>`;
    }
    const replay = `<button class="go" id="go">Watch our recorded ${esc(REC.name)} run</button>`;
    if (!CFG) return `<div class="card"><h1>How ACE builds its playbook</h1>
      <div class="lead">A replay of our real ACE run on ${REC.name}, step by step, from its call logs. Press play, change the speed, or click any example or bullet.</div>${roles()}${keys}
      ${replay}<div class="src">Keys: space = play / pause · ← → = previous / next example · results5/runs/${REC.task}__ace__s0</div></div>`;
    const opt = (v, l, sel) => `<option value="${esc(v)}" ${sel ? 'selected' : ''}>${esc(l)}</option>`;
    return `<div class="card"><h1>How ACE builds its playbook</h1>
      <div class="lead">Run ACE live on a few training examples with your own OpenAI key, or watch one of our recorded runs.</div>${roles()}
      <div class="live"><h2>Run ACE live</h2>
        <div class="lf">
          <label>Dataset<select id="lv-task">${CFG.tasks.map(t => opt(t.id, t.name, t.id === REC.task)).join('')}</select></label>
          <label>Examples<input id="lv-n" class="num" type="number" min="1" max="${CFG.max_examples}" value="${Math.min(5, CFG.max_examples)}"></label>
          <label>Model<select id="lv-model">${CFG.models.map(m => opt(m, m)).join('')}</select></label>
          <label>OpenAI API key<input id="lv-key" class="key" type="password" autocomplete="off" spellcheck="false" placeholder="sk-…"></label>
          ${CFG.owner_key ? '<label>or demo password<input id="lv-pw" class="num" style="width:180px" type="password" autocomplete="off"></label>' : ''}
          <button class="go" id="lv-go">Start live run</button>
        </div>
        <div class="lv-msg" id="lv-msg"></div>
        <div class="src">Your key goes only to this server, is used for this one run and is never stored. About 20 seconds and roughly 1 cent per example; a run stops at $${CFG.cap.toFixed(2)}.</div>
      </div>
      <div class="alt">or ${replay}</div></div>`;
  }

  function showOverlay(kind, opacity = 1) {
    const o = $('#overlay');
    if (!kind || opacity <= 0) { o.classList.remove('on'); ui.ov = ''; return; }
    if (ui.ov !== kind) {
      o.innerHTML = card(kind); ui.ov = kind;
      const g = $('#go');
      if (g) g.onclick = () => { showOverlay(null); if (D.live) { setTask(REC.task); } play(true); };
      const lg = $('#lv-go');
      if (lg) lg.onclick = startLive;
    }
    o.classList.add('on');
    o.style.opacity = opacity;
  }

  // ------------------------------------------------------------------ live runs (served by live/server.py)
  let CFG = null, REC = null;                            // server config; the recorded run shown by default
  const toast = (msg, ms) => {
    $('#toasttext').textContent = msg; $('#toast').classList.add('on');
    clearTimeout(toast.t); if (ms) toast.t = setTimeout(() => $('#toast').classList.remove('on'), ms);
  };
  async function startLive() {
    const val = id => ($(id) ? $(id).value : '');
    const body = { task: val('#lv-task'), n: +val('#lv-n'), model: val('#lv-model'), api_key: val('#lv-key'), password: val('#lv-pw') };
    $('#lv-msg').textContent = 'Starting…';
    let res, j = {};
    try {
      res = await fetch('api/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      j = await res.json().catch(() => ({}));
    } catch (e) { $('#lv-msg').textContent = 'Could not reach the server.'; return; }
    if (!res.ok) { $('#lv-msg').textContent = typeof j.detail === 'string' ? j.detail : `Error ${res.status}`; return; }
    if ($('#lv-key')) $('#lv-key').value = '';          // the page keeps no copy of the key
    play(false);
    S.live = { id: j.id, offset: performance.now() / 1000, done: false };
    S.speed = 1; S.view = 'auto';
    document.body.classList.add('living');
    showOverlay(null);
    $('#livestat').textContent = 'starting ACE…';
    const es = new EventSource(`api/runs/${j.id}/events`);
    S.live.es = es;
    es.onmessage = e => liveUpdate(JSON.parse(e.data));
    es.addEventListener('end', () => { es.close(); liveEnd(); });
    es.onerror = () => { if (es.readyState === 2 && !S.live.done) { toast('Lost the connection to the run.'); liveEnd(); } };
  }
  function liveUpdate(m) {
    const fresh = !D || !D.live || D._rid !== S.live.id;
    const structural = fresh || m.bullets.length !== D.bullets.length || m.sections.length !== D.sections.length
      || m.steps.length !== D.steps.length;
    m._rid = S.live.id; m.duration = 1e9;
    D = m; prepare();
    if (structural) build(); else ui.sig = '';
    S.live.offset = performance.now() / 1000 - m.now;
    S.live.status = m.status;
    const done = m.steps.filter(s => s.e < 1e11).length;
    $('#livestat').textContent = `${done} of ${m.steps.length} examples · ${m.bullets.length} bullets · $${(m.status.dollars || 0).toFixed(3)} spent`;
    if (m.status.state === 'error' || m.status.state === 'stopped') toast(m.status.message || 'The run stopped.');
  }
  function liveEnd() {
    if (!S.live || S.live.done) return;
    S.live.done = true;
    document.body.classList.remove('living');
    if (D && D.live) {
      D.steps = D.steps.filter(s => s.ev.length);         // keep the examples that ran
      D.duration = Math.max(0.1, ...D.steps.map(s => s.e).filter(e => e < 1e11), ...D.bullets.map(b => b.t));
      D._ready = false; prepare(); build(); speeds();
      const st = S.live.status || {};
      if (st.state === 'done') toast(`Finished: ${D.steps.length} examples, ${D.bullets.length} bullets, $${(st.dollars || 0).toFixed(3)}. Press Play to replay it at any speed.`, 15000);
      render(D.duration);
    }
  }

  // ------------------------------------------------------------------ interactive controls
  const SPEEDS = () => [[1, '1× real time'], [5, '5×'], [20, '20×'], [D.fit, `whole run in 3 min (${Math.round(D.fit)}×)`], [200, '200×']];
  function speeds() {
    $('#speeds').innerHTML = '<span class="lbl">Speed</span>' + SPEEDS().map(([v, l]) =>
      `<button data-sp="${v}" class="${Math.abs(v - S.speed) < 1e-6 ? 'on' : ''}">${l}</button>`).join('');
  }
  function play(on) {
    S.playing = on ?? !S.playing;
    if (S.playing && S.r >= D.duration) S.r = 0;
    $('#play').textContent = S.playing ? 'Pause' : 'Play';
    S.last = performance.now();
  }
  function seek(r) { render(r); }
  function stepJump(d) {
    const si = Math.max(0, countLE(D.steps, s => s.s, S.r) - 1);
    const to = Math.min(D.steps.length - 1, Math.max(0, si + d));
    seek(D.steps[to].s + 0.001);
  }
  function setTask(t) {
    D = window.ACE_RUNS[t]; REC = D;
    prepare(); build(); speeds(); render(0);
  }
  function wire() {
    $('#task').innerHTML = ORDER.filter(t => window.ACE_RUNS[t]).map(t => `<option value="${t}">${window.ACE_RUNS[t].name}</option>`).join('');
    $('#task').value = D.task;
    $('#task').onchange = e => { play(false); setTask(e.target.value); history.replaceState(null, '', `?task=${e.target.value}`); };
    $('#play').onclick = () => play();
    $('#newrun').onclick = () => { play(false); ui.ov = ''; showOverlay('about'); };
    $('#stoprun').onclick = () => { if (S.live) fetch(`api/runs/${S.live.id}/stop`, { method: 'POST' }); };
    $('#toastx').onclick = () => $('#toast').classList.remove('on');
    $('#prev').onclick = () => stepJump(-1);
    $('#next').onclick = () => stepJump(1);
    $('#speeds').onclick = e => { const b = e.target.closest('[data-sp]'); if (b) { S.speed = +b.dataset.sp; speeds(); render(S.r); } };
    document.querySelectorAll('.ctl [data-view]').forEach(b => { b.onclick = () => { S.view = b.dataset.view; ui.sig = ''; render(S.r); }; });
    $('#follow').onclick = () => { S.follow = !S.follow; ui.scrolled = -1; render(S.r); };
    $('#list').addEventListener('wheel', () => { if (S.follow) { S.follow = false; render(S.r); } }, { passive: true });
    const scrub = e => {
      const rect = $('#strip').getBoundingClientRect();
      const i = Math.min(D.steps.length - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * D.steps.length)));
      seek(D.steps[i].s + 0.001);
    };
    $('#strip').addEventListener('mousedown', e => { scrub(e); const mv = ev => scrub(ev); addEventListener('mousemove', mv);
      addEventListener('mouseup', () => removeEventListener('mousemove', mv), { once: true }); });
    $('#ticker').onclick = e => { const row = e.target.closest('[data-step]'); if (row) { S.speed = 1; speeds(); seek(D.steps[+row.dataset.step].s + 0.001); } };
    const jumpToBullet = i => {
      const b = D.bullets[i];
      if (i >= ui.vis) { seek(b.t + 0.001); }
      S.view = 'full'; S.follow = false; ui.sig = ''; render(S.r);
      const el = ui.items[i], list = $('#list');
      list.scrollTop = Math.max(0, el.offsetTop - list.clientHeight * 0.4);
      document.querySelectorAll('.b.flash').forEach(x => x.classList.remove('flash'));
      el.classList.add('flash');
    };
    $('#tiles').onclick = e => { const t = e.target.closest('.t.on'); if (t) jumpToBullet(+t.dataset.i); };
    $('#feed').onclick = e => { const f = e.target.closest('.f'); if (f) jumpToBullet(+f.dataset.i); };
    $('#list').onclick = e => {                           // click a bullet: jump to the example where it was written
      const b = e.target.closest('.b'); if (!b) return;
      const x = D.bullets[+b.dataset.i];
      play(false); S.follow = false;
      const st = D.steps.find(s => s.n === x.a);
      if (st && st.cur) seek(st.cur.e + 0.001);
    };
    addEventListener('keydown', e => {
      if (['SELECT', 'INPUT'].includes(e.target.tagName) || (S.live && !S.live.done)) return;
      if (e.code === 'Space') { e.preventDefault(); showOverlay(null); play(); }
      if (e.code === 'ArrowRight') stepJump(1);
      if (e.code === 'ArrowLeft') stepJump(-1);
    });
    const tick = now => {
      if (S.live && !S.live.done && D.live) render(now / 1000 - S.live.offset);
      else if (S.playing) {
        const dt = Math.min(0.1, (now - S.last) / 1000);
        S.r += dt * S.speed;
        if (S.r >= D.duration) { S.r = D.duration; play(false); }
        render(S.r);
      }
      S.last = now;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function fit() {
    const s = Math.min(innerWidth / 1920, innerHeight / 1080);
    const st = $('#stage');
    st.style.transform = `translate(${(innerWidth - 1920 * s) / 2}px, ${(innerHeight - 1080 * s) / 2}px) scale(${s})`;
  }

  // ------------------------------------------------------------------ start
  addEventListener('resize', fit);
  fit();
  const task = P.get('task') && window.ACE_RUNS[P.get('task')] ? P.get('task') : 'goemotions';
  D = window.ACE_RUNS[task];
  prepare(); build();
  if (VIDEO) {
    document.body.classList.add('video');
    S.speed = VIDEO === 'fast' ? D.fit : 1;
    S.view = VIDEO === 'fast' ? 'feed' : 'full';
    const OUT = VIDEO_OUT[VIDEO], span = VIDEO_LEN - VIDEO_IN - OUT;
    window.demo = {
      length: VIDEO_LEN,
      frame(p) {                                          // p = seconds into the video
        const r = Math.min(Math.max(p - VIDEO_IN, 0), span) * S.speed;
        render(r);
        if (p < VIDEO_IN) showOverlay(`intro-${VIDEO}`, Math.min(1, (VIDEO_IN - p) / 0.6));
        else if (p > VIDEO_LEN - OUT) showOverlay(`outro-${VIDEO}`, Math.min(1, (p - (VIDEO_LEN - OUT)) / 0.6));
        else showOverlay(null);
        return { r, step: D.steps[Math.max(0, countLE(D.steps, s => s.s, r) - 1)].n };
      },
    };
    window.demo.frame(0);
  } else {
    REC = D;
    speeds(); wire(); render(0);
    fetch('api/config').then(r => (r.ok ? r.json() : null)).catch(() => null).then(c => {
      CFG = c;
      if (CFG) document.body.classList.add('served');
      ui.ov = ''; showOverlay('about');
    });
  }
})();
