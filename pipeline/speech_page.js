// Records a list of takes on https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts ("Create new dialog" open, signed in).
// Claude runs this in the page, then: bn.takes = await (await fetch(RAW_URL_OF season/takes/X.json)).json(); bn.season(); and later bn.save('X.json').
// Every finished recording is kept in the browser (IndexedDB "binnight"), so a reload loses nothing. Follow it with bn.log. About 80 s a take.
window.bn = {
  rec: {}, log: [], stop: false,
  w: ms => new Promise(r => setTimeout(r, ms)),
  bl: () => [...document.querySelectorAll('[aria-label="Speech block"]')],
  o: () => document.querySelector('.cdk-overlay-container'),
  src: () => (document.querySelector('audio') || {}).src || '',
  run: () => [...document.querySelectorAll('button')].find(b => /^\s*Run\b/.test(b.innerText)),
  name: b => b.querySelector('.voice-chip-label').innerText,
  type(el, t) { el.focus(); el.select && el.select(); document.execCommand('insertText', false, t); el.dispatchEvent(new Event('change', {bubbles: true})); },
  async add() { [...document.querySelectorAll('button')].find(b => /Add speech block/.test(b.innerText)).click(); await bn.w(500); },
  async del(k) { const n = bn.bl().length; [...bn.bl()[k].querySelectorAll('button')].pop().click(); await bn.w(400); if (bn.bl().length !== n - 1) throw Error('delete failed'); },
  async text(k, t) { const a = bn.bl()[k].querySelector('textarea'); bn.type(a, t); await bn.w(150); if (a.value !== t) throw Error('text ' + k); },
  async voice(k, name) {
    if (bn.name(bn.bl()[k]).endsWith('- ' + name)) return;
    bn.bl()[k].querySelector('.voice-chip').click(); await bn.w(900);
    const i = bn.o().querySelector('input[aria-label="Search voices"]'); i.focus(); i.value = name; i.dispatchEvent(new Event('input', {bubbles: true})); await bn.w(1200);
    const c = [...bn.o().querySelectorAll('button.voice-card-content')].find(b => b.getAttribute('aria-label') === name); if (!c) throw Error('no voice ' + name);
    c.click(); await bn.w(500); const x = bn.o().querySelector('button[aria-label="Close panel"]'); x && x.click(); await bn.w(600);
  },
  async style(k, t) {
    bn.bl()[k].querySelector('.attribute-chip').click(); await bn.w(600);
    const a = bn.o().querySelector('textarea'); bn.type(a, t); await bn.w(150);
    a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true})); a.blur(); await bn.w(300);
    const d = bn.o().querySelector('.cdk-overlay-backdrop'); d && d.click(); await bn.w(500);
    if (!bn.bl()[k].querySelector('.attribute-chip').innerText.startsWith(t.slice(0, 10))) throw Error('style ' + k);
  },
  // New blocks alternate between the two speakers, so for two lines in a row by one person an extra block is added and the wrong one removed.
  async build(take) {
    while (bn.bl().length > 1) await bn.del(bn.bl().length - 1);
    const vs = [...new Set(take.blocks.map(b => b.voice))], want = take.blocks.map(b => 'Speaker ' + (vs.indexOf(b.voice) + 1));
    for (let k = 0; k < want.length; k++) {
      const is = () => bn.name(bn.bl()[k]).slice(0, 9) === want[k];
      if (k) { await bn.add(); if (!is()) { await bn.add(); await bn.del(k); } }
      if (!is()) throw Error('speaker order ' + k);
      await bn.text(k, take.blocks[k].text);
    }
    for (const v of vs) await bn.voice(take.blocks.findIndex(b => b.voice === v), v);
    for (let k = 0; k < want.length; k++) await bn.style(k, take.blocks[k].style);
  },
  // The sound grows while it is being made: it is finished once it has stopped changing and Run is back.
  async go(take) {
    const old = bn.src(); bn.run().click(); let last = '', same = 0;
    for (let t = 0; t < 170; t++) {
      await bn.w(1000); const s = bn.src(), a = document.querySelector('audio'); if (a) a.muted = true;
      if (s && s !== old && s.length > 60000 && s === last && bn.run()) { if (++same >= 4) { bn.rec[take.id] = s; return Math.round((s.length * .75 - 44) / 4800) / 10; } } else same = 0;
      last = s;
      const er = [...document.querySelectorAll('[role=alert],.mat-mdc-snack-bar-label')].map(e => e.innerText).join(' ').trim(); if (er && t > 3) throw Error('page says ' + er.slice(0, 200));
    }
    throw Error('no sound after 170 s');
  },
  db: () => new Promise((r, j) => { const q = indexedDB.open('binnight', 1); q.onupgradeneeded = () => q.result.createObjectStore('rec'); q.onsuccess = () => r(q.result); q.onerror = () => j(q.error); }),
  async keep(id) { const t = (await bn.db()).transaction('rec', 'readwrite'); t.objectStore('rec').put(bn.rec[id], id); await new Promise(r => t.oncomplete = r); },
  async load() { const s = (await bn.db()).transaction('rec').objectStore('rec'); for (const t of bn.takes) { const v = await new Promise(r => { const q = s.get(t.id); q.onsuccess = () => r(q.result); }); if (v) bn.rec[t.id] = v; } },
  async season() {
    let bad = 0;
    for (const t of bn.takes) {
      if (bn.stop || bad >= 3) break;
      if (bn.rec[t.id]) continue;
      let ok = false;
      for (let k = 0; k < 2 && !ok; k++) try { await bn.build(t); bn.log.push(t.id + ' ' + await bn.go(t)); await bn.keep(t.id); ok = true; bad = 0; } catch (e) { bn.log.push('ERR ' + t.id + ' ' + e.message); await bn.w(5000); }
      if (!ok) bad++;
    }
    bn.log.push(bad >= 3 ? 'STOPPED' : 'DONE');
  },
  // One file for all of them, so there is one Save box to press.
  save(name) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(bn.rec)], {type: 'application/json'})); a.download = name; document.body.appendChild(a); a.click(); a.remove(); },
};
