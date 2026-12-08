// Körs i mötessidan (Google Meet) innan sidans egen kod, injicerat av motesrobot.mjs via Chrome DevTools-protokollet.
// - Kameran: en canvas med Robins ansikte. Levande lyssnarström från Avatar Forcing (andas, blinkar, tittar, reagerar
//   på den han pratar med) och talet i samma tidslinje; tomgångsloopen bara tills lyssnarströmmen har kommit igång.
// - Mikrofonen: tvillingens röst (WebAudio -> MediaStreamDestination).
// - Mötesljudet (de andras röster): tappas av från Meets Web Audio och skickas till roboten (__tvillingUt) i 16 kHz.
// Roboten styr: lyssna(true/false), pushLev(bilder) för lyssnandet, push(paket) och slut() för talet, ahead().
(() => {
  if (window.__tvilling) return;
  const FPS = 25, W = 1280, H = 720, FACE = 720, BUFFERT_S = 0.4, SR_UT = 16000;  // kameran 16:9, ansiktet 720x720
  // I Meet rörde sig läpparna före rösten: ljudet går genom Meets ljudbehandling och jitterbuffert, bilden kortare väg.
  // Rösten spelas därför så här mycket före sina bilder (justerbart: __tvilling.forskjut(ms), styrporten).
  // Mätt i riktiga Meet 2026-12-05 (twin/app/lappsynk.py, Sams inspelning): 0 ms -> ljudet 100 ms efter munnen,
  // 120 ms -> synk (10 ms), 200 ms -> ljudet 85 ms före (märks). 110 ms: i synk eller en aning efter, som ögat förlåter.
  let FORSKJUT_S = 0.11;
  const ut = (o) => { try { window.__tvillingUt(JSON.stringify(o)); } catch (e) { /* bindningen saknas: test */ } };
  let actx = null, dest = null, canvas = null, g = null, vtrack = null, mix = null;
  const idle = [];              // tomgångsloopen (JPEG-blobbar), reserv tills lyssnarströmmen är igång
  let kö = [];                  // bilder att visa: {t (ljudklockan), blob, bmp, p, idx}
  let talar = false, fryst = false, lyssnar = false, tNext = 0, slutResume = null;
  let horUnderTal = false;  // avbrott: mötesljudet går till roboten även medan tvillingen pratar
  const kallor = [];  // ljudkällorna som är schemalagda för talet (stoppas vid avbrott)
  let tonBmp = null, tonT0 = 0, koMs = 0; const TON_S = 0.12;
  let lev = false, tLev = 0, talSlut = null;  // levande ström: allt i en tidslinje som slutar vid tLev
  let idleNasta = 0, idleT = 0, visadIdx = 0, cur = null;
  const pcs = [];
  let nivaMax = 0;
  const fjarrspar = [];
  let pcm16 = [], pcmLen = 0;
  const egna = [];
  let senastBild = 0;
  const rit = { n: 0, sena: 0, max: 0, hopp: 0, t: 0 };
  function skickaBild() {
    senastBild = performance.now();
    if (window.__natStat) window.__natStat.bild('ut');
    for (const t of [vtrack, ...egna]) if (t && t.readyState === 'live' && typeof t.requestFrame === 'function') t.requestFrame();
  }

  function init() {
    if (actx) return;
    actx = new AudioContext({ sampleRate: 48000 });
    dest = actx.createMediaStreamDestination();
    canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
    g = canvas.getContext('2d'); g.fillStyle = '#e9e7e2'; g.fillRect(0, 0, W, H);
    const pc = document.createElement('canvas'); pc.width = pc.height = 1; pg = pc.getContext('2d', { willReadFrequently: true });
    // captureStream(0) + requestFrame efter varje ritad bild (captureStream(25) gav dubbla och tappade bilder)
    vtrack = canvas.captureStream(0).getVideoTracks()[0];
    setInterval(() => { if (performance.now() - senastBild > 250) skickaBild(); }, 250);
    mix = actx.createGain();
    // Mötesljudet till roboten i bitar om 64 ms, räknat i en AudioWorklet (egen tråd). Förut ScriptProcessor med 4096
    // prover (85 ms) och minst 0,2 s per bit: turslut och avbrott märktes upp till 0,26 s senare än de hördes. Med
    // ScriptProcessor 1024 på huvudtråden hackade bilden i stället (47 anrop/s bredvid ritningen).
    const skickaPcm = (y, topp) => {
      nivaMax = Math.max(nivaMax, topp);
      if (!(lyssnar && !talar) && !horUnderTal) return;
      const u8 = new Uint8Array(y.buffer, y.byteOffset, y.byteLength); let s = '';
      for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
      ut({ typ: 'ljud', b64: btoa(s) });
    };
    const tyst = actx.createGain(); tyst.gain.value = 0; tyst.connect(actx.destination);
    const medSkript = () => {  // reserv om sidan inte tillåter en worklet
      const sp = actx.createScriptProcessor(2048, 1, 1);
      mix.connect(sp); sp.connect(tyst);
      sp.onaudioprocess = (e) => {
        const x = e.inputBuffer.getChannelData(0); let topp = 0;
        for (let i = 0; i < x.length; i += 16) topp = Math.max(topp, Math.abs(x[i]));
        const n = Math.floor(x.length / 3), y = new Int16Array(n);
        for (let i = 0; i < n; i++) { const v = (x[3 * i] + x[3 * i + 1] + x[3 * i + 2]) / 3; y[i] = Math.max(-32768, Math.min(32767, v * 32767)); }
        skickaPcm(y, topp);
      };
    };
    const kod = `registerProcessor('tvilling-in', class extends AudioWorkletProcessor {
      constructor() { super(); this.y = new Int16Array(1024); this.n = 0; this.r = []; this.topp = 0; }
      process(ins) {
        const x = ins[0] && ins[0][0]; if (!x) return true;
        for (let i = 0; i < x.length; i++) {
          const v = x[i]; const a = v < 0 ? -v : v; if (a > this.topp) this.topp = a;
          this.r.push(v);
          if (this.r.length === 3) { const m = (this.r[0] + this.r[1] + this.r[2]) / 3; this.r.length = 0; this.y[this.n++] = Math.max(-32768, Math.min(32767, m * 32767)); }
        }
        if (this.n >= 1024) { const ut = this.y.slice(0, this.n); this.port.postMessage({ y: ut, topp: this.topp }, [ut.buffer]); this.n = 0; this.topp = 0; }
        return true;
      }
    });`;
    try {
      const url = URL.createObjectURL(new Blob([kod], { type: 'text/javascript' }));
      actx.audioWorklet.addModule(url).then(() => {
        const nod = new AudioWorkletNode(actx, 'tvilling-in', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
        nod.port.onmessage = (e) => skickaPcm(e.data.y, e.data.topp);
        mix.connect(nod); nod.connect(tyst);
        ut({ typ: 'logg', text: 'mötesljudet via AudioWorklet (64 ms)' });
      }).catch((e) => { ut({ typ: 'logg', text: 'ingen AudioWorklet (' + e.message + '), ScriptProcessor i stället' }); medSkript(); });
    } catch (e) { medSkript(); }
    setInterval(rita, 8);  // inte requestAnimationFrame: den stannar när fönstret är dolt
  }

  // ---- kamera och mikrofon ----
  const md = navigator.mediaDevices;
  const origGUM = md && md.getUserMedia ? md.getUserMedia.bind(md) : null;
  if (md) md.getUserMedia = async (c) => {
    init(); if (actx.state !== 'running') await actx.resume().catch(() => {});
    const spar = [];
    if (c && c.video) { const k = vtrack.clone(); egna.push(k); spar.push(k); }
    if (c && c.audio) spar.push(dest.stream.getAudioTracks()[0].clone());
    if (!spar.length && origGUM) return origGUM(c);
    return new MediaStream(spar);
  };

  // ---- mötesljudet ----
  const RPC = window.RTCPeerConnection;
  if (RPC) {
    const Ny = function (...a) {
      const pc = new RPC(...a);
      pcs.push(pc);
      pc.addEventListener('track', (e) => { if (e.track && e.track.kind === 'audio' && !pc.__ejTappa) koppla(e.track); });
      return pc;
    };
    Ny.prototype = RPC.prototype; Object.setPrototypeOf(Ny, RPC);
    window.RTCPeerConnection = Ny;
  }
  // Meet 2026 spelar upp mötesljudet med Web Audio (WebRTC-spåren mätte nivå 0 medan någon pratade): allt som kopplas
  // till en annan ljudkontexts högtalare kopplas också hit, via en MediaStream.
  const origConnect = AudioNode.prototype.connect;
  const hogtalare = new WeakMap();
  AudioNode.prototype.connect = function (mal, ...rest) {
    const r = origConnect.call(this, mal, ...rest);
    try {
      if (mal instanceof AudioDestinationNode && this.context !== actx) {
        let d = hogtalare.get(this.context);
        if (!d) {
          d = this.context.createMediaStreamDestination(); hogtalare.set(this.context, d);
          init(); actx.createMediaStreamSource(d.stream).connect(mix);
          ut({ typ: 'logg', text: 'mötesljud: avtappning av sidans högtalare (Web Audio)' });
        }
        origConnect.call(this, d);
      }
    } catch (e) { /* aldrig störa Meets eget ljud */ }
    return r;
  };
  setInterval(() => {
    for (const p of pcs) {
      if (p.connectionState === 'closed' || p.__ejTappa) continue;  // testsidans egen mottagare av tvillingens röst
      for (const r of p.getReceivers()) if (r.track && r.track.kind === 'audio') koppla(r.track);
    }
  }, 2000);
  function koppla(track) {
    if (fjarrspar.some((a) => a.srcObject.getAudioTracks()[0] === track)) return;
    init();
    const ms = new MediaStream([track]);
    const a = new Audio(); a.srcObject = ms; a.muted = true; a.play().catch(() => {}); fjarrspar.push(a);
    actx.createMediaStreamSource(ms).connect(mix);
  }

  // ---- bilderna ----
  function b64bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
  const blob = (b) => new Blob([b64bytes(b)], { type: 'image/jpeg' });
  function fyllIdle(now) {  // reserv: tomgångsloopen, tills lyssnarströmmen har kommit igång
    if (lev || talar || fryst || !idle.length) return;
    if (idleT < now) idleT = now;
    while (idleT < now + 0.5) {
      const i = idleNasta % idle.length;
      kö.push({ t: idleT, blob: idle[i], idx: i }); idleNasta = i + 1; idleT += 1 / FPS;
    }
  }
  function rita() {
    if (!g || !actx) return;
    const now = actx.currentTime;
    fyllIdle(now);
    for (const f of kö) if (f.t < now + 0.5 && !f.p) f.p = createImageBitmap(f.blob).then((b) => { f.bmp = b; }).catch(() => { f.bmp = 'fel'; });
    let i = -1; while (i + 1 < kö.length && kö[i + 1].t <= now) i++;
    if (i >= 0 && kö[i].bmp) {
      for (let j = 0; j < i; j++) { const b = kö[j].bmp; if (b && b !== 'fel') b.close(); }
      rit.hopp += i;
      const pn = performance.now(); if (rit.t) { const dt = pn - rit.t; rit.max = Math.max(rit.max, dt); if (dt > 60) rit.sena++; } rit.t = pn; rit.n++;
      const f = kö[i]; kö.splice(0, i + 1);
      if (f.bmp !== 'fel') {
        if (cur && cur !== f && cur.bmp && cur.bmp !== 'fel') {
          if (f.ton) { if (tonBmp) tonBmp.close(); tonBmp = cur.bmp; tonT0 = now; } else cur.bmp.close();
        }
        cur = f; if (f.idx !== undefined) visadIdx = f.idx; komponera();
      }
    } else if (performance.now() - senastBild > 120) komponera();  // inga nya ansiktsbilder: tavlan och texten ändå
    if (lev) {  // levande: talet är slut när dess sista bild har visats; lyssnandet fortsätter i samma ström
      if (talar && talSlut !== null && now >= talSlut) { talar = false; talSlut = null; ut({ typ: 'klar' }); }
    } else if (talar && slutResume !== null && !kö.length && now >= tNext + FORSKJUT_S) {
      talar = false; fryst = false; idleNasta = slutResume % Math.max(1, idle.length); idleT = now; slutResume = null;
      ut({ typ: 'klar' });
    }
  }
  // ---- bilden som går ut: ansiktet, tavlan (mattehjälpen), skillen och textningen ----
  let pg = null, bg = [233, 231, 226], faceX = (W - FACE) / 2, chip = null, ljudSlut = 0;
  const texter = [];  // {t (ljudklockan), text}
  const tavla = { pa: false, t0: 0, rubrik: [], tips: [], img: null, iw: 1, ih: 1 };
  const TB = { x: 756, y: 150, w: 500, h: 440 };
  // Minneskortet i demon (POST /kort till mötesroboten): det tvillingen "delar" bredvid ansiktet. Ligger kvar över
  // turerna (nyTur rensar bara tavlan) tills tiden gått ut. rader: text, eller {t, c: färg, s: liten}.
  let kort = null;
  const kortPa = (pn) => kort && pn < kort.slut;
  const SKILLNAMN = { senior_utvecklare: 'Senior developer', laxhjalp_matte: 'Math teacher', peppa: 'Pep talk',
    beratta: 'Storyteller', busig: 'Playful', gratulera: 'Celebrate', trosta: 'Comfort', jobbprat: 'Work talk' };
  const ok = (f) => f && f.bmp && f.bmp !== 'fel';
  // Sidorna bredvid ansiktet: bildens egna kantfärger rad för rad (bakgrunden är ljusare upptill), tonade mjukt in över
  // ansiktsbildens kant. Med en enda färg syntes kanten som svaga lodräta ränder och tröjan som ett snitt.
  let sid = null, sidG = null, sidT = 0, sidX = -1;
  function ritaSidor() {
    if (!sid) { sid = document.createElement('canvas'); sid.width = W; sid.height = H; sidG = sid.getContext('2d'); }
    const pn = performance.now();
    if (pn - sidT > 1500 || Math.abs(sidX - faceX) > 0.5) {
      const bw = cur.bmp.width, bh = cur.bmp.height, N = 24;
      pg.canvas.width = 2; pg.canvas.height = N;
      pg.drawImage(cur.bmp, 0, 0, 6, bh, 0, 0, 1, N); pg.drawImage(cur.bmp, bw - 6, 0, 6, bh, 1, 0, 1, N);
      const d = pg.getImageData(0, 0, 2, N).data, F = 110;
      const farg = (x, y) => { const i = (Math.min(y, Math.round(N * 0.7)) * 2 + x) * 4; return `rgb(${d[i]},${d[i + 1]},${d[i + 2]})`; };
      bg = [d[0], d[1], d[2]];
      sidG.clearRect(0, 0, W, H);
      for (const [x, x0, x1, f0, f1] of [[0, 0, faceX + F, faceX, faceX + F], [1, faceX + FACE - F, W, faceX + FACE, faceX + FACE - F]]) {
        const lager = document.createElement('canvas'); lager.width = W; lager.height = H; const lg = lager.getContext('2d');
        const v = lg.createLinearGradient(0, 0, 0, H); for (let y = 0; y < N; y++) v.addColorStop(y / (N - 1), farg(x, y));
        lg.fillStyle = v; lg.fillRect(x0, 0, x1 - x0, H);
        lg.globalCompositeOperation = 'destination-in';
        const h = lg.createLinearGradient(f0, 0, f1, 0); h.addColorStop(0, 'rgba(0,0,0,1)'); h.addColorStop(1, 'rgba(0,0,0,0)');
        lg.fillStyle = h; lg.fillRect(0, 0, W, H);
        sidG.drawImage(lager, 0, 0);
      }
      sidT = pn; sidX = faceX;
    }
    g.drawImage(sid, 0, 0);
  }
  function komponera() {
    const pn = performance.now(), now = actx.currentTime;
    g.fillStyle = `rgb(${bg})`; g.fillRect(0, 0, W, H);
    const mal = tavla.pa || kortPa(pn) ? 24 : (W - FACE) / 2;
    faceX += (mal - faceX) * 0.12; if (Math.abs(mal - faceX) < 0.5) faceX = mal;
    if (ok(cur)) {
      g.drawImage(cur.bmp, faceX, 0, FACE, FACE);
      if (tonBmp) {  // svaret klipper in: den sista lyssnarbilden tonas ut över talets första bilder
        const a = 1 - (actx.currentTime - tonT0) / TON_S;
        if (a <= 0) { tonBmp.close(); tonBmp = null; } else { g.globalAlpha = a; g.drawImage(tonBmp, faceX, 0, FACE, FACE); g.globalAlpha = 1; }
      }
      try { ritaSidor(); } catch (e) { /* aldrig stoppa bilden */ }
    }
    if (tavla.pa) ritaTavla(pn); else if (kortPa(pn)) ritaKort(pn);
    if (chip) ritaChip(pn);
    ritaText(now);
    skickaBild();
  }
  function ritaChip(pn) {
    const a = Math.min(1, (pn - chip.t0) / 300);
    g.save(); g.globalAlpha = a; g.textBaseline = 'middle'; g.textAlign = 'left';
    g.font = '600 15px "Segoe UI", sans-serif'; const w1 = g.measureText('SKILL').width;
    g.font = '600 24px "Segoe UI", sans-serif'; const w2 = g.measureText(chip.namn).width;
    const x = 24, y = 24, h = 46, w = w1 + w2 + 54;
    g.fillStyle = 'rgba(20,24,31,.78)'; g.beginPath(); g.roundRect(x, y, w, h, 23); g.fill();
    g.fillStyle = '#7dd3fc'; g.font = '600 15px "Segoe UI", sans-serif'; g.fillText('SKILL', x + 20, y + h / 2 + 1);
    g.fillStyle = '#fff'; g.font = '600 24px "Segoe UI", sans-serif'; g.fillText(chip.namn, x + 34 + w1, y + h / 2 + 1);
    g.restore();
  }
  function ritaKort(pn) {
    const a = Math.min(1, (pn - kort.t0) / 450, (kort.slut - pn) / 400);
    const K = { x: 690, y: 165, w: 546, h: 535 };  // under intervjuarens ruta uppe till höger
    g.save(); g.globalAlpha = Math.max(0, a); g.translate(0, (1 - Math.min(1, (pn - kort.t0) / 450)) * 24);
    g.shadowColor = 'rgba(0,0,0,.25)'; g.shadowBlur = 28; g.fillStyle = '#fff';
    g.beginPath(); g.roundRect(K.x, K.y, K.w, K.h, 22); g.fill(); g.shadowBlur = 0;
    g.fillStyle = '#0f766e'; g.font = '600 17px "Segoe UI", sans-serif'; g.textBaseline = 'alphabetic'; g.textAlign = 'left';
    g.fillText((kort.over || 'SHARED FROM MEMORY').toUpperCase(), K.x + 32, K.y + 44);
    g.fillStyle = '#111827'; g.font = '700 32px "Segoe UI", sans-serif'; g.fillText(kort.rubrik || '', K.x + 32, K.y + 86);
    let y = K.y + 128;
    for (const r0 of kort.rader || []) {
      const r = typeof r0 === 'string' ? { t: r0 } : r0;
      if (r.linje) { g.strokeStyle = '#e5e7eb'; g.lineWidth = 2; g.beginPath(); g.moveTo(K.x + 32, y - 10); g.lineTo(K.x + K.w - 32, y - 10); g.stroke(); y += 10; continue; }
      g.font = r.s ? '18px "Segoe UI", sans-serif' : (r.b ? '600 23px "Segoe UI", sans-serif' : '23px "Segoe UI", sans-serif');
      g.fillStyle = r.c || (r.s ? '#6b7280' : '#1f2937');
      for (const rr of rader(r.t, K.w - 64)) { g.fillText(rr, K.x + 32, y); y += r.s ? 24 : 31; }
      y += r.s ? 8 : 4;
      if (y > K.y + K.h - 20) break;
    }
    g.restore();
  }
  function ritaTavla(pn) {
    const a = Math.min(1, (pn - tavla.t0) / 450);
    g.save(); g.globalAlpha = a; g.translate(0, (1 - a) * 24);
    g.shadowColor = 'rgba(0,0,0,.22)'; g.shadowBlur = 28; g.fillStyle = '#fff';
    g.beginPath(); g.roundRect(TB.x, TB.y, TB.w, TB.h, 22); g.fill(); g.shadowBlur = 0;
    g.font = '700 44px "Segoe UI", sans-serif'; g.textBaseline = 'alphabetic'; g.textAlign = 'left';
    const y = TB.y + 62, tot = tavla.rubrik.reduce((s, p) => s + g.measureText(p.t).width, 0);
    let x = TB.x + (TB.w - tot) / 2;
    for (const p of tavla.rubrik) { g.fillStyle = p.c; g.fillText(p.t, x, y); x += g.measureText(p.t).width; }
    const tipsH = tavla.tips.length * 32 + 14;
    if (tavla.img) {
      const bx = TB.x + 28, by = y + 18, bw = TB.w - 56, bh = TB.y + TB.h - by - tipsH - 8;
      const sk = Math.min(bw / tavla.iw, bh / tavla.ih), w = tavla.iw * sk, h = tavla.ih * sk;
      g.drawImage(tavla.img, bx + (bw - w) / 2, by + (bh - h) / 2, w, h);
    }
    g.font = '24px "Segoe UI", sans-serif'; g.fillStyle = '#4b5563'; g.textAlign = 'center';
    tavla.tips.forEach((t, i) => g.fillText(t, TB.x + TB.w / 2, TB.y + TB.h - tipsH + 26 + i * 32));
    g.restore();
  }
  // textningen: den fras som hörs just nu, högst två rader åt gången (längre fraser bläddras i takt med talet)
  function rader(text, maxW) {
    const ut_ = []; let r = '';
    for (const o of text.split(/\s+/)) { if (r && g.measureText(r + ' ' + o).width > maxW) { ut_.push(r); r = o; } else r = r ? r + ' ' + o : o; }
    if (r) ut_.push(r); return ut_;
  }
  function ritaText(now) {
    if (!window.__textning) return;  // ingen textning i Meet (Robin 2026-12-07); --textning slår på
    if (now > ljudSlut + 0.9) return;
    let i = -1; while (i + 1 < texter.length && texter[i + 1].t <= now) i++;
    if (i < 0) return;
    const f = texter[i];
    g.save(); g.font = '500 31px "Segoe UI", sans-serif';
    if (!f.rader) f.rader = rader(f.text, W - 440);  // smalare än bilden: namnet i inspelningens hörn får plats
    const sidor = []; for (let k = 0; k < f.rader.length; k += 2) sidor.push(f.rader.slice(k, k + 2));
    const tecken = sidor.map((s) => s.join(' ').length), sek = (now - f.t) * 14.5;  // ungefär 14,5 tecken/s
    let s = 0, acc = 0; while (s < sidor.length - 1 && sek > acc + tecken[s]) { acc += tecken[s]; s++; }
    const rr = sidor[s], lh = 42, bw = Math.max(...rr.map((r) => g.measureText(r).width)) + 48, bh = rr.length * lh + 20;
    const bx = (W - bw) / 2, by = H - 28 - bh;
    g.fillStyle = 'rgba(12,14,18,.72)'; g.beginPath(); g.roundRect(bx, by, bw, bh, 14); g.fill();
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'top';
    rr.forEach((r, k) => g.fillText(r, W / 2, by + 12 + k * lh));
    g.restore();
  }
  function tavlaIn(ev) {
    if (!window.__tavlaFabrik) return;
    const el = { tavla: document.createElement('div'), tavlaRubrik: document.createElement('div'),
      tavlaRit: document.createElementNS('http://www.w3.org/2000/svg', 'svg'), tavlaTips: document.createElement('div') };
    let visad = false;
    try { window.__tavlaFabrik((id) => el[id], () => { visad = true; })(ev); } catch (e) { ut({ typ: 'logg', text: 'tavlan: ' + e.message }); return; }
    if (!visad) return;
    tavla.rubrik = [...el.tavlaRubrik.childNodes].map((n) => ({ t: n.textContent,
      c: n.classList && n.classList.contains('svar') ? '#1a9a4b' : n.classList && n.classList.contains('fraga') ? '#d9480f' : '#1d2733' }));
    const tipsEl = el.tavlaTips.children.length ? [...el.tavlaTips.children].map((d) => d.textContent) : [el.tavlaTips.textContent];
    tavla.tips = tipsEl.filter((t) => t && t.trim()).slice(0, 4);
    const vb = (el.tavlaRit.getAttribute('viewBox') || '0 0 10 1').split(/\s+/).map(Number);
    tavla.img = null;
    if (vb[2] > 10) {
      el.tavlaRit.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
      try {  // beskär till det som är ritat: bråkets pizza låg förut liten mitt i en bred ruta
        const vard = document.createElement('div'); vard.style.cssText = 'position:fixed;left:-9999px;top:0;width:600px;height:400px';
        vard.appendChild(el.tavlaRit); document.documentElement.appendChild(vard);
        const bb = el.tavlaRit.getBBox(); vard.remove();
        if (bb.width > 20 && bb.height > 20) { const p = 14; vb.splice(0, 4, bb.x - p, bb.y - p, bb.width + 2 * p, bb.height + 2 * p); el.tavlaRit.setAttribute('viewBox', vb.join(' ')); }
      } catch (e) { /* hela rutan då */ }
      el.tavlaRit.setAttribute('width', vb[2]); el.tavlaRit.setAttribute('height', vb[3]);
      const img = new Image(); tavla.iw = vb[2]; tavla.ih = vb[3];
      img.onload = () => { tavla.img = img; };
      img.onerror = () => ut({ typ: 'logg', text: 'tavlan: bilden gick inte att rita' });
      img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(el.tavlaRit));
    }
    if (!tavla.pa) tavla.t0 = performance.now();
    tavla.pa = true;
  }

  function forstaLev(now) {  // första levande bilderna: tomgångsloopen slutar där de tar vid
    if (lev) return;
    lev = true; tLev = Math.max(now + 0.1, ...kö.map((f) => f.t).slice(-1));
    kö = kö.filter((f) => f.t < tLev);
  }

  window.__tvilling = {
    idle(lista) { for (const b of lista) idle.push(blob(b)); return idle.length; },
    forskjut(ms) { FORSKJUT_S = Math.max(0, Math.min(1, Number(ms) / 1000)); return Math.round(FORSKJUT_S * 1000); },
    lyssna(p) { lyssnar = !!p; pcm16 = []; pcmLen = 0; },
    horUnderTal(p) { horUnderTal = !!p; if (!p) { pcm16 = []; pcmLen = 0; } },
    // Avbrott: tystna direkt (det schemalagda ljudet och bilderna framåt bort) och säg vad som hann höras: fraserna
    // som hade börjat spelas, så att hjärnans historik bara får det som faktiskt sades.
    avbryt() {
      if (!actx) return { sagt: '' };
      const now = actx.currentTime, sagt = [];
      for (const k of kallor) {
        if (k.start <= now) { if (k.text) sagt.push(k.text); }
        try { if (k.slut > now) k.src.stop(); } catch (e) { /* redan stoppad */ }
      }
      kallor.length = 0;
      kö = kö.filter((f) => f.t <= now);
      texter.length = 0; ljudSlut = now;
      talar = false; talSlut = null; tLev = Math.max(now, Math.min(tLev, now + 0.05)); tNext = now;
      return { sagt: sagt.join(' ') };
    },
    idx() { return visadIdx; },
    ahead() { if (!actx) return 0; const now = actx.currentTime; return Math.max(0, (lev ? tLev : idleT) - now); },
    pushLev(lista) {  // lyssnarströmmens bilder (tysta), i tur och ordning efter det som redan ligger i tidslinjen
      init(); const now = actx.currentTime; forstaLev(now);
      let t = Math.max(tLev, now + 0.05);
      // elastiskt: är kön nästan slut går bilderna 20 % långsammare (syns inte, men ett stopp gör det)
      const steg = (t - now < 0.35 ? 1.2 : 1) / FPS;
      for (const b of lista) { kö.push({ t, blob: blob(b) }); t += steg; }
      tLev = t;
      return Math.round((tLev - now) * 1000);
    },
    frys() { init(); fryst = true; kö = kö.filter((f) => f.t <= actx.currentTime); return visadIdx; },  // utan levande ström
    push(ev) {
      init();
      const now = actx.currentTime;
      const forsta = !talar;
      if (!talar) {
        talar = true; ut({ typ: 'talar' });
        if (!lev) { tNext = now + BUFFERT_S; kö = []; }
        else {
          // Svaret klipper in: lyssnarbilderna som låg i förväg (upp till 0,7 s) kastas, och den första talbilden tonas
          // in över den sista lyssnarbilden (TON_S). Förut väntade svaret på hela kön: 0,35-0,9 s av svarstiden.
          const klipp = now + 0.02 + FORSKJUT_S;
          koMs = Math.max(0, Math.round((tLev - klipp) * 1000));
          for (const f of kö) if (f.t > klipp && f.bmp && f.bmp !== 'fel') f.bmp.close();
          kö = kö.filter((f) => f.t <= klipp); tLev = Math.min(tLev, klipp);
        }
      }
      let dur = (ev.frames || []).length / FPS;
      // bilden: i tidslinjen (levande: efter det som redan visas); rösten FORSKJUT_S före sina bilder
      const bildStart = lev ? Math.max(tLev, now + 0.02 + FORSKJUT_S) : Math.max(tNext, now + 0.02) + FORSKJUT_S;
      if (ev.audio) {
        const b = b64bytes(ev.audio), n = b.length / 2, dv = new DataView(b.buffer);
        const buf = actx.createBuffer(1, n, ev.sr || 24000), ch = buf.getChannelData(0);
        for (let i = 0; i < n; i++) ch[i] = dv.getInt16(i * 2, true) / 32768;
        dur = n / (ev.sr || 24000);
        const start = Math.max(now + 0.01, bildStart - FORSKJUT_S);
        const src = actx.createBufferSource(); src.buffer = buf; src.connect(dest); src.start(start);
        kallor.push({ src, start, slut: start + dur, text: ev.text || '' });
        while (kallor.length > 200) kallor.shift();
        if (ev.text) texter.push({ t: start, text: ev.text });
        ljudSlut = Math.max(ljudSlut, start + dur);
        while (texter.length > 40) texter.shift();
      }
      const fr = ev.frames || [], steg = fr.length ? dur / fr.length : 0;
      fr.forEach((f, k) => kö.push({ t: bildStart + k * steg, blob: blob(f), ton: forsta && lev && k === 0 }));
      if (lev) tLev = bildStart + dur; else tNext = bildStart - FORSKJUT_S + dur;
      if (forsta) return { bild_ms: Math.round((bildStart - now) * 1000), klippt_ms: koMs };
      return Math.round(((lev ? tLev : tNext) - now) * 1000);
    },
    slut(resume) {
      if (lev) { talSlut = tLev; if (!talar) ut({ typ: 'klar' }); return; }
      slutResume = Number(resume) || 0; if (!talar) { fryst = false; idleNasta = slutResume; ut({ typ: 'klar' }); }
    },
    bild() {  // stillbild av den man pratar med (Meet märker de andras video "remote video"), JPEG base64, eller null
      const vara = new Set([vtrack, ...egna].filter(Boolean).flatMap((t) => [t.id, t.label]));
      let basta = null, yta = 0;
      for (const v of document.querySelectorAll('video')) {
        const t = v.srcObject && v.srcObject.getVideoTracks ? v.srcObject.getVideoTracks()[0] : null;
        if (!t || vara.has(t.id) || vara.has(t.label) || t.readyState !== 'live' || !v.videoWidth) continue;
        const r = v.getBoundingClientRect(), a = r.width * r.height * (/remote/i.test(t.label) ? 100 : 1);
        if (a > yta) { yta = a; basta = v; }
      }
      if (!basta) return null;
      const sk = Math.min(1, 1024 / Math.max(basta.videoWidth, basta.videoHeight));  // 1024: kod och whiteboard ska gå att läsa
      // JPEG-kodningen utanför huvudtråden (convertToBlob): toDataURL i 1024 stoppade sidan ~0,1 s varje gång (var
      // 1,5:e s medan han lyssnar), och tvillingens egen video stod still lika länge (repetition 12: 0,13 s-frysningar
      // en gång i sekunden medan Sam visade något)
      const w = Math.round(basta.videoWidth * sk), h = Math.round(basta.videoHeight * sk);
      if (typeof OffscreenCanvas === 'undefined') {
        const c = document.createElement('canvas'); c.width = w; c.height = h;
        c.getContext('2d').drawImage(basta, 0, 0, w, h);
        return c.toDataURL('image/jpeg', 0.8).split(',')[1];
      }
      const oc = new OffscreenCanvas(w, h); oc.getContext('2d').drawImage(basta, 0, 0, w, h);
      return oc.convertToBlob({ type: 'image/jpeg', quality: 0.8 }).then((bl) => new Promise((ok) => {
        const fr = new FileReader(); fr.onload = () => ok(String(fr.result).split(',')[1]); fr.readAsDataURL(bl);
      }));
    },
    nyTur() {
      tavla.pa = false; tavla.img = null; chip = null;
      // Källorna från förra svaret räknades förut med i "hann säga" vid ett avbrott (hela förra svaret, och servern
      // klippte då historiken fel: "klippt till 440 av 125 tecken", 2026-12-06). Bara det som fortfarande spelas
      // behålls, utan text, så att ett avbrott ändå kan tysta det.
      const now = actx ? actx.currentTime : 0;
      for (let i = kallor.length - 1; i >= 0; i--) { if (kallor[i].slut <= now) kallor.splice(i, 1); else kallor[i].text = ''; }
    },  // ny fråga: tavlan och skillen bort tills svaret har egna
    tavla(ev) { tavlaIn(ev); return tavla.pa; },
    kort(k) { const pn = performance.now(); kort = k ? { ...k, t0: pn, slut: pn + (k.s || 25) * 1000 } : null; return !!kort; },
    skill(ev) { const namn = SKILLNAMN[ev.slug] || ev.titel; if (!chip || chip.namn !== namn) chip = { namn, t0: performance.now() }; },
    bildUt() { return canvas ? canvas.toDataURL('image/jpeg', 0.85).split(',')[1] : null; },  // test: det mötet ser
    rit() { const r = { ...rit }; delete r.t; rit.n = rit.sena = rit.max = rit.hopp = 0; r.max = Math.round(r.max); return r; },
    status() { const n = nivaMax; nivaMax = 0; return { actx: actx && actx.state, idle: idle.length, lev, talar, fryst, lyssnar, ljudspar: fjarrspar.length, kö: kö.length, niva: +n.toFixed(4) }; },
  };
})();
