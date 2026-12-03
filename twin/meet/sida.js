// Körs i mötessidan (Google Meet) innan sidans egen kod, injicerat av motesrobot.mjs via Chrome DevTools-protokollet.
// - Kameran: en canvas med Robins ansikte. Levande lyssnarström från Avatar Forcing (andas, blinkar, tittar, reagerar
//   på den han pratar med) och talet i samma tidslinje; tomgångsloopen bara tills lyssnarströmmen har kommit igång.
// - Mikrofonen: tvillingens röst (WebAudio -> MediaStreamDestination).
// - Mötesljudet (de andras röster): tappas av från Meets Web Audio och skickas till roboten (__tvillingUt) i 16 kHz.
// Roboten styr: lyssna(true/false), pushLev(bilder) för lyssnandet, push(paket) och slut() för talet, ahead().
(() => {
  if (window.__tvilling) return;
  const FPS = 25, W = 600, H = 600, BUFFERT_S = 0.4, SR_UT = 16000;
  // I Meet rörde sig läpparna före rösten: ljudet går genom Meets ljudbehandling och jitterbuffert, bilden kortare väg.
  // Rösten spelas därför så här mycket före sina bilder (justerbart: __tvilling.forskjut(ms), styrporten).
  let FORSKJUT_S = 0.2;
  const ut = (o) => { try { window.__tvillingUt(JSON.stringify(o)); } catch (e) { /* bindningen saknas: test */ } };
  let actx = null, dest = null, canvas = null, g = null, vtrack = null, mix = null;
  const idle = [];              // tomgångsloopen (JPEG-blobbar), reserv tills lyssnarströmmen är igång
  let kö = [];                  // bilder att visa: {t (ljudklockan), blob, bmp, p, idx}
  let talar = false, fryst = false, lyssnar = false, tNext = 0, slutResume = null;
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
    for (const t of [vtrack, ...egna]) if (t && t.readyState === 'live' && typeof t.requestFrame === 'function') t.requestFrame();
  }

  function init() {
    if (actx) return;
    actx = new AudioContext({ sampleRate: 48000 });
    dest = actx.createMediaStreamDestination();
    canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
    g = canvas.getContext('2d'); g.fillStyle = '#e9e7e2'; g.fillRect(0, 0, W, H);
    // captureStream(0) + requestFrame efter varje ritad bild (captureStream(25) gav dubbla och tappade bilder)
    vtrack = canvas.captureStream(0).getVideoTracks()[0];
    setInterval(() => { if (performance.now() - senastBild > 250) skickaBild(); }, 250);
    mix = actx.createGain();
    const sp = actx.createScriptProcessor(4096, 1, 1);
    const tyst = actx.createGain(); tyst.gain.value = 0;
    mix.connect(sp); sp.connect(tyst); tyst.connect(actx.destination);
    sp.onaudioprocess = (e) => {
      const x = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < x.length; i += 16) nivaMax = Math.max(nivaMax, Math.abs(x[i]));
      if (!lyssnar || talar) return;
      const n = Math.floor(x.length / 3), y = new Int16Array(n);
      for (let i = 0; i < n; i++) { const v = (x[3 * i] + x[3 * i + 1] + x[3 * i + 2]) / 3; y[i] = Math.max(-32768, Math.min(32767, v * 32767)); }
      pcm16.push(y); pcmLen += n;
      if (pcmLen >= SR_UT * 0.2) {
        const all = new Int16Array(pcmLen); let o = 0; for (const b of pcm16) { all.set(b, o); o += b.length; }
        pcm16 = []; pcmLen = 0;
        const u8 = new Uint8Array(all.buffer); let s = '';
        for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
        ut({ typ: 'ljud', b64: btoa(s) });
      }
    };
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
      pc.addEventListener('track', (e) => { if (e.track && e.track.kind === 'audio') koppla(e.track); });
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
      if (p.connectionState === 'closed') continue;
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
      if (f.bmp !== 'fel') { g.drawImage(f.bmp, 0, 0, W, H); skickaBild(); if (cur && cur.bmp && cur.bmp !== 'fel') cur.bmp.close(); cur = f; if (f.idx !== undefined) visadIdx = f.idx; }
    }
    if (lev) {  // levande: talet är slut när dess sista bild har visats; lyssnandet fortsätter i samma ström
      if (talar && talSlut !== null && now >= talSlut) { talar = false; talSlut = null; ut({ typ: 'klar' }); }
    } else if (talar && slutResume !== null && !kö.length && now >= tNext + FORSKJUT_S) {
      talar = false; fryst = false; idleNasta = slutResume % Math.max(1, idle.length); idleT = now; slutResume = null;
      ut({ typ: 'klar' });
    }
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
      if (!talar) { talar = true; ut({ typ: 'talar' }); if (!lev) { tNext = now + BUFFERT_S; kö = []; } }
      let dur = (ev.frames || []).length / FPS;
      // bilden: i tidslinjen (levande: efter det som redan visas); rösten FORSKJUT_S före sina bilder
      const bildStart = lev ? Math.max(tLev, now + 0.02 + FORSKJUT_S) : Math.max(tNext, now + 0.02) + FORSKJUT_S;
      if (ev.audio) {
        const b = b64bytes(ev.audio), n = b.length / 2, dv = new DataView(b.buffer);
        const buf = actx.createBuffer(1, n, ev.sr || 24000), ch = buf.getChannelData(0);
        for (let i = 0; i < n; i++) ch[i] = dv.getInt16(i * 2, true) / 32768;
        dur = n / (ev.sr || 24000);
        const src = actx.createBufferSource(); src.buffer = buf; src.connect(dest); src.start(Math.max(now + 0.01, bildStart - FORSKJUT_S));
      }
      const fr = ev.frames || [], steg = fr.length ? dur / fr.length : 0;
      fr.forEach((f, k) => kö.push({ t: bildStart + k * steg, blob: blob(f) }));
      if (lev) tLev = bildStart + dur; else tNext = bildStart - FORSKJUT_S + dur;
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
      const sk = Math.min(1, 640 / Math.max(basta.videoWidth, basta.videoHeight));
      const c = document.createElement('canvas'); c.width = Math.round(basta.videoWidth * sk); c.height = Math.round(basta.videoHeight * sk);
      c.getContext('2d').drawImage(basta, 0, 0, c.width, c.height);
      return c.toDataURL('image/jpeg', 0.8).split(',')[1];
    },
    rit() { const r = { ...rit }; delete r.t; rit.n = rit.sena = rit.max = rit.hopp = 0; r.max = Math.round(r.max); return r; },
    status() { const n = nivaMax; nivaMax = 0; return { actx: actx && actx.state, idle: idle.length, lev, talar, fryst, lyssnar, ljudspar: fjarrspar.length, kö: kö.length, niva: +n.toFixed(4) }; },
  };
})();
