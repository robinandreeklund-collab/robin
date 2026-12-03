// Körs i mötessidan (Google Meet) innan sidans egen kod, injicerat av motesrobot.mjs via Chrome DevTools-protokollet.
// - Kameran: en canvas med Robins ansikte (tomgångsbilder, och Avatar Forcing-bilder när han pratar).
// - Mikrofonen: tvillingens röst (WebAudio -> MediaStreamDestination).
// - Mötesljudet (de andras röster): fångas från WebRTC och skickas till roboten (__tvillingUt) i 16 kHz PCM16.
// Roboten styr turerna: lyssna(true/false), frys() före ett svar, push(paket) och slut(resume).
(() => {
  if (window.__tvilling) return;
  const FPS = 25, W = 600, H = 600, BUFFERT_S = 0.4, SR_UT = 16000;
  // I Meet rörde sig läpparna före rösten: ljudet går genom Meets ljudbehandling och jitterbuffert, bilden kortare väg.
  // Bilderna i talet visas därför så här mycket efter sitt ljud (justerbart: __tvilling.forskjut(ms), styrporten).
  let FORSKJUT_S = 0.2;
  const ut = (o) => { try { window.__tvillingUt(JSON.stringify(o)); } catch (e) { /* bindningen saknas: test */ } };
  let actx = null, dest = null, canvas = null, g = null, vtrack = null, mix = null;
  const idle = [];              // tomgångens JPEG-bilder (Blob), index = bildnummer i ansiktsserverns loop
  let kö = [];                  // bilder att visa: {t (ljudklockan), blob, bmp, p, idx}
  let talar = false, fryst = false, lyssnar = false, tNext = 0, slutResume = null;
  let idleNasta = 0, idleT = 0, visadIdx = 0, cur = null;
  const pcs = [];               // alla anslutningar (felsökning: ljudnivå per mottaget spår)
  let nivaMax = 0;              // högsta nivån i blandningen sedan senaste status()
  const fjarrspar = [];         // håller kvar ljud-elementen för mötesljudet (Chrome tystar annars WebAudio-källan)
  let pcm16 = [], pcmLen = 0;
  const egna = [];              // våra kameraspår (kloner av canvasens), så att de skiljs från de andras video
  let senastBild = 0;
  const rit = { n: 0, sena: 0, max: 0, hopp: 0, t: 0 };  // ritmätning: bilder, sena (>60 ms), längsta glapp, överhoppade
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
    // captureStream(0) + requestFrame efter varje ritad bild: med captureStream(25) tog webbläsaren bilder på sin egen
    // klocka, i otakt med ritningen, så vissa bilder kom två gånger och andra inte alls (små tickar i tomgången).
    vtrack = canvas.captureStream(0).getVideoTracks()[0];
    setInterval(() => { if (performance.now() - senastBild > 250) skickaBild(); }, 250);  // stilla bild: ändå några per sekund
    // Mötesljudet: alla fjärrspår blandas, tas ner till 16 kHz och skickas i bitar om 200 ms.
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

  // ---- mötesljudet: varje inkommande ljudspår kopplas till blandningen ----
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
  // Meet 2026 spelar upp mötesljudet själv med Web Audio (inga ljudelement; WebRTC-spåret mätte nivå 0 medan någon
  // pratade). Allt som kopplas till en annan ljudkontexts högtalare kopplas därför också hit, via en MediaStream.
  const origConnect = AudioNode.prototype.connect;
  const hogtalare = new WeakMap();  // Meets ljudkontext -> vår avtappning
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
  setInterval(() => {  // skyddsnät: alla mottagna ljudspår kopplas, även om ingen track-händelse kom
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
    ut({ typ: 'logg', text: 'mötesljud kopplat (' + fjarrspar.length + ')' });
  }

  // ---- bilderna ----
  function b64bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
  function fyllIdle(now) {  // tomgången: nästa bilder i loopen, när han varken pratar eller väntar på svar
    if (talar || fryst || !idle.length) return;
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
    if (talar && slutResume !== null && !kö.length && now >= tNext + FORSKJUT_S) {  // klart: tillbaka till tomgången där talet slutade
      talar = false; fryst = false; idleNasta = slutResume % Math.max(1, idle.length); idleT = now; slutResume = null;
      ut({ typ: 'klar' });
    }
  }

  window.__tvilling = {
    idle(lista) { for (const b of lista) idle.push(new Blob([b64bytes(b)], { type: 'image/jpeg' })); return idle.length; },
    forskjut(ms) { FORSKJUT_S = Math.max(0, Math.min(1, Number(ms) / 1000)); return Math.round(FORSKJUT_S * 1000); },
    lyssna(p) { lyssnar = !!p; pcm16 = []; pcmLen = 0; },
    frys() {  // före ett svar: stå still på nuvarande bild, så att talet börjar där (inget hopp)
      init(); fryst = true;
      kö = kö.filter((f) => f.t <= actx.currentTime);
      return visadIdx;
    },
    push(ev) {
      init();
      if (!talar) { talar = true; tNext = actx.currentTime + BUFFERT_S; kö = []; ut({ typ: 'talar' }); }
      let dur = (ev.frames || []).length / FPS;
      const start = Math.max(tNext, actx.currentTime + 0.02);
      if (ev.audio) {
        const b = b64bytes(ev.audio), n = b.length / 2, dv = new DataView(b.buffer);
        const buf = actx.createBuffer(1, n, ev.sr || 24000), ch = buf.getChannelData(0);
        for (let i = 0; i < n; i++) ch[i] = dv.getInt16(i * 2, true) / 32768;
        dur = n / (ev.sr || 24000);
        const src = actx.createBufferSource(); src.buffer = buf; src.connect(dest); src.start(start);
      }
      const fr = ev.frames || [], steg = fr.length ? dur / fr.length : 0;
      fr.forEach((f, k) => kö.push({ t: start + FORSKJUT_S + k * steg, blob: new Blob([b64bytes(f)], { type: 'image/jpeg' }) }));
      tNext = start + dur;
      return Math.round((tNext - actx.currentTime) * 1000);
    },
    slut(resume) { slutResume = Number(resume) || 0; if (!talar) { fryst = false; idleNasta = slutResume; ut({ typ: 'klar' }); } },
    bild() {  // stillbild av den största videon som inte är vår egen (den man pratar med), JPEG base64, eller null
      const vara = new Set([vtrack, ...egna].filter(Boolean).flatMap((t) => [t.id, t.label]));
      let basta = null, yta = 0;
      for (const v of document.querySelectorAll('video')) {
        const t = v.srcObject && v.srcObject.getVideoTracks ? v.srcObject.getVideoTracks()[0] : null;
        if (!t || vara.has(t.id) || vara.has(t.label) || t.readyState !== 'live' || !v.videoWidth) continue;
        // Meet klonar vårt kameraspår (nytt id), men de andras video heter "remote video": den går före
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
    status() { const n = nivaMax; nivaMax = 0; return { actx: actx && actx.state, idle: idle.length, talar, fryst, lyssnar, ljudspar: fjarrspar.length, kö: kö.length, niva: +n.toFixed(4), pcs: pcs.map((p) => p.connectionState) }; },
    async mottaget() {  // ljudnivå per mottaget spår enligt WebRTC (inbound-rtp), och om spåret är kopplat till blandningen
      const ut_ = [];
      for (const p of pcs) {
        if (p.connectionState === 'closed') continue;
        const st = await p.getStats();
        st.forEach((r) => { if (r.type === 'inbound-rtp' && r.kind === 'audio') ut_.push({ id: r.trackIdentifier, niva: r.audioLevel, bytes: r.bytesReceived, kopplat: fjarrspar.some((a) => a.srcObject.getAudioTracks()[0].id === r.trackIdentifier) }); });
      }
      return ut_;
    },
  };
})();
