// Körs i intervjuarens Meet-sida (intervjuare.mjs). Kameran: ett namnkort. Mikrofonen: frågorna (WAV). Mötesljudet
// tappas av (som i sida.js) för att höra när tvillingen pratar. Inspelning av fliken (Meet-vyn) med ljud: flikens ljud
// (tvillingen) + egna frågor, till roboten i bitar via __samUt.
(() => {
  if (window.__sam) return;
  const ut = (o) => { try { window.__samUt(JSON.stringify(o)); } catch (e) { /* test */ } };
  let actx = null, dest = null, mix = null, rec = null, vtrack = null, recMix = null;
  let niva = 0, textning = '', textningT = 0, kort = null;
  const NAMN = (window.__samNamn || 'Sam');
  function init() {
    if (actx) return;
    actx = new AudioContext({ sampleRate: 48000 });
    dest = actx.createMediaStreamDestination();
    recMix = actx.createMediaStreamDestination();   // till inspelningen: egna frågor (flikens ljud läggs till där)
    mix = actx.createGain();
    const an = actx.createAnalyser(); an.fftSize = 1024; mix.connect(an);
    const buf = new Float32Array(1024);
    setInterval(() => { an.getFloatTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v)); niva = Math.max(niva * 0.6, m); }, 50);
    // namnkortet som kamera
    const c = document.createElement('canvas'); c.width = 640; c.height = 360;
    const g = c.getContext('2d');
    const rita = () => {
      g.fillStyle = '#1f2a36'; g.fillRect(0, 0, 640, 360);
      g.fillStyle = '#5b8def'; g.beginPath(); g.arc(320, 150, 70, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#fff'; g.font = 'bold 72px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(NAMN[0], 320, 154);
      g.font = '28px sans-serif'; g.fillText(NAMN, 320, 280);
    };
    rita();
    kort = c;
    vtrack = c.captureStream(5).getVideoTracks()[0];
  }
  const md = navigator.mediaDevices;
  // utan Chromes låtsasenheter (de förstör flikinspelningen) visar vi upp en egen kamera och mikrofon för Meet
  const enhet = (deviceId, kind, label) => ({ deviceId, kind, label, groupId: 'sam', toJSON() { return { deviceId, kind, label, groupId: 'sam' }; } });
  if (md) md.enumerateDevices = async () => [enhet('sam-kamera', 'videoinput', NAMN + ' kamera'), enhet('sam-mik', 'audioinput', NAMN + ' mikrofon'), enhet('default', 'audiooutput', 'Högtalare')];
  if (md) md.getUserMedia = async (cn) => {
    init(); await actx.resume().catch(() => {});
    const spar = [];
    if (cn && cn.video) spar.push(vtrack.clone());
    if (cn && cn.audio) spar.push(dest.stream.getAudioTracks()[0].clone());
    return new MediaStream(spar);
  };
  const origConnect = AudioNode.prototype.connect;
  const hogtalare = new WeakMap();
  AudioNode.prototype.connect = function (mal, ...rest) {
    const r = origConnect.call(this, mal, ...rest);
    try {
      if (mal instanceof AudioDestinationNode && this.context !== actx) {
        let d = hogtalare.get(this.context);
        if (!d) { d = this.context.createMediaStreamDestination(); hogtalare.set(this.context, d); init(); actx.createMediaStreamSource(d.stream).connect(mix); }
        origConnect.call(this, d);
      }
    } catch (e) { /* aldrig störa Meet */ }
    return r;
  };
  function b64bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }

  window.__sam = {
    niva() { return +niva.toFixed(3); },
    async fraga(b64, text) {  // spela en fråga i mikrofonen (och i inspelningen); ger längden i sekunder
      init(); await actx.resume().catch(() => {});
      const ab = await actx.decodeAudioData(b64bytes(b64).buffer);
      const s = actx.createBufferSource(); s.buffer = ab; s.connect(dest); s.connect(recMix); s.start();
      textning = text || ''; textningT = performance.now();
      return ab.duration;
    },
    // Inspelningen byggs av mötets egna strömmar (tvillingens video och röst, egna frågor), aldrig av skärmen eller
    // fliken: en skärminspelning fångade en gång hela skrivbordet. Inget utanför mötets strömmar kan komma med.
    async spelaIn() {
      init();
      const W = 1280, H = 720, c = document.createElement('canvas'); c.width = W; c.height = H;
      const g = c.getContext('2d');
      const tvilling = () => {
        let basta = null, yta = 0;
        for (const v of document.querySelectorAll('video')) {
          const t = v.srcObject && v.srcObject.getVideoTracks ? v.srcObject.getVideoTracks()[0] : null;
          if (!t || !/remote/i.test(t.label) || t.readyState !== 'live' || !v.videoWidth) continue;
          const a = v.videoWidth * v.videoHeight; if (a > yta) { yta = a; basta = v; }
        }
        return basta;
      };
      const etikett = (x, y, txt) => { g.font = '600 22px sans-serif'; const w = g.measureText(txt).width + 24; g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(x, y - 30, w, 38); g.fillStyle = '#fff'; g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillText(txt, x + 12, y - 11); };
      const rad = (txt, x, y, maxW, lh) => { const ord = txt.split(' '); let r = '', yy = y; for (const o of ord) { if (g.measureText(r + o).width > maxW && r) { g.fillText(r.trim(), x, yy); r = ''; yy += lh; } r += o + ' '; } if (r) g.fillText(r.trim(), x, yy); };
      const rita = () => {
        g.fillStyle = '#202124'; g.fillRect(0, 0, W, H);
        const v = tvilling(), X = 24, Y = 24, TW = 852, TH = 672;
        g.save(); g.beginPath(); g.roundRect(X, Y, TW, TH, 18); g.clip();
        g.fillStyle = '#3c4043'; g.fillRect(X, Y, TW, TH);
        if (v) { const sk = Math.max(TW / v.videoWidth, TH / v.videoHeight), w = v.videoWidth * sk, h = v.videoHeight * sk; g.drawImage(v, X + (TW - w) / 2, Y + (TH - h) * 0.3, w, h); }
        g.restore(); etikett(X + 16, Y + TH - 16, 'Robin (AI)');
        const SX = 900, SY = 24, SW = 356, SH = 200;
        g.save(); g.beginPath(); g.roundRect(SX, SY, SW, SH, 14); g.clip(); g.drawImage(kort, SX, SY, SW, SH); g.restore();
        etikett(SX + 12, SY + SH - 12, NAMN);
        if (textning && performance.now() - textningT < 15000) {
          g.fillStyle = 'rgba(255,255,255,.08)'; g.beginPath(); g.roundRect(SX, 248, SW, 300, 14); g.fill();
          g.fillStyle = '#9aa0a6'; g.font = '600 18px sans-serif'; g.textAlign = 'left'; g.textBaseline = 'top'; g.fillText(NAMN + ' asks', SX + 18, 266);
          g.fillStyle = '#e8eaed'; g.font = '24px sans-serif'; rad(textning, SX + 18, 300, SW - 36, 32);
        }
      };
      setInterval(rita, 40);
      mix.connect(recMix);  // tvillingens röst (avtappad från Meet) + frågorna (kopplas i fraga())
      const strom = new MediaStream([c.captureStream(25).getVideoTracks()[0], ...recMix.stream.getAudioTracks()]);
      rec = new MediaRecorder(strom, { mimeType: 'video/webm;codecs=vp9,opus', videoBitsPerSecond: 6e6 });
      rec.ondataavailable = async (e) => {
        if (!e.data.size) return;
        const u8 = new Uint8Array(await e.data.arrayBuffer()); let s2 = '';
        for (let i = 0; i < u8.length; i += 0x8000) s2 += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
        ut({ typ: 'bit', b64: btoa(s2) });
      };
      rec.onstop = () => setTimeout(() => ut({ typ: 'slut' }), 500);
      rec.start(1000);
      ut({ typ: 'logg', text: 'spelar in mötets strömmar' + (tvilling() ? '' : ' (ingen video från tvillingen än)') });
      return true;
    },
    stoppa() { if (rec && rec.state !== 'inactive') rec.stop(); else ut({ typ: 'slut' }); },
  };
})();
