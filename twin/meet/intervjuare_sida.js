// Körs i intervjuarens Meet-sida (intervjuare.mjs). Kameran: ett namnkort. Mikrofonen: frågorna (WAV). Mötesljudet
// tappas av (som i sida.js) för att höra när tvillingen pratar. Inspelning av fliken (Meet-vyn) med ljud: flikens ljud
// (tvillingen) + egna frågor, till roboten i bitar via __samUt.
(() => {
  if (window.__sam) return;
  const ut = (o) => { try { window.__samUt(JSON.stringify(o)); } catch (e) { /* test */ } };
  let actx = null, dest = null, mix = null, rec = null, vtrack = null, recMix = null;
  let niva = 0, textning = '', textningT = 0, textningS = 0, sprak = '', sprakT = 0, kort = null, titel = null;
  let scen = null, scenT = 0, ritaKamera = () => {}, renInspelning = false, ram = null;
  const NAMN = (window.__samNamn || 'Sam');
  // Det Sam håller upp för kameran. Allt är ritat här (inga foton): en whiteboard med en skiss av tvillingens
  // arkitektur med ett medvetet fel (ett molnmoln), en kodsnutt med buggar att granska, och en gummianka.
  const SCENER = window.__SCENER || {};  // scener.js (läses in före den här filen)
  function init() {
    if (actx) return;
    actx = new AudioContext({ sampleRate: 48000 });
    dest = actx.createMediaStreamDestination();
    recMix = actx.createMediaStreamDestination();   // till inspelningen: egna frågor (flikens ljud läggs till där)
    mix = actx.createGain();
    const an = actx.createAnalyser(); an.fftSize = 1024; mix.connect(an);
    const buf = new Float32Array(1024);
    setInterval(() => { an.getFloatTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v)); niva = Math.max(niva * 0.6, m); }, 50);
    // kameran: namnkortet, eller det Sam håller upp (visa(): whiteboard, kod, anka), ritat i 1280x720 så att texten går
    // att läsa även när Meet skalar ner bilden
    const c = document.createElement('canvas'); c.width = 1280; c.height = 720;
    const g = c.getContext('2d');
    const rita = () => {
      if (scen && SCENER[scen]) { SCENER[scen](g, 1280, 720); return; }
      g.fillStyle = '#1f2a36'; g.fillRect(0, 0, 1280, 720);
      g.fillStyle = '#5b8def'; g.beginPath(); g.arc(640, 360, 168, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#fff'; g.font = 'bold 144px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(NAMN[0], 640, 368);
      if (window.__samUnder) {  // namnkortet med en rad under (demon: "Robin" / "the real one"), stort nog för en liten ruta
        g.fillStyle = '#1f2a36'; g.fillRect(0, 0, 1280, 720);
        g.fillStyle = '#5b8def'; g.beginPath(); g.arc(640, 250, 150, 0, Math.PI * 2); g.fill();
        g.fillStyle = '#fff'; g.font = 'bold 130px sans-serif'; g.fillText(NAMN[0], 640, 258);
        g.font = '600 110px "Segoe UI", sans-serif'; g.fillText(NAMN, 640, 500);
        g.fillStyle = '#9fb3c8'; g.font = '76px "Segoe UI", sans-serif'; g.fillText(window.__samUnder, 640, 610);
      }
    };
    rita();
    ritaKamera = rita;
    setInterval(rita, 400);  // en ny bildruta då och då, så att Meet alltid har den aktuella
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
    async fraga(b64, text, lang) {  // spela en fråga i mikrofonen (och i inspelningen); ger längden i sekunder
      init(); await actx.resume().catch(() => {});
      const ab = await actx.decodeAudioData(b64bytes(b64).buffer);
      const s = actx.createBufferSource(); s.buffer = ab; s.connect(dest); if (!renInspelning) s.connect(recMix); s.start();
      textning = text || ''; textningT = performance.now(); textningS = ab.duration;
      if (lang && lang !== sprak) { sprak = lang; sprakT = performance.now(); }
      return ab.duration;
    },
    titel(rader, ms) { titel = { rader, t0: performance.now(), ms }; },  // titelkort över hela bilden (början och slutet)
    visa(namn) { init(); scen = namn || null; scenT = performance.now(); ritaKamera(); return !!(scen && SCENER[scen]); },  // håll upp något för kameran
    // Inspelningen byggs av mötets egna strömmar (tvillingens video och röst, egna frågor), aldrig av skärmen eller
    // fliken: en skärminspelning fångade en gång hela skrivbordet. Inget utanför mötets strömmar kan komma med.
    async spelaIn(ren = false) {
      renInspelning = !!ren;
      init();
      const W = 1280, H = 720, c = document.createElement('canvas'); c.width = W; c.height = H;
      const g = c.getContext('2d');
      const tvilling = () => {
        let basta = null, yta = 0;
        for (const v of document.querySelectorAll('video')) {
          const t = v.srcObject && v.srcObject.getVideoTracks ? v.srcObject.getVideoTracks()[0] : null;
          if (!t || t.readyState !== 'live' || !v.videoWidth || (vtrack && t.id === vtrack.id)) continue;
          // Meet märker de andras video "remote"; annars (testsidan) den största videon som inte är vår egen
          const a = v.videoWidth * v.videoHeight * (/remote/i.test(t.label) ? 100 : 1); if (a > yta) { yta = a; basta = v; }
        }
        return basta;
      };
      const SPRAK = { en: 'English', sv: 'Svenska', de: 'Deutsch' };
      const piller = (x, y, liten, stor, farg) => {
        g.textBaseline = 'middle'; g.textAlign = 'left';
        g.font = '600 15px "Segoe UI", sans-serif'; const w1 = g.measureText(liten).width;
        g.font = '600 24px "Segoe UI", sans-serif'; const w2 = g.measureText(stor).width, w = w1 + w2 + 54, h = 46;
        g.fillStyle = 'rgba(20,24,31,.78)'; g.beginPath(); g.roundRect(x - w, y, w, h, 23); g.fill();
        g.fillStyle = farg; g.font = '600 15px "Segoe UI", sans-serif'; g.fillText(liten, x - w + 20, y + h / 2 + 1);
        g.fillStyle = '#fff'; g.font = '600 24px "Segoe UI", sans-serif'; g.fillText(stor, x - w + 34 + w1, y + h / 2 + 1);
      };
      const radbryt = (txt, maxW) => { const ut_ = []; let r = ''; for (const o of txt.split(' ')) { if (r && g.measureText(r + ' ' + o).width > maxW) { ut_.push(r); r = o; } else r = r ? r + ' ' + o : o; } if (r) ut_.push(r); return ut_; };
      const rita = () => {
        const pn = performance.now();
        g.fillStyle = '#202124'; g.fillRect(0, 0, W, H);
        const v = tvilling();  // tvillingens kamera är 16:9 (1280x720): hela bilden, ingenting beskärs
        // Sam håller upp något: tvillingen glider åt vänster och Sams kamera visas stort till höger
        const visas = scen && SCENER[scen], dx = visas ? -300 * Math.min(1, (pn - scenT) / 500) : 0;
        const kb = ram || v, kw = ram ? ram.displayWidth : (v && v.videoWidth), kh = ram ? ram.displayHeight : (v && v.videoHeight);
        if (kb && kw) { const sk = Math.min(W / kw, H / kh), w = kw * sk, h = kh * sk; g.drawImage(kb, (W - w) / 2 + dx, (H - h) / 2, w, h); }
        if (visas) {
          const a = Math.min(1, (pn - scenT) / 500), KW = 640, KH = 360, KX = W - 24 - KW, KY = 150;
          g.save(); g.globalAlpha = a; g.shadowColor = 'rgba(0,0,0,.45)'; g.shadowBlur = 24;
          g.beginPath(); g.roundRect(KX, KY, KW, KH, 14); g.clip(); g.drawImage(kort, KX, KY, KW, KH); g.restore();
          g.save(); g.globalAlpha = a; piller(W - 24, KY - 58, 'LIVE', NAMN + "'s camera", '#f87171'); g.restore();
        }
        // namnet nere till vänster, som i Meet
        g.font = '600 20px "Segoe UI", sans-serif'; const nw = g.measureText('Robin (AI)').width + 28;
        g.fillStyle = 'rgba(0,0,0,.5)'; g.beginPath(); g.roundRect(20, H - 20 - 36, nw, 36, 8); g.fill();
        g.fillStyle = '#fff'; g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillText('Robin (AI)', 34, H - 20 - 18);
        // intervjuaren som liten bild uppe till höger
        const SW = 224, SH = 126, SX = W - 20 - SW, SY = 20;
        if (!visas) {
        g.save(); g.shadowColor = 'rgba(0,0,0,.35)'; g.shadowBlur = 16; g.beginPath(); g.roundRect(SX, SY, SW, SH, 12); g.clip(); g.drawImage(kort, SX, SY, SW, SH); g.restore();
        if (pn - textningT < textningS * 1000 + 300) { g.strokeStyle = '#8ab4f8'; g.lineWidth = 3; g.beginPath(); g.roundRect(SX, SY, SW, SH, 12); g.stroke(); }  // pratar
        g.font = '600 15px "Segoe UI", sans-serif'; g.fillStyle = '#fff'; g.textBaseline = 'alphabetic'; g.textAlign = 'left'; g.fillText(NAMN, SX + 10, SY + SH - 10);
        }
        if (sprak && sprak !== 'en' && !visas) { g.save(); g.globalAlpha = Math.min(1, (pn - sprakT) / 300); piller(W - 20, SY + SH + 12, 'LANGUAGE', SPRAK[sprak] || sprak, '#fbbf24'); g.restore(); }
        // frågan som textning längst ner medan den hörs (och strax efter)
        if (window.__textning && textning && pn - textningT < textningS * 1000 + 900) {
          g.font = '500 31px "Segoe UI", sans-serif'; const rr = radbryt(textning, W - 560).slice(0, 3), lh = 42;
          g.font = '600 31px "Segoe UI", sans-serif'; const lw = g.measureText(NAMN + ':  ').width;
          g.font = '500 31px "Segoe UI", sans-serif';
          const bw = Math.max(...rr.map((r, i) => g.measureText(r).width + (i ? 0 : lw))) + 48, bh = rr.length * lh + 20, bx = (W - bw) / 2, by = H - 28 - bh;
          g.fillStyle = 'rgba(12,14,18,.78)'; g.beginPath(); g.roundRect(bx, by, bw, bh, 14); g.fill();
          g.textBaseline = 'top'; g.textAlign = 'left';
          rr.forEach((r, i) => { let x = bx + 24; if (!i) { g.font = '600 31px "Segoe UI", sans-serif'; g.fillStyle = '#8ab4f8'; g.fillText(NAMN + ':', x, by + 12); x += lw; g.font = '500 31px "Segoe UI", sans-serif'; } g.fillStyle = '#fff'; g.fillText(r, x, by + 12 + i * lh); });
        }
        if (titel) {  // titelkort: tonas in och ut
          const t = pn - titel.t0, a = Math.max(0, Math.min(1, t / 400, (titel.ms - t) / 600));
          if (t > titel.ms) titel = null;
          else {
            g.save(); g.globalAlpha = a; g.fillStyle = 'rgba(16,18,22,.9)'; g.fillRect(0, 0, W, H);
            g.textAlign = 'center'; g.textBaseline = 'middle';
            titel.rader.forEach((r, i) => { g.font = i ? '400 30px "Segoe UI", sans-serif' : '700 56px "Segoe UI", sans-serif'; g.fillStyle = i ? '#c7cbd1' : '#fff'; g.fillText(r, W / 2, H / 2 - (titel.rader.length - 1) * 28 + i * 56 + (i ? 14 : 0)); });
            g.restore();
          }
        }
      };
      // En bild i inspelningen per bild från tvillingen: bilderna läses direkt ur tvillingens spår
      // (MediaStreamTrackProcessor) och varje ny bild ritas och skickas med requestFrame. Förut ritade en setInterval på
      // 40 ms och captureStream(25) tog bilder i egen takt (0,12-0,36 s "frysningar"), och requestVideoFrameCallback
      // följde fönstrets egen ritning (glapp på 133 ms fast Meet levererade allt). Utan bilder från tvillingen (inte
      // ansluten än, eller videon står) ritar en reservtimer, så att titelkort och textning ändå kommer med.
      const spar = c.captureStream(0).getVideoTracks()[0];
      let senast = 0, kopplad = null;
      const ruta = () => { rita(); spar.requestFrame(); senast = performance.now(); };
      const koppla = (v) => {
        const t = v.srcObject.getVideoTracks()[0];
        if (window.MediaStreamTrackProcessor && t) {
          kopplad = t;
          const kopia = t.clone(), r = new MediaStreamTrackProcessor({ track: kopia }).readable.getReader();
          (async () => {
            for (;;) {
              const { value: f, done } = await r.read();
              if (done || kopplad !== t) { if (f) f.close(); break; }
              if (ram) ram.close();
              ram = f; if (window.__natStat) window.__natStat.bild('in'); ruta();
            }
            try { r.cancel(); } catch (e) { /* redan stängd */ }
            kopia.stop();
          })();
        } else if (v.requestVideoFrameCallback) {
          kopplad = v;
          const cb = () => { if (kopplad !== v) return; if (window.__natStat) window.__natStat.bild('in'); ruta(); v.requestVideoFrameCallback(cb); };
          v.requestVideoFrameCallback(cb);
        }
      };
      setInterval(() => {
        const v = tvilling(), t = v && v.srcObject.getVideoTracks()[0];
        if (v && kopplad !== t && kopplad !== v) { if (ram) { ram.close(); ram = null; } koppla(v); }
        if (performance.now() - senast > 80) ruta();
      }, 40);
      ruta();
      window.__samBild = () => c.toDataURL('image/jpeg', 0.85).split(',')[1];  // test: en bild av inspelningen
      mix.connect(recMix);  // tvillingens röst (avtappad från Meet) + frågorna (kopplas i fraga())
      const strom = new MediaStream([spar, ...recMix.stream.getAudioTracks()]);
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
