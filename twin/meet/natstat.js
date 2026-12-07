// Nätstatistik för Meet-sidorna (studieguide-analys-2026-12-07.md, steg 0): var uppstår frysningarna?
// Injiceras före sida.js (roboten, sändaren) och intervjuare_sida.js (Sam, mottagaren). Fångar sidans
// RTCPeerConnection, och __natStat.las() ger skillnaden sedan förra anropet:
//   kalla: bilder från vår canvas in i WebRTC (media-source), ut: det kodaren skickade (största aktiva lagret),
//   begr: andel av tiden kodaren var begränsad (cpu/bandbredd), in: det mottagaren avkodade, tappade och frös,
//   intervall: våra egna bildintervall (roboten: requestFrame, Sam: bilder ur tvillingens spår).
// Frysningar i WebRTC räknas först över max(3 x snitt, snitt + 150 ms) (~190 ms vid 25 fps); Meets 0,12 s-hack syns
// därför bara i intervallen (in.ifdStd, over80/over120), inte i freezeCount.
(() => {
  if (window.__natStat) return;
  const pcs = [];
  const RPC = window.RTCPeerConnection;
  if (RPC) {
    const Ny = function (...a) { const pc = new RPC(...a); pcs.push(pc); return pc; };
    Ny.prototype = RPC.prototype; Object.setPrototypeOf(Ny, RPC);
    window.RTCPeerConnection = Ny;
  }
  const iv = { ut: [], in: [] }, senast = { ut: 0, in: 0 };
  let forra = {};
  const fordel = (a) => {
    if (!a.length) return { n: 0 };
    const s = [...a].sort((x, y) => x - y), q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    const over = (g) => a.filter((x) => x > g).length;
    return { n: a.length, p50: +q(0.5).toFixed(1), p99: +q(0.99).toFixed(1), max: +s[s.length - 1].toFixed(1),
      over50: over(50), over80: over(80), over120: over(120) };
  };
  const d = (nu, id, f) => (nu[f] ?? 0) - ((forra[id] && forra[id][f]) ?? 0);
  window.__natStat = {
    bild(typ) {  // anropas per bild: 'ut' (requestFrame hos roboten) eller 'in' (Sam, bild ur tvillingens spår)
      const pn = performance.now();
      if (senast[typ]) iv[typ].push(pn - senast[typ]);
      senast[typ] = pn;
      if (iv[typ].length > 5000) iv[typ].splice(0, 2500);
    },
    async las() {
      const r = { t: Date.now(), pcs: pcs.filter((p) => p.connectionState !== 'closed').length };
      const nu = {};
      for (const pc of pcs) {
        if (pc.connectionState === 'closed' || pc.__ejTappa) continue;
        let st; try { st = await pc.getStats(); } catch (e) { continue; }
        st.forEach((s) => { nu[s.id] = s; });
      }
      const alla = Object.values(nu);
      const sek = (id) => Math.max(0.001, ((nu[id].timestamp ?? 0) - ((forra[id] && forra[id].timestamp) ?? nu[id].timestamp - 1000)) / 1000);
      // kalla: canvasens bilder in i WebRTC
      const ms = alla.filter((s) => s.type === 'media-source' && s.kind === 'video');
      if (ms.length && forra[ms[0].id]) { const s = ms[0]; r.kalla = { fps: +(d(s, s.id, 'frames') / sek(s.id)).toFixed(1), w: s.width, h: s.height }; }
      // ut: det största lagret som skickar
      const ut = alla.filter((s) => s.type === 'outbound-rtp' && s.kind === 'video' && forra[s.id] && d(s, s.id, 'framesSent') > 0)
        .sort((a, b) => (b.frameWidth || 0) - (a.frameWidth || 0));
      if (ut.length) {
        const s = ut[0], sk = d(s, s.id, 'framesSent'), kod = d(s, s.id, 'framesEncoded');
        const qd = s.qualityLimitationDurations || {}, qf = (forra[s.id] && forra[s.id].qualityLimitationDurations) || {};
        const q = (k) => (qd[k] ?? 0) - (qf[k] ?? 0), tot = Math.max(0.001, q('none') + q('cpu') + q('bandwidth') + q('other'));
        r.ut = { fps: +(sk / sek(s.id)).toFixed(1), w: s.frameWidth, h: s.frameHeight, lager: ut.length, kodare: s.encoderImplementation,
          kodMs: kod ? +(1000 * d(s, s.id, 'totalEncodeTime') / kod).toFixed(1) : null,
          kbps: Math.round(ut.reduce((m, x) => m + 8 * d(x, x.id, 'bytesSent') / sek(x.id), 0) / 1000),
          begr: s.qualityLimitationReason, begrCpu: +(q('cpu') / tot).toFixed(2), begrBw: +(q('bandwidth') / tot).toFixed(2),
          nack: d(s, s.id, 'nackCount'), pli: d(s, s.id, 'pliCount') };
        const ri = alla.find((x) => x.type === 'remote-inbound-rtp' && x.localId === s.id);
        if (ri) { r.ut.rttMs = ri.roundTripTime != null ? Math.round(ri.roundTripTime * 1000) : null; r.ut.forlust = ri.fractionLost; }
      }
      const cp = alla.find((x) => x.type === 'candidate-pair' && x.nominated && x.state === 'succeeded');
      if (cp) r.natet = { rttMs: cp.currentRoundTripTime != null ? Math.round(cp.currentRoundTripTime * 1000) : null,
        tillgKbps: cp.availableOutgoingBitrate ? Math.round(cp.availableOutgoingBitrate / 1000) : null };
      // in: den mest avkodade inkommande videon
      const inn = alla.filter((s) => s.type === 'inbound-rtp' && s.kind === 'video' && forra[s.id]).sort((a, b) => d(b, b.id, 'framesDecoded') - d(a, a.id, 'framesDecoded'));
      if (inn.length && d(inn[0], inn[0].id, 'framesDecoded') > 0) {
        const s = inn[0], n = d(s, s.id, 'framesDecoded');
        const sum = d(s, s.id, 'totalInterFrameDelay'), sq = d(s, s.id, 'totalSquaredInterFrameDelay');
        const medel = n ? sum / n : 0, std = n ? Math.sqrt(Math.max(0, sq / n - medel * medel)) : 0;
        const jb = d(s, s.id, 'jitterBufferEmittedCount');
        r.in = { fps: +(n / sek(s.id)).toFixed(1), w: s.frameWidth, h: s.frameHeight, avkodare: s.decoderImplementation,
          tappade: d(s, s.id, 'framesDropped'), frys: d(s, s.id, 'freezeCount'), frysS: +d(s, s.id, 'totalFreezesDuration').toFixed(2),
          pauser: d(s, s.id, 'pauseCount'), ifdMs: +(medel * 1000).toFixed(1), ifdStdMs: +(std * 1000).toFixed(1),
          jbMs: jb ? Math.round(1000 * d(s, s.id, 'jitterBufferDelay') / jb) : null,
          forlorade: d(s, s.id, 'packetsLost'), kbps: Math.round(8 * d(s, s.id, 'bytesReceived') / sek(s.id) / 1000) };
      }
      r.intervall = { ut: fordel(iv.ut), in: fordel(iv.in) };
      iv.ut.length = 0; iv.in.length = 0;
      forra = nu;
      return r;
    },
  };
})();
