// Gemensam utskrift av __natStat.las() (natstat.js) för motesrobot.mjs och intervjuare.mjs.
export function natRad(r) {
  if (!r) return 'ingen statistik';
  const del = [];
  if (r.kalla) del.push(`källa ${r.kalla.fps} fps`);
  if (r.ut) del.push(`ut ${r.ut.fps} fps ${r.ut.w}x${r.ut.h} (${r.ut.lager} lager${r.ut.kodare ? ", " + r.ut.kodare : ""}) kod ${r.ut.kodMs} ms ${r.ut.kbps} kbps` +
    ` begr ${r.ut.begr} cpu ${Math.round(100 * r.ut.begrCpu)}% bw ${Math.round(100 * r.ut.begrBw)}%` +
    (r.ut.rttMs != null ? ` rtt ${r.ut.rttMs} ms förlust ${r.ut.forlust}` : '') + (r.ut.pli ? ` pli ${r.ut.pli}` : ''));
  if (r.natet && r.natet.tillgKbps) del.push(`nätet ${r.natet.tillgKbps} kbps`);
  if (r.in) del.push(`in ${r.in.fps} fps ${r.in.w}x${r.in.h} intervall ${r.in.ifdMs}±${r.in.ifdStdMs} ms tappade ${r.in.tappade}` +
    ` frys ${r.in.frys} (${r.in.frysS} s) jb ${r.in.jbMs} ms förlorade ${r.in.forlorade}`);
  for (const k of ['ut', 'in']) {
    const f = r.intervall && r.intervall[k];
    if (f && f.n) del.push(`bilder ${k} p50 ${f.p50} p99 ${f.p99} max ${f.max} ms, >80: ${f.over80}, >120: ${f.over120}`);
  }
  return del.join(' | ');
}

// Summering över en hel körning (rader från las()).
export function natSumma(rader) {
  const s = { rader: rader.length, utFps: [], inFps: [], frys: 0, frysS: 0, tappade: 0, begrCpuMax: 0, begrBwMax: 0, ifdStd: [],
    ut80: 0, ut120: 0, utN: 0, in80: 0, in120: 0, inN: 0, utMax: 0, inMax: 0 };
  for (const r of rader) {
    if (r.ut) { s.utFps.push(r.ut.fps); s.begrCpuMax = Math.max(s.begrCpuMax, r.ut.begrCpu); s.begrBwMax = Math.max(s.begrBwMax, r.ut.begrBw); }
    if (r.in) { s.inFps.push(r.in.fps); s.frys += r.in.frys; s.frysS += r.in.frysS; s.tappade += r.in.tappade; s.ifdStd.push(r.in.ifdStdMs); }
    const iu = r.intervall && r.intervall.ut, ii = r.intervall && r.intervall.in;
    if (iu && iu.n) { s.ut80 += iu.over80; s.ut120 += iu.over120; s.utN += iu.n; s.utMax = Math.max(s.utMax, iu.max); }
    if (ii && ii.n) { s.in80 += ii.over80; s.in120 += ii.over120; s.inN += ii.n; s.inMax = Math.max(s.inMax, ii.max); }
  }
  const med = (a) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] : null);
  return { rader: s.rader, utFpsMedian: med(s.utFps), inFpsMedian: med(s.inFps), frysningar: s.frys, frysS: +s.frysS.toFixed(2),
    tappade: s.tappade, begrCpuMax: s.begrCpuMax, begrBwMax: s.begrBwMax, ifdStdMedianMs: med(s.ifdStd),
    utBilder: s.utN, utOver80: s.ut80, utOver120: s.ut120, utMaxMs: s.utMax,
    inBilder: s.inN, inOver80: s.in80, inOver120: s.in120, inMaxMs: s.inMax };
}
