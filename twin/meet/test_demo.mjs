// Generalrepetition av Meet-demon utan Google: en lokal sida gör som Meet (som test_mote.mjs), spelar intervjuarens
// frågor (fragor.txt, inlästa av intervjuare.mjs --bara-ljud) en i taget i "mötet", väntar ut tvillingens svar och
// spelar in det mötet får från tvillingen (kameran med tavla, skill och textning, och rösten). Webm i %TEMP%.
//
//   node twin/meet/test_demo.mjs [--fran 1] [--till 7] [--fragor twin/meet/fragor_snabb.txt]
import { createServer } from 'node:http';
import { spawn, spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const flagga = (n, d) => { const i = argv.indexOf('--' + n); return i >= 0 ? argv[i + 1] : d; };
const PORT = 8783, UT = mkdtempSync(join(tmpdir(), 'meet_demo_test_'));
const lista = spawnSync(process.execPath, [join(HERE, 'intervjuare.mjs'), '--bara-ljud', ...(flagga('fragor') ? ['--fragor', flagga('fragor')] : [])], { encoding: 'utf8' }).stdout
  .split(/\r?\n/).filter((r) => r.includes('\t')).map((r) => r.split('\t')[1]);
const fran = Number(flagga('fran', '1')), till = Number(flagga('till', String(lista.length)));
const filer = lista.slice(fran - 1, till);
// Sams kamera: visa=scen (scener.js) och avbryt=s per rad, som intervjuare.mjs. Utan det tittade tvillingen på sin egen
// bild som "den andra" (generalrepet 2026-12-06: en påhittad mustasch).
const rader = readFileSync(flagga('fragor', join(HERE, 'fragor.txt')), 'utf8').split(/\r?\n/).filter((r) => r.trim() && !r.trim().startsWith('#'))
  .map((r) => /^(?:sv|en|de)\|(?:(visa|forskjut|avbryt)=([\w.]+)\|)?/.exec(r.trim()) || []).slice(fran - 1, till);
const VISA = rader.map((m) => (m[1] === 'visa' ? m[2] : null)), AVB = rader.map((m) => (m[1] === 'avbryt' ? Number(m[2]) : 0));
// forskjut=ms (fragor_lappsynk.txt): robotens försprång för ljudet sätts före frågan (styrporten), och tidsavsnitten
// sparas som motet_ser_segment.json så att twin/app/lappsynk.py mäter synken per försprång
const FSK = rader.map((m) => (m[1] === 'forskjut' ? Number(m[2]) : null));
// --avbryt N: på fråga N (räknat från 1) avbryter "Sam" 3 s in i svaret (avbryt.wav i meet_fragor) och provet mäter
// hur snabbt tvillingen tystnar
const AVBRYT = Number(flagga('avbryt', '0'));
// --ren: bara tvillingens ljud i inspelningen (läppsynksmätningen, twin/app/lappsynk.py): Sams frågor förstör annars
// korrelationen mellan munnen och ljudet
const REN = argv.includes('--ren');
const AVBRYT_FIL = join(dirname(filer[0] || '.'), 'avbryt.wav');
console.log(`${filer.length} frågor`);

const SIDA = `<!doctype html><meta charset=utf-8><title>testmöte</title>
<body data-tvilling-test="i-mote" style="font:14px sans-serif;background:#222;color:#ddd">
<video id=b autoplay playsinline width=480></video><video id=samv autoplay playsinline muted width=960></video><pre id=st></pre>
<script src="/scener.js"></script>
<script>
const logg = (t) => { st.textContent += t + '\\n'; fetch('/logg', { method: 'POST', body: t }); };
(async () => {
  const lokal = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
  const syster = new RTCPeerConnection(), robot = new RTCPeerConnection();
  syster.__ejTappa = true;  // den här tar emot tvillingens röst: roboten (samma sida) ska inte höra sig själv
  syster.onicecandidate = (e) => e.candidate && robot.addIceCandidate(e.candidate);
  robot.onicecandidate = (e) => e.candidate && syster.addIceCandidate(e.candidate);
  const fran = new MediaStream();
  syster.ontrack = (e) => { fran.addTrack(e.track); b.srcObject = fran; };
  lokal.getTracks().forEach((t) => robot.addTrack(t, lokal));
  const ac = new AudioContext({ sampleRate: 48000 }), mic = ac.createMediaStreamDestination(), rec = ac.createMediaStreamDestination();
  mic.stream.getAudioTracks().forEach((t) => syster.addTrack(t, mic.stream));
  // Sams kamera: namnkort eller det Sam håller upp, till roboten som en vanlig deltagares video
  const sc = document.createElement('canvas'); sc.width = 1280; sc.height = 720; const sg = sc.getContext('2d');
  let scen = null;
  const ritaSam = () => {
    if (scen && window.__SCENER[scen]) return window.__SCENER[scen](sg, 1280, 720);
    sg.fillStyle = '#1f2a36'; sg.fillRect(0, 0, 1280, 720); sg.fillStyle = '#5b8def'; sg.beginPath(); sg.arc(640, 360, 168, 0, 7); sg.fill();
    sg.fillStyle = '#fff'; sg.font = 'bold 144px sans-serif'; sg.textAlign = 'center'; sg.textBaseline = 'middle'; sg.fillText('S', 640, 368);
  };
  ritaSam(); setInterval(ritaSam, 400);
  const samStrom = sc.captureStream(5); samStrom.getVideoTracks().forEach((t) => syster.addTrack(t, samStrom));
  robot.ontrack = (e) => { if (e.track.kind === 'video') samv.srcObject = new MediaStream([e.track]); };
  const VISA = ${JSON.stringify(VISA)}, AVB = ${JSON.stringify(AVB)}, FSK = ${JSON.stringify(FSK)}, segment = [];
  const o = await syster.createOffer(); await syster.setLocalDescription(o); await robot.setRemoteDescription(o);
  const s = await robot.createAnswer(); await robot.setLocalDescription(s); await syster.setRemoteDescription(s);
  await new Promise((r) => setTimeout(r, 2500));
  // tvillingens röst: till inspelningen och till nivåmätaren
  const an = ac.createAnalyser(); an.fftSize = 1024; const buf = new Float32Array(1024);
  const src = ac.createMediaStreamSource(new MediaStream(fran.getAudioTracks())); src.connect(an); src.connect(rec);
  const niva = () => { an.getFloatTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v)); return m; };
  // som intervjuaren: videon ritas på en canvas i 1280x720 (MediaRecorder låser annars storleken vid första bilden,
  // och WebRTC börjar lågupplöst), och den verkliga upplösningen loggas
  const cv = document.createElement('canvas'); cv.width = 1280; cv.height = 720; const cg = cv.getContext('2d');
  // Varje mottagen bild ritas när den kommer (requestVideoFrameCallback) och skickas till inspelningen med requestFrame.
  // Förut ritade en setInterval på 40 ms: timerns egna hack blev 0,12-0,36 s "frysningar" i inspelningen, fast sidan
  // och WebRTC levererade alla bilder (repetition 10, 2026-12-06).
  const cvSpar = cv.captureStream(0).getVideoTracks()[0];
  const mott = { n: 0, luckor: 0, max: 0, t: 0 };  // bilder som mottagaren visade, och glapp över 100 ms mellan dem
  // Bilderna läses direkt ur det mottagna spåret (MediaStreamTrackProcessor): rVFC följde fönstrets egen ritning och
  // gav glapp på 133 ms fast WebRTC levererade allt (repetition 11-12: 98 sådana "frysningar" i inspelningen).
  const rakna = (nu) => { if (mott.t) { const dt = nu - mott.t; mott.max = Math.max(mott.max, dt); if (dt > 100) mott.luckor++; } mott.t = nu; mott.n++; };
  const vt = fran.getVideoTracks()[0];
  if (window.MediaStreamTrackProcessor && vt) {
    (async () => {
      const r = new MediaStreamTrackProcessor({ track: vt.clone() }).readable.getReader();
      for (;;) {
        const { value: f, done } = await r.read(); if (done) break;
        cg.drawImage(f, 0, 0, 1280, 720); f.close(); cvSpar.requestFrame(); rakna(performance.now());
      }
    })();
  } else {
    const ritaB = (nu) => {
      if (b.videoWidth) { cg.drawImage(b, 0, 0, 1280, 720); cvSpar.requestFrame(); }
      rakna(nu);
      b.requestVideoFrameCallback(ritaB);
    };
    b.requestVideoFrameCallback(ritaB);
  }
  // Chromes egna mått på mottagarsidan (det mötet upplever): frysningar enligt WebRTC-statistiken och tappade bilder
  let forraStat = null, forraUt = null;
  const rtcStat = async () => {
    let v = null; (await syster.getStats()).forEach((r) => { if (r.type === 'inbound-rtp' && r.kind === 'video') v = r; });
    if (!v) return '';
    const nu = { f: v.freezeCount || 0, fs: v.totalFreezesDuration || 0, d: v.framesDropped || 0, p: v.totalPausesDuration || 0 };
    const f = forraStat || { f: 0, fs: 0, d: 0, p: 0 }; forraStat = nu;
    const m = { ...mott }; mott.n = 0; mott.luckor = 0; mott.max = 0;
    // avsändarens sida (roboten): kodade bilder, och om Chrome själv drar ner takten (processor eller bandbredd)
    let o = null, src = null; (await robot.getStats()).forEach((r) => { if (r.type === 'outbound-rtp' && r.kind === 'video') o = r; if (r.type === 'media-source' && r.kind === 'video') src = r; });
    const ut = o ? { e: o.framesEncoded || 0, s: src ? src.frames || 0 : 0 } : null;
    const fu = forraUt || { e: 0, s: 0 }; forraUt = ut;
    const sand = o ? ' | avsändaren: ' + (ut.s - fu.s) + ' bilder in, ' + (ut.e - fu.e) + ' kodade, gräns: ' + (o.qualityLimitationReason || '-') + ', ' + (o.frameWidth || '?') + 'x' + (o.frameHeight || '?') + ', kodare ' + (o.encoderImplementation || '?') : '';
    return ' | mottagaren: ' + m.n + ' bilder, ' + m.luckor + ' glapp > 100 ms (längsta ' + Math.round(m.max) + ' ms), WebRTC-frysningar ' + (nu.f - f.f) + ' (' + (nu.fs - f.fs).toFixed(2) + ' s), tappade ' + (nu.d - f.d) + sand;
  };
  setInterval(() => logg('upplösning ' + b.videoWidth + 'x' + b.videoHeight), 30000);
  const strom = new MediaStream([cvSpar, ...rec.stream.getAudioTracks()]);
  const mr = new MediaRecorder(strom, { mimeType: 'video/webm;codecs=vp9,opus', videoBitsPerSecond: 6e6 }), bitar = [];
  mr.ondataavailable = (e) => bitar.push(e.data); mr.start(1000); const recStart = performance.now();
  await new Promise((r) => setTimeout(r, 8000));  // roboten ska hinna börja lyssna
  await rtcStat();  // nollställ
  const t00 = performance.now();
  for (let i = 0; i < ${filer.length}; i++) {
    if (VISA[i] && scen !== VISA[i]) { scen = VISA[i]; ritaSam(); await new Promise((r) => setTimeout(r, 1500)); }
    if (FSK[i] !== null) logg('försprång ' + await fetch('http://127.0.0.1:8786/forskjut', { method: 'POST', body: String(FSK[i]) }).then((r) => r.text()).catch((e) => 'fel ' + e) + ' ms');
    const segStart = (performance.now() - recStart) / 1000;
    const ab = await ac.decodeAudioData(await (await fetch('/fraga' + i + '.wav')).arrayBuffer());
    const k = ac.createBufferSource(); k.buffer = ab; k.connect(mic); if (!${REN}) k.connect(rec); k.start();
    // frågans slut = sista ljudet i filen (rösten lägger tystnad efter), och svarets början mäts på 20 ms när
    // (förut 250 ms-steg: 0,98 / 1,23 / 1,48 / 1,74 s var bara stegen)
    const kd = ab.getChannelData(0); let sist = kd.length - 1; while (sist > 0 && Math.abs(kd[sist]) < 0.01) sist--;
    const slutFraga = performance.now() + (sist / ab.sampleRate) * 1000;
    await new Promise((r) => setTimeout(r, (sist / ab.sampleRate) * 1000));
    let borjade = 0, tyst = 0, avbrot = false;
    for (let u = 0; u < 400 && !borjade; u++) { if (niva() > 0.02 && performance.now() > slutFraga + 150) borjade = performance.now(); else await new Promise((r) => setTimeout(r, 20)); }
    for (let t = 0; t < 4 * 120; t++) {
      const n = niva();
      if (n > 0.02) { if (!borjade) borjade = performance.now(); tyst = 0; } else if (borjade) tyst += 250;
      if (${AVBRYT} === i + 1 && borjade && !avbrot && performance.now() - borjade > 3000) {
        avbrot = true;
        const ab2 = await ac.decodeAudioData(await (await fetch('/avbryt.wav')).arrayBuffer());
        const k2 = ac.createBufferSource(); k2.buffer = ab2; k2.connect(mic); k2.connect(rec); k2.start();
        const ta = performance.now();
        let tystT = 0;
        for (let u = 0; u < 400; u++) {  // tills tvillingens röst har tystnat (0,3 s under tröskeln)
          await new Promise((r) => setTimeout(r, 25));
          if (niva() < 0.02) { tystT += 25; if (tystT >= 300) break; } else tystT = 0;
        }
        logg('avbrott: tvillingen tystnade ' + ((performance.now() - ta - 300) / 1000).toFixed(2) + ' s efter att Sam började prata');
        await new Promise((r) => setTimeout(r, ab2.duration * 1000));
        borjade = 0; tyst = 0;  // vänta in svaret på avbrottet
        continue;
      }
      if (AVB[i + 1] && borjade && performance.now() - borjade > AVB[i + 1] * 1000) { logg('Sam avbryter'); break; }
      if (borjade && tyst >= 750) {  // klart när tvillingen släppt ordet (robotens styrport), som intervjuare.mjs
        const har = await fetch('http://127.0.0.1:8786/tur').then((r) => r.json()).then((j) => j.tur).catch(() => null);
        if (har === false || (har === null && tyst >= 3000) || tyst >= 8000) break;
      }
      if (!borjade && t > 4 * 25) break;
      await new Promise((r) => setTimeout(r, 250));
    }
    segment.push({ fraga: i + 1, forskjut: FSK[i], start_s: segStart, slut_s: (performance.now() - recStart) / 1000 });
    logg('fråga ' + (i + 1) + ': ' + (borjade ? 'svaret började ' + ((borjade - slutFraga) / 1000).toFixed(2) + ' s efter frågan, klart vid ' + ((performance.now() - t00) / 1000).toFixed(0) + ' s' : 'INGET SVAR') + await rtcStat());
    if (scen && VISA[i + 1] !== scen) { scen = null; ritaSam(); }
    await new Promise((r) => setTimeout(r, AVB[i + 1] ? 0 : 800));
  }
  mr.stop(); await new Promise((r) => (mr.onstop = r));
  if (FSK.some((f) => f !== null)) await fetch('/segment', { method: 'POST', body: JSON.stringify(segment) });
  await fetch('/upp', { method: 'POST', body: new Blob(bitar) });
})();
</script>`;

let klar;
const fardig = new Promise((r) => { klar = r; });
createServer((req, res) => {
  const m = /^\/fraga(\d+)\.wav$/.exec(req.url);
  if (m) { res.writeHead(200, { 'Content-Type': 'audio/wav' }); return res.end(readFileSync(filer[Number(m[1])])); }
  if (req.url === '/scener.js') { res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' }); return res.end(readFileSync(join(HERE, 'scener.js'))); }
  if (req.url === '/avbryt.wav') { res.writeHead(200, { 'Content-Type': 'audio/wav' }); return res.end(readFileSync(AVBRYT_FIL)); }
  if (req.url === '/logg' && req.method === 'POST') {
    const d = []; req.on('data', (c) => d.push(c)); req.on('end', () => { console.log('  sidan | ' + Buffer.concat(d).toString()); res.end('ok'); });
    return;
  }
  if (req.url === '/segment' && req.method === 'POST') {
    const d = []; req.on('data', (c) => d.push(c)); req.on('end', () => { writeFileSync(join(UT, 'motet_ser_segment.json'), Buffer.concat(d)); res.end('ok'); });
    return;
  }
  if (req.url === '/upp' && req.method === 'POST') {
    const d = []; req.on('data', (c) => d.push(c)); req.on('end', () => { const p = join(UT, 'motet_ser.webm'); writeFileSync(p, Buffer.concat(d)); res.end('ok'); klar(p); });
    return;
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(SIDA);
}).listen(PORT, '127.0.0.1');

const robot = spawn(process.execPath, [join(HERE, 'motesrobot.mjs'), `http://127.0.0.1:${PORT}/`, '--test', '--vem', 'publik', '--port', '9334', '--styr', '8786', ...(argv.includes('--utan-spek') ? ['--utan-spek'] : [])],
  { stdio: ['ignore', 'pipe', 'inherit'] });
robot.stdout.on('data', (d) => process.stdout.write('  robot | ' + d.toString().replace(/\n(?=.)/g, '\n  robot | ')));
const fil = await Promise.race([fardig, new Promise((r) => setTimeout(() => r(null), 15 * 60000))]);
robot.kill();
spawn('taskkill', ['/F', '/T', '/PID', String(robot.pid)], { stdio: 'ignore' });
if (!fil) { console.log('FEL: ingen inspelning kom tillbaka'); process.exit(1); }
console.log('inspelning:', fil);
process.exit(0);
