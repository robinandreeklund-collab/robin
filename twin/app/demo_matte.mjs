// Demo och test av mattehjälpen genom den riktiga appen: en Chrome (ljudet avstängt) öppnar appen som ett av barnen,
// ställer frågorna med röst genom appens mikrofon (VoxCPM:s egen röst, inte Robins: annars tror röstigenkänningen att
// det är Robin), väntar ut svaret och tar en skärmbild av sidan med tavlan. Tider och hack: analys_lagg.py efteråt.
//
//   node twin/app/demo_matte.mjs [--vem elton] [--ut <katalog>] [--video]
//
// --video: en MP4 i twin/private/demo/ (gitignorerad). Bilden är sidans egna pixlar (CDP Page.startScreencast: bara
// den här fliken renderad, aldrig skrivbordet eller andra fönster) och ljudet tappas inne i sidan från appens egen
// Web Audio-uppspelning plus frågornas ljud. Ingen skärm- eller flikinspelning av operativsystemet.
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, existsSync, readFileSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..');
const argv = process.argv.slice(2);
const flagga = (n, d) => { const i = argv.indexOf('--' + n); return i >= 0 ? argv[i + 1] : d; };
const VEM = flagga('vem', 'elton');
const VIDEO = argv.includes('--video');
const UT = flagga('ut', join(process.env.TEMP, 'matte_demo'));
const APP = 'http://127.0.0.1:8790', TTS = 'http://127.0.0.1:8797', PORT = 9336;
mkdirSync(UT, { recursive: true });
const logg = (...a) => console.log(new Date().toTimeString().slice(0, 8), ...a);
const vila = (ms) => new Promise((r) => setTimeout(r, ms));

const FRAGOR = [
  ['ganger', 'Pappa, vad är sju gånger åtta?'],
  ['fel_svar', 'Femtiofyra.'],
  ['ratt_svar', 'Femtiosex!'],
  ['plus', 'Vad blir fyrtiofem plus trettioåtta?'],
  ['minus', 'Vad blir hundra minus trettiosju?'],
  ['delat', 'Vad blir tjugotre delat med fyra?'],
  ['brak', 'Vad är ett bråk?'],
  ['brak_folj', 'Kan du visa två tredjedelar?'],
  ['procent', 'Vad betyder procent?'],
  ['klocka', 'Hur läser man klockan? Vad är kvart över två?'],
  ['omkrets', 'Vad är skillnaden mellan omkrets och area?'],
];

// frågornas ljud (VoxCPM:s egen röst: roll utan referensklipp)
for (const [namn, text] of FRAGOR) {
  const f = join(UT, namn + '.wav');
  if (existsSync(f)) continue;
  const r = await fetch(`${TTS}/say?roll=demo_barn`, { method: 'POST', body: text });
  writeFileSync(f, Buffer.from(await r.arrayBuffer()));
}
logg('frågornas ljud klart');

const INJEKT = `(() => {
  // inspelningens ljud: allt som sidan kopplar till högtalaren kopplas också till en mixer (bara den här sidans ljud)
  const rec = new AudioContext({ sampleRate: 48000 }), recDest = rec.createMediaStreamDestination();
  const tappar = new WeakMap(), connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (mal, ...r) {
    const ut = connect.call(this, mal, ...r);
    try { if (mal instanceof AudioDestinationNode && this.context !== rec) {
      let t = tappar.get(this.context);
      if (!t) { t = this.context.createMediaStreamDestination(); tappar.set(this.context, t);
        rec.createMediaStreamSource(t.stream).connect(recDest); }
      connect.call(this, t);
    } } catch (e) { /* */ }
    return ut;
  };
  const ac = new AudioContext({ sampleRate: 48000 }), dest = ac.createMediaStreamDestination();
  const fragaTill = ac.createMediaStreamDestination(); rec.createMediaStreamSource(fragaTill.stream).connect(recDest);
  let mr = null, bitar = [];
  window.__inspelning = {
    async starta() { await rec.resume(); bitar = []; mr = new MediaRecorder(recDest.stream, { mimeType: 'audio/webm;codecs=opus', audioBitsPerSecond: 128000 });
      mr.ondataavailable = (e) => e.data.size && bitar.push(e.data); const t = await new Promise((r) => { mr.onstart = () => r(Date.now()); mr.start(1000); }); return t; },
    async stoppa() { await new Promise((r) => { mr.onstop = r; mr.stop(); }); const b = new Uint8Array(await new Blob(bitar).arrayBuffer());
      let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode.apply(null, b.subarray(i, i + 32768)); return btoa(s); } };
  const c = document.createElement('canvas'); c.width = 320; c.height = 240; const g = c.getContext('2d');
  g.fillStyle = '#555'; g.fillRect(0, 0, 320, 240); const vtrack = c.captureStream(5).getVideoTracks()[0];
  navigator.mediaDevices.getUserMedia = async (k) => { await ac.resume(); const s = [];
    if (k && k.audio) s.push(dest.stream.getAudioTracks()[0].clone()); if (k && k.video) s.push(vtrack.clone()); return new MediaStream(s); };
  window.__demo = { async spela(b64) { await ac.resume(); const b = Uint8Array.from(atob(b64), (x) => x.charCodeAt(0));
    const ab = await ac.decodeAudioData(b.buffer); const s = ac.createBufferSource(); s.buffer = ab; s.connect(dest); s.connect(fragaTill); s.start(); return ab.duration; } };
})();`;

const profil = join(REPO, 'brain', 'data', 'demo_chrome');
mkdirSync(profil, { recursive: true });
const chrome = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profil}`,
  '--no-first-run', '--no-default-browser-check', '--use-fake-ui-for-media-stream', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  '--window-size=1280,800', 'about:blank'], { stdio: 'ignore' });
const stang = () => { try { spawn('taskkill', ['/F', '/T', '/PID', String(chrome.pid)], { stdio: 'ignore' }); } catch { /* */ } };
let mal = null;
for (let i = 0; i < 60 && !mal; i++) { try { mal = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === 'page'); } catch { /* */ } if (!mal) await vila(500); }
const ws = new WebSocket(mal.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
let nid = 0; const vantar = new Map();
const rutor = [];  // skärmcastens bildrutor: [fil, tid i sekunder]
const VDIR = join(UT, 'video'); if (VIDEO) mkdirSync(VDIR, { recursive: true });
ws.onmessage = (m) => { const d = JSON.parse(m.data);
  if (d.method === 'Page.screencastFrame') { const f = join(VDIR, `f${String(rutor.length).padStart(6, '0')}.jpg`);
    writeFileSync(f, Buffer.from(d.params.data, 'base64')); rutor.push([f, d.params.metadata.timestamp]);
    ws.send(JSON.stringify({ id: ++nid, method: 'Page.screencastFrameAck', params: { sessionId: d.params.sessionId } })); return; }
  if (d.id && vantar.has(d.id)) { const { r, f } = vantar.get(d.id); vantar.delete(d.id); d.error ? f(new Error(d.error.message)) : r(d.result); } };
const cdp = (method, params = {}) => new Promise((r, f) => { const id = ++nid; vantar.set(id, { r, f }); ws.send(JSON.stringify({ id, method, params })); });
const kor = async (x) => { const r = await cdp('Runtime.evaluate', { expression: x, returnByValue: true, awaitPromise: true, userGesture: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.text); return r.result.value; };
const bild = async (namn) => { const r = await cdp('Page.captureScreenshot', { format: 'png' }); writeFileSync(join(UT, namn + '.png'), Buffer.from(r.data, 'base64')); };
await cdp('Page.enable'); await cdp('Runtime.enable');
await cdp('Emulation.setDeviceMetricsOverride', { width: 1280, height: 760, deviceScaleFactor: 1, mobile: false });
await cdp('Page.addScriptToEvaluateOnNewDocument', { source: INJEKT });
await cdp('Page.navigate', { url: `${APP}/?vem=${VEM}&test=1` });  // test=1: inget sparas (inga falska minnen)
await vila(3000);
for (let i = 0; i < 120; i++) { if (await kor(`!!document.getElementById('start') && !document.getElementById('start').classList.contains('varmer')`).catch(() => false)) break; await vila(1000); }
let ljudStart = null;
if (VIDEO) {
  ljudStart = await kor('__inspelning.starta()');
  await cdp('Page.startScreencast', { format: 'jpeg', quality: 85, maxWidth: 1280, maxHeight: 760, everyNthFrame: 1 });
  logg('spelar in');
}
await kor(`document.getElementById('start').click()`);
logg('startade samtalet');
const lage = () => kor('document.body.dataset.state || ""').catch(() => '');
async function vantaTyst(maxS, tystMs = 1500) {  // tills han har pratat klart och lyssnar igen i 1,5 s
  let stilla = 0, t0 = Date.now();
  while (Date.now() - t0 < maxS * 1000) { const l = await lage(); stilla = l === 'listening-idle' ? stilla + 250 : 0; if (stilla >= tystMs) return true; await vila(250); }
  return false;
}
await vantaTyst(60, 6000);  // hälsningen kan komma i två delar ("Hej!" och sedan en fråga, 4 s senare)

const resultat = [];
for (const [namn, text] of FRAGOR) {
  const b64 = readFileSync(join(UT, namn + '.wav')).toString('base64');
  const t0 = Date.now();
  const dur = await kor(`__demo.spela(${JSON.stringify(b64)})`);
  let tankte = null, pratade = null;
  for (let i = 0; i < 160; i++) {
    const l = await lage();
    if (!tankte && (l === 'thinking' || l === 'speaking')) tankte = Date.now() - t0;
    if (l === 'speaking') { pratade = Date.now() - t0; break; }
    await vila(250);
  }
  await vila(3500);
  await bild(namn);
  const tavla = await kor(`(() => { const t = document.getElementById('tavla'); return t && t.classList.contains('show') ? (document.getElementById('tavlaRubrik').innerText + ' | ' + document.getElementById('tavlaTips').innerText.replace(/\\n/g, ' / ')) : '(ingen tavla)'; })()`);
  await vantaTyst(120);
  const sub = await kor(`(document.getElementById('you') || {}).textContent || ''`);
  const r = { namn, fraga: text, fragans_langd_s: +dur.toFixed(1), hord: sub, tankte_ms: tankte, borjade_prata_ms: pratade, efter_fragan_ms: pratade ? pratade - Math.round(dur * 1000) : null, tavla };
  resultat.push(r);
  logg(`${namn}: hörd "${sub}" | pratade efter ${r.efter_fragan_ms} ms från frågans slut | tavla: ${tavla}`);
}
writeFileSync(join(UT, 'resultat.json'), JSON.stringify(resultat, null, 1));
if (VIDEO) {
  await vila(1500);
  await cdp('Page.stopScreencast');
  const ljud = join(UT, 'ljud.webm'); writeFileSync(ljud, Buffer.from(await kor('__inspelning.stoppa()'), 'base64'));
  // bildrutorna har egna tider (skärmcasten skickar bara när något ändras): concat med varaktighet per ruta
  const snedstreck = (f) => f.split('\\').join('/');
  const lista = rutor.map(([f, t], i) => `file '${snedstreck(f)}'\nduration ${Math.max(0.001, ((rutor[i + 1] || [0, t + 0.04])[1] - t)).toFixed(4)}`).join('\n')
    + `\nfile '${snedstreck(rutor.at(-1)[0])}'\n`;
  writeFileSync(join(UT, 'rutor.txt'), lista);
  const forskjut = ljudStart / 1000 - rutor[0][1];  // ljudet startade så här långt efter första bildrutan
  const mapp = join(REPO, 'twin', 'private', 'demo'); mkdirSync(mapp, { recursive: true });
  const fil = join(mapp, `matte_demo_${new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 16).replace(/[-:T]/g, '')}.mp4`);
  const ff = ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', join(UT, 'rutor.txt'),
    ...(forskjut >= 0 ? ['-itsoffset', forskjut.toFixed(3)] : ['-ss', (-forskjut).toFixed(3)]), '-i', ljud,
    '-map', '0:v', '-map', '1:a', '-vf', 'fps=30,pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
    '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-shortest', fil];
  await new Promise((r) => spawn('ffmpeg', ff, { stdio: 'inherit' }).on('exit', r));
  logg(`video: ${fil} (${rutor.length} bildrutor, ljudet ${forskjut.toFixed(2)} s efter bilden)`);
}
logg('klart:', UT);
stang();
process.exit(0);
