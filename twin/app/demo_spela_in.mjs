// Spelar in arkitekturvideon: en egen Chrome (ljudet avstängt) öppnar demosidan, Sam ställer frågorna (demo_sam.py) och tvillingen
// svarar live. Samma teknik som demo_matte.mjs: sidans egna pixlar (CDP screencast) och sidans eget ljud, aldrig skrivbordet.
// Appen måste vara startad med TWIN_DEMO_MINNE (brain/demo_minne.py). Videon hamnar i twin/private/demo/ (gitignorerad).
//
//   node twin/app/demo_spela_in.mjs [--max sekunder]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..'), argv = process.argv.slice(2);
const MAX = +(argv[argv.indexOf('--max') + 1] || 420) || 420, VIDEO = true, W = 1920, H = 1080;
const UT = join(process.env.TEMP, 'arkitektur_demo'), APP = 'http://127.0.0.1:8790', PORT = 9337;
rmSync(UT, { recursive: true, force: true }); mkdirSync(UT, { recursive: true });
const logg = (...a) => console.log(new Date().toTimeString().slice(0, 8), ...a), vila = (ms) => new Promise((r) => setTimeout(r, ms));

const INJEKT = `(() => {
  // inspelningens ljud: allt som sidan kopplar till högtalaren kopplas också till en mixer (bara den här sidans ljud)
  const rec = new AudioContext({ sampleRate: 48000 }), recDest = rec.createMediaStreamDestination();
  const tyst = rec.createConstantSource(); tyst.offset.value = 0; tyst.connect(recDest); tyst.start();  // utan källa startar inspelningen aldrig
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
  let mr = null, bitar = [];
  window.__inspelning = {
    async starta() { await rec.resume(); bitar = []; mr = new MediaRecorder(recDest.stream, { mimeType: 'audio/webm;codecs=opus', audioBitsPerSecond: 128000 });
      mr.ondataavailable = (e) => e.data.size && bitar.push(e.data); const t = await new Promise((r) => { mr.onstart = () => r(Date.now()); mr.start(1000); }); return t; },
    async stoppa() { await new Promise((r) => { mr.onstop = r; mr.stop(); }); const b = new Uint8Array(await new Blob(bitar).arrayBuffer());
      let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode.apply(null, b.subarray(i, i + 32768)); return btoa(s); } };
})();`;

await fetch(`${APP}/api/ny_session`, { method: 'POST', body: JSON.stringify({ vem: 'publik' }) });  // ingen historik från förra tagningen
const profil = join(REPO, 'brain', 'data', 'demo_chrome'); mkdirSync(profil, { recursive: true });
const chrome = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profil}`,
  '--headless=new', '--force-device-scale-factor=1', '--hide-scrollbars', '--use-angle=d3d11', '--enable-gpu', '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required', '--mute-audio', '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', `--window-size=${W},${H}`, 'about:blank'], { stdio: 'ignore' });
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
await cdp('Page.enable'); await cdp('Runtime.enable');
await cdp('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await cdp('Page.addScriptToEvaluateOnNewDocument', { source: INJEKT });
await cdp('Page.navigate', { url: `${APP}/?panel=1&sam=1&sprak=en&vem=publik` });
await vila(3000);
for (let i = 0; i < 180; i++) { if (await kor(`document.getElementById('startText').textContent === 'Start talking'`).catch(() => false)) break; await vila(1000); }
// varje svars siffror, som de står på skärmen
await kor(String.raw`window.__siffror = []; window.__fel = []; addEventListener('error', e => __fel.push(e.message)); addEventListener('unhandledrejection', e => __fel.push(String(e.reason))); (() => { let f = ''; setInterval(() => { const t = document.getElementById('dpTal').textContent; if (t !== f) { f = t; if (/\d/.test(t)) setTimeout(() => __siffror.push(t + ' ' + document.getElementById('dpUnder').textContent + ' | ' + document.getElementById('you').textContent + ' | ' + [...document.querySelectorAll('#dp .omr')].map(o => o.querySelector('b').textContent + ': ' + o.querySelector('.vad').textContent.replace(/\n/g, ', ')).join('; ')), 2000); } }, 100); })(); 1`);
const ljudStart = await kor('__inspelning.starta()');
await kor(`document.getElementById('start').click()`); await vila(700);
await cdp('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
logg('spelar in');
const t0 = Date.now(); let skrivet = 0;
while (Date.now() - t0 < MAX * 1000) {
  const s = await kor('[window.__samKlar === true, __siffror]'); for (; skrivet < s[1].length; skrivet++) logg(s[1][skrivet]);
  if (s[0]) break; await vila(500);
}
await vila(5000);
logg('sidfel:', JSON.stringify(await kor('__fel')));
await cdp('Page.stopScreencast');
const ljud = join(UT, 'ljud.webm'); writeFileSync(ljud, Buffer.from(await kor('__inspelning.stoppa()'), 'base64'));
// bildrutorna har egna tider (skärmcasten skickar bara när något ändras): concat med varaktighet per ruta
const snedstreck = (f) => f.split('\\').join('/');
const lista = rutor.map(([f, t], i) => `file '${snedstreck(f)}'\nduration ${Math.max(0.001, ((rutor[i + 1] || [0, t + 0.04])[1] - t)).toFixed(4)}`).join('\n')
  + `\nfile '${snedstreck(rutor.at(-1)[0])}'\n`;
writeFileSync(join(UT, 'rutor.txt'), lista);
const forskjut = ljudStart / 1000 - rutor[0][1];  // ljudet startade så här långt efter första bildrutan
const mapp = join(REPO, 'twin', 'private', 'demo'); mkdirSync(mapp, { recursive: true });
const fil = join(mapp, `arkitektur_${new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 16).replace(/[-:T]/g, '')}.mp4`);
const ff = ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', join(UT, 'rutor.txt'),
  ...(forskjut >= 0 ? ['-itsoffset', forskjut.toFixed(3)] : ['-ss', (-forskjut).toFixed(3)]), '-i', ljud,
  '-map', '0:v', '-map', '1:a', '-vf', 'fps=30,pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
  '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-shortest', fil];
await new Promise((r) => spawn('ffmpeg', ff, { stdio: 'inherit' }).on('exit', r));
logg(`video: ${fil} (${rutor.length} bildrutor, ljudet ${forskjut.toFixed(2)} s efter bilden)`);
const gl = rutor.slice(1).map(([, t], i) => t - rutor[i][1]); logg(`bildrutor: ${(rutor.length / (rutor.at(-1)[1] - rutor[0][1])).toFixed(1)}/s, längsta glapp ${Math.max(...gl).toFixed(2)} s`);
stang();
process.exit(0);
