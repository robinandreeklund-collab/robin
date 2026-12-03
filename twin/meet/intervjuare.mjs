// Demo: en intervjuare ("Sam") går med i samma Meet-möte som tvillingen, ställer frågorna i fragor.txt på engelska
// (Windows inbyggda röst, fragor.ps1) och spelar in sin Meet-flik med ljud. Videon hamnar i twin/private/demo/
// (gitignorerad: Robins ansikte). Kräver att motesrobot.mjs redan är i mötet.
//
//   node twin/meet/intervjuare.mjs <möteslänk> [--namn "Sam"]
import { spawn, spawnSync } from 'node:child_process';
import { readFileSync, mkdirSync, writeFileSync, existsSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..');
const argv = process.argv.slice(2);
const flagga = (n, d) => { const i = argv.indexOf('--' + n); return i >= 0 ? argv[i + 1] : d; };
const URL_MOTE = argv.find((a) => /^https?:\/\//.test(a));
const NAMN = flagga('namn', 'Sam');
const PORT = 9335;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FRAGOR = flagga('fragor', join(process.env.TEMP, 'meet_fragor'));
const UTDIR = join(REPO, 'twin', 'private', 'demo');
if (!URL_MOTE) { console.error('Ange möteslänken'); process.exit(1); }
const logg = (...a) => console.log(new Date().toTimeString().slice(0, 8), ...a);
const vila = (ms) => new Promise((r) => setTimeout(r, ms));

if (!existsSync(join(FRAGOR, 'fraga1.wav'))) spawnSync('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', join(HERE, 'fragor.ps1'), FRAGOR], { stdio: 'inherit' });
const fragor = readdirSync(FRAGOR).filter((f) => /^fraga\d+\.wav$/.test(f)).sort((a, b) => parseInt(a.slice(5)) - parseInt(b.slice(5)));
const texter = readFileSync(join(HERE, 'fragor.txt'), 'utf8').split(/\r?\n/).filter((s) => s.trim());

const profil = join(REPO, 'brain', 'data', 'meet_chrome_sam');
mkdirSync(profil, { recursive: true });
const chrome = spawn(CHROME, [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profil}`, '--lang=en-US', '--no-first-run',
  '--no-default-browser-check', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  '--autoplay-policy=no-user-gesture-required',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  '--window-size=1280,800', 'about:blank'], { stdio: 'ignore' });
const stang = () => { try { spawn('taskkill', ['/F', '/T', '/PID', String(chrome.pid)], { stdio: 'ignore' }); } catch { /* */ } };
process.on('SIGINT', () => { stang(); setTimeout(() => process.exit(0), 500); });

let mal = null;
for (let i = 0; i < 60 && !mal; i++) { try { mal = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === 'page'); } catch { /* */ } if (!mal) await vila(500); }
const ws = new WebSocket(mal.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let nid = 0; const vantar = new Map(), lyss = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && vantar.has(d.id)) { const { r, f } = vantar.get(d.id); vantar.delete(d.id); d.error ? f(new Error(d.error.message)) : r(d.result); } else if (d.method) for (const l of lyss) l(d.method, d.params); };
const cdp = (method, params = {}) => new Promise((r, f) => { const id = ++nid; vantar.set(id, { r, f }); ws.send(JSON.stringify({ id, method, params })); });
const kor = async (x, gest = false) => { const r = await cdp('Runtime.evaluate', { expression: x, returnByValue: true, awaitPromise: true, userGesture: gest }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };

const bitar = []; let slutCb = null;
lyss.push((m, p) => {
  if (m !== 'Runtime.bindingCalled' || p.name !== '__samUt') return;
  const d = JSON.parse(p.payload);
  if (d.typ === 'bit') bitar.push(Buffer.from(d.b64, 'base64'));
  else if (d.typ === 'slut' && slutCb) slutCb();
  else if (d.typ === 'logg') logg('sidan:', d.text);
});
await cdp('Page.enable'); await cdp('Runtime.enable');
await cdp('Runtime.addBinding', { name: '__samUt' });
await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `window.__samNamn = ${JSON.stringify(NAMN)};\n` + readFileSync(join(HERE, 'intervjuare_sida.js'), 'utf8') });
await cdp('Page.navigate', { url: URL_MOTE });
await vila(4000);

const GA_MED = `(() => {
  const knapp = (re) => [...document.querySelectorAll('button, [role=button]')].find((b) => re.test((b.innerText || b.getAttribute('aria-label') || '').trim()));
  if (/Asking to be let in|waiting for someone|Someone will let you in|Please wait until/i.test(document.body.innerText)) return 'vantar';
  if (knapp(/^(Leave call)/i) || document.querySelector('[aria-label^="Leave call"]')) return 'i-mote';
  const stang = knapp(/^(Got it|Dismiss|OK)$/i); if (stang) stang.click();
  const gast = knapp(/^(Continue as guest)/i);
  if (gast && !document.querySelector('input[type=text]')) { gast.click(); return 'gast'; }
  const namn = document.querySelector('input[type=text]');
  if (namn && !namn.value) { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(namn, ${JSON.stringify(NAMN)}); namn.dispatchEvent(new Event('input', { bubbles: true })); return 'namn'; }
  const in_ = knapp(/^(Ask to join|Join now)$/i); if (in_ && !in_.disabled) { in_.click(); return 'bad-om'; }
  return 'laddar';
})()`;
let lage = '', forra = '';
for (let i = 0; i < 600 && lage !== 'i-mote'; i++) { lage = await kor(GA_MED).catch(() => 'laddar'); if (lage !== forra) { logg('mötet:', lage); forra = lage; } await vila(1000); }
if (lage !== 'i-mote') { logg('kom inte in'); stang(); process.exit(1); }

// vänta på tvillingen i mötet, slå på textning (Meet: tangenten c) och starta inspelningen
for (let i = 0; i < 60; i++) { if (await kor(`document.body.innerText.includes('Robin (AI)')`)) break; await vila(1000); }
await vila(3000);
for (const type of ['keyDown', 'keyUp']) await cdp('Input.dispatchKeyEvent', { type, key: 'c', code: 'KeyC', text: type === 'keyDown' ? 'c' : undefined, windowsVirtualKeyCode: 67 });
const spelar = await kor('__sam.spelaIn()', true).catch((e) => { logg('inspelning:', e.message); return false; });
if (!spelar) { logg('ingen inspelning, avbryter'); stang(); process.exit(1); }
await vila(4000);

for (let i = 0; i < fragor.length; i++) {
  const b64 = readFileSync(join(FRAGOR, fragor[i])).toString('base64');
  logg(`fråga ${i + 1}: ${texter[i] || fragor[i]}`);
  const dur = await kor(`__sam.fraga(${JSON.stringify(b64)}, ${JSON.stringify(texter[i] || '')})`);
  await vila(dur * 1000 + 300);
  let borjade = false, tyst = 0;
  for (let t = 0; t < 120 * 4; t++) {  // högst 2 min per svar
    const n = await kor('__sam.niva()');
    if (n > 0.02) { borjade = true; tyst = 0; } else if (borjade) tyst += 250;
    if (borjade && tyst >= 2500) break;
    if (!borjade && t > 25 * 4) { logg('  inget svar på 25 s'); break; }
    await vila(250);
  }
  logg(borjade ? '  svaret klart' : '  går vidare');
  await vila(800);
}
await vila(2000);
const klar = new Promise((r) => { slutCb = r; });
await kor('__sam.stoppa()');
await Promise.race([klar, vila(15000)]);
mkdirSync(UTDIR, { recursive: true });
const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, '');
const webm = join(UTDIR, `meet_demo_${stamp}.webm`), mp4 = webm.replace(/\.webm$/, '.mp4');
writeFileSync(webm, Buffer.concat(bitar));
spawnSync('ffmpeg', ['-nostdin', '-loglevel', 'error', '-y', '-i', webm, '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '25', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', mp4], { stdio: 'inherit' });
logg('demo:', mp4);
for (const type of ['keyDown', 'keyUp']) await cdp('Input.dispatchKeyEvent', { type, key: 'd', code: 'KeyD', modifiers: 2, windowsVirtualKeyCode: 68 }).catch(() => {});
stang();
process.exit(0);
