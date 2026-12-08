// Demo: en intervjuare ("Sam") går med i samma Meet-möte som tvillingen, ställer frågorna i fragor.txt (rad: språk|fråga)
// med en påhittad VoxCPM-röst (rollen "sam", ingen verklig persons röst) och spelar in mötets egna strömmar, aldrig
// skärmen. Videon hamnar i twin/private/demo/ (gitignorerad: Robins ansikte). Kräver att motesrobot.mjs är i mötet.
//
//   node twin/meet/intervjuare.mjs <möteslänk> [--namn "Sam"]
//   node twin/meet/intervjuare.mjs --bara-ljud      (läser bara in frågorna, skriver sökvägarna)
import { spawn, spawnSync } from 'node:child_process';
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { natRad, natSumma } from './natrad.mjs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..');
const argv = process.argv.slice(2);
const flagga = (n, d) => { const i = argv.indexOf('--' + n); return i >= 0 ? argv[i + 1] : d; };
const URL_MOTE = argv.find((a) => /^https?:\/\//.test(a));
const NAMN = flagga('namn', 'Sam');
const ROBOT_STYR = Number(flagga('robot-styr', '8785'));  // mötesrobotens styrport (GET /tur: har tvillingen ordet?)
const PORT = 9335;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FRAGOR = join(process.env.TEMP, 'meet_fragor');  // ljudet per fråga, sparat efter textens hash
const TTS = flagga('tts', 'http://127.0.0.1:8797'), ROLL = flagga('roll', 'sam');
const UTDIR = join(REPO, 'twin', 'private', 'demo');
const BARA_LJUD = argv.includes('--bara-ljud');
if (!URL_MOTE && !BARA_LJUD) { console.error('Ange möteslänken'); process.exit(1); }
const logg = (...a) => console.log(new Date().toTimeString().slice(0, 8), ...a);
const vila = (ms) => new Promise((r) => setTimeout(r, ms));

const fragor = readFileSync(flagga('fragor', join(HERE, 'fragor.txt')), 'utf8').split(/\r?\n/).filter((s) => s.trim())
  .filter((s) => !s.trim().startsWith('#'))
  // rad: språk|text, språk|visa=scen|text, språk|forskjut=ms|text (läppsynksprovet: robotens försprång för ljudet)
  .map((r) => {
    // avbryt=s: frågan ställs s sekunder in i förra svaret, som ett avbrott (visar att han tystnar och svarar på det nya)
    // Demon (--demo): tyst=s väntar s sekunder först; kort=namn visar minneskortet (--kort fil.json) när repliken
    // sagts; cue = ingen röst, texten (en scenanvisning) går direkt till tvillingen via robotens /fraga; slut = sägs
    // utan att tvillingen svarar (roboten görs döv), sedan slutar inspelningen.
    const m = /^(sv|en|de)\|((?:(?:visa|forskjut|avbryt|tyst|kort)=[\w.]+\||(?:cue|slut)\|)*)(.*)$/.exec(r.trim());
    if (!m) return { lang: 'en', visa: null, forskjut: null, avbryt: null, tyst: 0, kort: null, cue: false, slut: false, text: r.trim() };
    const o = {}; for (const x of m[2].split('|').filter(Boolean)) { const [k, v] = x.split('='); o[k] = v === undefined ? true : v; }
    return { lang: m[1], visa: o.visa || null, forskjut: o.forskjut !== undefined ? Number(o.forskjut) : null,
             avbryt: o.avbryt !== undefined ? Number(o.avbryt) : null, tyst: Number(o.tyst || 0), kort: o.kort || null,
             cue: !!o.cue, slut: !!o.slut, text: m[3].trim() };
  });
const KORT = flagga('kort', null) ? JSON.parse(readFileSync(flagga('kort', null), 'utf8')) : {};
const DIREKT = argv.includes('--spela-direkt');  // inspelningen börjar innan tvillingen går med (demon: han ansluter i bild)
const titlar = (namn, std) => { const v = flagga(namn, null); return v === null ? std : v === '-' ? null : v.split('|'); };
const REN = argv.includes('--ren');  // bara tvillingen i inspelningen (läppsynksmätningen): Sams frågor hörs inte där
const segment = [];  // läppsynksprovet: när varje svar började och slutade i inspelningen, och med vilket försprång
mkdirSync(FRAGOR, { recursive: true });
// Sams påhittade röst pausar 0,5-0,8 s mellan meningarna ("Let's go piece by piece. Your ears first: ..."), och då
// räknade tvillingen turen som slut och började svara mitt i frågan (generalrepet 2026-12-06). Pauser inne i en fråga
// kortas till PAUS_MAX_MS, som när en människa pratar på. Gäller WAV med PCM16.
const PAUS_MAX_MS = 220;
function kortaPauser(wav) {
  let o = 12, fmt = null, data = null;
  while (o + 8 <= wav.length) {
    const id = wav.toString('ascii', o, o + 4), n = wav.readUInt32LE(o + 4);
    if (id === 'fmt ') fmt = { kanaler: wav.readUInt16LE(o + 10), sr: wav.readUInt32LE(o + 12), bitar: wav.readUInt16LE(o + 22) };
    if (id === 'data') { data = { start: o + 8, n: Math.min(n, wav.length - o - 8) }; break; }
    o += 8 + n + (n % 2);
  }
  if (!fmt || !data || fmt.bitar !== 16 || fmt.kanaler !== 1) return wav;
  const prov = new Int16Array(wav.buffer.slice(wav.byteOffset + data.start, wav.byteOffset + data.start + data.n - (data.n % 2)));
  const fon = Math.round(fmt.sr * 0.02), max = Math.round(fmt.sr * PAUS_MAX_MS / 1000);
  const tyst = [];
  for (let i = 0; i < prov.length; i += fon) {
    let m = 0; for (let j = i; j < Math.min(i + fon, prov.length); j++) m = Math.max(m, Math.abs(prov[j]));
    tyst.push(m < 500);
  }
  const forsta = tyst.indexOf(false), sista = tyst.lastIndexOf(false);
  if (forsta < 0) return wav;
  const ut = [];
  let i = 0;
  while (i < tyst.length) {
    let j = i; while (j < tyst.length && tyst[j] === tyst[i]) j++;
    const a = i * fon, b = Math.min(j * fon, prov.length);
    const inne = tyst[i] && i > forsta && j <= sista;
    ut.push(prov.subarray(a, inne && b - a > max ? a + max : b));
    i = j;
  }
  const pcm = Buffer.concat(ut.map((x) => Buffer.from(x.buffer, x.byteOffset, x.byteLength)));
  const huvud = Buffer.from(wav.subarray(0, data.start));
  huvud.writeUInt32LE(pcm.length, data.start - 4);
  huvud.writeUInt32LE(huvud.length - 8 + pcm.length, 4);
  return Buffer.concat([huvud, pcm]);
}
// Hör tvillingen frågan rätt? Appens egen tolkning (/api/stt, bara_text: inget sparas för röstträning) ska ge rätt språk
// och minst 80 % av orden. Sams engelska röst uttalar svenska ibland obegripligt: "Vad är det roligaste med att vara en
// digital tvilling?" blev "Vad är äldst när krig och tidigare tvilling?" även i KB-Whisper med svenska låst, och
// tvillingen svarade på engelska om krig (före/efter-provet 2026-12-07). Det var frågeljudet, inte språkvalet.
const APP = flagga('app', 'http://127.0.0.1:8790');
const ord = (s) => s.toLowerCase().normalize('NFC').replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter(Boolean);
// Ord för ord ("trettio" / "30" kostar ett ord), och bokstav för bokstav utan mellanslag ("i dag" / "idag", "dem" / "de"):
// den bästa av de två gäller.
function ordLikhet(facit, hort) {
  const h = ord(hort), kvar = [...h];
  let traff = 0;
  for (const o of ord(facit)) { const i = kvar.indexOf(o); if (i >= 0) { traff++; kvar.splice(i, 1); } }
  const a = ord(facit).join(''), b = h.join('');
  let rad = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const ny = [i];
    for (let j = 1; j <= b.length; j++) ny[j] = Math.min(rad[j] + 1, ny[j - 1] + 1, rad[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    rad = ny;
  }
  return Math.max(traff / Math.max(ord(facit).length, h.length, 1), 1 - rad[b.length] / Math.max(a.length, b.length, 1));
}
async function hor(wav) {
  const r = await fetch(`${APP}/api/stt?bara_text=1`, { method: 'POST', body: wav });
  if (!r.ok) throw new Error(`appen svarade ${r.status}`);
  return r.json();
}
const FORSOK = Number(flagga('forsok', '6'));
for (const f of fragor.filter((x) => !x.cue)) {  // varje fråga läses in (VoxCPM, rollens referensklipp), kontrolleras och sparas
  f.fil = join(FRAGOR, `${ROLL}_${createHash('sha1').update(f.text).digest('hex').slice(0, 12)}_k.wav`);
  const okFil = f.fil + '.ok';  // det tolkningen hörde, när frågan godkänts
  if (existsSync(f.fil) && (existsSync(okFil) || argv.includes('--utan-kontroll'))) continue;
  let bast = null;
  for (let n = 0; n < FORSOK; n++) {
    let wav;
    if (n === 0 && existsSync(f.fil)) wav = readFileSync(f.fil);  // inläst förut, aldrig kontrollerad
    else {
      const r = await fetch(`${TTS}/say?roll=${ROLL}`, { method: 'POST', body: f.text });
      if (!r.ok) { console.error('rösten svarade', r.status); process.exit(1); }
      wav = kortaPauser(Buffer.from(await r.arrayBuffer()));
    }
    let h;
    try { h = await hor(wav); } catch (e) { logg('kan inte kontrollera frågan (appen igång?):', e.message); bast = { wav, l: 1, h: null }; break; }
    const l = h.sprak === f.lang ? ordLikhet(f.text, h.text) : 0;
    if (!bast || l > bast.l) bast = { wav, l, h };
    if (l >= 0.8) break;
    logg(`försök ${n + 1}: hördes som (${h.sprak}) "${h.text}", ${Math.round(l * 100)} % rätt ord`);
  }
  writeFileSync(f.fil, bast.wav);
  if (bast.h && bast.l >= 0.8) writeFileSync(okFil, `${bast.h.sprak}\t${bast.h.text}\n`);
  else if (bast.h) logg(`VARNING: frågan hörs fel efter ${FORSOK} försök (bäst ${Math.round(bast.l * 100)} %): ${f.text}`);
  logg('inläst:', f.text, bast.h ? `(hörs: "${bast.h.text}")` : '');
}
if (BARA_LJUD) { for (const f of fragor.filter((x) => !x.cue)) console.log(`${f.lang}	${f.fil}`); process.exit(0); }

const profil = join(REPO, 'brain', 'data', 'meet_chrome_sam');
mkdirSync(profil, { recursive: true });
const chrome = spawn(CHROME, [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profil}`, '--lang=en-US', '--no-first-run',
  '--no-default-browser-check', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  '--autoplay-policy=no-user-gesture-required', ...(argv.includes('--hogtalare') ? [] : ['--mute-audio']),  // tyst i högtalarna: annars hördes mötet dubbelt på datorn (Robin 2026-12-07); sidans ljudavtappning och inspelning påverkas inte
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
await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `window.__samNamn = ${JSON.stringify(NAMN)}; window.__samUnder = ${JSON.stringify(flagga('under', ''))}; window.__textning = ${argv.includes('--textning')};\n` + readFileSync(join(HERE, 'scener.js'), 'utf8') + '\n' + readFileSync(join(HERE, 'natstat.js'), 'utf8') + '\n' + readFileSync(join(HERE, 'intervjuare_sida.js'), 'utf8') });
// Nätstatistiken som Sam tar emot (natstat.js): var tionde sekund, sparas bredvid inspelningen
const natRader = [];
setInterval(async () => {
  const r = await kor('window.__natStat ? __natStat.las() : null').catch(() => null);
  if (!r || !r.in) return;
  natRader.push(r); logg('nät:', natRad(r));
}, 10000);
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

// vänta på tvillingen i mötet och starta inspelningen (--spela-direkt: inspelningen först, tvillingen går med i bild)
const spelaIn = async () => {
  const ok = await kor(`__sam.spelaIn(${REN})`, true).catch((e) => { logg('inspelning:', e.message); return false; });
  if (!ok) { logg('ingen inspelning, avbryter'); stang(); process.exit(1); }
  return Date.now();
};
let recStart = DIREKT ? await spelaIn() : 0;
if (DIREKT) logg('spelar in, väntar på tvillingen (starta mötesroboten nu)');
for (let i = 0; i < (DIREKT ? 600 : 60); i++) { if (await kor(`document.body.innerText.includes('Robin (AI)')`)) break; await vila(1000); }
await vila(3000);
if (!DIREKT) recStart = await spelaIn();
const TITEL = titlar('titel', ["Robin's AI twin, live in Google Meet", 'Brain, voice and face run 100% locally on one RTX 5090', 'One take. No edits. Everything is generated live.']);
if (TITEL) { await kor(`__sam.titel(${JSON.stringify(TITEL)}, 5200)`); await vila(6200); }
const robot = (vag, body) => fetch(`http://127.0.0.1:${ROBOT_STYR}${vag}`, { method: 'POST', body }).then((r) => r.text()).catch((e) => logg(`roboten ${vag}:`, e.message));

for (let i = 0; i < fragor.length; i++) {
  if (fragor[i].tyst) { logg(`  tyst i ${fragor[i].tyst} s`); await vila(fragor[i].tyst * 1000); }
  if (fragor[i].slut) await robot('/dov', '1');
  const b64 = fragor[i].cue ? null : readFileSync(fragor[i].fil).toString('base64');
  logg(`fråga ${i + 1} (${fragor[i].lang}${fragor[i].visa ? ', visar ' + fragor[i].visa : ''}): ${fragor[i].text}`);
  if (fragor[i].visa) { await kor(`__sam.visa(${JSON.stringify(fragor[i].visa)})`); await vila(1500); }  // upp med det i kameran först
  if (fragor[i].forskjut !== null) {  // läppsynksprovet: nytt försprång för ljudet i roboten (dess styrport)
    await fetch('http://127.0.0.1:8785/forskjut', { method: 'POST', body: String(fragor[i].forskjut) }).catch((e) => logg('styrporten:', e.message));
  }
  const segStart = (Date.now() - recStart) / 1000;
  let dur = 0;
  if (fragor[i].cue) {  // scenanvisning: ingen röst, tvillingen får texten direkt
    for (let n = 0; n < 40 && (await robot('/fraga', fragor[i].text)) !== 'ok'; n++) await vila(500);
  } else {
    dur = await kor(`__sam.fraga(${JSON.stringify(b64)}, ${JSON.stringify(fragor[i].text)}, ${JSON.stringify(fragor[i].lang)})`);
  }
  if (fragor[i].kort) { if (!KORT[fragor[i].kort]) logg('  inget kort som heter', fragor[i].kort); else await robot('/kort', JSON.stringify(KORT[fragor[i].kort])); }
  await vila(dur * 1000 + 300);
  if (fragor[i].slut) { await vila(2500); segment.push({ fraga: i + 1, start_s: segStart, slut_s: (Date.now() - recStart) / 1000 }); break; }
  let borjade = false, tyst = 0, borjadeT = 0;
  for (let t = 0; t < 120 * 4; t++) {  // högst 2 min per svar
    const n = await kor('__sam.niva()');
    if (n > 0.02) { if (!borjade) borjadeT = Date.now(); borjade = true; tyst = 0; } else if (borjade) tyst += 250;
    const nasta = fragor[i + 1];
    if (nasta && nasta.avbryt && borjade && Date.now() - borjadeT > nasta.avbryt * 1000) { logg('  Sam avbryter'); break; }
    // klart när tvillingen släppt ordet (robotens styrport, GET /tur) och det varit tyst en stund; utan styrporten som
    // förut på tystnad. En paus mitt i svaret (bilden tolkas, rösten hinner inte med) avbröts annars av nästa fråga.
    if (borjade && tyst >= 750) {
      const har = await fetch(`http://127.0.0.1:${ROBOT_STYR}/tur`).then((r) => r.json()).then((j) => j.tur).catch(() => null);
      if (har === false || (har === null && tyst >= 2500) || (har !== true && tyst >= 8000) || tyst >= 30000) break;  // har han fortfarande ordet (hjärnan tänker) väntar vi
    }
    if (!borjade && t > 25 * 4) { logg('  inget svar på 25 s'); break; }
    await vila(250);
  }
  logg(borjade ? '  svaret klart' : '  går vidare');
  segment.push({ fraga: i + 1, forskjut: fragor[i].forskjut, start_s: segStart, slut_s: (Date.now() - recStart) / 1000 });
  if (fragor[i].visa && !(fragor[i + 1] && fragor[i + 1].visa === fragor[i].visa)) await kor('__sam.visa(null)');  // ner igen
  await vila(fragor[i + 1] && fragor[i + 1].avbryt ? 0 : 800);
}
await vila(1500);
const SLUTTITEL = titlar('sluttitel', ['Qwen 3.5 9B · VoxCPM 2 · Avatar Forcing', 'KB-Whisper · Smart Turn · memory: bge-m3 fine-tuned on Robin', 'One RTX 5090 at home · no cloud']);
if (SLUTTITEL) { await kor(`__sam.titel(${JSON.stringify(SLUTTITEL)}, 5000)`); await vila(4800); }
await robot('/dov', '0');
const klar = new Promise((r) => { slutCb = r; });
await kor('__sam.stoppa()');
await Promise.race([klar, vila(15000)]);
mkdirSync(UTDIR, { recursive: true });
const d0 = new Date(), stamp = new Date(d0 - d0.getTimezoneOffset() * 60000).toISOString().slice(0, 16).replace(/[-:T]/g, '');  // lokal tid
const webm = join(UTDIR, `meet_demo_${stamp}.webm`), mp4 = webm.replace(/\.webm$/, '.mp4');
writeFileSync(webm, Buffer.concat(bitar));
spawnSync('ffmpeg', ['-nostdin', '-loglevel', 'error', '-y', '-i', webm, '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '25', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', mp4], { stdio: 'inherit' });
logg('demo:', mp4);
if (segment.some((x) => x.forskjut !== null)) writeFileSync(mp4.replace(/\.mp4$/, '_segment.json'), JSON.stringify(segment, null, 1));
if (natRader.length) {
  const summa = natSumma(natRader);
  writeFileSync(mp4.replace(/\.mp4$/, '_natstat.json'), JSON.stringify({ summa, segment, rader: natRader }, null, 1));
  logg('nät, hela körningen (Sam tar emot):', JSON.stringify(summa));
}
for (const type of ['keyDown', 'keyUp']) await cdp('Input.dispatchKeyEvent', { type, key: 'd', code: 'KeyD', modifiers: 2, windowsVirtualKeyCode: 68 }).catch(() => {});
stang();
process.exit(0);
