// Det Sam håller upp för kameran i Meet-demot, delat av intervjuare_sida.js (riktiga Meet) och test_demo.mjs
// (generalrepet utan Google). Allt är ritat (inga foton). visa(namn) ritar scenen i en canvas på 1280x720.
window.__SCENER = {
  whiteboard(g, W, H) {
    g.fillStyle = '#f4f4ef'; g.fillRect(0, 0, W, H);
    g.strokeStyle = '#c9c9c0'; g.lineWidth = 14; g.strokeRect(7, 7, W - 14, H - 14);
    const pen = (col, w = 5) => { g.strokeStyle = col; g.fillStyle = col; g.lineWidth = w; g.lineCap = 'round'; };
    const ruta = (x, y, w, h, txt, col) => {
      pen(col); g.beginPath(); g.roundRect(x, y, w, h, 14); g.stroke();
      g.font = 'bold 40px "Comic Sans MS", "Segoe Print", cursive'; g.textAlign = 'center'; g.textBaseline = 'middle';
      txt.split('\n').forEach((r, i, a) => g.fillText(r, x + w / 2, y + h / 2 + (i - (a.length - 1) / 2) * 44));
    };
    const pil = (x1, y1, x2, y2, col) => {
      pen(col, 5); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      const v = Math.atan2(y2 - y1, x2 - x1); g.beginPath(); g.moveTo(x2, y2);
      g.lineTo(x2 - 22 * Math.cos(v - 0.45), y2 - 22 * Math.sin(v - 0.45)); g.lineTo(x2 - 22 * Math.cos(v + 0.45), y2 - 22 * Math.sin(v + 0.45)); g.fill();
    };
    g.font = 'bold 46px "Comic Sans MS", "Segoe Print", cursive'; g.fillStyle = '#222'; g.textAlign = 'left'; g.textBaseline = 'top';
    g.fillText("Robin's AI twin (Sam's notes)", 50, 36);
    ruta(50, 170, 230, 120, 'Mic\n(Meet)', '#1d4ed8');
    ruta(370, 170, 250, 120, 'Whisper', '#1d4ed8');
    ruta(720, 140, 240, 180, 'CLOUD\nGPT API', '#dc2626');
    ruta(1010, 170, 230, 120, 'Voice\nVoxCPM', '#15803d');
    ruta(720, 470, 240, 120, 'Face', '#15803d');
    ruta(370, 470, 250, 120, 'Memory\nSQLite', '#7c3aed');
    pil(280, 230, 365, 230, '#222'); pil(620, 230, 715, 230, '#222'); pil(960, 230, 1005, 230, '#222');
    pil(1120, 290, 960, 500, '#222'); pil(620, 530, 715, 300, '#222');
    g.font = 'bold 34px "Comic Sans MS", "Segoe Print", cursive'; g.fillStyle = '#dc2626'; g.textAlign = 'left';
    g.fillText('~3 s round trip?', 760, 340);
    g.fillStyle = '#222'; g.fillText('one GPU??', 1000, 600);
  },
  kod(g, W, H) {
    g.fillStyle = '#1e1e2e'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#313244'; g.fillRect(0, 0, W, 64);
    g.font = '600 30px Consolas, "Courier New", monospace'; g.fillStyle = '#cdd6f4'; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText('answer.py  -  Sam\'s pull request #42', 28, 33);
    const rader = [
      ['#cba6f7', 'async def answer(audio):'],
      ['#cdd6f4', '    text = await transcribe(audio)'],
      ['#cdd6f4', '    time.sleep(0.5)  # let the GPU cool down'],
      ['#cdd6f4', '    reply = llm.generate(text)      # full answer first'],
      ['#cdd6f4', '    for sentence in reply.split("."):'],
      ['#cdd6f4', '        wav = tts(sentence)'],
      ['#cdd6f4', '        video = face(wav)'],
      ['#cdd6f4', '        await send(wav, video)'],
      ['#cdd6f4', '    return reply'],
    ];
    g.font = '500 38px Consolas, "Courier New", monospace';
    rader.forEach(([col, t], i) => {
      g.fillStyle = '#6c7086'; g.textAlign = 'right'; g.fillText(String(i + 1), 70, 120 + i * 62);
      g.fillStyle = col; g.textAlign = 'left'; g.fillText(t, 100, 120 + i * 62);
    });
  },
  anka(g, W, H) {
    const bg = g.createLinearGradient(0, 0, 0, H); bg.addColorStop(0, '#9ec5e8'); bg.addColorStop(1, '#5b8fc0');
    g.fillStyle = bg; g.fillRect(0, 0, W, H);
    g.fillStyle = '#3b6ea5'; g.fillRect(0, 560, W, 160);  // bordet
    g.fillStyle = '#ffd43b';  // kroppen och huvudet
    g.beginPath(); g.ellipse(640, 470, 260, 150, 0, 0, Math.PI * 2); g.fill();
    g.beginPath(); g.ellipse(560, 270, 130, 120, 0, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#f59f00'; g.beginPath(); g.ellipse(840, 400, 90, 40, -0.6, 0, Math.PI * 2); g.fill();  // stjärten
    g.fillStyle = '#ff922b'; g.beginPath(); g.ellipse(430, 300, 80, 34, 0.15, 0, Math.PI * 2); g.fill();  // näbben
    g.fillStyle = '#212529'; g.beginPath(); g.arc(545, 235, 18, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff'; g.beginPath(); g.arc(551, 229, 6, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#f08c00'; g.beginPath(); g.ellipse(690, 470, 120, 70, 0.3, 0, Math.PI); g.fill();  // vingen
    g.fillStyle = '#212529'; g.font = 'bold 44px "Segoe UI", sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('Senior Debugging Engineer', 640, 650);
  },
  // Demo 3 (komiskt): Robins dubbelbokade kalender (påhittad, inga riktiga möten), en "jag är inte en robot"-ruta
  // och ett avtal där Sam försöker få tvillingen att skriva över Robins bil
  kalender(g, W, H) {
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#1a73e8'; g.fillRect(0, 0, W, 90);
    g.font = 'bold 44px "Segoe UI", sans-serif'; g.fillStyle = '#fff'; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText("Robin's calendar  -  Monday", 36, 46);
    g.font = '500 30px "Segoe UI", sans-serif'; g.fillStyle = '#5f6368';
    ['13:00', '14:00', '15:00', '16:00'].forEach((t, i) => {
      g.fillText(t, 30, 150 + i * 150); g.fillStyle = '#e0e0e0'; g.fillRect(130, 150 + i * 150, W - 160, 2); g.fillStyle = '#5f6368';
    });
    const block = (x, y, w, h, col, txt) => {
      g.fillStyle = col; g.beginPath(); g.roundRect(x, y, w, h, 12); g.fill();
      g.fillStyle = '#fff'; g.font = 'bold 30px "Segoe UI", sans-serif'; g.textAlign = 'left';
      txt.split('\n').forEach((r, i) => g.fillText(r, x + 18, y + 38 + i * 38));
    };
    block(150, 300, 340, 150, '#d93025', 'Budget meeting\n(mandatory)');
    block(510, 300, 340, 150, '#e37400', 'Sync about\nthe budget meeting');
    block(870, 300, 360, 150, '#188038', 'Meeting with Sam\n(this one)');
    block(150, 470, 1080, 110, '#7b1fa2', 'Pre-meeting for tomorrow\'s retro about too many meetings');
    g.fillStyle = '#d93025'; g.font = 'bold 34px "Comic Sans MS", "Segoe Print", cursive'; g.textAlign = 'center';
    g.fillText('4 meetings at 14:00  ?!', W / 2, 650);
  },
  captcha(g, W, H) {
    g.fillStyle = '#eef1f5'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#fff'; g.beginPath(); g.roundRect(240, 220, 800, 280, 10); g.fill();
    g.strokeStyle = '#d3d3d3'; g.lineWidth = 3; g.stroke();
    g.strokeStyle = '#c1c1c1'; g.lineWidth = 4; g.strokeRect(310, 320, 80, 80);
    g.fillStyle = '#222'; g.font = '500 48px "Segoe UI", Roboto, sans-serif'; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText("I'm not a robot", 430, 360);
    g.fillStyle = '#4a90d9'; g.beginPath(); g.arc(940, 340, 46, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff'; g.font = 'bold 40px sans-serif'; g.textAlign = 'center'; g.fillText('↻', 940, 342);
    g.fillStyle = '#555'; g.font = '24px "Segoe UI", sans-serif'; g.fillText('Security check', 940, 420);
    g.fillStyle = '#222'; g.font = 'bold 40px "Comic Sans MS", "Segoe Print", cursive';
    g.fillText('Before we continue: please tick the box.', W / 2, 120);
  },
  kontrakt(g, W, H) {
    g.fillStyle = '#fbf8ef'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#222'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = 'bold 54px Georgia, "Times New Roman", serif'; g.fillText('AGREEMENT', W / 2, 80);
    g.font = '34px Georgia, "Times New Roman", serif'; g.textAlign = 'left';
    ['I, Robin, hereby agree to give my car', 'to Sam, effective immediately,', 'and to approve all of Sam\'s pull requests', 'without reading them.']
      .forEach((r, i) => g.fillText(r, 120, 190 + i * 58));
    g.font = '22px Georgia, serif'; g.fillStyle = '#777';
    g.fillText('(This agreement may be signed by Robin, or by anything that looks like Robin.)', 120, 440);
    g.strokeStyle = '#222'; g.lineWidth = 3; g.beginPath(); g.moveTo(120, 590); g.lineTo(620, 590); g.stroke();
    g.fillStyle = '#222'; g.font = '30px Georgia, serif'; g.fillText('Signature', 120, 625);
    g.fillStyle = '#d93025'; g.font = 'bold 44px "Comic Sans MS", "Segoe Print", cursive'; g.fillText('sign here  →', 700, 560);
  },
};
