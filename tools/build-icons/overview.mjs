// all icons side by side, numbered, in the iPhone's shape, and small like on the Home Screen. node overview.mjs <out.png>
import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const S = here + '/work/out/';
const list = [['1', 'Drift', 'icon-1-drift'], ['2', 'Tyre marks', 'icon-2-tyre-marks'], ['3', 'Burnout', 'icon-3-burnout'], ['4', 'Flames', 'icon-4-flames'], ['5', 'S dark', 'icon-5-s-dark'], ['6', 'S coral', 'icon-6-s-coral']];
const src = (f) => 'data:image/png;base64,' + fs.readFileSync(S + f + '.png').toString('base64');
const font = 'data:font/ttf;base64,' + fs.readFileSync(here + '/../../unity/Assets/Slipline/Resources/Slipline/Fonts/Montserrat-Bold.ttf').toString('base64');
const clip = 'border-radius:22.4%'; // the iPhone's icon shape
const html = `<style>@font-face{font-family:M;src:url(${font})}*{box-sizing:border-box;margin:0}body{width:660px;background:#17112a;font-family:M;color:#fff;padding:30px 30px 34px}
.g{display:grid;grid-template-columns:1fr 1fr;gap:26px 28px}.i img{width:286px;height:286px;display:block;${clip}}.t{display:flex;align-items:center;justify-content:center;gap:10px;margin-top:12px;font-size:21px}
.t b{background:#ec5a5d;border-radius:50%;width:34px;height:34px;display:grid;place-items:center;font-size:19px}
.h{margin-top:30px;border-radius:26px;padding:22px 20px 18px;display:flex;justify-content:space-between}.h div{text-align:center;font:500 12px M}.h img{width:66px;height:66px;display:block;margin:0 auto 7px;${clip}}
.d{background:linear-gradient(160deg,#2b4a78,#0d1b33)}.l{background:linear-gradient(160deg,#dfe9f3,#b9cbe0);color:#1a2233;margin-top:16px}</style>
<div class="g">${list.map(([n, t, f]) => `<div class="i"><img src="${src(f)}"><div class="t"><b>${n}</b>${t}</div></div>`).join('')}</div>
${['d', 'l'].map((c) => `<div class="h ${c}">${list.map(([n, , f]) => `<div><img src="${src(f)}">Slipline</div>`).join('')}</div>`).join('')}`;
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 660, height: 800 }, deviceScaleFactor: 2 });
await p.setContent(html);
await p.waitForTimeout(400);
await p.screenshot({ path: process.argv[2], fullPage: true });
await b.close();
