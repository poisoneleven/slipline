// icons 5 and 6: the S of the title as a clean sign, cut by the slip line. node s_sign.mjs
import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const S = path.dirname(fileURLToPath(import.meta.url)) + '/', out = S + 'work/out/s';
const d = fs.readFileSync(S + 's_path.txt', 'utf8');
// the letter's box in title pixels: 15.8..240.9 x 12.5..201; placed with its visual middle in the icon's middle
const k = 3.2, tx = 512 - k * 126.5, ty = 512 - k * 106.75;
// the slip line: a long thin blade from the lower left to the upper right, rising like the one in the title
const blade = (w) => `M-60 ${742} Q 470 ${612 - w * 0.55} 1090 ${300} Q 520 ${612 + w} -60 ${742} Z`;
const dark = { s: ['#FF8A6E', '#EC5A5D', '#D5304E'], line: '#FFFFFF', size: 1 };
const looks = {
  dark,
  'dark-android': { ...dark, size: 0.84 }, // Android cuts icons into circles: the sign stays inside
  coral: { s: ['#FFFFFF', '#FFFFFF', '#FFE9E4'], line: '#3A1233', size: 1 },
};
const svg = (c) => `<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
<defs>
<linearGradient id="s" gradientUnits="userSpaceOnUse" x1="60" y1="12" x2="190" y2="201"><stop offset="0" stop-color="${c.s[0]}"/><stop offset=".5" stop-color="${c.s[1]}"/><stop offset="1" stop-color="${c.s[2]}"/></linearGradient>
<linearGradient id="ln" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="${c.line}" stop-opacity="0"/><stop offset=".22" stop-color="${c.line}" stop-opacity=".9"/><stop offset=".8" stop-color="${c.line}"/><stop offset="1" stop-color="${c.line}" stop-opacity=".25"/></linearGradient>
<mask id="cut" maskUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024"><rect width="1024" height="1024" fill="#fff"/><path d="${blade(34)}" fill="#000" stroke="#000" stroke-width="30"/></mask>
<filter id="sh" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="22"/></filter>
</defs>
<g transform="translate(512 512) scale(${c.size}) translate(-512 -512)">
<g mask="url(#cut)"><g transform="translate(${tx} ${ty + 26}) scale(${k})" filter="url(#sh)" opacity=".42"><path d="${d}" fill="#12061C"/></g>
<g transform="translate(${tx} ${ty}) scale(${k})"><path d="${d}" fill="url(#s)"/></g></g>
<path d="${blade(20)}" fill="url(#ln)"/></g>
</svg>`;
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1024, height: 1024 }, deviceScaleFactor: 1 });
for (const [n, c] of Object.entries(looks)) {
  await p.setContent(`<body style="margin:0">${svg(c)}</body>`);
  fs.writeFileSync(`${out}-${n}.svg`, svg(c));
  await p.screenshot({ path: `${out}-${n}.png`, omitBackground: true });
}
await b.close();
