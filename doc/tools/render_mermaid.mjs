// Render ```mermaid blocks of Markdown files to PNG (for the Word versions of the docs).
//   node doc/tools/render_mermaid.mjs <out-dir> <file.md>...
// Writes <out-dir>/<md-name>-<n>.png per diagram (n = 1..). Uses the host Chromium through the browser-test
// CDP driver and a local mermaid.min.js (MERMAID_JS, default /tmp/mermaid-pkg/package/dist/mermaid.min.js;
// mermaid 12.4.0 from `npm pack mermaid@12.4.0`).
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { basename } from 'node:path';
import { launch, sleep } from '../../tests/browser/cdp.mjs';

const [outDir, ...files] = process.argv.slice(2);
const mermaidJs = process.env.MERMAID_JS || '/tmp/mermaid-pkg/package/dist/mermaid.min.js';
mkdirSync(outDir, { recursive: true });
const page = await launch({ width: 1800, height: 1400 });
await page.open('about:blank');
await page.eval(`(() => { const s = document.createElement('script'); s.textContent = ${JSON.stringify(readFileSync(mermaidJs, 'utf8'))};
  document.head.appendChild(s); mermaid.initialize({ startOnLoad: false, theme: 'default', securityLevel: 'strict',
  flowchart: { htmlLabels: true, useMaxWidth: false } }); document.body.style.margin = '0'; document.body.style.background = '#fff'; return true; })()`);
for (const file of files) {
  const blocks = [...readFileSync(file, 'utf8').matchAll(/```mermaid\n([\s\S]*?)```/g)].map((m) => m[1]);
  for (const [i, code] of blocks.entries()) {
    const box = await page.eval(`(async () => { const { svg } = await mermaid.render('d${i}', ${JSON.stringify(code)});
      document.body.innerHTML = '<div id="wrap" style="display:inline-block;padding:16px;background:#fff">' + svg + '</div>';
      const r = document.getElementById('wrap').getBoundingClientRect();
      return { x: r.x, y: r.y, width: Math.ceil(r.width), height: Math.ceil(r.height) }; })()`);
    await sleep(200);
    const shot = await page.send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { ...box, scale: 2 } });
    const out = `${outDir}/${basename(file, '.md')}-${i + 1}.png`;
    writeFileSync(out, Buffer.from(shot.result.data, 'base64'));
    console.log(`rendered ${out} (${box.width}x${box.height})`);
  }
}
page.close();
process.exit(0);
