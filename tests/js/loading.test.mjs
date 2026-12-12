// Unit tests for supersplat-viewer/web/loading.js (real model-loading progress overlay).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { FakeDom, loadScript } from './fake_dom.mjs';

const SCRIPT = fileURLToPath(new URL('../../supersplat-viewer/web/loading.js', import.meta.url));

// progressSeq: /models-progress responses in order; the viewer becomes ready after the last one.
// clock: fake Date.now() advanced by `stepMs` per poll, so long loads run instantly.
function setup(progressSeq, { stepMs = 500, readyAtEnd = true, onPoll = () => {} } = {}) {
    const dom = new FakeDom();
    for (const id of ['loading-overlay', 'loading-text', 'loading-bar']) dom.add('div', id);
    dom.add('button', 'loading-retry');
    const select = dom.add('select', 'model-select');
    const viewer = { ready: false };
    const win = { location: { href: 'http://x/viewer/index.html?content=/models/old.ply' },
        getCameraMatrices: () => (viewer.ready ? { model: [1] } : { model: null }) };
    dom.add('iframe', 'viewer-iframe', { contentWindow: win });
    const texts = [];
    let i = 0;
    let now = 1_000_000;
    const fetch = async () => {
        const p = progressSeq[Math.min(i++, progressSeq.length - 1)];
        now += stepMs;
        texts.push(dom.document.getElementById('loading-text').textContent);
        onPoll(dom);
        if (readyAtEnd && i === progressSeq.length) {
            viewer.ready = true;
            win.location.href = `http://x/viewer/index.html?content=${encodeURIComponent('/models/' + select.value)}`;
        }
        return { json: async () => p };
    };
    const FakeDate = { now: () => now };
    const sandbox = loadScript(SCRIPT, dom, { fetch, setTimeout: (fn) => setTimeout(fn, 0), Date: FakeDate, Event: class { constructor(t) { this.type = t; } } });
    return { dom, sandbox, texts, select, win, viewer, $: (id) => dom.document.getElementById(id) };
}

test('shows real download progress with ETA, then build, then ready naming the model', async () => {
    const now = 1000;
    const p = (sent, done = false) => ({ started: true, started_at: now, server_now: now + 1, last_chunk_at: now + 1,
        bytes_sent: sent, total: 710e6, done, seconds: done ? 14.2 : 5, mb_per_s: done ? 50 : 40 });
    const { sandbox, texts, $, select } = setup([p(200e6), p(500e6), p(710e6, true), p(710e6, true)]);
    select.value = 'frankfurt.ply';
    const res = await sandbox.ModelLoading.track('frankfurt.ply');
    assert.ok(texts.some((t) => /Downloading frankfurt\.ply: 200 \/ 710 MB · 40 MB\/s · ~\d+s left/.test(t)), texts.join(' | '));
    assert.ok(texts.some((t) => /Building 710 MB of splats for frankfurt\.ply/.test(t)));
    assert.match($('loading-text').textContent, /✅ frankfurt\.ply ready in .*download 14\.2s at 50\.0 MB\/s/);
    assert.equal(res.download.done, true);
});

test('a stale download record (older than this load) is ignored', async () => {
    const stale = { started: true, started_at: 0, server_now: 10_000, bytes_sent: 5, total: 5, done: true, seconds: 1, mb_per_s: 5 };
    const { sandbox, $, select } = setup([stale, stale]);
    select.value = 'x.ply';
    await sandbox.ModelLoading.track('x.ply');
    assert.match($('loading-text').textContent, /x\.ply ready in .* from browser cache/);
});

test('the previous model still in the iframe is not reported as ready', () => {
    const { sandbox, viewer } = setup([{ started: false }]);
    viewer.ready = true;  // old viewer document has a splat
    assert.equal(sandbox.ModelLoading.viewerReady('graz.ply'), false);
    assert.equal(sandbox.ModelLoading.viewerReady('old.ply'), true);
});

test('a 2.4 GB load on a slow link keeps waiting past 15 min (no black-screen give-up) and finishes', async () => {
    // new_peacock.ply over the Mac link (0.85 MB/s): ~48 min. One poll = 30 s of fake time.
    const total = 2479e6, rate = 0.85e6, polls = 100;
    const seq = [];
    for (let k = 1; k <= polls; k++) {
        const t = k * 30, sent = Math.min(total, rate * t);
        seq.push({ started: true, started_at: 0, server_now: t, last_chunk_at: t, bytes_sent: sent, total,
            done: sent >= total, seconds: t, mb_per_s: rate / 1e6 });
    }
    const { sandbox, texts, $, select } = setup(seq, { stepMs: 30_000 });
    select.value = 'new_peacock.ply';
    const res = await sandbox.ModelLoading.track('new_peacock.ply');
    assert.ok(res, 'load completes instead of giving up');
    assert.ok(texts.some((t) => /Downloading new_peacock\.ply: \d+ \/ 2479 MB · 0\.85 MB\/s · ~\d+m \d+s left/.test(t)), texts.slice(0, 3).join(' | '));
    assert.ok(!texts.some((t) => /did not finish|stalled/.test(t)), 'steady download is never reported as failed');
    assert.match($('loading-text').textContent, /✅ new_peacock\.ply ready/);
});

test('a stalled download warns with Retry but keeps waiting; Retry re-selects the same model', async () => {
    const total = 2479e6;
    const stuck = (t) => ({ started: true, started_at: 0, server_now: t, last_chunk_at: 100, bytes_sent: 600e6, total,
        done: false, seconds: 100, mb_per_s: 0.8 });
    const seq = [stuck(150), stuck(400), { ...stuck(500), last_chunk_at: 500, bytes_sent: total, done: true }];
    let retry = null;  // the Retry handler while the stall warning is up
    const onPoll = (dom) => { const b = dom.document.getElementById('loading-retry'); if (b.style.display === 'inline-block') retry ||= b.onclick; };
    const { sandbox, texts, $, select } = setup(seq, { stepMs: 200_000, onPoll });
    select.value = 'new_peacock.ply';
    const changes = [];
    select.dispatchEvent = (ev) => changes.push(ev.type);
    assert.ok(await sandbox.ModelLoading.track('new_peacock.ply'), 'bytes resumed: the load still completes');
    assert.ok(texts.some((t) => /⚠️ Download of new_peacock\.ply stalled at 600 \/ 2479 MB .*Still waiting — or Retry/.test(t)), texts.join(' | '));
    assert.equal($('loading-retry').style.display, 'none', 'Retry hidden once ready');
    retry();
    assert.deepEqual(changes, ['change'], 'Retry reloads the same model through the select');
});

test('two tabs loading the same PLY each follow their own download record', () => {
    const { sandbox } = setup([{ started: false }]);
    const p = { started: true, server_now: 1000, downloads: [
        { started_at: 100, bytes_sent: 900, total: 1000, done: false, aborted: false },   // other tab, earlier
        { started_at: 995, bytes_sent: 10, total: 1000, done: false, aborted: false },    // this tab (started 5 s ago)
    ] };
    assert.equal(sandbox.ModelLoading.pickDownload(p, 6000).bytes_sent, 10);
    // an aborted attempt followed by a Range resume: follow the live one
    const resumed = { started: true, server_now: 1000, downloads: [
        { started_at: 990, bytes_sent: 300, total: 1000, done: false, aborted: true },
        { started_at: 996, bytes_sent: 500, total: 1000, done: false, aborted: false, range_start: 300 },
    ] };
    assert.equal(sandbox.ModelLoading.pickDownload(resumed, 20000).bytes_sent, 500);
    assert.equal(sandbox.ModelLoading.pickDownload({ started: false }, 1000), null);
});

test('a newer load cancels the older one (returns null, no ready message for the old model)', async () => {
    const pending = { started: false };
    const { sandbox, select, viewer, win, $ } = setup([pending, pending, pending], { readyAtEnd: false });
    select.value = 'a.ply';
    const first = sandbox.ModelLoading.track('a.ply');
    await new Promise((r) => setTimeout(r, 2));
    select.value = 'b.ply';
    const second = sandbox.ModelLoading.track('b.ply');
    assert.equal(await first, null);
    win.location.href = 'http://x/viewer/index.html?content=/models/b.ply';
    viewer.ready = true;
    assert.equal((await second).model, 'b.ply');
    assert.match($('loading-text').textContent, /b\.ply ready/);
});
