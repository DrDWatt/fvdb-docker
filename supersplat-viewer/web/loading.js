// Real model-loading progress for the SuperSplat viewer page.
//
// The viewer iframe runs with ?noui, so it shows nothing while it downloads and parses a PLY. The old
// overlay closed on the iframe's `load` event (HTML loaded), long before a 700 MB-1.3 GB splat arrived,
// leaving a black canvas. This polls the server's /models-progress/<model> (bytes sent, MB/s) and the
// viewer's getCameraMatrices().model (the splat entity exists), and only then reports "Ready".
//
// 2026-12-10: the Mac link measured 0.23-0.85 MB/s, so new_peacock.ply (2.4 GB) takes 40-60 min. A fixed
// 15 min give-up faded the overlay out mid-download and left a black canvas. Now there is no time limit
// while bytes keep arriving: a download with no new bytes for STALL_MS, or a finished download the viewer
// has not built after BUILD_WARN_MS, shows a warning + Retry but keeps waiting (the load may still finish).
(() => {
    const $ = (id) => document.getElementById(id);
    const POLL_MS = 500;
    const STALL_MS = 2 * 60 * 1000;        // no new bytes for 2 min -> "stalled" + Retry
    const BUILD_WARN_MS = 10 * 60 * 1000;  // downloaded but not on the GPU after 10 min -> warning + Retry
    const START_WARN_MS = 3 * 60 * 1000;   // no download seen and no splat after 3 min -> warning + Retry
    let token = 0;

    const mb = (b) => (b / 1e6).toFixed(0);
    const eta = (s) => (s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`
        : s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`);

    // Ready = the iframe document is the viewer for THIS model (right after a model switch the iframe still
    // holds the previous viewer for a moment) and its splat entity exists.
    function viewerReady(model) {
        try {
            const win = $('viewer-iframe').contentWindow;
            const content = new URL(win.location.href).searchParams.get('content') || '';
            if (model && decodeURIComponent(content.split('/').pop()) !== model) return false;
            const m = win.getCameraMatrices();
            return !!(m && m.model);
        } catch (e) { return false; }
    }

    // This load's download: the server lists recent downloads of the model (several tabs, retries, Range
    // resumes). Keep those that started after this load began (server clock, no browser/server skew) and
    // prefer the first one still running, else the newest.
    function pickDownload(p, sinceMs) {
        if (!p || !p.started) return null;
        const list = (p.downloads || [p]).filter((d) => (p.server_now - d.started_at) * 1000 <= sinceMs + 2000);
        if (!list.length) return null;
        const live = list.filter((d) => !d.aborted && !d.done);
        const pick = live.length ? live[0] : list[list.length - 1];
        return { ...pick, server_now: p.server_now };
    }

    function retryButton(model, visible) {
        const btn = $('loading-retry');
        if (!btn) return;
        btn.style.display = visible ? 'inline-block' : 'none';
        btn.onclick = () => {
            // Same path as picking the model again: reloads the viewer iframe and starts a new tracked load
            const select = $('model-select');
            if (select && select.value === model) select.dispatchEvent(new Event('change'));
        };
    }

    function show(text, pct, model, warn = false) {
        const overlay = $('loading-overlay');
        overlay.classList.remove('fade-out');
        overlay.style.display = 'flex';
        $('loading-text').textContent = text;
        $('loading-text').style.color = warn ? '#f0ad4e' : '';
        if (pct !== undefined) $('loading-bar').style.width = `${Math.max(2, Math.min(100, pct)).toFixed(0)}%`;
        retryButton(model, warn);
    }

    function hide(text) {
        $('loading-text').textContent = text;
        $('loading-text').style.color = '';
        $('loading-bar').style.width = '100%';
        retryButton('', false);
        setTimeout(() => {
            $('loading-overlay').classList.add('fade-out');
            setTimeout(() => { $('loading-overlay').style.display = 'none'; }, 500);
        }, 1200);
    }

    // Track one model load until its splat is on the GPU; a newer call cancels older ones.
    // Resolves with timing details, or null when a newer load replaced this one.
    async function track(model) {
        const mine = ++token;
        const t0 = Date.now();
        let download = null;
        let doneAt = 0;   // browser time the download finished (build phase timer)
        show(`Loading ${model}…`, 2, model);
        async function poll() {
            try {
                const d = pickDownload(await (await fetch(`/models-progress/${encodeURIComponent(model)}`)).json(), Date.now() - t0);
                if (d) download = d;
            } catch (e) { /* keep polling */ }
        }
        const finished = (d) => d && (d.done || d.bytes_sent >= d.total);
        while (mine === token) {
            if (viewerReady(model)) {
                // The same-origin viewer iframe blocks this page's JS while it builds the splats, so the last
                // poll may predate the end of the download: refresh it once before reporting.
                await poll();
                const total = (Date.now() - t0) / 1000;
                const dl = finished(download)
                    ? ` · download ${download.seconds.toFixed(1)}s at ${download.mb_per_s.toFixed(1)} MB/s` : ' · from browser cache';
                hide(`✅ ${model} ready in ${total.toFixed(1)}s${dl}`);
                return { model, seconds: total, download };
            }
            await poll();
            if (mine !== token) break;
            if (download && !finished(download)) {
                const idle = (download.server_now - (download.last_chunk_at ?? download.server_now)) * 1000;
                const pct = 85 * download.bytes_sent / download.total;
                const sent = `${mb(download.bytes_sent)} / ${mb(download.total)} MB`;
                if (download.aborted || idle > STALL_MS) {
                    show(`⚠️ Download of ${model} stalled at ${sent} (no data for ${eta(idle / 1000)}). Still waiting — or Retry.`, pct, model, true);
                } else {
                    const rate = download.mb_per_s;
                    const left = rate > 0 ? ` · ~${eta((download.total - download.bytes_sent) / 1e6 / rate)} left` : '';
                    show(`Downloading ${model}: ${sent} · ${rate.toFixed(rate < 10 ? 2 : 0)} MB/s${left}`, pct, model);
                }
            } else if (finished(download)) {
                doneAt = doneAt || Date.now();
                const building = Date.now() - doneAt;
                if (building > BUILD_WARN_MS) {
                    show(`⚠️ ${model} downloaded ${eta(building / 1000)} ago but is not on the GPU yet (browser memory? see console). Still waiting — or Retry.`, 92, model, true);
                } else {
                    show(`Building ${mb(download.total)} MB of splats for ${model} in the browser (${eta(download.seconds)} download)…`, 92, model);
                }
            } else if (Date.now() - t0 > START_WARN_MS) {
                show(`⚠️ ${model}: no download has started after ${eta((Date.now() - t0) / 1000)}. Still waiting — or Retry.`, 10, model, true);
            } else if (Date.now() - t0 > 3000) {
                show(`Loading ${model} (browser cache or starting download)…`, 10, model);
            }
            await new Promise((r) => setTimeout(r, POLL_MS));
        }
        return null;
    }

    window.ModelLoading = { track, viewerReady, pickDownload };
})();
