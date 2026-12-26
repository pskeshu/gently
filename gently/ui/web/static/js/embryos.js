/**
 * Embryos Tab - Timelapse Task Tracking
 * Displays active timelapse tasks with per-embryo breakdown
 */

const EmbryosManager = {
    // Which imaging path the pictures are of. A run can take a volume from
    // each side a round; B is filed beside A and was on disk with no way to
    // see it. The switch shows only for a session that has a side B.
    side: 'A',
    _sideSeen: {},          // session id -> true once a side-B picture answered
    sideQ() { return this.side === 'B' ? '&side=B' : ''; },
    setSide(side) {
        if (side !== 'A' && side !== 'B') return;
        this.side = side;
        this.renderSideSwitch();
        this.render();
    },
    renderSideSwitch() {
        const host = document.getElementById('embryos-side');
        if (!host) return;
        host.hidden = !this._sideSeen[this.currentSessionId];
        if (host.hidden && this.side !== 'A') this.side = 'A';
        host.querySelectorAll('[data-side]').forEach(b => {
            const on = b.dataset.side === this.side;
            b.classList.toggle('active', on);
            b.setAttribute('aria-pressed', on ? 'true' : 'false');
        });
    },
    // One request per session and timepoint count: does this embryo have a side B?
    async lookForSideB(embryoId, tp) {
        const sid = this.currentSessionId;
        if (!sid || !tp || this._sideSeen[sid] || this._sideAsked === `${sid}|${embryoId}|${tp}`) return;
        this._sideAsked = `${sid}|${embryoId}|${tp}`;
        try {
            const r = await fetch(`/api/sessions/${encodeURIComponent(sid)}/projection?embryo=${encodeURIComponent(embryoId)}&t=${tp}&side=B`);
            if (r.ok) { this._sideSeen[sid] = true; this.renderSideSwitch(); }
        } catch (_) { /* no side B to show */ }
    },
    // Session ID for tracking experiment boundaries
    // When session_id changes, all state is cleared (new experiment)
    currentSessionId: null,

    state: {
        status: 'IDLE', // IDLE, RUNNING, PAUSED, COMPLETED, STOPPED, FAILED
        startedAt: null,
        embryos: {},  // embryo_id -> EmbryoTaskState
        totalTimepoints: 0,
        baseInterval: 120
    },

    // Detection reasoning cache (per-embryo)
    detectionReasoning: {},  // embryo_id -> list of detection results with reasoning
    MAX_REASONING_PER_EMBRYO: 200,

    // Track if we've reconciled with server (prevents showing stale cached data)
    hasReconciledWithServer: false,

    // Currently selected embryo for detail view
    selectedEmbryoId: null,

    // Expanded image states
    expandedImages: {},  // detection index -> true/false

    // Cached DOM element references for countdown updates (invalidated on re-render)
    _countdownCache: null,

    // Expanded reasoning states (for collapsible reasoning text)
    expandedReasoning: {},  // detection index -> true/false

    // Expanded range states (for collapsed timepoint ranges)
    expandedRanges: {},  // range key -> true/false

    // Filter state for detection panel
    detectionFilter: 'all',

    // Number of items to show in expanded ranges (high number = show all)
    rangeLoadLimit: 500,
    rangeLoadMore: {},  // range key -> number of items loaded

    // Expanded range item states (for inline expansion within ranges)
    expandedRangeItems: {},  // "{rangeKey}-{timepoint}" -> true/false

    // Detail panel state
    currentDetailItem: null,  // Currently viewed item in detail panel
    detailPanelVisible: false,

    // Multi-view system
    currentView: 'default',  // 'default' | 'board' | 'filmstrip' | 'vitals'

    // What the views ship with. Each key is declared in the settings
    // registry with the line that reads it; eight that nothing read are gone.
    // What is in effect is this, under the rig's defaults, under what this
    // browser has chosen: see SettingsStore.
    dashboardConfig: {
        defaultView: 'default',
        board: {
            columns: ['stage', 'clock', 'stereo', 'pace', 'eta', 'sparkline', 'alert'],
            sparklineLength: 20,
            warnOvertimeRatio: 1.5
        },
        filmstrip: {
            thumbnailSize: 56,
            showStageLabels: true,
            skipInterval: 1
        },
        vitals: {
            showExpectedLine: true
        },
        ambient: {
            enabled: true,
            sensitivity: 'normal'
        }
    },

    // Stage timing reference (20C, minutes from first cell division)
    STAGE_TIMING: {
        'early': 0, '1_cell': 0, '2_cell': 40, '4_cell': 70, 'bean': 120,
        'comma': 180, '1_5_fold': 240, '2_fold': 360,
        'pretzel': 420, '3_fold': 420, 'hatching': 510, 'hatched': 570
    },

    // Stage ordinal for sparkline/vitals
    STAGE_ORDINAL: {
        'early': 0, '1_cell': 0, '2_cell': 1, '4_cell': 2, 'bean': 3,
        'comma': 4, '1_5_fold': 5, '2_fold': 6,
        'pretzel': 7, '3_fold': 7, 'hatching': 8, 'hatched': 9
    },

    // Badge state for new detection notifications
    newDetectionCount: 0,  // Count of NEW detections since user last viewed
    lastSeenDetectionTime: null,  // When user last viewed the Embryos tab

    countdownInterval: null,
    storageKey: 'gently-tasks-state',

    init() {
        // Load dashboard config from localStorage
        this.loadDashboardConfig();
        // Restore state from localStorage
        this.loadState();
        // Load detection agreements
        // Load badge state (new detection count)
        this.loadBadgeState();
        // Start countdown update timer
        this.startCountdownUpdates();
        // Set initial view from config
        this.currentView = this.dashboardConfig.defaultView || 'default';
        // Initial render (reasoning will show loading until server reconciles)
        this.render();
        // Don't auto-open detail until we've reconciled with server
        // (prevents showing stale cached data from previous session)
        // Update badge on init
        this.updateDetectionBadge();
        // Setup view switcher
        this._setupViewSwitcher();
        // Setup keyboard shortcuts for views
        this._setupViewKeyboard();
        // Start ambient pulse updates
        this._startAmbientPulse();

        // Subscribe to events via ClientEventBus
        this._subscribeToEvents();
    },

    // Publishes an OPERATOR-CHOSEN embryo (MIGRATION.md: this id had 7 writers
    // here and a private copy in three other files). The local property stays —
    // ~20 readers below use it directly.
    //
    // Deliberately not used by the derived/clearing writers (loadState,
    // reconcileWithServerState, clearAllState, handleAcquisitionStarted): those
    // publish a null or an auto-picked first embryo, and operate.js follows this
    // key, so they would blank or hijack its acquisition target.
    //
    // Deliberately no subscription either: operate.js re-publishes
    // ``_embryos[0].id`` on every EMBRYOS_UPDATE even when its tab is hidden,
    // so following this key would move the reasoning panel off the embryo the
    // operator is reading. Fan-IN needs a selection event that means "the
    // operator chose this", which this key does not yet carry.
    _setSelectedEmbryo(id) {
        this.selectedEmbryoId = id;
        SharedState.set('selectedEmbryoId', id);
    },

    _subscribeToEvents() {
        // No SharedState.on('selectedEmbryoId') here — see _setSelectedEmbryo.
        ClientEventBus.on('ACQUISITION_STARTED', (data) => this.handleAcquisitionStarted(data));
        ClientEventBus.on('ACQUISITION_COMPLETED', (data) => this.handleAcquisitionCompleted(data));
        ClientEventBus.on('VOLUME_ACQUIRED', (data) => this.handleVolumeAcquired(data));
        ClientEventBus.on('DETECTOR_EVALUATED', (data) => this.handleDetectorEvaluated(data));
        ClientEventBus.on('DETECTION_TRIGGERED', (data) => this.handleDetectionTriggered(data));
        ClientEventBus.on('STATUS_CHANGED', (data) => this.handleStatusChanged(data));
        ClientEventBus.on('HATCHING_DETECTED', (data) => this.handleDetectionTriggered({
            embryo_id: data.embryo_id,
            detector_name: 'hatching',
            ...data
        }));
        ClientEventBus.on('VERIFICATION_STARTED', (data) => this.handleVerificationStarted(data));
        ClientEventBus.on('VERIFICATION_STRATEGY', (data) => this.handleVerificationStrategy(data));
        ClientEventBus.on('VERIFICATION_PROGRESS', (data) => this.handleVerificationProgress(data));
        ClientEventBus.on('VERIFICATION_COMPLETED', (data) => this.handleVerificationCompleted(data));
        ClientEventBus.on('TIMELAPSE_STATE', (data) => this.reconcileWithServerState(data));
        // What each embryo is read for, and the answers the agent holds for it.
        ClientEventBus.on('EMBRYOS_UPDATE', (data) => {
            this._readFor = Object.fromEntries(((data && data.embryos) || [])
                .map(e => [e.id, { questions: e.questions, answers: e.answers }]));
            // The questions' labels come with this list: whatever view is up says them.
            if (this.currentView === 'default') this.renderEmbryoCards();
            else this._renderActiveView();
            this.loadReadings();
        });
        // The run's budget for questions ran out: what is paused comes with the
        // embryo list, read now for every page that draws from it.
        ClientEventBus.on('QUESTION_BUDGET_SPENT', () => fetch('/api/embryos/current')
            .then(r => r.json())
            .then(d => ClientEventBus.emit('EMBRYOS_UPDATE', { embryos: d.embryos || [] }))
            .catch(() => {}));
        // The brightfield overview channel: a frame of the whole field, per round.
        ClientEventBus.on('IMAGE_ACQUIRED', (data) => this.handleBfFrame(data));
        // A run that started before this page did has frames on disk already.
        ClientEventBus.on('ACQUISITION_STARTED', () => this.refreshBfStrip());
        // A setting changed, here or in Settings: the views are redrawn with
        // it. The rig's defaults arrive a moment after load; if they name a
        // different opening view and nobody has chosen one yet, that is shown.
        ClientEventBus.on('SETTINGS_CHANGED', (d) => {
            this.loadDashboardConfig();
            const opens = this.dashboardConfig.defaultView;
            if (d && d.source === 'rig' && !this._viewChosen && opens && opens !== this.currentView) {
                this.switchView(opens);
                this._viewChosen = false;
                return;
            }
            this._renderActiveView();
            this.updateAmbientPulse();
        });
        if (typeof SettingsStore !== 'undefined') SettingsStore.loadRigDefaults();
        this._wireBfStrip();
        this.refreshBfStrip();
        this.refreshRun();
        // The run's own account of itself — kind, cadence, next frame — is a
        // poll, not the embryo state: a brightfield run has no embryos to
        // carry it. Every 5 s while the page is shown.
        setInterval(() => { if (document.visibilityState === 'visible') this.refreshRun(); }, 5000);
    },

    // ==========================================
    // What kind of run this is
    // ==========================================
    // volumes:false with the brightfield channel on is a brightfield run: the frames
    // are the experiment and there are no embryo volumes. volumes:true with
    // the channel on is a mixed run. The status route says which, with how
    // many frames have landed, when the next is due, and whether they have a
    // dark and flat.
    run: null,

    runKind() {
        const r = this.run;
        const embryos = Object.keys(this.state.embryos).length;
        const live = r && r.status && r.status !== 'idle';
        if (live) {
            if (r.volumes === false && r.bf && r.bf.enabled) return 'brightfield';
            if (r.bf && r.bf.enabled) return 'mixed';
            return 'volumes';
        }
        // At rest, go by what the session holds: frames and no embryos means
        // the frames are the experiment, and they get the stage.
        if (this._bfFrames.length && !embryos) return 'brightfield';
        return 'none';
    },

    runIsLive() {
        const r = this.run;
        return !!(r && r.status && r.status !== 'idle');
    },

    async refreshRun() {
        try {
            const r = await fetch('/api/devices/timelapse/status');
            if (!r.ok) { if (r.status === 503) this.run = null; return; }
            const d = await r.json();
            const before = JSON.stringify([this.runKind(), (this.run || {}).status, ((this.run || {}).bf || {}).frames, ((this.run || {}).bf || {}).references]);
            this.run = d;
            const after = JSON.stringify([this.runKind(), d.status, (d.bf || {}).frames, (d.bf || {}).references]);
            if (before !== after) this.render();
        } catch (_) { /* the rig is away; the last answer stands */ }
    },

    // ==========================================
    // The brightfield overview strip
    // ==========================================
    // The overview channel is the field's, not an embryo's, so its frames
    // have a strip above the cards rather than a card each. Frames arrive
    // two ways: live, on IMAGE_ACQUIRED{source: bf} with a thumbnail; and
    // from disk, through /api/bf/frames, for a page that opened after the
    // run began. Either way a click opens the full frame, rendered from the
    // TIFF the orchestrator filed — a thumbnail is for noticing, not looking.
    _bfFrames: [],          // every frame known, oldest first: {stem, frame, url, thumb, when}
    // The overview taken from more than one position is one series per
    // field, and they are looked at one at a time: this is the field on the
    // stage. null until the frames say there are fields.
    _bfField: null,

    /** The fields the frames come from, when there is more than one. */
    _bfFields() {
        const seen = new Set();
        for (const f of this._bfFrames) if (f.fields > 1 && f.field) seen.add(f.field);
        return [...seen].sort((a, b) => a - b);
    },

    /** The frames of the field on the stage: all of them when there is one field. */
    _bfFramesShown() {
        const fields = this._bfFields();
        if (!fields.length) return this._bfFrames;
        if (this._bfField == null || !fields.includes(this._bfField)) this._bfField = fields[0];
        return this._bfFrames.filter(f => f.field === this._bfField);
    },

    /** Look at another field: the strip, the stage and the filmstrip follow. */
    selectBfField(field) {
        if (field === this._bfField) return;
        this._bfField = field;
        this.renderBfStrip();
        if (this._stageMounted && typeof OverviewStage !== 'undefined') OverviewStage.framesChanged();
    },
    _bfViewerAt: -1,

    _bfStemOf(path) {
        const base = String(path || '').split(/[\\/]/).pop();
        return base.replace(/\.tiff?$/i, '') || null;
    },

    _bfRemember(frame) {
        const i = frame.stem ? this._bfFrames.findIndex(f => f.stem === frame.stem) : -1;
        if (i >= 0) this._bfFrames[i] = Object.assign(this._bfFrames[i], frame);
        else this._bfFrames.push(frame);
        this._bfFrames.sort((a, b) => ((a.frame || 0) - (b.frame || 0)) || ((a.field || 1) - (b.field || 1)));
    },

    async refreshBfStrip() {
        try {
            const r = await fetch('/api/bf/frames');
            if (!r.ok) return;
            const d = await r.json();
            (d.frames || []).forEach(f => this._bfRemember({
                stem: f.stem, frame: f.frame, field: f.field, fields: f.fields, url: f.url, when: f.captured_at, position: f.position,
                round: f.round, exposure_ms: f.exposure_ms, light: f.light, led_intensity_pct: f.led_intensity_pct,
                correctable: !!f.correctable,
                thumb: `${f.url}?max=256`,
            }));
        } catch (_) { /* no session, or no frames yet */ }
        this.renderBfStrip();
        this.renderStatusBadge();
        this.renderSummary();
    },

    handleBfFrame(data) {
        if (!data || data.source !== 'bf') return;
        this.refreshRun();
        const stem = this._bfStemOf(data.image_path);
        this._bfRemember({
            stem,
            frame: Number(data.frame) || (this._bfFrames.length + 1),
            url: stem ? `/api/bf/frames/${stem}.png` : null,
            thumb: data.image_b64 ? `data:image/png;base64,${data.image_b64}` : (stem ? `/api/bf/frames/${stem}.png?max=256` : null),
            when: data.timestamp,
            field: data.field,
            fields: data.fields,
            position: data.position,
            round: data.round,
            exposure_ms: data.exposure_ms,
            light: data.light,
            led_intensity_pct: data.led_intensity_pct,
        });
        this.renderBfStrip();
        // The list says whether the new frame can be corrected; ask it shortly.
        clearTimeout(this._bfListTimer);
        this._bfListTimer = setTimeout(() => this.refreshBfStrip(), 1500);
    },

    // The overview frames. In a brightfield-only run they are the experiment
    // and get the stage: the newest large, a timeline beneath (panels/
    // overview-stage.js). In a mixed run the strip is the stage folded — one
    // row of thumbnails — and opens in place. There is no modal: a frame you
    // can see does not need a lightbox.
    _overviewOpen: false,
    _stageMounted: false,

    renderBfStrip() {
        const strip = document.getElementById('bf-strip');
        const frames = document.getElementById('bf-strip-frames');
        const count = document.getElementById('bf-strip-count');
        const stage = document.getElementById('embryos-overview');
        if (!strip || !frames) return;
        const all = this._bfFrames;
        const kind = this.runKind();
        const inFilm = this.currentView === 'filmstrip';
        const expanded = all.length > 0 && !inFilm && (kind === 'brightfield' || this._overviewOpen);
        if (stage) {
            stage.hidden = !expanded;
            if (expanded) this._mountStage();
        }
        strip.hidden = all.length === 0 || inFilm || expanded;
        // A brightfield run with no embryos has nothing for the rail and the
        // drawer to show; the stage takes the body.
        const def = document.getElementById('view-default');
        if (def) def.classList.toggle('is-overview-only', kind === 'brightfield' && Object.keys(this.state.embryos).length === 0);
        const fields = this._bfFields();
        if (count) count.textContent = `${all.length} frame${all.length === 1 ? '' : 's'}${fields.length ? ` · ${fields.length} fields` : ''}`;
        if (inFilm) { this.renderFilmstripView(); return; }
        if (strip.hidden) return;
        // Taken from more than one position: a row per field, so a field
        // reads as the series it is, not every other thumbnail.
        const groups = fields.length ? fields.map(n => [n, all.filter(f => f.field === n)]) : [[null, all]];
        frames.classList.toggle('is-fields', fields.length > 0);
        frames.innerHTML = groups.map(([n, list]) => {
            const cells = list.slice(-12).map(f => {
                const t = f.when ? this.formatTime(f.when) : '';
                const idx = all.indexOf(f);
                const fld = n ? ` · field ${n}` : '';
                return `<button type="button" class="bf-frame" data-bf-index="${idx}" title="Frame ${f.frame}${fld}${t ? `, ${t}` : ''} — open">` +
                    (f.thumb ? `<img src="${f.thumb}" alt="brightfield overview, frame ${f.frame}${fld}" loading="lazy">` : '<span class="bf-frame-blank"></span>') +
                    `<span class="bf-frame-cap">${f.frame}${t ? ` · ${t}` : ''}</span></button>`;
            }).join('');
            return n
                ? `<div class="bf-strip-row"><span class="bf-strip-field">field ${n}</span><div class="bf-strip-cells">${cells}</div></div>`
                : cells;
        }).join('');
        frames.querySelectorAll('.bf-strip-cells').forEach(el => { el.scrollLeft = el.scrollWidth; });
        frames.scrollLeft = frames.scrollWidth;
    },

    _mountStage() {
        if (typeof OverviewStage === 'undefined') return;
        if (!this._stageMounted) {
            OverviewStage.mount('embryos-overview', {
                frames: () => this._bfFramesShown(),
                fields: () => ({ list: this._bfFields(), current: this._bfField }),
                onField: n => this.selectBfField(n),
                references: () => (this.run && this.run.bf && this.run.bf.references) || null,
                onFold: this.runKind() === 'brightfield' ? null : () => this.closeOverview(),
                onTakeReferences: () => {
                    if (typeof switchTab === 'function') switchTab('devices');
                    if (typeof OperateManager !== 'undefined' && OperateManager.roster) OperateManager.roster.goTo('acquire');
                },
            });
            this._stageMounted = true;
        } else {
            OverviewStage.framesChanged();
        }
    },

    /** A frame on the folded strip was chosen: open the stage on it. */
    openBfViewer(index) {
        this._overviewOpen = true;
        index = this._bfPlaceOnStage(index);
        this.renderBfStrip();
        if (typeof OverviewStage !== 'undefined') OverviewStage.go(index, true);
    },

    /** The stage shows one field at a time: put the frame's field on it,
     *  and say where the frame is within that field. */
    _bfPlaceOnStage(index) {
        const f = this._bfFrames[index];
        if (f && f.fields > 1 && f.field) this._bfField = f.field;
        const shown = this._bfFramesShown();
        return f ? Math.max(0, shown.indexOf(f)) : shown.length - 1;
    },

    closeOverview() {
        this._overviewOpen = false;
        this.renderBfStrip();
    },

    formatTime(iso) {
        return GentlyTime.format(iso, { hour: '2-digit', minute: '2-digit', hour12: false });
    },

    _wireBfStrip() {
        const frames = document.getElementById('bf-strip-frames');
        if (frames) {
            frames.addEventListener('click', ev => {
                const b = ev.target.closest('[data-bf-index]');
                if (b) this.openBfViewer(Number(b.dataset.bfIndex));
            });
        }
        const open = document.getElementById('bf-strip-open');
        if (open) open.addEventListener('click', () => this.openBfViewer(this._bfFrames.length - 1));
    },

    _setupViewSwitcher() {
        const switcher = document.getElementById('view-switcher');
        if (!switcher) return;
        switcher.addEventListener('click', (e) => {
            const btn = e.target.closest('.view-btn');
            if (!btn) return;
            this.switchView(btn.dataset.view);
        });
        // Set initial active state
        this._updateViewButtons();
        this.switchView(this.currentView);
    },

    _setupViewKeyboard() {
        // Note: arrow-key timepoint navigation lives in
        // ``setupKeyboardNavigation()`` further down (it gates on
        // ``currentDetailItem``, which all views set on detail open).
        // Here we only handle view-switch hotkeys (1..4).
        document.addEventListener('keydown', (e) => {
            if (typeof state !== 'undefined' && state.tab !== TABS.EMBRYOS) return;
            if (e.target.matches('input, textarea, select, [contenteditable]')) return;
            const viewMap = { '1': 'default', '2': 'board', '3': 'vitals' };   // Film is no longer offered
            if (viewMap[e.key]) {
                e.preventDefault();
                this.switchView(viewMap[e.key]);
            }
        });
    },

    switchView(viewName) {
        if (!['default', 'board', 'filmstrip', 'vitals'].includes(viewName)) return;
        this.currentView = viewName;
        this._viewChosen = true;
        // Hide all view containers
        ['default', 'board', 'filmstrip', 'vitals'].forEach(v => {
            const el = document.getElementById(`view-${v}`);
            if (el) el.style.display = 'none';
        });
        // Show active view
        const activeEl = document.getElementById(`view-${viewName}`);
        if (activeEl) {
            activeEl.style.display = viewName === 'default' ? 'grid' : '';
        }
        // Update buttons
        this._updateViewButtons();
        // The brightfield strip gives way to the film's own brightfield row, and comes back.
        this.renderBfStrip();
        // Render the active view's content
        this._renderActiveView();
    },

    _updateViewButtons() {
        const switcher = document.getElementById('view-switcher');
        if (!switcher) return;
        switcher.querySelectorAll('.view-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.view === this.currentView);
        });
    },

    _renderActiveView() {
        switch (this.currentView) {
            case 'default':
                this.renderEmbryoCards();
                this.renderReasoningPanel();
                break;
            case 'board':
                this.renderBoardView();
                break;
            case 'filmstrip':
                this.renderFilmstripView();
                break;
            case 'vitals':
                this.renderVitalsView();
                this.loadVitalsReadings();
                break;
        }
    },

    // Vitals draws each embryo by what it is read for: the answers of every
    // standing question along time, from the session's files (so a page
    // opened mid-run has them), read again a moment after a reading lands.
    _vitalsReadings: {},
    loadVitalsReadings() {
        clearTimeout(this._vitalsTimer);
        this._vitalsTimer = setTimeout(async () => {
            const sid = this.currentSessionId;
            if (!sid || this.currentView !== 'vitals') return;
            try {
                const r = await fetch(`/api/sessions/${encodeURIComponent(sid)}`);
                if (!r.ok) return;
                const d = await r.json();
                this._vitalsReadings = Object.fromEntries((d.embryos || []).map(e => [e.embryo_id, e]));
                this._vitalsOntology = d.stage_ontology;
            } catch (_) { return; }
            if (this.currentView === 'vitals') this.renderVitalsView();
        }, 300);
    },

    // ==========================================
    // Dashboard Config
    // ==========================================

    loadDashboardConfig() {
        try {
            // The shipped values are kept aside, so a reload after a setting
            // is cleared goes back to them and not to what was last merged.
            if (!this._shippedConfig) this._shippedConfig = JSON.parse(JSON.stringify(this.dashboardConfig));
            if (typeof SettingsStore !== 'undefined') {
                this.dashboardConfig = SettingsStore.merged(this._shippedConfig);
            } else {
                const stored = localStorage.getItem('gently-dashboard-config');
                this.dashboardConfig = this._deepMerge(this._shippedConfig, stored ? JSON.parse(stored) : {});
            }
            // Migrate legacy board columns: drop the never-populated
            // 'confidence' column and the misleading 'rate' column in
            // favour of clock/stereo/pace. Idempotent — runs on every load.
            const cols = this.dashboardConfig.board?.columns;
            if (Array.isArray(cols)) {
                const filtered = cols.filter(c => c !== 'confidence' && c !== 'rate');
                const ensure = (key, after) => {
                    if (filtered.includes(key)) return;
                    const idx = filtered.indexOf(after);
                    if (idx === -1) filtered.push(key);
                    else filtered.splice(idx + 1, 0, key);
                };
                ensure('clock', 'stage');
                ensure('stereo', 'clock');
                ensure('pace', 'stereo');
                this.dashboardConfig.board.columns = filtered;
            }
        } catch (e) {
            console.warn('Failed to load dashboard config:', e);
        }
    },

    _deepMerge(target, source) {
        const result = { ...target };
        for (const key of Object.keys(source)) {
            if (source[key] && typeof source[key] === 'object' && !Array.isArray(source[key])) {
                result[key] = this._deepMerge(target[key] || {}, source[key]);
            } else {
                result[key] = source[key];
            }
        }
        return result;
    },

    // ==========================================
    // Ambient Heartbeat Pulse
    // ==========================================

    _startAmbientPulse() {
        // Update every 10 seconds
        this._ambientInterval = setInterval(() => this.updateAmbientPulse(), 10000);
        this.updateAmbientPulse();
    },

    updateAmbientPulse() {
        const el = document.getElementById('ambient-pulse');
        if (!el) return;
        if (!this.dashboardConfig.ambient.enabled) {
            el.className = 'ambient-pulse';
            return;
        }
        const health = this.computeHealthScore();
        el.className = `ambient-pulse ${health}`;
    },

    computeHealthScore() {
        const embryos = Object.values(this.state.embryos);
        if (embryos.length === 0) return 'normal';

        const sensitivity = this.dashboardConfig.ambient.sensitivity;
        const warnThreshold = sensitivity === 'high' ? 1.2 : sensitivity === 'low' ? 2.0 : 1.5;

        for (const embryo of embryos) {
            const reasoning = this.detectionReasoning[embryo.embryoId];
            if (!reasoning?.length) continue;
            const latest = reasoning[reasoning.length - 1];

            // Check for hatching
            if (latest.stage === 'hatching' || latest.stage === 'hatched') return 'hatching';

            // Check for arrested
            const temporal = latest.temporal_analysis;
            if (temporal?.is_potentially_arrested) return 'critical';
        }

        // Check for slow/uncertain embryos
        for (const embryo of embryos) {
            const reasoning = this.detectionReasoning[embryo.embryoId];
            if (!reasoning?.length) continue;
            const latest = reasoning[reasoning.length - 1];
            const overtime = latest.temporal_analysis?.overtime_ratio;
            if (overtime && overtime > warnThreshold) return 'warning';
        }

        return 'normal';
    },

    // ==========================================
    // Board View
    // ==========================================

    renderBoardView() {
        const container = document.getElementById('view-board');
        if (!container) return;

        const embryos = Object.values(this.state.embryos);
        if (embryos.length === 0) {
            container.innerHTML = `<div class="board-empty"><div class="reasoning-empty-icon">&#x1F4CA;</div><div class="reasoning-empty-text">No embryos to display</div></div>`;
            return;
        }

        // Sort embryos
        embryos.sort((a, b) => {
            if (a.isComplete !== b.isComplete) return a.isComplete ? 1 : -1;
            return a.embryoId.localeCompare(b.embryoId);
        });

        const cols = this.dashboardConfig.board.columns;
        const headerHtml = `
            <div class="board-header">
                <span class="board-col board-col-embryo">Embryo</span>
                ${cols.includes('stage') ? '<span class="board-col board-col-stage">Stage</span>' : ''}
                ${cols.includes('clock') ? '<span class="board-col board-col-clock" title="Clock time in current stage">Clock</span>' : ''}
                ${cols.includes('stereo') ? '<span class="board-col board-col-stereo" title="Stereotypic developmental position (20°C reference)">Stereo</span>' : ''}
                ${cols.includes('pace') ? '<span class="board-col board-col-pace" title="Clock / stereotypic time — 1.0× means on reference pace">Pace</span>' : ''}
                ${cols.includes('eta') ? '<span class="board-col board-col-eta" title="Estimated clock-time to hatch, pace-corrected">ETA</span>' : ''}
                ${cols.includes('sparkline') ? '<span class="board-col board-col-spark">Progression</span>' : ''}
                ${cols.includes('alert') ? '<span class="board-col board-col-alert">Alert</span>' : ''}
            </div>
        `;

        const rowsHtml = embryos.map(embryo => this._renderBoardRow(embryo)).join('');

        container.innerHTML = `
            <div class="board-table">
                ${headerHtml}
                <div class="board-rows">${rowsHtml}</div>
            </div>
            <div class="board-detail" id="board-detail"></div>
        `;

        // Add click handlers
        container.querySelectorAll('.board-row').forEach(row => {
            row.addEventListener('click', () => {
                const eid = row.dataset.embryoId;
                this._setSelectedEmbryo(eid);
                // Toggle expansion
                const detail = document.getElementById('board-detail');
                const wasOpen = row.classList.contains('expanded');
                container.querySelectorAll('.board-row').forEach(r => r.classList.remove('expanded'));
                if (!wasOpen) {
                    row.classList.add('expanded');
                    this._renderBoardDetail(eid, detail);
                } else {
                    detail.innerHTML = '';
                }
            });
        });
    },

    _renderBoardRow(embryo) {
        const reasoning = this.detectionReasoning[embryo.embryoId] || [];
        const latest = reasoning.length > 0 ? reasoning[reasoning.length - 1] : null;
        const cols = this.dashboardConfig.board.columns;

        const says = this.glance(embryo);
        const stage = says.stage || '—';
        const stageIcon = this.getStageIcon(stage);
        const stageName = this.formatStageName(stage);

        const align = this._computeAlignment(latest);
        const overtime = align?.overtime;

        const clockText = align ? this._formatMinutes(align.inStageClockMin) : '—';
        const stereoText = align ? this._formatStereoLabel(align) : '—';
        const pace = align ? this._formatPace(align) : { text: '—', className: '' };
        const eta = align ? this._formatEta(align) : '—';

        const sparklineSvg = cols.includes('sparkline') ? this._renderBoardSparkline(reasoning.filter(r => this.stageOf(r))) : '';

        const arrested = latest?.temporal_analysis?.is_potentially_arrested;
        const slow = overtime && overtime > (this.dashboardConfig.board.warnOvertimeRatio || 1.5);
        let alertHtml = '<span class="board-alert-none">—</span>';
        if (arrested) {
            alertHtml = '<span class="board-alert board-alert-critical">⚠ arrested</span>';
        } else if (slow) {
            alertHtml = `<span class="board-alert board-alert-warn">⚠ slow ${overtime.toFixed(1)}×</span>`;
        }

        const status = embryo.isComplete ? 'complete' : embryo.lastError ? 'error' : 'running';
        const isExpanded = this.selectedEmbryoId === embryo.embryoId;

        return `
            <div class="board-row ${status} ${isExpanded ? 'expanded' : ''}" data-embryo-id="${embryo.embryoId}">
                <span class="board-col board-col-embryo">
                    <span class="board-status-dot ${status}">●</span>
                    <span class="board-embryo-name">${embryo.embryoId.replace(/embryo_?/i, 'E')}</span>
                </span>
                ${cols.includes('stage') ? `<span class="board-col board-col-stage"><span class="board-stage-badge" style="color:${stageColor(stage)}">${says.stage ? `${stageIcon} ${stageName}` : this.escapeHtml(says.text)}</span></span>` : ''}
                ${cols.includes('clock') ? `<span class="board-col board-col-clock">${clockText}</span>` : ''}
                ${cols.includes('stereo') ? `<span class="board-col board-col-stereo">${stereoText}</span>` : ''}
                ${cols.includes('pace') ? `<span class="board-col board-col-pace ${pace.className}">${pace.text}</span>` : ''}
                ${cols.includes('eta') ? `<span class="board-col board-col-eta">${eta}</span>` : ''}
                ${cols.includes('sparkline') ? `<span class="board-col board-col-spark">${sparklineSvg}</span>` : ''}
                ${cols.includes('alert') ? `<span class="board-col board-col-alert">${alertHtml}</span>` : ''}
            </div>
        `;
    },

    /** Compute clock↔stereotypic alignment from perception temporal_analysis.
     *
     * Definitions:
     *   inStageClockMin  — wall-clock minutes elapsed in current stage
     *   inStageStereoMin — stereotypic minutes "used" within the stage,
     *                      capped at the stage's expected duration. An
     *                      overdue embryo is stuck at the stage end in
     *                      stereo time while clock keeps ticking.
     *   overtime         — ratio inStageClockMin / expected_duration.
     *                      >1 means the embryo has spent more clock time
     *                      in the stage than the reference 20°C textbook
     *                      duration. <1 just means "still within stage" —
     *                      no slow/fast signal yet.
     *   stereoAgeMin     — total stereotypic age, anchored at the start
     *                      minute of the current stage in the reference
     *                      table plus the (capped) in-stage stereo offset.
     */
    _computeAlignment(latest) {
        const ta = latest?.temporal_analysis;
        if (!ta || !ta.current_stage) return null;
        const stage = ta.current_stage;
        const stageStart = this.STAGE_TIMING[this._sk(stage)];
        if (stageStart == null) return null;

        const expDur = Number(ta.expected_duration_min) || 0;
        const inClock = Number(ta.time_in_stage_min) || 0;
        const overtime = Number(ta.overtime_ratio) || 0;

        const inStereo = expDur > 0 ? Math.min(inClock, expDur) : inClock;
        const stereoAge = stageStart + inStereo;

        return {
            stage,
            stageStart,
            expDur,
            inStageClockMin: inClock,
            inStageStereoMin: inStereo,
            stereoAgeMin: stereoAge,
            overtime,
        };
    },

    /** Render the stereo cell: "≈early", "≈bean +12m", or "≈comma +88m ⚠"
     * when overdue (stereo capped at stage end while clock keeps running). */
    _formatStereoLabel(align) {
        const stageName = this.formatStageName(align.stage);
        const offsetMin = Math.round(align.inStageStereoMin);
        const overdue = align.expDur > 0 && align.inStageClockMin > align.expDur + 1;
        const offsetStr = offsetMin > 0 ? ` +${offsetMin}m` : '';
        const overdueMark = overdue ? ' <span class="stereo-overdue" title="Clock ran past expected stage duration">⚠</span>' : '';
        return `≈${stageName}${offsetStr}${overdueMark}`;
    },

    _formatPace(align) {
        // Only emit a pace signal once we have meaningful clock data.
        // Within the first few minutes the ratio is tiny and noisy — show
        // a dashed placeholder so the column doesn't lie about precision.
        const NORMAL_BAND = 1.05;
        const SLOW_BAND = 1.5;
        if (align.inStageClockMin < 1 || align.expDur <= 0) {
            return { text: '—', className: 'pace-unknown' };
        }
        const r = align.overtime;
        if (r <= NORMAL_BAND) {
            return { text: '1.0×', className: 'pace-normal' };
        }
        if (r <= SLOW_BAND) {
            return { text: `${r.toFixed(1)}× slow`, className: 'pace-slow' };
        }
        return { text: `⚠ ${r.toFixed(1)}×`, className: 'pace-slow-bad' };
    },

    /** ETA in hours from current stereotypic position to hatched, scaled
     * by observed pace when the embryo is demonstrably slow. */
    _formatEta(align) {
        const hatchStereo = this.STAGE_TIMING['hatched'] || 570;
        const remainStereo = hatchStereo - align.stereoAgeMin;
        if (remainStereo <= 0) return 'done';
        const paceFactor = align.overtime > 1.05 ? align.overtime : 1.0;
        const remainClockMin = remainStereo * paceFactor;
        return `~${(remainClockMin / 60).toFixed(1)}h`;
    },

    /** Compact minute formatter: "45s" / "10m" / "1h 22m" / "3h". */
    _formatMinutes(min) {
        if (min == null || !isFinite(min)) return '—';
        if (min < 1) return `${Math.round(min * 60)}s`;
        if (min < 60) return `${Math.round(min)}m`;
        const h = Math.floor(min / 60);
        const m = Math.round(min - h * 60);
        return m > 0 ? `${h}h ${m}m` : `${h}h`;
    },

    _renderBoardSparkline(reasoning) {
        if (!reasoning.length) return '';
        const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const maxItems = this.dashboardConfig.board.sparklineLength || 20;
        const items = sorted.slice(-maxItems);

        const width = 160;
        const height = 28;
        const maxOrd = 9; // hatched
        const step = width / Math.max(items.length - 1, 1);

        let pathD = '';
        let lastColor = '#8b949e';
        items.forEach((item, i) => {
            const ord = this.STAGE_ORDINAL[this._sk(item.stage)] ?? 0;
            const x = i * step;
            const y = height - (ord / maxOrd) * (height - 4) - 2;
            pathD += i === 0 ? `M${x},${y}` : `L${x},${y}`;
            lastColor = stageColor(item.stage);
        });

        return `<svg class="board-sparkline" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
            <path d="${pathD}" fill="none" stroke="${lastColor}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" opacity="0.8"/>
        </svg>`;
    },

    _renderBoardDetail(embryoId, container) {
        if (!container) return;
        const reasoning = this.detectionReasoning[embryoId] || [];
        if (reasoning.length === 0) {
            container.innerHTML = '<div class="board-detail-empty">No evaluations yet</div>';
            return;
        }
        // Show latest evaluation detail
        const sorted = [...reasoning].sort((a, b) => (b.timepoint ?? 0) - (a.timepoint ?? 0));
        const latest = sorted[0];
        this.currentDetailItem = latest;
        container.innerHTML = `<div class="board-detail-content">${this.renderDetailPanel(latest)}</div>`;
        this.initChatPanel(container, embryoId, latest.timepoint);
    },

    // ==========================================
    // Filmstrip View
    // ==========================================

    /**
     * The brightfield overview as the film's first row: the same cell as an embryo's
     * timepoint, on the same scroll, one frame per round. It used to sit above
     * the film as its own block, at twice the size, showing the last twelve
     * frames over a film that starts at the first.
     */
    _filmBfRow(thumbSize, config) {
        const all = this._bfFrames;
        if (!all.length) return '';
        // Taken from more than one position: a row per field.
        const fields = this._bfFields();
        const groups = fields.length ? fields.map(n => [n, all.filter(f => f.field === n)]) : [[null, all]];
        return groups.map(([n, list]) => this._filmBfFieldRow(list, n, thumbSize, config)).join('');
    },

    _filmBfFieldRow(all, fieldNo, thumbSize, config) {
        const every = this._bfFrames;
        const skip = (config && config.skipInterval) || 1;
        const shown = skip > 1 ? all.filter((_, i) => i % skip === 0 || i === all.length - 1) : all;
        let html = '<div class="filmstrip-row filmstrip-bf-row">';
        html += `<div class="filmstrip-label">
                <span class="filmstrip-name">Brightfield</span>
                <span class="filmstrip-stage">${fieldNo ? `field ${fieldNo}` : 'overview'}</span>
                <span class="filmstrip-count">${all.length} frame${all.length === 1 ? '' : 's'}</span>
            </div>`;
        html += '<div class="filmstrip-thumbs">';
        for (const f of shown) {
            const t = GentlyTime.format(f.when, { hour: '2-digit', minute: '2-digit' });
            const idx = every.indexOf(f);
            html += `<div class="filmstrip-cell filmstrip-bf-cell" data-bf-index="${idx}" title="brightfield overview, frame ${f.frame}${t ? ` — ${t}` : ''}">`;
            if (f.thumb) {
                html += `<img class="filmstrip-thumb filmstrip-bf-thumb" src="${f.thumb}" loading="lazy" width="${thumbSize}" height="${thumbSize}" alt="brightfield overview, frame ${f.frame}"/>`;
            } else {
                html += `<div class="filmstrip-placeholder" style="width:${thumbSize}px;height:${thumbSize}px">${f.frame}</div>`;
            }
            if (config && config.showStageLabels) {
                html += `<span class="filmstrip-stage-label">${t || f.frame}</span>`;
            }
            html += '</div>';
        }
        html += '</div></div>';
        return html;
    },

    renderFilmstripView() {
        const container = document.getElementById('view-filmstrip');
        if (!container) return;

        // Capture scroll state before we blow away the DOM. If the user was
        // at (or near) the right edge — the "leading edge" showing the newest
        // frames — auto-follow to keep them pinned to newest. Otherwise
        // preserve their exact scroll position so the strip doesn't jump.
        const prevScroll = (() => {
            const sc = container.querySelector('.filmstrip-container');
            if (!sc) return null;
            const max = sc.scrollWidth - sc.clientWidth;
            const FOLLOW_THRESHOLD_PX = 24;  // within 24px of the right edge
            return {
                left: sc.scrollLeft,
                wasAtRightEdge: max <= 0 || sc.scrollLeft >= max - FOLLOW_THRESHOLD_PX,
            };
        })();

        const embryos = Object.values(this.state.embryos);
        if (embryos.length === 0) {
            container.innerHTML = `<div class="board-empty"><div class="reasoning-empty-icon">&#x1F3AC;</div><div class="reasoning-empty-text">No embryos to display</div></div>`;
            return;
        }

        embryos.sort((a, b) => a.embryoId.localeCompare(b.embryoId));
        const config = this.dashboardConfig.filmstrip;
        const thumbSize = config.thumbnailSize || 56;

        let html = '<div class="filmstrip-container">';
        html += this._filmBfRow(thumbSize, config);
        for (const embryo of embryos) {
            const reasoning = this.detectionReasoning[embryo.embryoId] || [];
            const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));

            // Apply skip interval
            const skip = config.skipInterval || 1;
            const filtered = skip > 1 ? sorted.filter((_, i) => i % skip === 0 || i === sorted.length - 1) : sorted;

            const shortName = embryo.embryoId.replace(/embryo_?/i, 'E');
            const latestStage = this.escapeHtml(this.glance(embryo).text);
            const isTerminated = !!embryo.isComplete;
            const termReason = embryo.completionReason || '';
            // Short label for the badge — humanise the no_object terminal
            // reason, otherwise keep the first clause of whatever the
            // backend sent so the user still gets a hint.
            const termBadge = isTerminated
                ? (termReason.includes('no_object') ? 'HATCHED?' : 'STOPPED')
                : '';
            const termTooltip = isTerminated
                ? `Terminated — ${termReason || 'no reason given'}`
                : '';

            html += `<div class="filmstrip-row${isTerminated ? ' terminated' : ''}"${termTooltip ? ` title="${termTooltip.replace(/"/g, '&quot;')}"` : ''}>`;
            html += `<div class="filmstrip-label">
                <span class="filmstrip-name">${shortName}</span>
                <span class="filmstrip-stage">${latestStage}</span>
                <span class="filmstrip-count">${reasoning.length} eval</span>
                ${isTerminated ? `<span class="filmstrip-terminated-badge">${termBadge}</span>` : ''}
            </div>`;
            html += `<div class="filmstrip-thumbs">`;

            for (const item of filtered) {
                const imageUid = item.image_uid || item.projection_uid;
                const isPending = item._pending === true;
                const stage = item.stage || (isPending ? 'pending' : '—');
                const thumbColor = isPending ? 'var(--text-muted)' : this.rowColor(embryo.embryoId, item);
                // Under a frame, the word; in its title, the question it answers.
                const stageLabel = isPending ? '…' : (this.stageOf(item) ? this.formatStageName(stage) : this.escapeHtml(String(stage).replace(/_/g, ' ')));
                const cellSays = isPending ? '…' : (this.escapeHtml(this.rowSays(embryo.embryoId, item)) || '—');
                const cellClass = `filmstrip-cell${isPending ? ' pending' : ''}`;

                html += `<div class="${cellClass}" data-embryo-id="${embryo.embryoId}" data-timepoint="${item.timepoint}" title="T${item.timepoint} — ${isPending ? 'analyzing…' : cellSays}">`;
                if (imageUid) {
                    html += `<img class="filmstrip-thumb" src="/api/images/${imageUid}/png?size=${thumbSize * 2}" loading="lazy" width="${thumbSize}" height="${thumbSize}" style="border-color:${thumbColor}"/>`;
                } else {
                    html += `<div class="filmstrip-placeholder" style="width:${thumbSize}px;height:${thumbSize}px;border-color:${thumbColor}">T${item.timepoint}</div>`;
                }
                if (config.showStageLabels) {
                    html += `<span class="filmstrip-stage-label" style="color:${thumbColor}">${stageLabel}</span>`;
                }
                html += `</div>`;
            }

            html += `</div></div>`;
        }
        html += '</div>';
        html += '<div class="filmstrip-detail" id="filmstrip-detail"></div>';
        container.innerHTML = html;

        // Click handlers. A brightfield cell opens the overview viewer; it is not
        // an embryo's timepoint and has no detail panel.
        container.querySelectorAll('.filmstrip-bf-cell').forEach(cell => {
            cell.addEventListener('click', () => this.openBfViewer(Number(cell.dataset.bfIndex)));
        });
        container.querySelectorAll('.filmstrip-cell:not(.filmstrip-bf-cell)').forEach(cell => {
            cell.addEventListener('click', () => {
                const eid = cell.dataset.embryoId;
                const tp = parseInt(cell.dataset.timepoint);
                this._setSelectedEmbryo(eid);
                // Find the matching item
                const reasoning = this.detectionReasoning[eid] || [];
                const item = reasoning.find(r => r.timepoint === tp);
                if (item) {
                    container.querySelectorAll('.filmstrip-cell').forEach(c => c.classList.remove('active'));
                    cell.classList.add('active');
                    this.currentDetailItem = item;
                    const detail = document.getElementById('filmstrip-detail');
                    if (detail) {
                        detail.innerHTML = `<div class="filmstrip-detail-content">${this.renderDetailPanel(item)}</div>`;
                        this.initChatPanel(detail, eid, tp);
                    }
                }
            });
        });

        // Convert vertical scroll to horizontal on the single shared
        // filmstrip scroll container, BUT only while there's still
        // horizontal room to scroll in the wheel's direction. When the
        // container is at the left/right edge for the requested direction,
        // let the wheel event bubble so the page (and the detail panel
        // below the rows) can scroll vertically. Shift+wheel always
        // bubbles for vertical (standard convention).
        const scrollContainer = container.querySelector('.filmstrip-container');
        if (scrollContainer) {
            scrollContainer.addEventListener('wheel', (e) => {
                if (e.shiftKey || e.deltaY === 0) return;
                const maxScroll = scrollContainer.scrollWidth - scrollContainer.clientWidth;
                const atLeftEdge = scrollContainer.scrollLeft <= 0 && e.deltaY < 0;
                const atRightEdge = scrollContainer.scrollLeft >= maxScroll && e.deltaY > 0;
                if (atLeftEdge || atRightEdge || maxScroll <= 0) {
                    // Nothing left to scroll horizontally — let the wheel
                    // bubble so vertical page/detail scroll takes over.
                    return;
                }
                e.preventDefault();
                // deltaY is screen px; scrollLeft is layout px. Under a bench
                // transform they differ by the live scale — measured box over
                // layout box. Snap to 1 when untransformed (offsetWidth is an
                // integer, so the ratio only lands near 1) to keep this a
                // no-op on the tabbed UI.
                const measured = scrollContainer.getBoundingClientRect().width / scrollContainer.offsetWidth;
                const scale = measured > 0 && Math.abs(measured - 1) >= 0.01 ? measured : 1;
                scrollContainer.scrollLeft += e.deltaY / scale;
            }, { passive: false });
        }

        // Restore any open detail panel — re-render strips wipe the
        // filmstrip-detail container, so paint the previously-selected
        // item back in.
        if (this.currentDetailItem && this.selectedEmbryoId) {
            const tp = this.currentDetailItem.timepoint;
            const cell = container.querySelector(
                `.filmstrip-cell[data-embryo-id="${this.selectedEmbryoId}"][data-timepoint="${tp}"]`
            );
            if (cell) cell.classList.add('active');
            const detail = document.getElementById('filmstrip-detail');
            if (detail) {
                detail.innerHTML = `<div class="filmstrip-detail-content">${this.renderDetailPanel(this.currentDetailItem)}</div>`;
                this.initChatPanel(detail, this.selectedEmbryoId, tp);
            }
        }

        // Restore horizontal scroll position. Done after innerHTML is set so
        // scrollWidth reflects the (possibly grown) new content.
        if (prevScroll && scrollContainer) {
            if (prevScroll.wasAtRightEdge) {
                scrollContainer.scrollLeft =
                    scrollContainer.scrollWidth - scrollContainer.clientWidth;
            } else {
                scrollContainer.scrollLeft = prevScroll.left;
            }
        }
    },

    // ==========================================
    // Vitals (Strip Chart) View
    // ==========================================

    renderVitalsView() {
        const container = document.getElementById('view-vitals');
        if (!container) return;

        const embryos = Object.values(this.state.embryos);
        if (embryos.length === 0) {
            container.innerHTML = `<div class="board-empty"><div class="reasoning-empty-icon">&#x1F4C8;</div><div class="reasoning-empty-text">No embryos to display</div></div>`;
            return;
        }

        embryos.sort((a, b) => a.embryoId.localeCompare(b.embryoId));

        let html = '<div class="vitals-container">';
        for (const embryo of embryos) {
            html += this._renderVitalsStrip(embryo);
        }
        html += '</div>';
        html += '<div class="vitals-detail" id="vitals-detail"></div>';
        // A list of readings someone has open stays open through a redraw.
        const was = typeof Readings !== 'undefined' ? Readings.opened(container) : [];
        container.innerHTML = html;
        if (typeof Readings !== 'undefined') {
            Readings.wire(container, this.currentSessionId);
            Readings.reopen(container, was);
        }

        // Click handlers on SVG data points
        container.querySelectorAll('.vitals-point').forEach(pt => {
            pt.addEventListener('click', (e) => {
                e.stopPropagation();
                const eid = pt.dataset.embryoId;
                const tp = parseInt(pt.dataset.timepoint);
                this._setSelectedEmbryo(eid);
                const reasoning = this.detectionReasoning[eid] || [];
                const item = reasoning.find(r => r.timepoint === tp);
                if (item) {
                    this.currentDetailItem = item;
                    container.querySelectorAll('.vitals-point').forEach(p => p.classList.remove('active'));
                    pt.classList.add('active');
                    const detail = document.getElementById('vitals-detail');
                    if (detail) {
                        detail.innerHTML = `<div class="vitals-detail-content">${this.renderDetailPanel(item)}</div>`;
                        this.initChatPanel(detail, eid, tp);
                    }
                }
            });
        });

        // Restore any open detail panel after a strip rebuild (e.g. when
        // a new timepoint arrives mid-conversation).
        if (this.currentDetailItem && this.selectedEmbryoId) {
            const tp = this.currentDetailItem.timepoint;
            const pt = container.querySelector(
                `.vitals-point[data-embryo-id="${this.selectedEmbryoId}"][data-timepoint="${tp}"]`
            );
            if (pt) pt.classList.add('active');
            const detail = document.getElementById('vitals-detail');
            if (detail) {
                detail.innerHTML = `<div class="vitals-detail-content">${this.renderDetailPanel(this.currentDetailItem)}</div>`;
                this.initChatPanel(detail, this.selectedEmbryoId, tp);
            }
        }
    },

    _renderVitalsStrip(embryo) {
        const reasoning = this.detectionReasoning[embryo.embryoId] || [];
        const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));

        const shortName = embryo.embryoId.replace(/embryo_?/i, 'E');
        // The chart, the pace and the badge are the stage question's: they
        // are drawn from its readings and from nothing else.
        const staged = sorted.filter(r => this.stageOf(r));
        const latest = staged.length > 0 ? staged[staged.length - 1] : null;
        const says = this.glance(embryo);
        const currentStage = says.stage || '—';
        // Every other question the embryo is read for: its answers along
        // time, as its strip everywhere else. With no stage reading, the
        // stage's too (it says it has no answer yet).
        const read = (this._vitalsReadings[embryo.embryoId] || {}).questions || [];
        const others = staged.length ? read.filter(q => q.name !== 'stage') : read;
        const answered = others.some(q => (q.readings || []).some(r => r.answer != null));
        const strips = (staged.length ? others.length : answered) && typeof Readings !== 'undefined'
            ? `<div class="vitals-answers">${Readings.strips({ embryo_id: embryo.embryoId, questions: others }, this._vitalsOntology)}</div>`
            : '';
        // How many readings in a row gave the stage (a labelled answer says its own).
        const held = { ...((this._readFor[embryo.embryoId] || {}).answers || {}), ...(embryo.answers || {}) }.stage;
        const stable = says.stage && held && held.stable_for ? `×${held.stable_for}` : '';
        const overtime = latest?.temporal_analysis?.overtime_ratio;
        const rate = overtime ? (1 / overtime).toFixed(1) + 'x' : '—';
        const arrested = latest?.temporal_analysis?.is_potentially_arrested;

        // Status badge
        let statusBadge = '<span class="vitals-status vitals-ok">ON TRACK</span>';
        if (arrested) {
            statusBadge = '<span class="vitals-status vitals-critical">ARRESTED</span>';
        } else if (overtime && overtime > 1.5) {
            statusBadge = `<span class="vitals-status vitals-warn">SLOW ${overtime.toFixed(1)}x</span>`;
        }

        // ETA
        let eta = '—';
        if (currentStage && this.STAGE_TIMING[this._sk(currentStage)] != null) {
            const remaining = (this.STAGE_TIMING['hatched'] || 570) - this.STAGE_TIMING[this._sk(currentStage)];
            if (remaining > 0) eta = `~${(remaining / 60).toFixed(1)}h`;
            else eta = 'done';
        }

        // SVG chart
        const svgWidth = 800;
        const svgHeight = 140;
        const padLeft = 60;
        const padRight = 20;
        const padTop = 10;
        const padBottom = 25;
        const chartW = svgWidth - padLeft - padRight;
        const chartH = svgHeight - padTop - padBottom;

        // Time range: 0 to max of (experiment duration, 10 hours)
        const experimentStart = this.state.startedAt ? this.state.startedAt.getTime() : Date.now();
        const maxMinutes = Math.max(
            sorted.length > 0 ? ((Date.now() - experimentStart) / 60000) : 60,
            120
        );

        // Stage labels for Y axis
        const stages = ['early', 'bean', 'comma', '1_5_fold', '2_fold', 'pretzel', 'hatching', 'hatched'];
        const stageLabels = ['Early', 'Bean', 'Comma', '1.5F', '2-Fold', 'Pretzel', 'Hatch', 'Done'];
        const stageY = (stageName) => {
            const ord = this.STAGE_ORDINAL[this._sk(stageName)] ?? 0;
            return padTop + chartH - (ord / 9) * chartH;
        };

        // Y-axis labels
        let yLabels = '';
        stages.forEach((s, i) => {
            const y = stageY(s);
            yLabels += `<text x="${padLeft - 5}" y="${y + 3}" text-anchor="end" fill="var(--text-muted)" font-size="9">${stageLabels[i]}</text>`;
            yLabels += `<line x1="${padLeft}" y1="${y}" x2="${svgWidth - padRight}" y2="${y}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="2,4"/>`;
        });

        // X-axis labels (time)
        let xLabels = '';
        const timeStep = maxMinutes > 300 ? 60 : 30;
        for (let m = 0; m <= maxMinutes; m += timeStep) {
            const x = padLeft + (m / maxMinutes) * chartW;
            const label = m < 60 ? `${m}m` : `${(m / 60).toFixed(0)}h`;
            xLabels += `<text x="${x}" y="${svgHeight - 3}" text-anchor="middle" fill="var(--text-muted)" font-size="9">${label}</text>`;
            xLabels += `<line x1="${x}" y1="${padTop}" x2="${x}" y2="${svgHeight - padBottom}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="2,4"/>`;
        }

        // Actual trace
        let actualPath = '';
        let pointsHtml = '';
        staged.forEach((item, i) => {
            const timestamp = item.timestamp ? new Date(item.timestamp).getTime() : experimentStart + (item.timepoint || 0) * (this.state.baseInterval || 120) * 1000;
            const minutes = (timestamp - experimentStart) / 60000;
            const x = padLeft + (minutes / maxMinutes) * chartW;
            const y = stageY(item.stage);
            actualPath += i === 0 ? `M${x},${y}` : `L${x},${y}`;
            const color = stageColor(item.stage);
            pointsHtml += `<circle class="vitals-point" cx="${x}" cy="${y}" r="4" fill="${color}" stroke="var(--bg-card)" stroke-width="1.5" data-embryo-id="${embryo.embryoId}" data-timepoint="${item.timepoint}" style="cursor:pointer"/>`;
        });

        // Expected trace
        let expectedPath = '';
        if (this.dashboardConfig.vitals.showExpectedLine) {
            const expectedStages = ['early', 'bean', 'comma', '1_5_fold', '2_fold', 'pretzel', 'hatching', 'hatched'];
            expectedStages.forEach((s, i) => {
                const m = this.STAGE_TIMING[s] ?? 0;
                if (m > maxMinutes) return;
                const x = padLeft + (m / maxMinutes) * chartW;
                const y = stageY(s);
                expectedPath += i === 0 ? `M${x},${y}` : `L${x},${y}`;
            });
        }

        const svg = `<svg class="vitals-chart" width="100%" viewBox="0 0 ${svgWidth} ${svgHeight}" preserveAspectRatio="xMidYMid meet">
            ${yLabels}
            ${xLabels}
            ${expectedPath ? `<path d="${expectedPath}" fill="none" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="6,4" opacity="0.4"/>` : ''}
            ${actualPath ? `<path d="${actualPath}" fill="none" stroke="${stageColor(currentStage)}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>` : ''}
            ${pointsHtml}
        </svg>`;

        return `
            <div class="vitals-strip" data-embryo-id="${embryo.embryoId}">
                <div class="vitals-info">
                    <span class="vitals-name">${shortName}</span>
                    ${staged.length ? `
                    <span class="vitals-stage" style="color:${stageColor(currentStage)}">${this.escapeHtml(says.text)}</span>
                    ${stable ? `<span class="vitals-conf" title="Readings in a row that gave this stage">${stable}</span>` : ''}
                    <span class="vitals-rate">${rate}</span>
                    <span class="vitals-eta">${eta}</span>
                    ${statusBadge}` : ''}
                </div>
                <div class="vitals-chart-container">
                    ${staged.length ? svg : ''}
                    ${strips || (staged.length ? '' : '<div class="q-none vitals-none">No readings yet.</div>')}
                </div>
            </div>
        `;
    },

    // Header panel collapse state
    // ==========================================
    // State Persistence
    // ==========================================

    saveState() {
        try {
            const toSave = {
                sessionId: this.currentSessionId,  // Include session ID for validation on load
                status: this.state.status,
                startedAt: this.state.startedAt ? this.state.startedAt.toISOString() : null,
                embryos: JSON.parse(JSON.stringify(this.state.embryos)),  // Deep clone
                totalTimepoints: this.state.totalTimepoints,
                baseInterval: this.state.baseInterval,
                detectionReasoning: this.detectionReasoning,
                selectedEmbryoId: this.selectedEmbryoId,
                savedAt: new Date().toISOString()
            };
            // Convert Date objects in embryos
            Object.values(toSave.embryos).forEach(e => {
                if (e.firstAcquired instanceof Date) {
                    e.firstAcquired = e.firstAcquired.toISOString();
                }
                if (e.lastAcquired instanceof Date) {
                    e.lastAcquired = e.lastAcquired.toISOString();
                }
            });
            localStorage.setItem(this.storageKey, JSON.stringify(toSave));
        } catch (err) {
            console.warn('Failed to save tasks state:', err);
        }
    },

    loadState() {
        try {
            const saved = localStorage.getItem(this.storageKey);
            if (!saved) return;

            const data = JSON.parse(saved);

            // Check if state is stale (older than 24 hours)
            if (data.savedAt) {
                const savedAge = Date.now() - new Date(data.savedAt).getTime();
                if (savedAge > 24 * 60 * 60 * 1000) {
                    console.log('Tasks state too old, discarding');
                    localStorage.removeItem(this.storageKey);
                    return;
                }
            }

            // Restore session ID (will be validated against server on connect).
            // A value already published wins over ours; otherwise we are the
            // one who discovered it, so publish it.
            this.currentSessionId = SharedState.get('sessionId') || data.sessionId || null;
            SharedState.set('sessionId', this.currentSessionId);

            this.state.status = data.status || 'IDLE';
            this.state.startedAt = data.startedAt ? new Date(data.startedAt) : null;
            this.state.totalTimepoints = data.totalTimepoints || 0;
            this.state.baseInterval = data.baseInterval || 120;
            this.state.embryos = data.embryos || {};

            // Restore Date objects in embryos
            Object.values(this.state.embryos).forEach(e => {
                if (e.firstAcquired && typeof e.firstAcquired === 'string') {
                    e.firstAcquired = new Date(e.firstAcquired);
                }
                if (e.lastAcquired && typeof e.lastAcquired === 'string') {
                    e.lastAcquired = new Date(e.lastAcquired);
                }
            });

            // Restore detection reasoning and selection
            this.detectionReasoning = data.detectionReasoning || {};
            this.selectedEmbryoId = data.selectedEmbryoId || null;

            // Auto-select first embryo if none selected
            if (!this.selectedEmbryoId && Object.keys(this.state.embryos).length > 0) {
                this.selectedEmbryoId = Object.keys(this.state.embryos)[0];
            }

            console.log('Restored tasks state:', this.state.status, Object.keys(this.state.embryos).length, 'embryos', 'session:', this.currentSessionId);
            this.updateEmbryosCount();
        } catch (err) {
            console.warn('Failed to load tasks state:', err);
        }
    },

    clearSavedState() {
        localStorage.removeItem(this.storageKey);
    },

    // ==========================================
    // Server State Reconciliation
    // ==========================================

    // Update the session ID link in the header
    updateSessionIdLink() {
        const link = document.getElementById('session-id-link');
        if (!link) return;

        if (this.currentSessionId) {
            link.textContent = this.currentSessionId;
            link.href = `/review?session=${this.currentSessionId}`;
        } else {
            link.textContent = '';
            link.href = '/review';
        }
    },

    reconcileWithServerState(serverState) {
        const serverSessionId = serverState.session_id;
        // Clear state if: server has new session ID, OR server is IDLE/fresh and client has stale data
        const serverHasNewSession = serverSessionId && serverSessionId !== this.currentSessionId;
        const serverIsIdleButClientHasData = !serverSessionId && this.currentSessionId;

        if (serverHasNewSession || serverIsIdleButClientHasData) {
            console.log(`Session changed: ${this.currentSessionId} → ${serverSessionId || '(none)'}`);
            this.clearAllState();
            // The overview strip is the session's too: drop the old session's
            // frames and read the new one's from disk. A restored session has
            // its frames under snapshots/ but fires no ACQUISITION_STARTED.
            this._bfFrames = [];
            this.refreshBfStrip();
        } else {
            console.log('Reconciling with server state:', serverState.status, 'session:', serverSessionId);
        }

        // Update session ID (the server value is the authoritative discovery)
        this.currentSessionId = serverSessionId;
        SharedState.set('sessionId', serverSessionId || null);
        this.updateSessionIdLink();

        // Server state is authoritative - replace everything
        this.state.status = serverState.status || 'IDLE';
        this.state.startedAt = serverState.started_at ? new Date(serverState.started_at) : null;
        this.state.totalTimepoints = serverState.total_timepoints || 0;
        this.state.baseInterval = serverState.base_interval || 120;

        // Replace embryo states entirely
        this.state.embryos = {};
        for (const [eid, embryoData] of Object.entries(serverState.embryos || {})) {
            this.state.embryos[eid] = {
                embryoId: eid,
                stopCondition: embryoData.stop_condition || 'unknown',
                intervalSeconds: embryoData.interval_seconds || this.state.baseInterval,
                timepoints: embryoData.timepoints || 0,
                isComplete: embryoData.is_complete || false,
                completionReason: embryoData.completion_reason || null,
                firstAcquired: embryoData.first_acquired ? new Date(embryoData.first_acquired) : null,
                lastAcquired: embryoData.last_acquired ? new Date(embryoData.last_acquired) : null,
                detections: embryoData.detections || {},
                current_stage: embryoData.current_stage || null,  // Restore stage from server
                answers: embryoData.answers || {},
                errorCount: 0,
                lastError: null
            };
        }

        // Replace detection reasoning from server
        this.detectionReasoning = serverState.detection_reasoning || {};
        this.expandedImages = {};  // Clear expanded image state

        // Clear selection if selected embryo no longer exists, then auto-select first
        if (this.selectedEmbryoId && !this.state.embryos[this.selectedEmbryoId]) {
            this.selectedEmbryoId = null;
        }
        if (!this.selectedEmbryoId && Object.keys(this.state.embryos).length > 0) {
            this.selectedEmbryoId = Object.keys(this.state.embryos)[0];
        }

        this.updateEmbryosCount();
        this.hasReconciledWithServer = true;  // Mark as reconciled - safe to show reasoning data
        this.render();
        this.saveState();
    },

    // Clear all state (for session boundary)
    clearAllState() {
        this.state = {
            status: 'IDLE',
            startedAt: null,
            embryos: {},
            totalTimepoints: 0,
            baseInterval: 120
        };
        this.detectionReasoning = {};
        this.selectedEmbryoId = null;
        this.expandedImages = {};
        this.expandedReasoning = {};
        this.expandedRanges = {};
        this.detectionFilter = 'all';
        this.rangeLoadMore = {};
        // Clear badge state for new session
        this.newDetectionCount = 0;
        this.lastSeenDetectionTime = null;
        this.saveBadgeState();
        // Also clear localStorage to prevent stale data on refresh
        this.clearSavedState();
        // Reset reconciliation flag (will be set true when we get fresh server state)
        this.hasReconciledWithServer = false;
    },

    // ==========================================
    // Event Handlers
    // ==========================================

    handleAcquisitionStarted(data) {
        // Clear all state for fresh experiment
        this.state.status = 'RUNNING';
        this.state.startedAt = new Date();
        this.state.totalTimepoints = 0;
        this.state.baseInterval = data.interval_seconds || 120;
        this.state.embryos = {};
        this.detectionReasoning = {};  // Clear old detection data
        this.selectedEmbryoId = null;
        this.expandedImages = {};

        // Initialize embryo states
        const embryoIds = data.embryo_ids || [];
        embryoIds.forEach(id => {
            this.state.embryos[id] = {
                embryoId: id,
                stopCondition: data.stop_condition || 'manual',
                intervalSeconds: data.interval_seconds || 120,
                timepoints: 0,
                isComplete: false,
                completionReason: null,
                firstAcquired: null,
                lastAcquired: null,
                detections: {},
                errorCount: 0,
                lastError: null
            };
        });

        this.updateEmbryosCount();
        this.render();
        this.saveState();
    },

    handleVolumeAcquired(data) {
        const embryoId = data.embryo_id;
        if (!embryoId) return;

        // If we don't have this embryo yet, add it
        if (!this.state.embryos[embryoId]) {
            this.state.embryos[embryoId] = {
                embryoId: embryoId,
                stopCondition: 'unknown',
                intervalSeconds: this.state.baseInterval,
                timepoints: 0,
                isComplete: false,
                completionReason: null,
                firstAcquired: null,
                lastAcquired: null,
                detections: {},
                errorCount: 0,
                lastError: null
            };
            // If we're receiving volumes, we're running
            if (this.state.status === 'IDLE') {
                this.state.status = 'RUNNING';
                this.state.startedAt = new Date();
            }
        }

        const embryo = this.state.embryos[embryoId];
        // data.timepoint is already the count (timepoints_acquired), not 0-indexed
        const newTimepoints = (data.timepoint !== undefined) ? data.timepoint : embryo.timepoints + 1;

        // Only update totalTimepoints if this is actually a new timepoint
        if (newTimepoints > embryo.timepoints) {
            this.state.totalTimepoints += (newTimepoints - embryo.timepoints);
        }
        embryo.timepoints = newTimepoints;
        const now = new Date();
        if (!embryo.firstAcquired) {
            embryo.firstAcquired = now;
        }
        embryo.lastAcquired = now;

        // Seed a pending detection entry with the projection image so every
        // view in the embryos tab (default, board, filmstrip, vitals) can
        // render the new frame immediately, without waiting for perception
        // to finish. handleDetectorEvaluated will upgrade this entry in
        // place once the detector result arrives (could be 20-40s later).
        //
        // detector_name is a sentinel '_pending' rather than 'perception'
        // because role-routed detection (Phase 2) means test embryos run
        // 'dopaminergic_signal' rather than 'perception'. The matcher in
        // handleDetectorEvaluated upgrades the sentinel to whatever
        // detector_name the result actually carries.
        if (data.projection_uid || data.volume_uid) {
            if (!this.detectionReasoning[embryoId]) {
                this.detectionReasoning[embryoId] = [];
            }
            const existing = this.detectionReasoning[embryoId].find(
                r => r.timepoint === data.timepoint
                  && (r.detector_name === '_pending' || r._pending === true)
            );
            if (!existing) {
                this.detectionReasoning[embryoId].push({
                    detector_name: '_pending',
                    timepoint: data.timepoint,
                    volume_uid: data.volume_uid,
                    projection_uid: data.projection_uid,
                    timestamp: new Date().toISOString(),
                    // Pending result — fields filled in by DETECTOR_EVALUATED
                    _pending: true,
                    stage: null,
                    confidence: null,
                    reasoning: null,
                    is_hatching: null,
                    is_transitional: null,
                    transition_between: null,
                    observed_features: null,
                    contrastive_reasoning: null,
                    reasoning_trace: null,
                    temporal_analysis: null,
                });
            }
        }

        this.updateEmbryosCount();
        this.updateEmbryoCard(embryoId);
        this.updateSummary();

        // Re-render whichever view is active so the new frame shows up now
        if (this.currentView !== 'default') {
            this._renderActiveView();
        }
        this.saveState();
    },

    handleAcquisitionCompleted(data) {
        this.state.status = 'COMPLETED';

        // Mark any remaining embryos as complete
        Object.values(this.state.embryos).forEach(embryo => {
            if (!embryo.isComplete) {
                embryo.isComplete = true;
                embryo.completionReason = embryo.completionReason || 'Timelapse completed';
            }
        });

        this.render();
        this.saveState();
    },

    handleDetectorEvaluated(data) {
        // All detector/perception evaluations (with reasoning) - populates reasoning panel
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo) return;
        // Whoever asked, the selected embryo's panel has a reading to show.
        if (embryoId === this.selectedEmbryoId) this.loadReadings();
        if (this.currentView === 'vitals') this.loadVitalsReadings();
        // A question put once is not the embryo's current state: it is in the
        // panel's "asked once" and on the session's card.
        if (data.by && data.by !== 'run') return;
        // The run's latest answer to each standing question, for the tile.
        // (A reading that came back after a newer one is not the latest.)
        if (data.question && data.answer != null && !data.late) {
            (embryo.answers ||= {})[data.question] = { answer: data.answer, timepoint: data.timepoint, stable_for: data.stable_for };
        }
        // The reasoning list pairs one reading with the frame it was read
        // from, and a volume has one frame: that row is the stage's, or a
        // detector's (whose event carries its word as `stage`). Any other
        // question's answer is the tile's line and has no row there.
        if (data.custom || (data.question && data.question !== 'stage' && !data.stage)) {
            if (this.currentView === 'default') this.updateEmbryoCard(embryoId);
            this.saveState();
            return;
        }

        const detectorName = data.detector_name;
        // Handle both legacy "detected" and perception "is_hatching"
        const detected = data.detected ?? data.is_hatching ?? false;
        const stage = data.stage;

        // Update detection status
        embryo.detections[detectorName] = {
            detected: detected,
            confidence: data.confidence,
            timepoint: data.timepoint,
            stage: stage,
        };

        // The current stage is the stage question's answer. A reporter's word
        // is not a stage: it is in `answers`.
        const question = data.question || (detectorName === 'perception' ? 'stage' : null);
        if (stage && question === 'stage' && !data.late) embryo.current_stage = stage;

        // Store detection reasoning for the panel.
        //
        // If handleVolumeAcquired already seeded a _pending entry for this
        // timepoint + detector (the common case now that we render cells
        // optimistically on VOLUME_ACQUIRED), mutate that entry in place
        // so views preserve ordering and don't have to reconcile a new
        // array element against the old one.
        if (!this.detectionReasoning[embryoId]) {
            this.detectionReasoning[embryoId] = [];
        }
        const perceptionFields = {
            detected: detected,
            confidence: data.confidence,
            reasoning: data.reasoning,
            // Perceiver prose from the two-stage dopaminergic detector.
            // Null for legacy single-call detectors / perception.
            description: data.description,
            volume_uid: data.volume_uid ?? null,
            projection_uid: data.projection_uid ?? null,
            timestamp: new Date().toISOString(),
            question: question,
            stage: stage,
            is_hatching: data.is_hatching,
            is_transitional: data.is_transitional,
            transition_between: data.transition_between,
            observed_features: data.observed_features,
            contrastive_reasoning: data.contrastive_reasoning,
            reasoning_trace: data.reasoning_trace,
            temporal_analysis: data.temporal_analysis,
            // Phase 2 Claude-detector findings: the test-embryo path
            // doesn't produce stage classifications; it produces
            // intensity_level / structure_quality / has_hatched. Keep
            // these alongside the perception fields so the reasoning
            // panel can render whichever ones are present.
            intensity_level: data.intensity_level,
            structure_quality: data.structure_quality,
            has_hatched: data.has_hatched,
            findings: data.findings,
            _pending: false,
        };
        // Match priority:
        //   1. Existing non-pending entry at (timepoint, detectorName)
        //      → upgrade in place (the detector fired again, e.g. burst).
        //   2. Pending placeholder at the same timepoint (any detector
        //      name) → claim it, overwriting detector_name. Handles the
        //      Phase 2 role-routed case where the seed says '_pending'
        //      but the result arrives as 'dopaminergic_signal'.
        //   3. Otherwise push a new entry.
        let existing = this.detectionReasoning[embryoId].find(
            r => r.timepoint === data.timepoint && r.detector_name === detectorName
        );
        if (!existing) {
            existing = this.detectionReasoning[embryoId].find(
                r => r.timepoint === data.timepoint
                  && (r._pending === true || r.detector_name === '_pending')
            );
            if (existing) {
                existing.detector_name = detectorName;
            }
        }
        if (existing) {
            // Only overwrite UIDs if the detector evaluation actually
            // shipped them - the optimistic seed from VOLUME_ACQUIRED
            // already knows the right projection_uid otherwise.
            if (perceptionFields.volume_uid == null) delete perceptionFields.volume_uid;
            if (perceptionFields.projection_uid == null) delete perceptionFields.projection_uid;
            Object.assign(existing, perceptionFields);
        } else {
            this.detectionReasoning[embryoId].push({
                detector_name: detectorName,
                timepoint: data.timepoint,
                ...perceptionFields,
            });
            // Cap per-embryo reasoning to prevent unbounded memory growth
            const arr = this.detectionReasoning[embryoId];
            if (arr.length > this.MAX_REASONING_PER_EMBRYO) {
                arr.splice(0, arr.length - this.MAX_REASONING_PER_EMBRYO);
            }
        }

        if (this.currentView === 'default') {
            this.updateEmbryoCard(embryoId);
            // Update reasoning panel if this embryo is selected
            if (this.selectedEmbryoId === embryoId) {
                this.renderReasoningPanel();
                // Only auto-open if no detail panel is currently visible
                // (avoid hijacking scroll when user is reading something)
                if (!this.detailPanelVisible) {
                    this.openLatestDetail();
                }
            }
        } else {
            this._renderActiveView();
        }
        this.saveState();
    },

    handleDetectionTriggered(data) {
        // Positive detection only - update embryo completion status
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo) return;

        const detectorName = data.detector_name;
        const condition = embryo.stopCondition?.toLowerCase() || '';

        // Check if this detection completes the embryo
        if (detectorName === 'hatching' && condition.includes('hatching')) {
            embryo.isComplete = true;
            embryo.completionReason = 'Hatching detected';
        } else if (detectorName === 'comma' && condition.includes('comma')) {
            embryo.isComplete = true;
            embryo.completionReason = 'Comma stage detected';
        }

        // Increment the new detection badge count
        this.incrementDetectionBadge();

        this.updateEmbryoCard(embryoId);
        this.saveState();
    },

    handleStatusChanged(data) {
        // Handle interval changes
        if (data.embryo_id && data.new_interval_seconds) {
            const embryo = this.state.embryos[data.embryo_id];
            if (embryo) {
                embryo.intervalSeconds = data.new_interval_seconds;
                this.updateEmbryoCard(data.embryo_id);
            }
        }

        // Handle pause/resume
        if (data.status) {
            this.state.status = data.status;
            this.render();
        }
    },

    // ==========================================
    // Verification Event Handlers
    // ==========================================

    handleVerificationStarted(data) {
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo) return;

        embryo.verification = {
            status: 'running',
            consecutive_count: data.consecutive_count || 0,
            required_count: data.required_count || 5,
            strategies_complete: 0,
            total_strategies: 5,
            strategies: {}
        };

        // Add to detection reasoning as a verification event
        if (!this.detectionReasoning[embryoId]) {
            this.detectionReasoning[embryoId] = [];
        }
        this.detectionReasoning[embryoId].push({
            type: 'verification_started',
            detector_name: data.detector_name || 'hatching',
            timepoint: data.round_number,
            consecutive_count: data.consecutive_count,
            required_count: data.required_count,
            timestamp: new Date().toISOString()
        });

        this.updateEmbryoCard(embryoId);
        this.saveState();
    },

    handleVerificationStrategy(data) {
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo || !embryo.verification) return;

        // Update strategy result
        embryo.verification.strategies[data.strategy] = {
            passed: data.passed,
            summary: data.summary
        };

        this.updateEmbryoCard(embryoId);
    },

    handleVerificationProgress(data) {
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo || !embryo.verification) return;

        embryo.verification.strategies_complete = data.strategies_complete;
        embryo.verification.total_strategies = data.total_strategies;

        this.updateEmbryoCard(embryoId);
    },

    handleVerificationCompleted(data) {
        const embryoId = data.embryo_id;
        const embryo = this.state.embryos[embryoId];
        if (!embryo) return;

        // Update verification state
        embryo.verification = {
            status: 'completed',
            consensus: data.consensus,
            reasoning: data.reasoning,
            strategies: data.strategies,
            ensemble_votes: data.ensemble_votes,
            duration_seconds: data.duration_seconds
        };

        // Update consecutive count
        if (data.consensus) {
            embryo.consecutive_verified = (embryo.consecutive_verified || 0) + 1;
        } else {
            embryo.consecutive_verified = 0;
        }

        // Add to detection reasoning
        if (!this.detectionReasoning[embryoId]) {
            this.detectionReasoning[embryoId] = [];
        }
        this.detectionReasoning[embryoId].push({
            type: 'verification_completed',
            detector_name: data.detector_name || 'hatching',
            consensus: data.consensus,
            reasoning: data.reasoning,
            strategies: data.strategies,
            ensemble_votes: data.ensemble_votes,
            duration_seconds: data.duration_seconds,
            consecutive_verified: embryo.consecutive_verified,
            timestamp: new Date().toISOString()
        });

        this.updateEmbryoCard(embryoId);
        if (this.selectedEmbryoId === embryoId) {
            this.renderReasoningPanel();
        }
        this.saveState();
    },

    // ==========================================
    // Rendering
    // ==========================================

    render() {
        this.renderStatusBadge();
        this.renderSummary();
        this._renderActiveView();
        this.updateAmbientPulse();
    },

    renderStatusBadge() {
        const statusEl = document.getElementById('timelapse-status');
        const textEl = document.getElementById('timelapse-status-text');
        if (!statusEl || !textEl) return;
        statusEl.classList.remove('running', 'paused', 'completed', 'stopped', 'idle');
        const kind = this.runKind();
        const status = (this.run && this.run.status) ? String(this.run.status).toUpperCase() : this.state.status;
        // What the run says of itself, never the embryo count: a brightfield
        // run has no embryos and is running all the same.
        if (!status || status === 'IDLE') {
            statusEl.classList.add('idle');
            textEl.textContent = 'No run';
            return;
        }
        const word = status === 'RUNNING' ? 'Running' : status === 'PAUSED' ? 'Paused'
            : status === 'COMPLETED' ? 'Done' : status === 'STOPPED' ? 'Stopped' : status.charAt(0) + status.slice(1).toLowerCase();
        statusEl.classList.add(status.toLowerCase());
        textEl.textContent = kind === 'brightfield' ? `${word} · brightfield` : word;
    },

    renderSummary() {
        this._countdownCache = null;
        const statsEl = document.getElementById('header-stats');
        if (!statsEl) return;
        const kind = this.runKind();
        const r = this.run || {};
        const bf = r.bf || {};
        const embryos = Object.values(this.state.embryos);
        const stat = (value, label, id, cls) => `
            <div class="header-stat${cls ? ` ${cls}` : ''}">
                <span class="stat-value"${id ? ` id="${id}"` : ''}>${value}</span>
                <span class="stat-label">${label}</span>
            </div>`;
        const startedAt = this.state.startedAt || (r.started_at ? new Date(r.started_at) : null);
        const elapsed = startedAt ? stat(this.formatDuration(Date.now() - startedAt.getTime()), 'elapsed', 'summary-duration') : '';
        const refs = bf.enabled
            ? stat(bf.references && bf.references.dark && bf.references.flat ? '✓' : '✕', 'dark/flat', null, bf.references && bf.references.dark ? 'is-ok' : 'is-missing')
            : '';
        if (kind === 'none') { statsEl.innerHTML = ''; return; }
        if (kind === 'brightfield') {
            const live = this.runIsLive();
            statsEl.innerHTML = [
                stat(live ? (bf.frames ?? this._bfFrames.length) : this._bfFrames.length, 'frames'),
                bf.every_seconds ? stat(`every ${this.fmtEvery(bf.every_seconds)}`, 'cadence') : '',
                live ? stat(this.getOverviewCountdown(), 'next frame', 'summary-next-countdown', 'is-live') : '',
                live ? elapsed : '',
                this._bfFrames.some(f => f.correctable) || (bf.references && bf.references.dark)
                    ? stat('✓', 'dark/flat', null, 'is-ok')
                    : stat('✕', 'dark/flat', null, 'is-missing'),
            ].join('');
            return;
        }
        const going = embryos.filter(e => !e.isComplete).length;
        const done = embryos.filter(e => e.isComplete).length;
        statsEl.innerHTML = [
            stat(embryos.length, `embryo${embryos.length !== 1 ? 's' : ''}`),
            going ? stat(going, 'going') : '',
            done ? stat(done, 'done') : '',
            // Volumes taken, not `current_round`: the orchestrator starts that
            // counter at -1 and bumps it once per embryo volume, so it read
            // "-1 round" before the first volume and acquisitions-minus-one after.
            stat(this.state.totalTimepoints, 'volumes'),
            going ? stat(this.getNextCountdown(), 'next volume', 'summary-next-countdown', 'is-live') : '',
            kind === 'mixed' ? stat(bf.frames ?? this._bfFrames.length, 'overview frames') : '',
            kind === 'mixed' ? stat(this.getOverviewCountdown(), 'next frame', 'summary-next-overview') : '',
            elapsed,
            refs,
        ].join('');
    },

    fmtEvery(sec) {
        const s = Number(sec);
        if (!Number.isFinite(s) || s <= 0) return '';
        if (s < 60) return `${s} s`;
        if (s < 3600) return `${Math.round(s / 60)} min`;
        return `${(s / 3600).toFixed(s % 3600 ? 1 : 0)} h`;
    },

    getOverviewCountdown() {
        const bf = (this.run && this.run.bf) || {};
        let secs = bf.seconds_until_next;
        if (bf.next_due_at) secs = Math.max(0, (new Date(bf.next_due_at).getTime() - Date.now()) / 1000);
        if (!Number.isFinite(Number(secs))) return '—';
        return this.formatCountdown(Math.floor(Number(secs)));
    },

    getNextCountdown() {
        const embryos = Object.values(this.state.embryos);
        const activeEmbryos = embryos.filter(e => !e.isComplete);
        if (activeEmbryos.length === 0) return '—';

        let minSeconds = Infinity;
        activeEmbryos.forEach(embryo => {
            if (embryo.lastAcquired) {
                const elapsed = (Date.now() - new Date(embryo.lastAcquired).getTime()) / 1000;
                const remaining = Math.max(0, embryo.intervalSeconds - elapsed);
                minSeconds = Math.min(minSeconds, remaining);
            } else if (embryo.intervalSeconds) {
                minSeconds = Math.min(minSeconds, embryo.intervalSeconds);
            }
        });

        if (minSeconds === Infinity) return '—';
        return this.formatCountdown(Math.floor(minSeconds));
    },

    updateSummary() {
        // Quick targeted update for duration and countdown only.
        // renderSummary() is intentionally NOT called here — it rebuilds the
        // entire header-stats innerHTML and would overwrite these same elements.
        // renderSummary() is called on full re-renders via render().
        const durationEl = document.getElementById('summary-duration');
        if (durationEl && this.state.startedAt) {
            durationEl.textContent = this.formatDuration(Date.now() - this.state.startedAt.getTime());
        }
        const countdownEl = document.getElementById('summary-next-countdown');
        if (countdownEl) {
            countdownEl.textContent = this.runKind() === 'brightfield' ? this.getOverviewCountdown() : this.getNextCountdown();
        }
        const overviewEl = document.getElementById('summary-next-overview');
        if (overviewEl) overviewEl.textContent = this.getOverviewCountdown();
    },

    renderEmbryoCards() {
        this._countdownCache = null;
        const container = document.getElementById('embryo-cards');
        if (!container) return;
        const embryos = Object.values(this.state.embryos);
        if (embryos.length === 0) {
            const kind = this.runKind();
            container.innerHTML = kind === 'brightfield'
                ? '<div class="tile-empty">Overview only. Embryos appear when a volume arrives.</div>'
                : kind === 'none' ? '<div class="tile-empty">No embryos.</div>'
                : '<div class="tile-empty">No embryos registered.</div>';
            return;
        }
        embryos.sort((a, b) => {
            if (a.isComplete !== b.isComplete) return a.isComplete ? 1 : -1;
            return a.embryoId.localeCompare(b.embryoId);
        });
        container.innerHTML = embryos.map(embryo => this.renderEmbryoCard(embryo)).join('');
        container.querySelectorAll('.embryo-tile').forEach(tile => {
            tile.addEventListener('click', () => this.selectEmbryo(tile.dataset.embryoId));
        });
        this._wireTileScrub(container);
    },

    // One tile per embryo: status shape, a thumbnail that scrubs through its
    // timepoints, the stage history as a bar on the ordinal ramp, the current
    // stage with its swatch, and one live line. No emoji: a pretzel is not
    // visibly later than a comma, and the glyphs differ by OS.
    renderEmbryoCard(embryo) {
        const status = embryo.isComplete ? 'complete' :
                       embryo.lastError ? 'error' :
                       this.state.status === 'PAUSED' ? 'paused' : 'running';
        const isSelected = this.selectedEmbryoId === embryo.embryoId;
        const reasoning = [...(this.detectionReasoning[embryo.embryoId] || [])]
            .filter(r => r && r.timepoint != null)
            .sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const latest = reasoning.length ? reasoning[reasoning.length - 1] : null;
        // The bar and the stage line are the stage question's. A row from
        // before readings had names is a stage if perception's.
        const staged = reasoning.filter(r => r.question ? r.question === 'stage'
            : (r._pending || r.detector_name === '_pending' || r.detector_name === 'perception'));
        const lines = this.tileAnswers(embryo);
        const readFor = (this._readFor[embryo.embryoId] || {}).questions;
        const showStage = staged.some(r => r.stage) || !!embryo.current_stage
            || (readFor ? readFor.some(q => q.name === 'stage') : !lines.length);
        const stage = (staged.length && staged[staged.length - 1].stage) || embryo.current_stage || null;
        const stageName = stage ? this.formatStageName(stage) : 'no call yet';
        const says = showStage ? stageName : lines.map(l => l.text).join(' · ');
        const color = (typeof stageColor === 'function') ? stageColor(stage) : '#8b949e';
        const shortLabel = embryo.embryoId.replace(/embryo_?/i, 'E');
        const tp = Number(embryo.timepoints) || (latest ? latest.timepoint : 0) || 0;
        const sid = this.currentSessionId;
        const thumb = sid && tp > 0 ? `/api/sessions/${encodeURIComponent(sid)}/projection?embryo=${encodeURIComponent(embryo.embryoId)}&t=${tp}${this.sideQ()}` : null;
        if (thumb) this.lookForSideB(embryo.embryoId, tp);
        // The tile shows the counts (gently.core.u16), drawn by the viewer at the
        // size a tile has; the JPEG is the fallback, mounted in _wireTileScrub.
        const thumbU16 = thumb ? `/api/sessions/${encodeURIComponent(sid)}/embryos/${encodeURIComponent(embryo.embryoId)}/volumes/${tp}/projection.u16?max=256${this.sideQ()}` : null;
        const bar = !showStage ? '' : staged.length
            ? `<span class="stage-bar" aria-hidden="true">${staged.map(r => `<span style="background:${(typeof stageColor === 'function') ? stageColor(r.stage) : '#8b949e'}" title="t${r.timepoint} · ${this.escapeHtml(this.formatStageName(r.stage || ''))}"></span>`).join('')}</span>`
            : '<span class="stage-bar is-empty" aria-hidden="true"><span></span></span>';
        const live = embryo.isComplete
            ? `done${embryo.completionReason ? ` · ${this.escapeHtml(String(embryo.completionReason).split(/[.;(]/)[0].trim().toLowerCase())}` : ''}`
            : embryo.lastError ? `error · ${this.escapeHtml(String(embryo.lastError).slice(0, 40))}`
            : this.state.status === 'PAUSED' ? 'paused'
            : !this.runIsLive() ? (tp ? `last t${tp}` : 'no volume yet')
            : `next in <span class="tile-countdown" data-embryo-id="${embryo.embryoId}">${this.getEmbryoCountdown(embryo)}</span>`;
        return `
            <button type="button" class="embryo-tile ${status}${isSelected ? ' is-selected' : ''}"
                    data-embryo-id="${embryo.embryoId}" aria-pressed="${isSelected ? 'true' : 'false'}"
                    title="${this.escapeHtml(embryo.embryoId)} · ${this.escapeHtml(says)} · ${tp} timepoint${tp !== 1 ? 's' : ''}">
                <span class="tile-head"><span class="tile-dot ${status}" aria-hidden="true"></span><span class="tile-id">${shortLabel}</span>${embryo.nickname ? `<span class="tile-nick">${this.escapeHtml(embryo.nickname)}</span>` : ''}</span>
                <span class="tile-thumb" data-embryo="${embryo.embryoId}" data-tp="${tp}">
                    ${thumb ? `<span class="tile-pix" data-u16="${thumbU16}" data-jpg="${thumb}" data-alt="${this.escapeHtml(shortLabel)}, timepoint ${tp}"></span><span class="tile-thumb-cap">t${tp}</span>` : `<span class="tile-thumb-empty">${tp ? `t${tp}` : 'no volume yet'}</span>`}
                </span>
                ${bar}
                ${showStage ? `<span class="tile-stage"><i class="tile-swatch" style="background:${color}" aria-hidden="true"></i>${this.escapeHtml(stageName)}</span>` : ''}
                <span class="tile-live">${live}</span>
                ${lines.length ? `<span class="tile-answers">${lines.map(l => `<span class="tile-answer${l.paused ? ' is-paused' : ''}" data-q="${this.escapeHtml(l.name)}" title="${this.escapeHtml(l.title)}">${this.escapeHtml(l.text)}</span>`).join('')}</span>` : ''}
            </button>
        `;
    },

    // The embryo's other standing questions, a line each: `label: answer ×N`,
    // N being how many readings in a row gave that answer. What it is read for
    // comes with the embryo list (EMBRYOS_UPDATE); the answers come a reading
    // at a time (DETECTOR_EVALUATED), from the server's replay for a page
    // opened mid-run, and with the embryo list. The newest of them is shown.
    _readFor: {},

    // Only the stage question's answer is a stage. A detector's word rides the
    // same field of a row, and is an answer to its own question.
    stageOf(r) {
        if (!r || !r.stage) return null;
        return (r.question ? r.question === 'stage' : r.detector_name === 'perception') ? r.stage : null;
    },

    // A row's answer in words: a stage the way stages are written, any other
    // question's answer labelled with its question.
    rowSays(embryoId, r) {
        if (!r || !r.stage) return '';
        if (this.stageOf(r)) return this.formatStageName(r.stage);
        const q = ((this._readFor[embryoId] || {}).questions || []).find(x => x.name === r.question);
        const label = (q && q.label) || String(r.question || r.detector_name || '').replace(/_/g, ' ');
        return `${label}: ${String(r.stage).replace(/_/g, ' ')}`;
    },

    // A row's colour: the stage's ramp for a stage; any other question's
    // answer in the palette its strip uses (--q-1 to --q-6, review.css), in
    // the order of the question's fixed answers, or of first appearance.
    rowColor(embryoId, r) {
        if (!r || !r.stage) return '#8b949e';
        if (this.stageOf(r)) return stageColor(r.stage);
        const q = ((this._readFor[embryoId] || {}).questions || []).find(x => x.name === r.question);
        const seen = (this.detectionReasoning[embryoId] || [])
            .filter(x => x.stage && x.question === r.question && x.detector_name === r.detector_name)
            .sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0)).map(x => x.stage);
        const order = [...new Set([...((q && q.choices) || []), ...seen])];
        return order.length > 6 ? 'var(--q-plain)' : `var(--q-${order.indexOf(r.stage) + 1})`;
    },

    // What a view with room for one thing says of an embryo: its stage when
    // the stage question has an answer, otherwise its first answer, labelled.
    glance(embryo) {
        const rows = (this.detectionReasoning[embryo.embryoId] || []).filter(r => this.stageOf(r))
            .sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const stage = (rows.length && rows[rows.length - 1].stage) || embryo.current_stage || null;
        if (stage) return { stage, text: this.formatStageName(stage) };
        const line = this.tileAnswers(embryo)[0];
        return { stage: null, text: line ? line.text : '—' };
    },

    // The selected embryo's readings, in its panel: what it is read for and
    // what was asked of it once, at the depths the session's card has
    // (readings.js). Read again, a moment after, whenever a reading lands or
    // what it is read for changes; what is open stays open.
    loadReadings() {
        clearTimeout(this._readingsTimer);
        this._readingsTimer = setTimeout(async () => {
            const eid = this.selectedEmbryoId, sid = this.currentSessionId;
            const at = () => { const b = document.getElementById('embryo-readings'); return b && b.dataset.embryo === eid ? b : null; };
            if (!eid || !sid || !at() || typeof Readings === 'undefined') return;
            let got;
            try {
                const r = await fetch(`/api/sessions/${encodeURIComponent(sid)}/embryos/${encodeURIComponent(eid)}/readings`);
                if (!r.ok) throw new Error(`HTTP ${r.status}`);
                got = await r.json();
            } catch (err) {
                const box = at();
                if (box && !box.children.length) box.innerHTML = `<div class="q-none">What it is read for could not be read (${this.escapeHtml(err.message)}).</div>`;
                return;
            }
            const box = at();
            if (!box) return;
            // The live list knows a pause the moment it happens.
            const live = (this._readFor[eid] || {}).questions || [];
            (got.questions || []).forEach(q => { q.paused = q.paused || (live.find(x => x.name === q.name) || {}).paused; });
            const was = Readings.opened(box);
            const asked = got.investigations || [];
            box.innerHTML = `
                <h3 class="embryo-readings-title">Read for</h3>
                ${Readings.strips(got, got.stage_ontology)}
                ${asked.length ? `<h3 class="embryo-readings-title">Asked once</h3><div class="asked">${Readings.asked(asked)}</div>` : ''}`;
            Readings.reopen(box, was);
        }, 300);
    },

    tileAnswers(embryo) {
        const held = this._readFor[embryo.embryoId] || {};
        const answers = { ...(held.answers || {}) };
        for (const [q, a] of Object.entries(embryo.answers || {})) {
            if (!answers[q] || (a.timepoint ?? 0) >= (answers[q].timepoint ?? 0)) answers[q] = a;
        }
        const qs = held.questions;
        // A question the embryo no longer carries has no line.
        const names = (qs ? qs.map(q => q.name) : Object.keys(answers)).filter(n => n !== 'stage');
        return names.map(name => {
            const q = (qs || []).find(x => x.name === name) || {};
            const a = answers[name];
            const label = q.label || name.replace(/_/g, ' ');
            const said = a && a.answer != null ? `${String(a.answer).replace(/_/g, ' ')}${a.stable_for ? ` ×${a.stable_for}` : ''}` : 'no answer yet';
            const paused = q.paused ? ` · paused (${q.paused})` : '';
            return {
                name, paused: !!q.paused,
                // A question in words ends in its own mark.
                text: `${label}${/[?!]$/.test(label) ? '' : ':'} ${said}${paused}`,
                title: `${q.asked || q.description || label}${a && a.timepoint != null ? ` · read at t${a.timepoint}` : ''}${q.every > 1 ? ` · every ${q.every} timepoints` : ''}${paused}`,
            };
        });
    },

    getEmbryoCountdown(embryo) {
        if (!embryo || embryo.isComplete) return '—';
        let remaining = null;
        if (embryo.lastAcquired && embryo.intervalSeconds) {
            const elapsed = (Date.now() - new Date(embryo.lastAcquired).getTime()) / 1000;
            remaining = Math.max(0, embryo.intervalSeconds - elapsed);
        } else if (embryo.intervalSeconds) remaining = embryo.intervalSeconds;
        return remaining == null ? '—' : this.formatCountdown(Math.floor(remaining));
    },

    // Each tile's picture is the counts, drawn by the viewer; the JPEG if they
    // cannot be had. Moving across a tile walks its timepoints; leaving snaps
    // back. The range the viewer set on the latest frame holds while scrubbing.
    _wireTileScrub(container) {
        const sid = this.currentSessionId;
        if (!sid) return;
        container.querySelectorAll('.tile-thumb[data-tp]').forEach(el => {
            const n = Number(el.dataset.tp) || 0;
            const eid = el.dataset.embryo;
            const cap = el.querySelector('.tile-thumb-cap');
            const jpg = t => `/api/sessions/${encodeURIComponent(sid)}/projection?embryo=${encodeURIComponent(eid)}&t=${t}${this.sideQ()}`;
            const host = el.querySelector('.tile-pix');
            let view = null;
            if (host) {
                if (typeof U16View !== 'undefined') view = U16View.tile(host, host.dataset.u16, host.dataset.jpg, host.dataset.alt);
                else host.replaceWith(Object.assign(document.createElement('img'), { src: host.dataset.jpg, alt: host.dataset.alt, loading: 'lazy' }));
            }
            if (n < 2) return;
            let shown = n;
            const show = t => {
                if (t === shown) return;
                shown = t;
                if (cap) cap.textContent = `t${t}`;
                if (view && view.host.isConnected) {
                    const keep = view.data ? [view.lo, view.hi, view.gamma] : null;
                    view.load(host.dataset.u16.replace(/\/volumes\/\d+\//, `/volumes/${t}/`)).then(m => { if (m && keep) view.setRange(keep[0], keep[1], keep[2]); }).catch(() => {});
                    return;
                }
                const img = el.querySelector('img');
                if (img) img.src = jpg(t);
            };
            el.addEventListener('mousemove', ev => {
                const r = el.getBoundingClientRect();
                const t = Math.min(n, Math.max(1, 1 + Math.floor(((ev.clientX - r.left) / r.width) * n)));
                show(t);
            });
            el.addEventListener('mouseleave', () => show(n));
        });
    },

    // Legacy full embryo card (keeping for reference, not used)
    // Python says "1.5fold" and "1_5_fold" both; every map here is keyed the
    // one way stage-colors.js spells it.
    _sk(stage) { return (typeof stageKey === 'function') ? stageKey(stage) : String(stage || '').toLowerCase(); },

    getStageIcon(stage) {
        const icons = {
            'early': '🥚',
            'bean': '🌱',  // seedling - more compatible than bean emoji
            'comma': '🌙',
            '1.5fold': '🔄',
            '2fold': '🔁',
            '3fold': '🔃',
            'pretzel': '🥨',
            'hatching': '🐣',
            'hatched': '🐛',
            'arrested': '⏸️',
            'no_object': '⬜',
        };
        return icons[this._sk(stage).replace('1_5_fold', '1.5fold').replace('2_fold', '2fold').replace('3_fold', '3fold')] || '○';
    },

    // Format stage name for display
    formatStageName(stage) {
        if (!stage) return 'Unknown';
        const names = {
            'early': 'Early',
            'bean': 'Bean',
            'comma': 'Comma',
            '1.5fold': '1.5-Fold',
            '2fold': '2-Fold',
            '3fold': '3-Fold',
            'pretzel': 'Pretzel',
            'hatching': 'Hatching',
            'hatched': 'Hatched',
            'arrested': 'Arrested',
            'no_object': 'Empty',
            // a reporter's reading, filed as a stage-shaped word
            'no_signal': 'No signal',
            'weak_signal': 'Weak signal',
            'lit_up': 'Lit up',
            'lit_up_saturating': 'Saturating',
            'uncertain': 'Uncertain',
        };
        return names[this._sk(stage).replace('1_5_fold', '1.5fold').replace('2_fold', '2fold').replace('3_fold', '3fold')] || String(stage).replace(/_/g, ' ');
    },

    // Render verification status for embryo card
    selectEmbryo(embryoId) {
        // Clear per-embryo UI state when switching embryos
        const isNewEmbryo = this.selectedEmbryoId !== embryoId;
        if (isNewEmbryo) {
            this.expandedImages = {};
            this.expandedRangeItems = {};
            // Clear detail panel state to prevent stale embryoId in timepoint links
            this.currentDetailItem = null;
            this.detailPanelVisible = false;
            // another embryo's series: its newest frame, following
            if (this._embryoStage) this._embryoStage.reset();
        }

        this._setSelectedEmbryo(embryoId);

        // Update card selection styles
        document.querySelectorAll('.embryo-tile').forEach(card => {
            const on = card.dataset.embryoId === embryoId;
            card.classList.toggle('is-selected', on);
            card.setAttribute('aria-pressed', on ? 'true' : 'false');
        });

        // Render reasoning panel
        this.renderReasoningPanel();

        // Auto-open latest evaluation's detail for this embryo
        if (isNewEmbryo) {
            this.openLatestDetail();
        }
    },

    // Open detail panel for the latest evaluation of the selected embryo
    openLatestDetail() {
        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        if (reasoning.length > 0) {
            // Sort by timepoint descending to find latest
            const sorted = [...reasoning].sort((a, b) => (b.timepoint ?? 0) - (a.timepoint ?? 0));
            const latest = sorted[0];
            this.openDetailPanel(latest.detector_name, latest.timepoint);
        }
    },

    renderReasoningPanel() {
        const panel = document.getElementById('reasoning-panel');
        if (!panel) return;

        // Show loading state until we've reconciled with server (prevents stale cached data)
        if (!this.hasReconciledWithServer) {
            panel.innerHTML = `
                <div class="reasoning-empty">
                    <div class="reasoning-empty-text">Connecting to the server.</div>
                </div>
            `;
            return;
        }

        // If no embryo selected or no embryos at all
        if (!this.selectedEmbryoId || !this.state.embryos[this.selectedEmbryoId]) {
            // Show contextual empty state
            const hasEmbryos = Object.keys(this.state.embryos).length > 0;
            if (hasEmbryos) {
                panel.innerHTML = `
                    <div class="reasoning-empty">
                        <div class="reasoning-empty-text">Select an embryo. Its stage calls appear here.</div>
                    </div>
                `;
            } else {
                panel.innerHTML = this.renderSmartEmptyState('no-embryos');
            }
            return;
        }

        const embryo = this.state.embryos[this.selectedEmbryoId];
        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];

        // Calculate statistics
        const totalEvaluations = reasoning.length;
        const positiveDetections = reasoning.filter(r => r.detected);
        // Check if this is perception data (has stage field)
        const isPerceptionData = reasoning.some(r => this.stageOf(r));
        const says = this.glance(embryo);

        // Get stage progression for perception data
        let stageTransitions = [];
        let currentStage = null;
        if (isPerceptionData) {
            const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
            sorted.filter(r => this.stageOf(r)).forEach(r => {
                if (r.stage !== currentStage) {
                    stageTransitions.push({
                        stage: r.stage,
                        timepoint: r.timepoint,
                        detector_name: r.detector_name || 'perception'
                    });
                    currentStage = r.stage;
                }
            });
            // Get latest stage
            currentStage = says.stage;
        }

        // Embryo info header
        const statusIcon = embryo.isComplete ? '&#x2714;' :
                          embryo.lastError ? '&#x2718;' : '&#x25CF;';
        const statusClass = embryo.isComplete ? 'complete' :
                           embryo.lastError ? 'error' : 'running';

        // Build quick jump badges (stage transitions for perception, positive detections for legacy)
        let quickJumpsHtml;
        const sw = stage => `<i class="tile-swatch" style="background:${(typeof stageColor === 'function') ? stageColor(stage) : '#8b949e'}" aria-hidden="true"></i>`;
        if (isPerceptionData && stageTransitions.length > 0) {
            quickJumpsHtml = stageTransitions.map(t => `
                <button type="button" class="quick-jump-badge stage-jump" onclick="EmbryosManager.scrollToDetection(${t.timepoint}, '${t.detector_name}')" title="First ${this.escapeHtml(this.formatStageName(t.stage).toLowerCase())} call">
                    ${sw(t.stage)} ${this.escapeHtml(this.formatStageName(t.stage))} <span class="quick-jump-t">t${t.timepoint}</span>
                </button>
            `).join('');
        } else if (positiveDetections.length > 0) {
            quickJumpsHtml = positiveDetections.map(d => `
                <button type="button" class="quick-jump-badge" onclick="EmbryosManager.scrollToDetection(${d.timepoint}, '${d.detector_name}')" title="Detection">
                    ${this.escapeHtml(this.formatDetectorName(d.detector_name))} <span class="quick-jump-t">t${d.timepoint}</span>
                </button>
            `).join('');
        } else {
            quickJumpsHtml = '';
        }

        // Build empty state if no evaluations
        const emptyStateHtml = totalEvaluations === 0 ? `
            <div class="no-detections">
                <div class="no-detections-text">No stage calls yet for ${this.escapeHtml(embryo.embryoId.replace(/embryo_?/i, 'E'))}.</div>
                <div class="no-detections-hint">The first comes after its first volume.</div>
            </div>
        ` : `
            <div class="eval-hint">
                <span>Select a timepoint to read its analysis.</span>
            </div>
        `;

        // Merged compact info bar: embryo name + stage + stats + quick-jumps
        // One sentence: who, what stage since when, how many timepoints.
        const since = isPerceptionData && currentStage && stageTransitions.length
            ? stageTransitions[stageTransitions.length - 1].timepoint : null;
        const sentence = isPerceptionData && currentStage
            ? `${sw(currentStage)} ${this.escapeHtml(this.formatStageName(currentStage))}${since != null ? ` since t${since}` : ''} · ${embryo.timepoints} timepoint${embryo.timepoints !== 1 ? 's' : ''}`
            : `${says.stage || says.text === '—' ? `${positiveDetections.length} detection${positiveDetections.length !== 1 ? 's' : ''}` : this.escapeHtml(says.text)} · ${embryo.timepoints} timepoint${embryo.timepoints !== 1 ? 's' : ''}`;
        void statusIcon;

        // The embryo's stage survives a re-render: its image, its playback and
        // the keys stay where they are while the calls around it refresh.
        const kept = panel.querySelector('#embryo-stage');
        const keepStage = kept && kept.dataset.embryo === embryo.embryoId ? kept : null;
        // So do its readings: they are redrawn when one lands, not with every call.
        const had = panel.querySelector('#embryo-readings');
        const keepReadings = had && had.dataset.embryo === embryo.embryoId ? had : null;
        panel.innerHTML = `
            <div class="reasoning-header">
                <div class="reasoning-embryo-info">
                    <span class="tile-dot ${statusClass}" aria-hidden="true"></span>
                    <span class="reasoning-embryo-name">${this.escapeHtml(embryo.embryoId.replace(/embryo_?/i, 'E'))}</span>
                    <span class="reasoning-sentence">${sentence}</span>
                    ${typeof Reveal !== 'undefined' ? Reveal.button(
                        { what: 'embryo', embryo_id: embryo.embryoId }, 'show',
                        { label: 'Folder', title: 'Open this embryo’s folder: volumes, projections, calibration' }) : ''}
                </div>
                <div class="detection-quick-jumps" style="display:flex;gap:0.35rem;flex-wrap:nowrap;overflow-x:auto;">
                    ${quickJumpsHtml}
                </div>
            </div>
            <div class="embryo-stage" id="embryo-stage" data-embryo="${this.escapeHtml(embryo.embryoId)}"></div>
            ${this.renderTimelineSparkline(reasoning, embryo.timepoints)}
            <section class="embryo-readings" id="embryo-readings" aria-label="What perception answered about this embryo" data-embryo="${this.escapeHtml(embryo.embryoId)}"></section>
            <div class="inline-detail-container" id="inline-detail-container"></div>
        `;
        if (keepReadings) panel.querySelector('#embryo-readings').replaceWith(keepReadings);
        else this.loadReadings();
        if (typeof Readings !== 'undefined') Readings.wire(panel, this.currentSessionId);
        if (keepStage) panel.querySelector('#embryo-stage').replaceWith(keepStage);
        this._mountEmbryoStage(embryo.embryoId, !keepStage);

        // Re-render current detail if one was open
        if (this.currentDetailItem) {
            this.renderInlineDetail(this.currentDetailItem);
        }
    },

    // ── the embryo's stage: its projections, one large, with the timeline ──
    // "there is no nice timelapse viewing features that were there for the
    // brightfield images. the show latest feature etc. the player was rather
    // nice." The same stage the overview has, on the selected embryo: the
    // newest projection large, every timepoint a slot on the bar coloured by
    // its stage call, play, scrub, and following newest as the run goes.
    _embryoStage: null,
    _stageSyncing: false,

    /** The selected embryo's projections, oldest first, with what each was called. */
    _embryoFrames(embryoId) {
        const embryo = this.state.embryos[embryoId];
        const sid = this.currentSessionId;
        if (!embryo || !sid) return [];
        const calls = {};
        (this.detectionReasoning[embryoId] || []).forEach(r => {
            if (r && r.timepoint != null && (!calls[r.timepoint] || calls[r.timepoint]._pending)) calls[r.timepoint] = r;
        });
        const n = Math.max(Number(embryo.timepoints) || 0, ...Object.keys(calls).map(Number));
        const out = [];
        for (let t = 1; t <= n; t++) {
            const c = calls[t];
            out.push({
                url: `/api/sessions/${encodeURIComponent(sid)}/projection?embryo=${encodeURIComponent(embryoId)}&t=${t}${this.sideQ()}`,
                scalable: false,            // the projection route serves the JPEG as it is
                // the same picture in counts, for the stage (gently.core.u16)
                u16: `/api/sessions/${encodeURIComponent(sid)}/embryos/${encodeURIComponent(embryoId)}/volumes/${t}/projection.u16?side=${this.side}`,
                // and any one plane of the volume behind it
                slice: z => `/api/sessions/${encodeURIComponent(sid)}/embryos/${encodeURIComponent(embryoId)}/volumes/${t}/slice/${z}.u16?side=${this.side}`,
                frame: t,
                when: c && c.timestamp ? c.timestamp : null,
                stage: c && !c._pending ? c.stage : null,
                detector: c && !c._pending ? c.detector_name : null,
                caption: c && !c._pending ? this.rowSays(embryoId, c) : '',
                colour: c && !c._pending && c.stage ? this.rowColor(embryoId, c) : null,
            });
        }
        return out;
    },

    _mountEmbryoStage(embryoId, fresh) {
        if (typeof createOverviewStage === 'undefined') return;
        if (!document.getElementById('embryo-stage')) return;
        if (!this._embryoStage) this._embryoStage = createOverviewStage();
        if (fresh) this._embryoStage.reset();
        this._embryoStage.mount('embryo-stage', {
            frames: () => this._embryoFrames(embryoId),
            label: `${embryoId.replace(/embryo_?/i, 'E')} projections`,
            tools: { corrected: false, compare: true, references: false, reveal: false, fields: false },
            // The bar is a canvas: a palette colour is read off the page for it.
            color: f => {
                const v = /^var\((--[\w-]+)\)$/.exec(f.colour || '');
                return v ? getComputedStyle(document.documentElement).getPropertyValue(v[1]).trim() : f.colour;
            },
            meta: (f, i, all) => [
                `<span class="ov-now">${f.when ? `<b>${this.formatTime(f.when)}</b> · ` : ''}t<b>${f.frame}</b>/${all.length}</span>`,
                f.stage
                    ? `<span><i class="tile-swatch" style="background:${f.colour}" aria-hidden="true"></i> ${this.escapeHtml(f.caption)}</span>`
                    : '<span>no call yet</span>',
                f.detector && f.detector !== 'perception' ? `<span>${this.escapeHtml(this.formatDetectorName(f.detector))}</span>` : '',
            ].filter(Boolean).join(''),
            // The detail pane follows the stage once it rests; not every tick of playback.
            onFrame: (i, { playing }) => { if (!playing) this._syncDetailToFrame(i + 1); },
        });
        this._embryoStage.framesChanged();
    },

    /** Open the call for the timepoint the stage shows, if there is one. */
    _syncDetailToFrame(t) {
        if (this._stageSyncing) return;
        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        const item = reasoning.find(r => r.timepoint === t && !r._pending) || reasoning.find(r => r.timepoint === t);
        if (!item || (this.currentDetailItem && this.currentDetailItem.timepoint === t)) return;
        this._stageSyncing = true;
        try { this.openDetailPanel(item.detector_name, t, false); } finally { this._stageSyncing = false; }
    },

    // Render detections with range collapse for "not detected" sequences
    scrollToDetection(timepoint, detectorName) {
        this.openDetailPanel(detectorName, timepoint, true);
    },

    // Show detail for a compact row (legacy - redirects to openDetailPanel)
    openDetailPanel(detectorName, timepoint, userInitiated = false) {
        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        const item = reasoning.find(r =>
            r.detector_name === detectorName && r.timepoint === timepoint
        );

        if (!item) {
            console.warn(`Detail panel: item not found for ${detectorName} at T${timepoint}`);
            return;
        }

        this.currentDetailItem = item;
        this.detailPanelVisible = true;

        // Highlight the selected eval dot
        this.highlightEvalDot(timepoint, detectorName);

        this.renderInlineDetail(item, userInitiated);

        // A call the operator chose puts its frame on the stage.
        if (userInitiated && this._embryoStage && !this._stageSyncing) {
            this._stageSyncing = true;
            try { this._embryoStage.go(timepoint - 1, true); } finally { this._stageSyncing = false; }
        }
    },

    // Highlight the currently selected eval dot in the timeline
    highlightEvalDot(timepoint, detectorName) {
        // Remove highlight from all dots
        document.querySelectorAll('.eval-dot.active').forEach(dot => {
            dot.classList.remove('active');
        });

        // Add highlight to the selected dot
        const selectedDot = document.querySelector(
            `.eval-dot[data-timepoint="${timepoint}"][data-detector="${detectorName}"]`
        );
        if (selectedDot) {
            selectedDot.classList.add('active');
        }
    },

    // Render detail content inline in the reasoning panel
    // scrollToIt: if true, scroll the detail into view (user-initiated actions only)
    renderInlineDetail(item, scrollToIt = false) {
        const container = document.getElementById('inline-detail-container');
        if (!container) return;

        container.innerHTML = this.renderDetailPanel(item);
        container.classList.add('visible');

        // No auto-scroll here: .eval-dots-track wraps rather than scrolling and
        // every ancestor is a fixed-height overflow:hidden box, so the dot is
        // always in view. A scrollIntoView would only find a scrollable
        // ancestor further out and pan that instead.

        this.initChatPanel(container, this.selectedEmbryoId, item.timepoint);
    },

    // Render the detail panel content
    renderDetailPanel(item) {
        // Only use stored UIDs - don't guess with fallback patterns as they can match wrong datasets
        const imageUid = item.projection_uid || item.volume_uid || null;
        const reasoning = item.reasoning || 'No reasoning provided';

        // Linkify timepoints in reasoning
        const linkedReasoning = this.linkifyTimepoints(reasoning, this.selectedEmbryoId, {
            detectionPoint: item.detected ? item.timepoint : null,
            reasoningText: reasoning
        });

        // Two-stage detectors (dopaminergic_signal) ship a perceiver
        // description alongside the classifier reasoning. Render it as a
        // separate block above the classifier; relabel the classifier
        // block from "VLM Summary" to "Classifier" so the two-stage
        // architecture is visually explicit.
        const hasDescription = !!item.description;
        // Icon + label are wrapped in spans so CSS can flex-align them and
        // size the icon independently — emoji glyphs don't share text
        // baselines and look misaligned when interpolated as raw text.
        const perceiverDetailHtml = hasDescription
            ? `<div class="detail-perceiver">
                   <div class="reasoning-label perceiver-label"><span class="stage-icon" aria-hidden="true">&#x1F441;</span><span class="stage-text">Perceiver</span></div>
                   <div class="vlm-perceiver-text-detail">${this.escapeHtml(item.description)}</div>
               </div>`
            : '';
        const classifierLabel = hasDescription
            ? '<span class="stage-icon" aria-hidden="true">&#x2699;</span><span class="stage-text">Classifier</span>'
            : 'VLM Summary';
        // Pretty-printed JSON of the classifier output (only for the
        // two-stage path — single-call detectors don't carry these
        // structured fields). Newer dopaminergic_signal payloads nest the
        // fields under `findings`; older ones put them at the top level —
        // fall back to `findings` so the JSON view never silently drops
        // them when only one shape is present.
        const f = item.findings || {};
        const classifierJsonDetailHtml = hasDescription
            ? `<pre class="classifier-json"><code>${this.escapeHtml(JSON.stringify({
                   intensity_level: item.intensity_level ?? f.intensity_level ?? null,
                   structure_quality: item.structure_quality ?? f.structure_quality ?? null,
                   has_hatched: item.has_hatched ?? f.has_hatched ?? null,
                   reasoning: item.reasoning,
               }, null, 2))}</code></pre>`
            : '';

        // Build metadata for lightbox
        const lightboxMeta = {
            embryo_id: this.selectedEmbryoId,
            timepoint: item.timepoint,
            data_type: 'Volume Projection',
            shape: item.shape || ''
        };
        const metaJson = JSON.stringify(lightboxMeta).replace(/'/g, "\\'").replace(/"/g, '&quot;');

        // Build image HTML - will be loaded async if UID not available
        // Use openTimepointInLightbox for navigation through all timepoints
        const imageHtml = imageUid
            ? `<img src="/api/images/${imageUid}/png"
                    alt="T${item.timepoint}"
                    onclick="EmbryosManager.openTimepointInLightbox('${this.selectedEmbryoId}', ${item.timepoint})" />`
            : `<div class="detail-image-loading"
                    data-embryo="${this.selectedEmbryoId}"
                    data-timepoint="${item.timepoint}">Loading image...</div>`;

        // Fetch image async if no UID
        if (!imageUid) {
            this.fetchDetailImage(this.selectedEmbryoId, item.timepoint);
        }

        // Build Claude-detector findings block (test embryos / Phase 2).
        // Surfaces intensity_level + structure_quality + has_hatched so
        // the user can see what the per-volume Claude vision call
        // returned, separate from the perception-style "stage" semantics.
        let detectorFindingsHtml = '';
        const claudeIntensity = item.intensity_level || (item.findings && item.findings.intensity_level);
        const claudeStructure = item.structure_quality || (item.findings && item.findings.structure_quality);
        const claudeHatched = (item.has_hatched != null)
            ? item.has_hatched
            : (item.findings && item.findings.has_hatched);
        if (claudeIntensity || claudeStructure || claudeHatched !== undefined) {
            const intensityColors = {
                NONE: 'var(--text-muted)', WEAK: 'var(--accent)', MEDIUM: 'var(--accent-amber)',
                STRONG: 'var(--accent-orange)', SATURATING: 'var(--accent-red)',
            };
            const structureColors = {
                NONE: 'var(--text-muted)', PARTIAL: 'var(--accent-amber)', GOOD: 'var(--accent-green)',
            };
            const chip = (c, text) => `<span class="finding-chip" style="background:color-mix(in srgb, ${c} 15%, transparent);color:${c};border:1px solid ${c}">${text}</span>`;
            const intensityChip = claudeIntensity ? chip(intensityColors[claudeIntensity] || 'var(--text-muted)', `intensity: ${claudeIntensity}`) : '';
            const structureChip = claudeStructure ? chip(structureColors[claudeStructure] || 'var(--text-muted)', `structure: ${claudeStructure}`) : '';
            const hatchedChip = claudeHatched ? chip(stageColor('hatched'), 'hatched') : '';
            detectorFindingsHtml = `
                <div class="detail-claude-findings">
                    <div class="reasoning-label">Claude detector — ${this.escapeHtml(item.detector_name || 'unknown')}</div>
                    <div class="findings-row">${intensityChip}${structureChip}${hatchedChip}</div>
                </div>
            `;
        }

        // Build observed features section if available
        let observedFeaturesHtml = '';
        if (item.observed_features) {
            const f = item.observed_features;
            observedFeaturesHtml = `
                <div class="detail-observed-features">
                    <div class="reasoning-label">Observed Features</div>
                    <div class="features-grid">
                        ${f.shape ? `<span class="feature-item"><span class="feature-label">Shape:</span> ${this.escapeHtml(f.shape)}</span>` : ''}
                        ${f.curvature ? `<span class="feature-item"><span class="feature-label">Curvature:</span> ${this.escapeHtml(f.curvature)}</span>` : ''}
                        ${f.shell_status ? `<span class="feature-item"><span class="feature-label">Shell:</span> ${this.escapeHtml(f.shell_status)}</span>` : ''}
                        ${f.body_segments ? `<span class="feature-item"><span class="feature-label">Segments:</span> ${this.escapeHtml(f.body_segments)}</span>` : ''}
                        ${f.emergence ? `<span class="feature-item"><span class="feature-label">Emergence:</span> ${this.escapeHtml(f.emergence)}</span>` : ''}
                    </div>
                </div>
            `;
        }

        // Build contrastive reasoning section if available
        let contrastiveHtml = '';
        if (item.contrastive_reasoning) {
            const c = item.contrastive_reasoning;
            contrastiveHtml = `
                <div class="detail-contrastive">
                    <div class="reasoning-label">Contrastive Reasoning</div>
                    <div class="contrastive-grid">
                        ${c.why_not_previous ? `<div class="contrastive-item"><span class="contrastive-label">Not previous stage:</span> ${this.escapeHtml(c.why_not_previous)}</div>` : ''}
                        ${c.why_not_next ? `<div class="contrastive-item"><span class="contrastive-label">Not next stage:</span> ${this.escapeHtml(c.why_not_next)}</div>` : ''}
                    </div>
                </div>
            `;
        }

        // Build transitional indicator if applicable
        let transitionalHtml = '';
        if (item.is_transitional && item.transition_between) {
            const stages = item.transition_between.map(s => this.formatStageName(s)).join(' → ');
            transitionalHtml = `
                <div class="detail-transitional">
                    <span class="transitional-badge">TRANSITIONAL</span>
                    <span class="transitional-stages">${stages}</span>
                </div>
            `;
        }

        // Build reasoning trace section if available (interleaved reasoning with tool calls)
        let reasoningTraceHtml = '';
        if (item.reasoning_trace && item.reasoning_trace.steps && item.reasoning_trace.steps.length > 0) {
            const steps = item.reasoning_trace.steps;
            const toolCalls = item.reasoning_trace.total_tool_calls || 0;

            let stepsHtml = steps.map(step => {
                // Add arrest-warning class if content mentions arrest
                const hasArrestWarning = step.content && step.content.includes('ARREST WARNING');
                const stepClass = `trace-step trace-${step.step_type}${hasArrestWarning ? ' arrest-warning' : ''}`;
                let icon = '';
                let label = '';

                switch (step.step_type) {
                    case 'temporal_context':
                        icon = '⏱';
                        label = 'Temporal';
                        break;
                    case 'initial_analysis':
                        icon = '🔍';
                        label = 'Analysis';
                        break;
                    case 'tool_call':
                        icon = '🔧';
                        if (step.tool_name === 'view_previous_timepoint') {
                            label = `View T-${step.tool_input?.offset || '?'}`;
                        } else if (step.tool_name === 'view_embryo') {
                            const rx = step.tool_input?.rotation_x || 0;
                            const ry = step.tool_input?.rotation_y || 0;
                            label = `View 3D (${rx}°, ${ry}°)`;
                        } else if (step.tool_name === 'request_verification') {
                            const numComparisons = step.tool_input?.comparisons?.length || 0;
                            label = `Verify (${numComparisons} comparisons)`;
                        } else if (step.tool_name === 'get_reference') {
                            label = `Get ${step.tool_input?.stage || '?'} ref`;
                        } else {
                            label = step.tool_name || 'Tool call';
                        }
                        break;
                    case 'tool_result':
                        icon = '📷';
                        label = step.tool_result_summary || 'Result';
                        break;
                    case 'final_decision':
                        icon = '✓';
                        label = 'Decision';
                        break;
                    case 'verification_requested':
                        icon = '🔀';
                        label = 'Verification';
                        break;
                    case 'verification_subagent':
                        icon = '🤖';
                        label = step.tool_result_summary || 'Subagent';
                        break;
                    case 'verification_result':
                        icon = '📊';
                        label = 'Aggregation';
                        break;
                    default:
                        icon = '•';
                        label = step.step_type;
                }

                // Show preview with expand option for long content
                const fullContent = step.content || '';
                const isLong = fullContent.length > 200;
                const previewContent = isLong ? fullContent.substring(0, 200) + '...' : fullContent;
                const contentId = `trace-content-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;

                // Use markdown rendering for analysis and decision steps
                const useMarkdown = step.step_type === 'final_decision' || step.step_type === 'initial_analysis';
                const renderFn = useMarkdown ? this.renderMarkdown.bind(this) : this.escapeHtml.bind(this);

                return `
                    <div class="${stepClass}">
                        <span class="trace-icon">${icon}</span>
                        <span class="trace-label">${label}</span>
                        ${fullContent ? `
                            <div class="trace-content ${isLong ? 'expandable' : ''} ${useMarkdown ? 'markdown' : ''}" id="${contentId}">
                                <div class="trace-content-preview">${useMarkdown ? renderFn(previewContent) : this.escapeHtml(previewContent)}</div>
                                ${isLong ? `
                                    <div class="trace-content-full" style="display: none;">${renderFn(fullContent)}</div>
                                    <button class="trace-expand-btn" onclick="EmbryosManager.toggleTraceContent('${contentId}')">Show more</button>
                                ` : ''}
                            </div>
                        ` : ''}
                    </div>
                `;
            }).join('');

            reasoningTraceHtml = `
                <div class="detail-reasoning-trace">
                    <div class="reasoning-label">
                        Reasoning Trace
                        ${toolCalls > 0 ? `<span class="trace-tool-count">${toolCalls} tool call${toolCalls > 1 ? 's' : ''}</span>` : ''}
                    </div>
                    <div class="trace-steps">
                        ${stepsHtml}
                    </div>
                </div>
            `;
        }


        return `
            <div class="detail-panel-header">
                <span class="detail-title">T${item.timepoint} - ${this.formatDetectorName(item.detector_name)}</span>
                <button class="view-projections-btn header-projections-btn"
                        onclick="ProjectionViewer.open('${this.selectedEmbryoId}', ${item.timepoint})"
                        data-tooltip="View all projection types from the 3D volume">
                    Projections
                </button>
                ${typeof Reveal !== 'undefined' ? Reveal.button(
                    { what: 'timepoint', embryo_id: this.selectedEmbryoId, timepoint: item.timepoint }, 'show',
                    { label: 'Show file', title: 'Show this timepoint’s volume in its folder' })
                    + Reveal.button(
                        { what: 'timepoint', embryo_id: this.selectedEmbryoId, timepoint: item.timepoint }, 'fiji',
                        { label: 'Open in Fiji', title: 'Open this timepoint’s volume in Fiji' }) : ''}
                <button class="detail-close" onclick="EmbryosManager.closeDetailPanel()">&times;</button>
            </div>
            <div class="detail-split">
                <div class="detail-split-left">
                    <div class="detail-image-container">
                        ${imageHtml}
                    </div>
                    <div class="detail-verdict ${item.detected ? 'detected' : ''}">
                        <span class="verdict-stage"${item.stage && !this.stageOf(item) ? ` style="color:${this.rowColor(this.selectedEmbryoId, item)}"` : ''}>${item.stage ? this.escapeHtml(this.rowSays(this.selectedEmbryoId, item)) : (item.detected ? 'DETECTED' : 'Not detected')}</span>
                        ${transitionalHtml}
                    </div>
                    ${detectorFindingsHtml}
                    ${observedFeaturesHtml}
                </div>
                <div class="detail-split-right">
                    ${contrastiveHtml}
                    ${reasoningTraceHtml}
                    ${perceiverDetailHtml}
                    <div class="detail-reasoning">
                        <div class="reasoning-label ${hasDescription ? 'classifier-label' : ''}">${classifierLabel}</div>
                        <div class="reasoning-text">${linkedReasoning}</div>
                        ${classifierJsonDetailHtml}
                    </div>
                    <div class="chat-panel"
                         data-embryo-id="${this.selectedEmbryoId}"
                         data-timepoint="${item.timepoint}">
                        <div class="chat-panel-label">Follow-up</div>
                        <div class="chat-thread"></div>
                        <form class="chat-input-row" onsubmit="return EmbryosManager.sendChat(event)">
                            <textarea class="chat-input"
                                      placeholder="Ask a follow-up about this timepoint…"
                                      rows="2"
                                      onkeydown="EmbryosManager.handleChatKeydown(event)"></textarea>
                            <button type="submit" class="chat-send">Send</button>
                        </form>
                    </div>
                </div>
            </div>
            <div class="detail-actions">
                <button class="detail-nav" onclick="EmbryosManager.navigateDetail(-1)">&#x2190; Previous</button>
                <button class="detail-nav" onclick="EmbryosManager.navigateDetail(1)">Next &#x2192;</button>
            </div>
        `;
    },

    // ==========================================
    // Chat — per-timepoint VLM follow-up
    // ==========================================

    // ``root`` is the element the detail panel was just rendered into.
    // Several views can hold a detail panel at once (hidden views keep
    // theirs in the DOM), so the thread must be resolved inside the panel
    // we are initialising, not at document root.
    async initChatPanel(root, embryoId, timepoint) {
        const sessionId = this.currentSessionId;
        if (!sessionId) return;

        const thread = root && root.querySelector('.chat-thread');
        if (!thread) return;
        thread.innerHTML = '';

        try {
            const resp = await fetch(
                `/api/perception/chat/${sessionId}/${embryoId}/${timepoint}`
            );
            if (!resp.ok) return;
            const data = await resp.json();
            for (const turn of (data.turns || [])) {
                this.appendChatMessage(thread, turn.role, turn.content);
            }
        } catch (err) {
            console.warn('Failed to load chat history', err);
        }
    },

    appendChatMessage(thread, role, content) {
        if (!thread) return null;

        const el = document.createElement('div');
        el.className = `chat-message chat-message-${role}`;

        const label = document.createElement('div');
        label.className = 'chat-message-label';
        label.textContent = role === 'user' ? 'You' : 'Gently';
        el.appendChild(label);

        const contentEl = document.createElement('div');
        contentEl.className = 'chat-message-content';
        contentEl.textContent = content;
        el.appendChild(contentEl);

        thread.appendChild(el);
        thread.scrollTop = thread.scrollHeight;
        return el;
    },

    handleChatKeydown(event) {
        // Enter submits; Shift+Enter inserts a newline.
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            event.target.form.requestSubmit();
        }
    },

    async sendChat(event) {
        event.preventDefault();
        const panel = event.target.closest('.chat-panel');
        const input = panel && panel.querySelector('.chat-input');
        const thread = panel && panel.querySelector('.chat-thread');
        if (!panel || !input) return false;

        const text = input.value.trim();
        if (!text) return false;

        const sessionId = this.currentSessionId;
        const embryoId = panel.dataset.embryoId;
        const timepoint = parseInt(panel.dataset.timepoint, 10);
        if (!sessionId || !embryoId || isNaN(timepoint)) {
            console.error('Chat: missing session/embryo/timepoint');
            return false;
        }

        this.appendChatMessage(thread, 'user', text);
        input.value = '';
        input.disabled = true;
        const sendBtn = panel.querySelector('.chat-send');
        if (sendBtn) sendBtn.disabled = true;

        const assistantEl = this.appendChatMessage(thread, 'assistant', '');
        const contentEl = assistantEl
            ? assistantEl.querySelector('.chat-message-content')
            : null;
        if (contentEl) contentEl.classList.add('streaming');

        try {
            const resp = await fetch(
                `/api/perception/chat/${sessionId}/${embryoId}/${timepoint}`,
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text }),
                }
            );

            if (!resp.ok) {
                const errTxt = await resp.text();
                if (contentEl) {
                    contentEl.textContent = `Error: ${errTxt}`;
                    contentEl.classList.add('error');
                }
                return false;
            }

            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let accumulated = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });

                const events = buffer.split('\n\n');
                buffer = events.pop();

                for (const ev of events) {
                    const line = ev.trim();
                    if (!line.startsWith('data:')) continue;
                    const payloadStr = line.slice(5).trim();
                    try {
                        const payload = JSON.parse(payloadStr);
                        if (payload.type === 'delta') {
                            accumulated += payload.text;
                            if (contentEl) contentEl.textContent = accumulated;
                            if (thread) thread.scrollTop = thread.scrollHeight;
                        } else if (payload.type === 'error') {
                            if (contentEl) {
                                contentEl.textContent = `Error: ${payload.message}`;
                                contentEl.classList.add('error');
                            }
                        }
                    } catch (e) {
                        console.warn('Bad SSE payload', payloadStr);
                    }
                }
            }
        } catch (err) {
            console.error('Chat request failed', err);
            if (contentEl) {
                contentEl.textContent = `Error: ${err.message}`;
                contentEl.classList.add('error');
            }
        } finally {
            if (contentEl) contentEl.classList.remove('streaming');
            input.disabled = false;
            if (sendBtn) sendBtn.disabled = false;
            input.focus();
        }

        return false;
    },

    // Fetch image for detail panel using sequence API
    // Tries multiple data types as fallbacks
    async fetchDetailImage(embryoId, timepoint) {
        // The panel HTML is still a string when this is called, and hidden
        // views keep their own placeholders in the DOM, so resolve by data
        // attributes at replacement time instead of by id up front.
        const placeholders = () => document.querySelectorAll(
            `.detail-image-loading[data-embryo="${embryoId}"][data-timepoint="${timepoint}"]`
        );

        // Try these data types in order of preference
        const dataTypes = ['volume_projection', 'volume', 'image'];

        for (const dataType of dataTypes) {
            try {
                const resp = await fetch(`/api/sequence/${embryoId}?start=${timepoint}&end=${timepoint}&data_type=${dataType}&buffer_percent=0`);
                const data = await resp.json();

                if (data.sequence && data.sequence.length > 0) {
                    const imgData = data.sequence[0];
                    const uid = imgData.uid;
                    // Use openTimepointInLightbox for navigation through all timepoints
                    const imgHtml = `<img src="/api/images/${uid}/png"
                                          alt="T${timepoint}"
                                          onclick="EmbryosManager.openTimepointInLightbox('${embryoId}', ${timepoint})" />`;
                    placeholders().forEach(el => { el.outerHTML = imgHtml; });
                    return; // Success - exit
                }
            } catch (err) {
                console.warn(`Failed to fetch ${dataType} for T${timepoint}:`, err);
            }
        }

        // All types failed
        placeholders().forEach(el => {
            el.outerHTML = '<div class="no-image">No image available for this timepoint</div>';
        });
    },

    // Close the detail panel
    closeDetailPanel() {
        const container = document.getElementById('inline-detail-container');
        if (container) {
            container.classList.remove('visible');
            container.innerHTML = '';
        }
        // Filmstrip side panel — clearing innerHTML lets the :empty CSS
        // rule collapse the panel and let the rows reclaim full width.
        const filmstripDetail = document.getElementById('filmstrip-detail');
        if (filmstripDetail) {
            filmstripDetail.innerHTML = '';
        }
        this.detailPanelVisible = false;
        this.currentDetailItem = null;

        // Clear eval dot + filmstrip cell highlight
        document.querySelectorAll('.eval-dot.active').forEach(dot => {
            dot.classList.remove('active');
        });
        document.querySelectorAll('.filmstrip-cell.active').forEach(cell => {
            cell.classList.remove('active');
        });
    },

    // Navigate to previous/next item in detail panel
    navigateDetail(direction) {
        if (!this.currentDetailItem) return;

        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        // Scope to the same detector and sort by timepoint so navigation
        // is monotonic — independent of insertion order in the array.
        // If multiple detectors fired per timepoint, we stay within the
        // currently-viewed detector instead of skipping over its siblings.
        const detectorName = this.currentDetailItem.detector_name;
        const sameDetector = reasoning
            .filter(r => r.detector_name === detectorName)
            .sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const currentIdx = sameDetector.findIndex(
            r => r.timepoint === this.currentDetailItem.timepoint
        );
        if (currentIdx === -1) return;
        const newIdx = currentIdx + direction;
        if (newIdx >= 0 && newIdx < sameDetector.length) {
            const newItem = sameDetector[newIdx];
            this.openDetailPanel(newItem.detector_name, newItem.timepoint);
        }
    },

    // Get icon for detector type
    getDetectorIcon(detectorName) {
        const name = detectorName?.toLowerCase() || '';
        if (name.includes('hatching')) return '&#x1F423;';
        if (name.includes('comma')) return '&#x1F52C;';
        if (name.includes('twofold')) return '&#x1F9EC;';
        return '&#x1F50D;';
    },

    // ==========================================
    // Badge State Management
    // ==========================================

    // Load badge state from localStorage
    loadBadgeState() {
        try {
            const saved = localStorage.getItem('gently-badge-state');
            if (saved) {
                const data = JSON.parse(saved);
                this.newDetectionCount = data.newDetectionCount || 0;
                this.lastSeenDetectionTime = data.lastSeenDetectionTime
                    ? new Date(data.lastSeenDetectionTime)
                    : null;
            }
        } catch (e) {
            console.warn('Failed to load badge state:', e);
        }
    },

    // Save badge state to localStorage
    saveBadgeState() {
        try {
            const data = {
                newDetectionCount: this.newDetectionCount,
                lastSeenDetectionTime: this.lastSeenDetectionTime
                    ? this.lastSeenDetectionTime.toISOString()
                    : null
            };
            localStorage.setItem('gently-badge-state', JSON.stringify(data));
        } catch (e) {
            console.warn('Failed to save badge state:', e);
        }
    },

    // Update the detection badge - applies .has-new class when there are new detections
    updateDetectionBadge() {
        const badge = document.getElementById('embryos-count');
        if (!badge) return;

        if (this.newDetectionCount > 0) {
            badge.textContent = this.newDetectionCount;
            badge.classList.add('has-new');
            badge.title = `${this.newDetectionCount} new detection${this.newDetectionCount > 1 ? 's' : ''} since last viewed`;
        } else {
            // Show active embryo count when no new detections
            const activeCount = Object.values(this.state.embryos).filter(e => !e.isComplete).length;
            badge.textContent = activeCount;
            badge.classList.remove('has-new');
            badge.title = `${activeCount} active embryo${activeCount !== 1 ? 's' : ''}`;
        }
    },

    // Clear the detection badge - called when user views the Embryos tab
    clearDetectionBadge() {
        this.newDetectionCount = 0;
        this.lastSeenDetectionTime = new Date();
        this.saveBadgeState();
        this.updateDetectionBadge();
    },

    // Increment detection count for a new positive detection
    incrementDetectionBadge() {
        this.newDetectionCount++;
        this.saveBadgeState();
        this.updateDetectionBadge();
    },

    // ==========================================
    // First-Run Contextual Hints
    // ==========================================

    /**
     * Show a first-run hint if it hasn't been dismissed
     * @param {string} key - Unique key for this hint
     * @param {string} title - Hint title
     * @param {string} message - Hint message
     * @param {string} targetSelector - CSS selector for where to insert the hint
     */
    renderSmartEmptyState(type) {
        const kind = this.runKind();
        const bf = (this.run && this.run.bf) || {};
        const every = bf.every_seconds ? this.fmtEvery(bf.every_seconds) : null;
        const states = {
            'no-embryos': kind === 'brightfield'
                ? {
                    title: 'Overview only.',
                    message: `This run takes one frame of the dish${every ? ` every ${every}` : ''} and no volumes. Embryos appear here when a volume arrives.`,
                    action: null,
                }
                : {
                    title: 'No embryos registered.',
                    message: 'Mark embryos on Operate and start the run. They appear here as volumes arrive.',
                    action: { label: 'Open Operate', tab: 'devices' },
                },
            'no-detections': {
                title: 'No stage calls yet.',
                message: 'Each volume is read as it arrives. The first call follows the first volume.',
                action: null,
            },
            'experiment-idle': {
                title: 'No run.',
                message: 'Start one from Operate. Frames and embryos appear here as they are taken.',
                action: { label: 'Open Operate', tab: 'devices' },
            },
            'waiting-first': kind === 'brightfield'
                ? { title: 'Run started.', message: `The first frame arrives at the end of the first interval${every ? ` (${every})` : ''}.`, action: null }
                : { title: 'Run started.', message: 'The first volume arrives at the end of the first interval. Stage calls start after it.', action: null },
        };
        const state = states[type] || states['no-embryos'];
        const actionHtml = state.action
            ? `<button type="button" class="empty-action" onclick="switchTab('${state.action.tab}')">${state.action.label}</button>`
            : '';
        return `
            <div class="smart-empty-state">
                <div class="empty-title">${state.title}</div>
                <div class="empty-message">${state.message}</div>
                ${actionHtml}
            </div>
        `;
    },

    /**
     * Show appropriate first-run hints based on current state
     */
    renderTimelineSparkline(reasoning, totalTimepoints) {
        if (!reasoning || reasoning.length === 0) {
            return '';
        }

        // Separate verification events from regular detections/perceptions
        const verificationEvents = reasoning.filter(r => r.type === 'verification_completed');
        const detectionEvents = reasoning.filter(r => !r.type || !r.type.startsWith('verification_'));

        // Check if this is perception data (has stage field)
        const isPerceptionData = detectionEvents.some(r => r.stage);

        // Group by timepoint
        const timepoints = {};
        detectionEvents.forEach(r => {
            const tp = r.timepoint ?? 0;
            if (!timepoints[tp]) {
                timepoints[tp] = {
                    detected: false,
                    type: 'detection',
                    stage: null,
                    is_hatching: false
                };
            }
            if (r.detected || r.is_hatching) {
                timepoints[tp].detected = true;
            }
            if (r.stage) {
                timepoints[tp].stage = r.stage;
                timepoints[tp].row = r;
            }
            if (r.is_hatching) {
                timepoints[tp].is_hatching = true;
            }
        });

        // Add verification events as special timepoints
        verificationEvents.forEach((v, idx) => {
            const verKey = `v${idx}`;
            timepoints[verKey] = {
                type: 'verification',
                passed: v.consensus,
                consecutiveCount: v.consecutive_verified || 0,
                timestamp: v.timestamp
            };
        });

        // Sort: regular timepoints first, then verifications by timestamp
        const regularTps = Object.keys(timepoints)
            .filter(k => !k.startsWith('v'))
            .map(Number)
            .sort((a, b) => a - b);

        const verificationTps = Object.keys(timepoints)
            .filter(k => k.startsWith('v'))
            .sort((a, b) => {
                const timeA = new Date(timepoints[a].timestamp).getTime();
                const timeB = new Date(timepoints[b].timestamp).getTime();
                return timeA - timeB;
            });

        // Generate dots for regular timepoints
        let dotsHtml = regularTps.map(tp => {
            const data = timepoints[tp];
            const stage = data.stage;
            const isHatching = data.is_hatching;

            // For perception data, use stage-based coloring
            if (isPerceptionData && stage) {
                // A stage on its ramp; any other question's answer in its own palette, with its question.
                const staged = this.stageOf(data.row);
                const stageClass = staged ? `stage-${this._sk(stage)}` : '';
                const colour = this.rowColor(this.selectedEmbryoId, data.row);
                const title = this.escapeHtml(isHatching
                    ? `t${tp} · hatching`
                    : `t${tp} · ${staged ? this.formatStageName(stage).toLowerCase() : this.rowSays(this.selectedEmbryoId, data.row)}`);

                const detectorName = detectionEvents.find(r => r.timepoint === tp)?.detector_name || 'perception';
                return `<button type="button" class="eval-dot ${stageClass} ${isHatching ? 'hatching' : ''}"
                             title="${title}" aria-label="${title}"
                             data-timepoint="${tp}"
                             data-detector="${detectorName}"
                             onclick="EmbryosManager.openDetailPanel('${detectorName}', ${tp}, true)">
                            <span class="eval-dot-swatch" style="background:${colour}" aria-hidden="true"></span>
                        </button>`;
            }

            // Legacy detection behavior
            const isPositive = data.detected;
            const className = isPositive ? 'positive' : '';
            const title = isPositive
                ? `T${tp}: DETECTED`
                : `T${tp}: Not detected`;

            const detectorName = detectionEvents.find(r => r.timepoint === tp)?.detector_name || '';
            return `<div class="eval-dot ${className}"
                         title="${title}"
                         data-timepoint="${tp}"
                         data-detector="${detectorName}"
                         onclick="EmbryosManager.openDetailPanel('${detectorName}', ${tp}, true)">
                        <span class="eval-dot-label">T${tp}</span>
                    </div>`;
        }).join('');

        // Generate dots for verification events (distinct purple color)
        const verificationDotsHtml = verificationTps.map((key, idx) => {
            const data = timepoints[key];
            const passed = data.passed;
            const className = passed ? 'verification-passed' : 'verification-failed';
            const title = passed
                ? `Verification ${idx + 1}: PASSED (${data.consecutiveCount}/5)`
                : `Verification ${idx + 1}: FAILED`;

            return `<div class="eval-dot ${className}"
                         title="${title}">
                        <span class="eval-dot-label">V${idx + 1}</span>
                    </div>`;
        }).join('');

        const evalCount = regularTps.length;
        const positiveCount = regularTps.filter(tp => timepoints[tp].detected).length;
        const verificationCount = verificationTps.length;
        const passedCount = verificationTps.filter(k => timepoints[k].passed).length;

        // Count stage transitions for perception data
        const uniqueStages = [...new Set(regularTps.map(tp => timepoints[tp].stage).filter(Boolean))];
        const hatchingCount = regularTps.filter(tp => timepoints[tp].is_hatching).length;

        // Build count text
        let countText = `${evalCount} checked`;
        if (isPerceptionData) {
            if (uniqueStages.length > 0) countText += `, ${uniqueStages.length} ${detectionEvents.some(r => this.stageOf(r)) ? 'stages' : 'answers'}`;
            if (hatchingCount > 0) countText += `, hatching detected`;
        } else {
            if (positiveCount > 0) countText += `, ${positiveCount} detected`;
        }
        if (verificationCount > 0) countText += `, ${passedCount}/${verificationCount} verified`;

        return `
            <div class="evaluation-dots">
                <div class="eval-dots-header">
                    <span class="eval-dots-title">Evaluations</span>
                    <span class="eval-dots-count">${countText}</span>
                </div>
                <div class="eval-dots-track">
                    ${dotsHtml}
                    ${verificationDotsHtml ? `<span class="eval-dots-separator"></span>${verificationDotsHtml}` : ''}
                </div>
            </div>
        `;
    },

    toggleTraceContent(contentId) {
        const container = document.getElementById(contentId);
        if (!container) return;

        const preview = container.querySelector('.trace-content-preview');
        const full = container.querySelector('.trace-content-full');
        const btn = container.querySelector('.trace-expand-btn');

        if (preview && full && btn) {
            const isExpanded = full.style.display !== 'none';
            preview.style.display = isExpanded ? 'block' : 'none';
            full.style.display = isExpanded ? 'none' : 'block';
            btn.textContent = isExpanded ? 'Show more' : 'Show less';
        }
    },

    escapeHtml(text) { return escapeHtml(text); },

    // Simple markdown renderer for reasoning trace
    renderMarkdown(text) {
        if (!text) return '';

        // Helper to extract useful info from JSON content
        const extractJsonSummary = (jsonContent) => {
            const stageMatch = jsonContent.match(/"stage"\s*:\s*"([^"]+)"/);
            if (stageMatch) {
                return `**Classification: ${stageMatch[1]}**`;
            }
            return null;
        };

        // Handle JSON code blocks - collapse them but keep a summary
        // Complete blocks: ```json ... ```
        let processedText = text.replace(/```json\s*([\s\S]*?)```/g, (match, jsonContent) => {
            const summary = extractJsonSummary(jsonContent);
            return summary ? `\n${summary}\n` : '';
        });

        // Incomplete JSON blocks (no closing ```) - extract what we can
        processedText = processedText.replace(/```json\s*([\s\S]*)$/g, (match, jsonContent) => {
            const summary = extractJsonSummary(jsonContent);
            return summary ? `\n${summary}\n` : '';
        });

        // Handle raw JSON objects embedded in text (VLM outputs JSON without code blocks)
        // Find JSON objects that contain stage classification using balanced brace matching
        const findJsonObjects = (text) => {
            const results = [];
            let i = 0;
            while (i < text.length) {
                if (text[i] === '{') {
                    let braceCount = 1;
                    let j = i + 1;
                    while (j < text.length && braceCount > 0) {
                        if (text[j] === '{') braceCount++;
                        if (text[j] === '}') braceCount--;
                        j++;
                    }
                    if (braceCount === 0) {
                        const jsonStr = text.slice(i, j);
                        // Only process if it contains a stage field
                        if (jsonStr.includes('"stage"')) {
                            results.push({ start: i, end: j, content: jsonStr });
                        }
                    }
                    i = j;
                } else {
                    i++;
                }
            }
            return results;
        };

        // Replace JSON objects from end to start (to preserve indices)
        const jsonObjects = findJsonObjects(processedText);
        for (let i = jsonObjects.length - 1; i >= 0; i--) {
            const obj = jsonObjects[i];
            const summary = extractJsonSummary(obj.content);
            if (summary) {
                processedText = processedText.slice(0, obj.start) + `\n\n${summary}\n` + processedText.slice(obj.end);
            }
        }

        // Escape HTML
        let html = this.escapeHtml(processedText);

        // Headers: ## Header -> <div class="md-h2">
        html = html.replace(/^## (.+)$/gm, '<div class="md-h2">$1</div>');
        html = html.replace(/^### (.+)$/gm, '<div class="md-h3">$1</div>');

        // Bold: **text** -> <strong>
        html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

        // Bullet points: - item or * item -> list items
        // Group consecutive bullets into a list
        html = html.replace(/^[-*] (.+)$/gm, '<li>$1</li>');
        html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul class="md-list">$&</ul>');

        // Style bracketed notes
        html = html.replace(/\[([^\]]+)\]/g, '<span class="md-json-note">[$1]</span>');

        // Line breaks for readability
        html = html.replace(/\n\n/g, '</p><p>');
        html = html.replace(/\n/g, '<br>');

        return `<div class="md-content"><p>${html}</p></div>`;
    },

    /**
     * Parse VLM reasoning text and convert timepoint references to clickable links
     * that trigger video playback when clicked.
     *
     * Recognizes patterns like:
     * - "timepoint 73", "timepoints 73-81"
     * - "T73", "T73-81", "T73-T81"
     * - "t=73"
     *
     * @param {string} text - The reasoning text to parse
     * @param {string} embryoId - The embryo ID for video playback
     * @param {object} context - Optional context {detectionPoint, detectorName}
     * @returns {string} HTML with clickable timepoint links
     */
    linkifyTimepoints(text, embryoId, context = {}) {
        if (!text) return '';

        // First escape HTML to prevent XSS
        let html = this.escapeHtml(text);

        // Pattern for "timepoint 73" or "timepoints 73-81" or "timepoints 73 - 81"
        html = html.replace(
            /timepoints?\s+(\d+)(?:\s*[-–]\s*(\d+))?/gi,
            (match, start, end) => {
                const startTp = parseInt(start);
                const endTp = end ? parseInt(end) : startTp;
                return this.createTimepointLink(match, embryoId, startTp, endTp, context);
            }
        );

        // Pattern for "T73" or "T73-81" or "T73-T81"
        html = html.replace(
            /(?<![a-zA-Z0-9])T(\d+)(?:\s*[-–]\s*T?(\d+))?(?![a-zA-Z0-9])/gi,
            (match, start, end) => {
                const startTp = parseInt(start);
                const endTp = end ? parseInt(end) : startTp;
                return this.createTimepointLink(match, embryoId, startTp, endTp, context);
            }
        );

        // Pattern for "t=73" (common in some scientific writing)
        html = html.replace(
            /t\s*=\s*(\d+)/gi,
            (match, tp) => {
                const timepoint = parseInt(tp);
                return this.createTimepointLink(match, embryoId, timepoint, timepoint, context);
            }
        );

        return html;
    },

    /**
     * Create a clickable timepoint link element
     */
    createTimepointLink(text, embryoId, start, end, context = {}) {
        const { detectionPoint } = context;
        // Note: reasoningText is NOT included in onclick to avoid bloated HTML and parsing issues

        // Build the onclick handler parameters (minimal - no long text)
        const params = {
            embryoId,
            start,
            end,
            detectionPoint: detectionPoint ?? null
        };

        // Escape for use in onclick attribute
        const paramsStr = JSON.stringify(params).replace(/'/g, "\\'").replace(/"/g, '&quot;');

        return `<span class="timepoint-link"
                      data-start="${start}"
                      data-end="${end}"
                      data-embryo="${embryoId}"
                      onclick="EmbryosManager.playTimepointRange(${paramsStr})"
                      title="Click to play timepoint ${start}${end !== start ? '-' + end : ''}">${text}</span>`;
    },

    /**
     * Handle click on a timepoint link - opens video player
     */
    async playTimepointRange(params) {
        const { embryoId, start, end, detectionPoint, reasoningText, stage, isHatching } = params;

        if (typeof TimepointPlayer !== 'undefined') {
            // For single timepoints, add context window of 5 frames before/after
            const contextWindow = 5;
            const actualStart = (start === end) ? Math.max(0, start - contextWindow) : start;
            const actualEnd = (start === end) ? end + contextWindow : end;

            await TimepointPlayer.openSequence(embryoId, actualStart, actualEnd, {
                vlmRange: { start, end },
                detectionPoint: detectionPoint ?? start,  // Highlight the clicked timepoint
                reasoningText,
                stage,
                isHatching: isHatching || false,
                bufferPercent: 0.15
            });
        } else {
            console.warn('TimepointPlayer not available');
        }
    },

    /**
     * Play all timepoints for an embryo as a video timelapse
     */
    updateEmbryoCard(embryoId) {
        // Invalidate countdown cache since card DOM is being replaced
        this._countdownCache = null;

        const embryo = this.state.embryos[embryoId];
        if (!embryo) return;

        const card = document.querySelector(`[data-embryo-id="${embryoId}"]`);
        if (card) {
            // Re-render just this card, preserving selection state
            const wasSelected = card.classList.contains('selected');
            const newCard = document.createElement('div');
            newCard.innerHTML = this.renderEmbryoCard(embryo);
            const renderedCard = newCard.firstElementChild;

            if (!renderedCard) {
                console.warn('Failed to render embryo card for', embryoId);
                return;
            }

            if (wasSelected) {
                renderedCard.classList.add('selected');
            }

            card.replaceWith(renderedCard);

            // Re-add click handler
            renderedCard.addEventListener('click', () => {
                this.selectEmbryo(embryoId);
            });
        } else {
            // Card doesn't exist, re-render all
            this.renderEmbryoCards();
        }
    },

    // ==========================================
    // Countdown Updates
    // ==========================================

    startCountdownUpdates() {
        // Update countdowns every second
        this.countdownInterval = setInterval(() => {
            this.updateCountdowns();
        }, 1000);
    },

    _ensureCountdownCache() {
        if (this._countdownCache) return this._countdownCache;
        this._countdownCache = {
            timelapseDuration: document.getElementById('timelapse-duration'),
            summaryDuration: document.getElementById('summary-duration'),
            miniCountdowns: {},  // embryoId -> element
        };
        // Cache per-embryo mini-countdown elements
        document.querySelectorAll('.mini-countdown[data-embryo]').forEach(el => {
            this._countdownCache.miniCountdowns[el.dataset.embryo] = el;
        });
        return this._countdownCache;
    },

    updateCountdowns() {
        if (this.state.status !== 'RUNNING') return;

        const cache = this._ensureCountdownCache();

        // Update main duration
        if (cache.timelapseDuration && this.state.startedAt) {
            cache.timelapseDuration.textContent = this.formatDuration(Date.now() - this.state.startedAt.getTime());
        }

        // Update summary duration
        if (cache.summaryDuration && this.state.startedAt) {
            cache.summaryDuration.textContent = this.formatDuration(Date.now() - this.state.startedAt.getTime());
        }

        // Update the header NEXT countdown. This ticks every second
        // instead of only on VOLUME_ACQUIRED events, so it no longer
        // freezes during the long wait between rounds.
        // In a brightfield run the next thing is a frame, not a volume: the
        // volume countdown has no embryo to count from and said "—".
        const nextEl = document.getElementById('summary-next-countdown');
        if (nextEl) {
            nextEl.textContent = this.runKind() === 'brightfield' ? this.getOverviewCountdown() : this.getNextCountdown();
        }

        // Update per-embryo countdowns (compact cards use mini-countdown class)
        Object.values(this.state.embryos).forEach(embryo => {
            if (embryo.isComplete) return;

            const countdownEl = cache.miniCountdowns[embryo.embryoId];
            if (countdownEl) {
                const seconds = this.getSecondsUntilNext(embryo);
                countdownEl.textContent = this.formatCountdown(seconds);
            }
        });
    },

    // ==========================================
    // Helpers
    // ==========================================

    getSecondsUntilNext(embryo) {
        if (!embryo.lastAcquired) return embryo.intervalSeconds;
        const elapsed = (Date.now() - embryo.lastAcquired.getTime()) / 1000;
        return Math.max(0, embryo.intervalSeconds - elapsed);
    },

    formatDetectorName(name) {
        return name.charAt(0).toUpperCase() + name.slice(1).replace(/_/g, ' ');
    },

    formatDuration(ms) {
        const seconds = Math.floor(ms / 1000);
        const minutes = Math.floor(seconds / 60);
        const hours = Math.floor(minutes / 60);

        if (hours > 0) {
            return `${hours}h ${minutes % 60}m`;
        } else if (minutes > 0) {
            return `${minutes}m ${seconds % 60}s`;
        } else {
            return `${seconds}s`;
        }
    },

    formatCountdown(seconds) {
        if (seconds <= 0) return '0:00';
        const mins = Math.floor(seconds / 60);
        const secs = Math.floor(seconds % 60);
        return `${mins}:${secs.toString().padStart(2, '0')}`;
    },

    updateEmbryosCount() {
        // Use the new detection badge system which handles both
        // new detection notifications and active embryo counts
        this.updateDetectionBadge();
    },

    // Reset state (e.g., when starting fresh)
    reset() {
        this.state = {
            status: 'IDLE',
            startedAt: null,
            embryos: {},
            totalTimepoints: 0,
            baseInterval: 120
        };
        this.updateEmbryosCount();
        this.render();
    },

    // Open lightbox for a timepoint with navigation through all timepoints for this embryo
    openTimepointInLightbox(embryoId, timepoint) {
        const reasoning = this.detectionReasoning[embryoId] || [];
        if (reasoning.length === 0) return;

        // Sort by timepoint to ensure correct order
        const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));

        // Build image list for Lightbox
        const imageList = sorted.map(item => {
            const uid = item.projection_uid || item.volume_uid ||
                        `volume_${embryoId}_t${String(item.timepoint).padStart(4, '0')}`;
            return {
                uid: uid,
                base64_png: null,  // Will be loaded via src
                data_type: item.stage ? (this.stageOf(item) ? `Stage: ${this.formatStageName(item.stage)}` : this.rowSays(embryoId, item)) : 'Volume Projection',
                metadata: {
                    embryo_id: embryoId,
                    timepoint: item.timepoint,
                    shape: item.shape || ''
                },
                // Include for info panel display
                shape: item.shape ? (Array.isArray(item.shape) ? item.shape : []) : [],
                timestamp: item.timestamp
            };
        });

        // Find the index of the clicked timepoint
        const startIndex = sorted.findIndex(item => item.timepoint === timepoint);
        const index = startIndex >= 0 ? startIndex : 0;

        // Open lightbox with full list and navigation
        if (imageList.length > 0 && typeof Lightbox !== 'undefined') {
            Lightbox.openWithSequence(imageList, index, 'reasoning');
        }
    },

    // Pick the right detail-renderer for the current view. The default
    // view uses openDetailPanel (full panel). Filmstrip and vitals
    // re-render their inline ``#filmstrip-detail`` / ``#vitals-detail``
    // containers. Used by arrow-key navigation so prev/next works
    // regardless of which view is active.
    _renderDetailForCurrentView(item) {
        if (!item) return;
        if (this.currentView === 'filmstrip') {
            const detail = document.getElementById('filmstrip-detail');
            if (detail) {
                // Update the highlighted cell
                document.querySelectorAll('.filmstrip-cell.active').forEach(c => c.classList.remove('active'));
                const cell = document.querySelector(
                    `.filmstrip-cell[data-embryo-id="${this.selectedEmbryoId}"][data-timepoint="${item.timepoint}"]`
                );
                if (cell) {
                    cell.classList.add('active');
                    // Scroll the filmstrip container itself, not every scrollable
                    // ancestor: scrollIntoView would also pan whatever encloses it.
                    // .filmstrip-container is position:relative, so it is the
                    // cell's offsetParent and these offsets are relative to it.
                    const sc = cell.closest('.filmstrip-container');
                    if (sc) {
                        sc.scrollTo({
                            left: cell.offsetLeft + cell.offsetWidth / 2 - sc.clientWidth / 2,
                            top: Math.min(
                                Math.max(sc.scrollTop, cell.offsetTop + cell.offsetHeight - sc.clientHeight),
                                cell.offsetTop
                            ),
                            behavior: 'smooth',
                        });
                    }
                }
                this.currentDetailItem = item;
                detail.innerHTML = `<div class="filmstrip-detail-content">${this.renderDetailPanel(item)}</div>`;
                this.initChatPanel(detail, this.selectedEmbryoId, item.timepoint);
            }
            return;
        }
        if (this.currentView === 'vitals') {
            const detail = document.getElementById('vitals-detail');
            if (detail) {
                this.currentDetailItem = item;
                detail.innerHTML = `<div class="vitals-detail-content">${this.renderDetailPanel(item)}</div>`;
                this.initChatPanel(detail, this.selectedEmbryoId, item.timepoint);
            }
            return;
        }
        // Default view (and board): open the full detail panel.
        this.openDetailPanel(item.detector_name, item.timepoint, true);
    },

    // Navigate to previous timepoint in detail panel
    navigateToPrevTimepoint() {
        if (!this.currentDetailItem || !this.selectedEmbryoId) return;

        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        if (reasoning.length === 0) return;

        const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const currentIdx = sorted.findIndex(r =>
            r.timepoint === this.currentDetailItem.timepoint &&
            r.detector_name === this.currentDetailItem.detector_name
        );

        if (currentIdx > 0) {
            this._renderDetailForCurrentView(sorted[currentIdx - 1]);
        }
    },

    // Navigate to next timepoint in detail panel
    navigateToNextTimepoint() {
        if (!this.currentDetailItem || !this.selectedEmbryoId) return;

        const reasoning = this.detectionReasoning[this.selectedEmbryoId] || [];
        if (reasoning.length === 0) return;

        const sorted = [...reasoning].sort((a, b) => (a.timepoint ?? 0) - (b.timepoint ?? 0));
        const currentIdx = sorted.findIndex(r =>
            r.timepoint === this.currentDetailItem.timepoint &&
            r.detector_name === this.currentDetailItem.detector_name
        );

        if (currentIdx >= 0 && currentIdx < sorted.length - 1) {
            this._renderDetailForCurrentView(sorted[currentIdx + 1]);
        }
    },

    // Setup keyboard navigation
    setupKeyboardNavigation() {
        document.addEventListener('keydown', (e) => {
            // Arrow keys navigate timepoints whenever a detail item is
            // active in ANY view — default / board / filmstrip / vitals.
            // (Previously gated on detailPanelVisible which is only set
            // by openDetailPanel — so filmstrip arrow nav silently
            // didn't fire.)
            if (!this.currentDetailItem || !this.selectedEmbryoId) return;
            if (typeof state !== 'undefined' && state.tab !== TABS.EMBRYOS) return;
            if (e.target.matches('input, textarea, select, [contenteditable]')) return;
            // With the embryo's stage on screen the arrows are its: it steps
            // the frame and the detail follows. Stepping both moved two.
            const stage = document.querySelector('#embryo-stage .ov');
            if (stage && stage.offsetParent) return;

            if (e.key === 'ArrowLeft') {
                e.preventDefault();
                this.navigateToPrevTimepoint();
            } else if (e.key === 'ArrowRight') {
                e.preventDefault();
                this.navigateToNextTimepoint();
            }
        });
    }
};

// Initialize on DOM ready
document.addEventListener('DOMContentLoaded', () => {
    EmbryosManager.init();
    EmbryosManager.setupKeyboardNavigation();
});
