/**
 * Read for — what perception is asked of each volume of an embryo, seen and
 * changed.
 *
 *     ReadForPanel.mount('op-readfor');
 *
 * Everything perception can read on every volume (GET /api/questions) is a
 * checkbox: ticked, the embryo is read for it. Nothing has to be typed to add
 * one of them. Under them, the questions someone put in their own words, and
 * the form that adds another.
 *
 * It acts on the selected embryos: the selection of the list it sits under
 * (Scope's rail, Acquisition's table), which its own row of embryo buttons
 * also shows and changes, so several are picked without knowing Ctrl-click
 * and one can be picked while a run has the table showing its rows. An embryo's
 * role is a preset of these (GET /api/roles); each line says whether it comes
 * with the role or is the embryo's own.
 *
 * It is one of two clients of one door. The agent's `watch_for` and
 * `stop_watching` and this panel all go through
 * `PUT /api/embryos/{id}/questions`' own function, and every change comes back
 * as the embryo list (EMBRYOS_UPDATE -> SharedState.embryos), which is all
 * this draws from. So a question the agent adds appears here, and one added
 * here is in the agent's state, with nothing kept in this file.
 */
const ReadForPanel = (() => {
    'use strict';

    const hosts = [];
    let known = [];         // the catalogue, as the route lists it
    let presets = {};       // role -> the names it starts an embryo with

    const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c =>
        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const words = a => String(a == null ? '' : a).replace(/_/g, ' ');
    const numberOf = id => { const m = String(id).match(/(\d+)/); return m ? m[1] : id; };
    const roleOf = e => e.role || 'unassigned';

    /** `opts.summary`: the id of an element outside the panel that says, in
     *  one line, what the panel would (the rail's card, which folds and has
     *  its own heading). */
    function mount(hostId, opts) {
        const host = document.getElementById(hostId);
        if (!host || hosts.includes(host)) return;
        host._summary = opts && opts.summary ? document.getElementById(opts.summary) : null;
        host.innerHTML = `
            ${host._summary ? '' : '<h3 class="op-panel-name">Read for</h3>'}
            <div class="op-seg rf-for" data-rf="for" role="group" aria-label="The embryos a change goes to"></div>
            <p class="rf-who" data-rf="who"></p>
            <ul class="rf-list" data-rf="known" aria-label="What perception can read on every volume"></ul>
            <ul class="rf-list rf-own" data-rf="own" aria-label="Questions asked in your own words"></ul>
            <p class="rf-error" data-rf="error" role="alert" hidden></p>
            <details class="rf-add">
                <summary>Ask something else…</summary>
                <form>
                    <label class="op-label">The question, in words
                        <input class="op-num-in" name="watch" required maxlength="400"
                               autocomplete="off" placeholder="Has the embryo moved since the last timepoint?"></label>
                    <label class="op-label">Answers it must choose from (optional, comma-separated)
                        <input class="op-num-in" name="answers" autocomplete="off" placeholder="yes, no, unclear"></label>
                    <label class="op-label rf-every">Every Nth timepoint
                        <input class="op-num-in" name="every" type="number" min="1" step="1" value="1" required></label>
                    <p class="rf-note">A question in your own words is a model call for every volume it is asked of, paid from the run's budget for questions.</p>
                    <button class="op-btn" type="submit">Ask</button>
                </form>
            </details>`;
        host.querySelector('[data-rf="known"]').onchange = e => {
            const box = e.target.closest('input[data-q]');
            if (!box) return;
            const name = box.dataset.q;
            // Ticked: every selected embryo without it gets it. Cleared: every one with it loses it.
            change(host, emb => {
                const has = (emb.questions || []).some(q => q.name === name);
                return box.checked ? (has ? null : { watch: name }) : (has ? { drop: name } : null);
            });
        };
        host.querySelector('[data-rf="for"]').onclick = e => {
            const b = e.target.closest('[data-for]');
            const roster = typeof OperateManager !== 'undefined' && OperateManager.roster;
            // The list's own selection, a member more or a member less.
            if (b && roster) roster.select(b.dataset.for, 'toggle');
        };
        host.querySelector('[data-rf="own"]').onclick = e => {
            const b = e.target.closest('[data-drop]');
            if (b) change(host, emb => ((emb.questions || []).some(q => q.name === b.dataset.drop) ? { drop: b.dataset.drop } : null));
        };
        host.querySelector('form').onsubmit = async e => {
            e.preventDefault();
            const f = e.target;
            const answers = f.answers.value.split(',').map(a => a.trim()).filter(Boolean);
            const body = { watch: f.watch.value.trim(), ...(answers.length ? { answers } : {}), every: Number(f.every.value) || 1 };
            if (await change(host, () => body)) f.reset();
        };
        hosts.push(host);
        if (hosts.length === 1) {
            SharedState.on('embryos', render);
            SharedState.on('selectedEmbryoId', render);
            SharedState.on('selectedEmbryoIds', render);
            const read = (url, key, then) => fetch(url).then(r => (r.ok ? r.json() : {}))
                .then(d => { then(d[key] || []); render(); }).catch(() => {});
            read('/api/questions', 'questions', qs => { known = qs; });
            read('/api/roles', 'roles', rs => { presets = Object.fromEntries(rs.map(r => [r.name, r.questions || []])); });
        }
        render();
    }

    /** The embryos a change goes to: the list's selection. */
    function targets() {
        const embryos = SharedState.get('embryos') || [];
        const ids = SharedState.get('selectedEmbryoIds') || [];
        const one = SharedState.get('selectedEmbryoId');
        const set = new Set(ids.length ? ids : (one ? [one] : []));
        return embryos.filter(e => set.has(e.id));
    }

    /** Send a change to each selected embryo through the door; the lists
     *  redraw when the embryo list comes back. `bodyOf(embryo)` is the change
     *  for that embryo, or null when it has none to make. */
    async function change(host, bodyOf) {
        const error = host.querySelector('[data-rf="error"]');
        error.hidden = true;
        const said = [];
        for (const emb of targets()) {
            const body = bodyOf(emb);
            if (!body) continue;
            let why = '';
            try {
                const res = await fetch(`/api/embryos/${encodeURIComponent(emb.id)}/questions`, {
                    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
                });
                if (res.ok) continue;
                const d = await res.json().catch(() => ({}));
                why = typeof d.detail === 'string' ? d.detail : `HTTP ${res.status}`;
            } catch (err) {
                why = 'The app did not answer.';
            }
            // The door's own words: it says what is wrong and what there is instead.
            if (!said.includes(why)) said.push(why);
        }
        if (!said.length) return true;
        error.textContent = said.join(' ');
        error.hidden = false;
        render();       // a box ticked for a change that was refused goes back
        return false;
    }

    function render() {
        hosts.forEach(draw);
    }

    function draw(host) {
        const all = SharedState.get('embryos') || [];
        const embs = targets();
        const many = embs.length > 1;
        const held = document.activeElement;
        const keyOf = el => el.dataset.for || el.dataset.q || el.dataset.drop;
        const focus = held && host.contains(held) && held.matches('input[data-q], button') ? keyOf(held) : null;
        const picked = new Set(embs.map(e => e.id));
        host.querySelector('[data-rf="for"]').innerHTML = all.map(e => {
            const on = picked.has(e.id);
            return `<button class="op-segbtn${on ? ' is-on' : ''}" type="button" data-for="${esc(e.id)}" aria-pressed="${on}"
                      aria-label="Embryo ${esc(numberOf(e.id))}" title="Embryo ${esc(numberOf(e.id))}${e.nickname ? ` · ${esc(e.nickname)}` : ''} · role ${esc(words(roleOf(e)))}">${esc(numberOf(e.id))}</button>`;
        }).join('');

        host.querySelector('[data-rf="who"]').innerHTML = !all.length ? 'No embryos yet.'
            : !embs.length ? 'Pick the embryos to change what they are read for.'
            : many ? `<b>${embs.length} embryos</b> (${embs.map(e => esc(numberOf(e.id))).join(', ')}): a change goes to each.`
            : `<b>Embryo ${esc(numberOf(embs[0].id))}</b>${embs[0].nickname ? ` · ${esc(embs[0].nickname)}` : ''} · role ${esc(words(roleOf(embs[0])))}. Pick more to change several at once.`;
        host.querySelector('.rf-add').hidden = !embs.length;
        if (host._summary) {
            const reads = e => (typeof RosterPanel !== 'undefined' ? RosterPanel.reads(e) : '');
            host._summary.innerHTML = !all.length ? 'No embryos yet.'
                : !embs.length ? 'Select an embryo to see what it is read for.'
                : many ? `${embs.length} embryos selected`
                : `Embryo ${esc(numberOf(embs[0].id))}: ${reads(embs[0])}`;
        }

        const carries = name => embs.filter(e => (e.questions || []).some(q => q.name === name));
        const preset = name => embs.filter(e => (presets[roleOf(e)] || []).includes(name));

        host.querySelector('[data-rf="known"]').innerHTML = known.map(k => {
            const on = carries(k.name), role = preset(k.name);
            const all_on = embs.length > 0 && on.length === embs.length;
            // Read from an image a run does not read yet: listed, and said why not.
            const cannot = k.source && k.source !== 'volume'
                ? `read from ${words(k.source)} images, which a run does not read yet` : '';
            const from = !embs.length ? ''
                : on.length && on.every(e => role.includes(e)) ? ['role', many ? 'Comes with their roles' : `Comes with the ${words(roleOf(embs[0]))} role`]
                : on.length && !on.some(e => role.includes(e)) ? ['own', many ? 'Added to these embryos; not part of their roles' : 'Added to this embryo; not part of its role']
                : on.length ? ['role for some', 'Comes with the role of some of these embryos; added to the others']
                : role.length ? ['taken off', many ? 'Their role asks this; it was taken off' : `The ${words(roleOf(embs[0]))} role asks this; it was taken off this embryo`]
                : '';
            const cost = k.cost === 'high' ? 'a model call per volume, paid from the run’s budget for questions'
                : k.cost === 'medium' ? 'a model call per volume'
                : k.cost ? `${k.cost} cost per volume` : '';
            const first = on.length ? (on[0].questions || []).find(q => q.name === k.name) : null;
            const a = !many && on.length ? (on[0].answers || {})[k.name] : null;
            const now = [
                many && on.length && !all_on ? `on ${on.map(e => numberOf(e.id)).join(', ')}` : '',
                first && first.paused ? `paused (${words(first.paused)})` : '',
                a && a.answer != null ? `${words(a.answer)}${a.stable_for ? ` ×${a.stable_for}` : ''}` : '',
            ].filter(Boolean).join(' · ');
            return `<li class="rf-q${cannot ? ' is-off' : ''}">
                      <label class="rf-pick"><input type="checkbox" data-q="${esc(k.name)}"${all_on ? ' checked' : ''}${on.length && !all_on ? ' data-some' : ''}${cannot || !embs.length ? ' disabled' : ''}>
                        <span class="rf-what">${esc(k.label || k.name)}</span></label>
                      ${from ? `<span class="rf-from" title="${esc(from[1])}">${esc(from[0])}</span>` : ''}
                      ${k.description ? `<span class="rf-meta rf-desc" title="${esc(k.description)}">${esc(k.description)}</span>` : ''}
                      ${cannot || cost ? `<span class="rf-meta rf-cost">${esc(cannot ? `Not available: ${cannot}` : cost)}</span>` : ''}
                      ${now ? `<span class="rf-meta rf-now">${esc(now)}</span>` : ''}
                    </li>`;
        }).join('') || '<li class="rf-empty">What perception can read has not been listed yet.</li>';
        // Ticked on some of the selected and not on others.
        host.querySelectorAll('input[data-some]').forEach(b => { b.indeterminate = true; });

        // In someone's own words: on its embryo, not in the catalogue.
        const own = new Map();
        embs.forEach(e => (e.questions || []).filter(q => q.custom).forEach(q => {
            if (!own.has(q.name)) own.set(q.name, { q, on: [] });
            own.get(q.name).on.push(e);
        }));
        host.querySelector('[data-rf="own"]').innerHTML = [...own.values()].map(({ q, on }) => {
            const what = q.asked || q.label || q.name;
            const a = !many ? (on[0].answers || {})[q.name] : null;
            const meta = [
                many ? `on ${on.map(e => numberOf(e.id)).join(', ')}` : '',
                q.every > 1 ? `every ${q.every} timepoints` : 'every timepoint',
                q.paused ? `paused (${words(q.paused)})` : '',
                a && a.answer != null ? `${words(a.answer)}${a.stable_for ? ` ×${a.stable_for}` : ''}` : '',
            ].filter(Boolean).join(' · ');
            return `<li class="rf-q rf-asked${q.paused ? ' is-paused' : ''}" data-q="${esc(q.name)}">
                      <span class="rf-what" title="${esc(what)}">${esc(what)}</span>
                      <span class="rf-meta">${esc(meta)}</span>
                      <button class="rp-btn rp-del" type="button" data-drop="${esc(q.name)}"
                        title="Stop asking this" aria-label="Stop asking: ${esc(what)}">×</button>
                    </li>`;
        }).join('');

        if (focus) {
            const again = [...host.querySelectorAll('input[data-q], button')].find(el => keyOf(el) === focus);
            if (again) again.focus();
        }
    }

    return { mount, render };
})();
