"""What an embryo is read for, on every surface that shows it.

A run answers each embryo's standing questions on every volume. The Sessions
page draws each question's answers as a strip on the embryo's card, marked at
the moment the page's scrubber is on; the live tile says the current answers;
the embryo's panel has the same strips, each reading opened in full; Operate
lists what perception can read as checkboxes and changes several embryos
through the one route; a rule that only watches says what it would have done. Launched as the other
browser tests are: the real app, offline, on a storage root of its own, with
the session `just seed` writes.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from gently.core.file_store import FileStore
from gently.harness import questions
from gently.settings import settings

sync_api = pytest.importorskip("playwright.sync_api")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import seed_demo_session  # noqa: E402

WATCHED = seed_demo_session.ASKED
DRIFT = "Where is the embryo in the field?"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _seed(root: Path) -> str:
    """The demo session, and on top of it the two shapes it has no embryo for:
    a question in free words that is no longer asked, and an embryo given
    no role."""
    store = FileStore(root)
    # The seed stages its volumes under the settings' root.
    original = settings.storage
    object.__setattr__(settings, "storage", dataclasses.replace(original, base_path=root))
    try:
        sid = seed_demo_session.seed(store, n_embryos=4, n_timepoints=12, seed_val=7)
    finally:
        object.__setattr__(settings, "storage", original)
    for t, where in enumerate(
        ["centre", "centre", "left of centre", "left", "far left", "at the edge", "half out", "out"]
    ):
        store.append_investigation(
            sid,
            "e03",
            questions.reading(
                questions.slug(DRIFT), asked=DRIFT, answer=where, timepoint=t, by="run"
            ),
        )
    store.register_embryo(sid, "e05", role="unassigned")
    _a_run_with_rules(store, sid)
    return sid


def _a_run_with_rules(store: FileStore, sid: str) -> None:
    """A finished run's checkpoint and timeline, as the orchestrator leaves
    them: one rule that acted, and one that only watched."""
    folder = store._require_session_dir(sid)
    started = datetime.now() - timedelta(hours=1)
    rules = [
        {"name": "comma_speedup", "trigger_stage": "comma", "new_interval_seconds": 60},
        {
            "name": "test_onset_speedup",
            "trigger_stage": "lit_up",
            "trigger_question": "reporter_signal",
            "trigger_answer": "lit_up",
            "new_interval_seconds": 60,
            "watch_only": True,
        },
    ]
    (folder / "timelapse.yaml").write_text(
        yaml.safe_dump(
            {
                "status": "stopped",
                "started_at": started.isoformat(),
                "base_interval_seconds": 120,
                "interval_rules": rules,
                "question_budget": {"spent": True},
                "embryos": {e: {"interval_seconds": 120} for e in ("e01", "e02")},
            }
        ),
        encoding="utf-8",
    )
    fired = [
        ("e01", 600, {"rule_name": "comma_speedup", "watch_only": False, "would_have": None}),
        (
            "e02",
            1200,
            {
                "rule_name": "test_onset_speedup",
                "trigger_question": "reporter_signal",
                "trigger_answer": "lit_up",
                "watch_only": True,
                "would_have": "changed the interval from 120 s to 60 s",
            },
        ),
    ]
    with (folder / "timeline.jsonl").open("a", encoding="utf-8") as f:
        for n, (embryo, after, data) in enumerate(fired):
            line = {
                "event_id": f"fired-{n}",
                "event_type": "timelapse",
                "event_subtype": "trigger_fired",
                "timestamp": (started + timedelta(seconds=after)).isoformat(),
                "session_id": sid,
                "embryo_id": embryo,
                "data": {"embryo_id": embryo, **data},
            }
            f.write(json.dumps(line) + "\n")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    root = tmp_path_factory.mktemp("gently-read-for")
    sid = _seed(root)
    port = _free_port()
    log = (root / "launch.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "launch_gently.py", "--offline", "--no-api", "--no-auth", "--no-browser"],
        cwd=REPO,
        env={
            **os.environ,
            "GENTLY_STORAGE_PATH": str(root),
            "GENTLY_VIZ_PORT": str(port),
            # A port nothing listens on: never a device layer that happens to be up.
            "GENTLY_DEVICE_PORT": str(_free_port()),
            "ANTHROPIC_API_KEY": "",
            "GENTLY_NO_AUTH": "1",
        },
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://localhost:{port}"
    try:
        deadline = time.time() + 90
        while True:
            try:
                # Past the launch gate by resuming the seeded session, never by
                # the gate's own button: that writes the repo's choices.
                urllib.request.urlopen(
                    urllib.request.Request(
                        f"{url}/api/sessions/{sid}/resume", data=b"", method="POST"
                    ),
                    timeout=30,
                ).read()
                break
            except Exception:
                if proc.poll() is not None or time.time() > deadline:
                    pytest.fail(f"no app on {url}:\n{(root / 'launch.log').read_text()[-3000:]}")
                time.sleep(0.5)
        yield {"url": url, "root": root, "sid": sid}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except sync_api.Error as exc:
            pytest.skip(f"no browser to drive here ({str(exc).splitlines()[0]})")
        yield b
        b.close()


@pytest.fixture
def page(browser, app):
    ctx = browser.new_context(viewport={"width": 1500, "height": 950})
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    yield pg
    ctx.close()
    assert not errors, errors


def _shot(page, name):
    out = os.environ.get("READINGS_SHOTS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(out) / f"{name}.png"))
        # And the same surface in the dark, to be looked at.
        page.evaluate("ThemeManager.setTheme('dark')")
        page.wait_for_timeout(700)  # the theme's colours ease in
        page.screenshot(path=str(Path(out) / f"{name}-dark.png"))
        page.evaluate("ThemeManager.setTheme('light')")


def _call(app, method, path, body=None):
    req = urllib.request.Request(
        f"{app['url']}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _known(app):
    """What perception can read on every volume, as the app lists it."""
    return _call(app, "GET", "/api/questions")[1]["questions"]


def _cards(page, app):
    page.goto(f"{app['url']}/#sessions:{app['sid']}", wait_until="domcontentloaded")
    page.locator('.session-tabs .tab[data-tab="embryos"]').click(timeout=20_000)
    page.wait_for_selector(".embryo-card", timeout=20_000)
    return page.locator(".embryo-card")


def _strip(card, name):
    return card.locator(f'.q-strip[data-q="{name}"]')


# ---- the Sessions page: a strip per standing question -------------------------


def test_a_card_has_a_strip_for_each_question_the_embryo_is_read_for(page, app):
    cards = _cards(page, app)

    # The stage alone: its answer, how long it has held, its ramp and its term.
    stage = cards.nth(0).locator(".q-strip")
    assert stage.count() == 1
    assert stage.locator(".q-label").inner_text() == "Stage"
    assert stage.locator(".q-answer").inner_text() == "hatching"
    assert stage.locator(".q-stable").inner_text() == "×2"
    assert stage.locator(".stage-bar-key span").all_inner_texts() == ["t0 bean", "hatching t11"]
    assert stage.locator(".stage-bar span").count() == 6
    assert "t0–t1 · bean" in stage.locator(".stage-bar span").first.get_attribute("title")
    # No statement of confidence anywhere on the page.
    assert "%" not in cards.nth(0).locator(".q-strip, .asked").first.inner_text()
    assert page.locator(".embryo-conf").count() == 0

    # A reporter, and no stage: its answers were never stages and draw as none.
    reporter = cards.nth(1).locator(".q-strip")
    assert reporter.count() == 1
    assert reporter.locator(".q-label").inner_text() == "Reporter signal"
    assert reporter.locator(".q-answer").inner_text() == "lit up saturating"
    assert reporter.locator(".q-stable").inner_text() == "×2"
    fills = reporter.locator(".stage-bar span").evaluate_all(
        "els => els.map(e => e.style.background)"
    )
    # Coloured by the order of the question's own answers, from the one palette.
    assert fills == ["var(--q-1)", "var(--q-2)", "var(--q-3)", "var(--q-4)"]
    assert reporter.locator(".stage-ontology").count() == 0

    # The stage and two questions in words: one asked every other timepoint,
    # one no longer asked whose answers were free text.
    both = cards.nth(2)
    assert both.locator(".q-strip .q-label").all_inner_texts() == ["Stage", WATCHED, DRIFT]
    watched = _strip(both, questions.slug(WATCHED))
    assert watched.locator(".q-answer").inner_text() == "yes"
    assert watched.locator(".q-stable").inner_text() == "×2"
    # The run's budget for questions in words is spent: it says so.
    assert watched.locator(".q-note").all_inner_texts() == [
        "every 2 timepoints",
        "paused (budget)",
    ]
    drift = _strip(both, questions.slug(DRIFT))
    assert drift.locator(".q-note").all_inner_texts() == ["no longer asked"]
    # More answers than colours: where it changed, and the latest in words.
    assert drift.locator(".stage-bar.is-changes span").count() == 7
    assert drift.locator(".q-answer").inner_text() == "out"
    assert "6 changes" in drift.locator(".stage-bar-key").inner_text()

    # Marked and given no role: staged, and not read yet. No bar is drawn of nothing.
    unread = cards.nth(4).locator(".q-strip")
    assert unread.locator(".q-label").all_inner_texts() == ["Stage"]
    assert unread.locator(".q-answer.is-none").inner_text() == "no answer yet"
    assert unread.locator(".stage-bar, .q-stable").count() == 0
    _shot(page, "cards")


def test_the_scrubber_marks_each_strip_and_says_what_was_read_then(page, app):
    cards = _cards(page, app)
    stage = cards.nth(0).locator(".q-strip")
    watched = _strip(cards.nth(2), questions.slug(WATCHED))
    # At the newest moment the head already says it.
    assert not stage.locator(".q-at").is_visible()
    assert not stage.locator(".q-mark").is_visible()

    page.locator("#session-scrub-in").fill("5")
    assert stage.locator(".q-at").inner_text() == "t5: 1.5fold"
    assert cards.nth(1).locator(".q-at").inner_text() == "t5: weak signal"
    # Asked every other timepoint: the newest answer at or before the moment.
    assert watched.locator(".q-at").inner_text() == "t4: no"
    # The mark sits on the reading: the sixth of twelve.
    left = stage.locator(".q-mark").evaluate("el => parseFloat(el.style.left)")
    assert left == pytest.approx(100 * 5.5 / 12)
    assert stage.locator(".q-mark").is_visible()
    _shot(page, "scrubbed")

    # A one-off question's timepoint is a way to its moment.
    page.locator("#session-scrub-in").fill("2")
    cards.nth(0).locator("button.asked-t").click()
    assert page.locator("#session-scrub-at").inner_text() == "t 11 of 11"
    assert not cards.nth(0).locator(".asked-one").first.evaluate("el => el.open")


# ---- the live tiles: the current answers --------------------------------------


def _tiles(page, app):
    page.goto(app["url"], wait_until="domcontentloaded")
    page.locator('nav button[data-tab="embryos"]').click()
    # The answers come with the server's replay, the questions' names with the embryo list.
    page.locator('.embryo-tile[data-embryo-id="e02"] .tile-answer').filter(
        has_text="Reporter signal"
    ).wait_for(timeout=20_000)
    return lambda eid: page.locator(f'.embryo-tile[data-embryo-id="{eid}"]')


def _reading(embryo, question, answer, stable, **more):
    return {
        "embryo_id": embryo,
        "timepoint": 12,
        "question": question,
        "answer": answer,
        "by": "run",
        "stable_for": stable,
        **more,
    }


def test_a_tile_says_the_current_answers_and_a_page_opened_later_says_the_same(page, app, browser):
    tile = _tiles(page, app)
    watched = questions.slug(WATCHED)
    label = WATCHED[:57] + "..."

    def said(of):
        return {
            eid: of(eid).locator(".tile-answer").all_inner_texts() for eid in ("e01", "e02", "e03")
        }

    # What the session's files hold, replayed by the server to a page that
    # was not there when the readings were taken.
    opened = said(tile)
    assert opened == {
        "e01": [],
        "e02": ["Reporter signal: lit up saturating ×2"],
        "e03": [f"{label}: yes ×2"],
    }
    # A reporter embryo has no stage, and is not drawn one.
    assert tile("e02").locator(".tile-stage, .stage-bar").count() == 0
    assert tile("e01").locator(".tile-stage").inner_text() == "Hatching"
    assert tile("e01").locator(".stage-bar span").count() == 12
    # The stage bar is the stage's alone: the other question's readings are not cells of it.
    assert tile("e03").locator(".stage-bar span").count() == 12

    # A reporter reading and a custom one arrive, as the run emits them.
    lit = {"stage": "lit_up", "detector_name": "dopaminergic_signal", "custom": False}
    page.evaluate(
        "evs => evs.forEach(e => ClientEventBus.emit('DETECTOR_EVALUATED', e))",
        [
            _reading("e02", "reporter_signal", "lit_up", 3, **lit),
            _reading("e03", watched, "no", 1, custom=True, detector_name="ask_perception"),
            # A question put once is not the embryo's current answer.
            {**_reading("e01", "ask", "It is fine.", None), "by": "agent"},
        ],
    )
    assert said(tile) == {
        "e01": [],
        "e02": ["Reporter signal: lit up ×3"],
        "e03": [f"{label}: no ×1"],
    }
    assert tile("e02").locator(".tile-stage, .stage-bar").count() == 0
    assert tile("e03").locator(".stage-bar span").count() == 12
    _shot(page, "tiles")

    # A reading that came back after a newer one is for the record: the tile
    # keeps the answer it has, and how long it has held.
    page.evaluate(
        "evs => evs.forEach(e => ClientEventBus.emit('DETECTOR_EVALUATED', e))",
        [
            {
                **_reading("e02", "reporter_signal", "no_signal", 1, **lit),
                "timepoint": 11,
                "late": True,
            },
            {**_reading("e03", watched, "yes", 1, custom=True), "timepoint": 11, "late": True},
            {
                **_reading("e01", "stage", "bean", 1, stage="bean", detector_name="perception"),
                "timepoint": 5,
                "late": True,
            },
        ],
    )
    assert said(tile)["e02"] == ["Reporter signal: lit up ×3"]
    assert said(tile)["e03"] == [f"{label}: no ×1"]
    assert tile("e01").locator(".tile-stage").inner_text() == "Hatching"

    # A built-in question that is not the stage and comes with no detector's
    # word (its event has no `stage`): a line of the tile, never a cell of
    # the stage bar, never the stage.
    other = next(q for q in _known(app) if q["name"] not in ("stage", "reporter_signal"))
    assert _call(app, "PUT", "/api/embryos/e01/questions", {"watch": other["name"]})[0] == 200
    line = tile("e01").locator(".tile-answer")
    line.filter(has_text="no answer yet").wait_for(timeout=10_000)
    page.evaluate(
        "e => ClientEventBus.emit('DETECTOR_EVALUATED', e)",
        _reading("e01", other["name"], "no", 4, custom=False, detector_name="perception"),
    )
    assert line.all_inner_texts() == [f"{other['label']}: no ×4"]
    assert tile("e01").locator(".tile-stage").inner_text() == "Hatching"
    assert tile("e01").locator(".stage-bar span").count() == 12
    assert _call(app, "PUT", "/api/embryos/e01/questions", {"drop": other["name"]})[0] == 200
    line.wait_for(state="detached")

    # Another page, opened now with nothing of its own kept: the server's replay.
    ctx = browser.new_context(viewport={"width": 1500, "height": 950})
    try:
        assert said(_tiles(ctx.new_page(), app)) == opened
    finally:
        ctx.close()


# ---- Operate: what an embryo is read for, and changing it ---------------------


def _read_for(page, app, pane="scope", host="#op-erail-readfor", roster="#op-erail-list"):
    page.goto(app["url"], wait_until="domcontentloaded")
    page.locator('nav button[data-tab="devices"]').click()
    page.locator(f'button.view-btn[data-view="{pane}"]').click()
    panel = page.locator(host)
    # (In Scope's rail the panel is a card that is folded until an embryo is selected.)
    panel.locator("input[data-q]").first.wait_for(state="attached", timeout=20_000)

    def row(embryo):
        return page.locator(f'{roster} [data-embryo="{embryo}"]')

    return panel, row


def _pick(panel, *embryos):
    """The panel's own embryo buttons: these pressed, and no other."""

    def pressed():
        return panel.locator('[data-for][aria-pressed="true"]').evaluate_all(
            "els => els.map(e => e.dataset.for)"
        )

    for e in embryos:
        if e not in pressed():
            panel.locator(f'[data-for="{e}"]').click()
    for e in pressed():
        if e not in embryos:
            panel.locator(f'[data-for="{e}"]').click()
    assert pressed() == sorted(embryos)


def _own(app, embryo):
    profile = FileStore(app["root"]).get_embryo(app["sid"], embryo).get("profile", {})
    return profile.get("questions")


def test_a_built_in_question_is_ticked_onto_two_embryos_at_once(page, app):
    known = _known(app)
    panel, row = _read_for(page, app)
    boxes = panel.locator("input[data-q]")
    # Everything perception can read is there to tick, by its label, with what it is.
    assert boxes.evaluate_all("els => els.map(e => e.dataset.q)") == [q["name"] for q in known]
    assert panel.locator(".rf-pick .rf-what").all_inner_texts() == [q["label"] for q in known]
    for q in known:
        line = panel.locator(".rf-q", has=page.locator(f'input[data-q="{q["name"]}"]'))
        assert line.locator(".rf-desc").inner_text() == q["description"]
        if q["source"] != "volume":
            # Listed, and said why it cannot be ticked.
            assert line.locator("input").is_disabled()
            assert "Not available" in line.locator(".rf-cost").inner_text()
        elif q["cost"] != "low":
            assert "a model call per volume" in line.locator(".rf-cost").inner_text()

    # In the rail it is a card that folds like the others there. It starts
    # folded: one line saying what the selected embryo is read for, and the
    # embryo list over it has the room.
    card = page.locator(".op-rail-readfor")
    summary = page.locator("#op-erail-readfor-summary")
    row("e02").locator(".rp-label").click()
    assert panel.is_hidden()
    assert summary.inner_text() == "Embryo 02: reporter signal"
    for width, height in ((1500, 950), (1366, 768)):
        page.set_viewport_size({"width": width, "height": height})
        # Over the folded card the list shows all five embryos on the
        # desktop screen, and most of them on a laptop's.
        box = page.locator("#op-erail-list").bounding_box()
        rows = [r.bounding_box() for r in page.locator("#op-erail-list [data-embryo]").all()]
        seen = [r for r in rows if r["y"] + r["height"] <= box["y"] + box["height"] + 1]
        assert len(seen) >= (5 if height == 950 else 3), (width, height, len(seen))
        _shot(page, f"read-for-scope-folded-{width}x{height}")
    # Opened, it is the catalogue; the rig keeps the choice (config/rail_cards.json).
    card.get_by_role("button", name="Show").click()
    panel.locator("input[data-q]").first.wait_for(timeout=10_000)
    assert summary.is_hidden()
    page.wait_for_function(
        "() => fetch('/api/ui/rail-cards').then(r => r.json()).then(d => d.cards.readfor === true)"
    )
    _shot(page, "read-for-scope-open-1366x768")
    page.set_viewport_size({"width": 1500, "height": 950})
    # One embryo: what its role gives it is ticked, and marked as the role's.
    row("e01").locator(".rp-label").click()
    assert "Embryo 01" in panel.locator(".rf-who").inner_text()
    assert boxes.evaluate_all("els => els.filter(e => e.checked).map(e => e.dataset.q)") == [
        "stage"
    ]
    stage = panel.locator(".rf-q", has=page.locator('input[data-q="stage"]'))
    assert stage.locator(".rf-from").inner_text() == "role"
    assert row("e01").locator(".rp-reads").inner_text() == "stage"
    # The embryo with a question of its own lists it by its words, with how often.
    row("e03").locator(".rp-label").click()
    asked = panel.locator(".rf-asked")
    assert asked.locator(".rf-what").all_inner_texts() == [WATCHED]
    assert "every 2 timepoints" in asked.locator(".rf-meta").inner_text()
    assert row("e03").locator(".rp-reads").inner_text().startswith("stage, ")

    # Two embryos selected the way the list selects several: one tick, both changed.
    row("e01").locator(".rp-label").click()
    row("e04").locator(".rp-label").click(modifiers=["Control"])
    assert "2 embryos" in panel.locator(".rf-who").inner_text()
    add = next(q for q in known if q["name"] != "stage" and q["source"] == "volume")
    panel.get_by_label(add["label"], exact=True).check()
    for embryo in ("e01", "e04"):
        row(embryo).locator(".rp-reads", has_text=add["label"].lower()).wait_for(timeout=10_000)
        assert row(embryo).locator(".rp-reads").inner_text() == f"stage, {add['label'].lower()}"
        assert _own(app, embryo) == [{"name": add["name"], "every": 1}]
    line = panel.locator(".rf-q", has=page.locator(f'input[data-q="{add["name"]}"]'))
    assert line.locator(".rf-from").inner_text() == "own"
    assert stage.locator(".rf-from").inner_text() == "role"
    _shot(page, "read-for")

    # On one and not the other, the box is neither ticked nor clear.
    assert _call(app, "PUT", "/api/embryos/e04/questions", {"drop": add["name"]})[0] == 200
    page.wait_for_function(
        'n => document.querySelector(`#op-erail-readfor input[data-q="${n}"]`).indeterminate',
        arg=add["name"],
    )
    # Cleared, it is taken off every one that had it.
    box = panel.get_by_label(add["label"], exact=True)
    box.check()
    row("e04").locator(".rp-reads", has_text=add["label"].lower()).wait_for(timeout=10_000)
    box.uncheck()
    for embryo in ("e01", "e04"):
        row(embryo).locator(".rp-reads", has_text=add["label"].lower()).wait_for(state="detached")
        assert _own(app, embryo) is None

    _shot(page, "read-for-scope")

    # The same panel under Acquisition's table, on the same selection. With a
    # run's rows showing there, its own embryo buttons are how one is picked.
    page.locator('button.view-btn[data-view="acquire"]').click()
    acq = page.locator("#op-readfor")
    assert acq.locator(".rf-pick .rf-what").all_inner_texts() == [q["label"] for q in known]
    _pick(acq, "e02")
    assert "Embryo 02" in acq.locator(".rf-who").inner_text()
    assert acq.locator("input[data-q]").evaluate_all(
        "els => els.filter(e => e.checked).map(e => e.dataset.q)"
    ) == ["reporter_signal"]
    _pick(acq, "e01", "e02")
    assert "2 embryos" in acq.locator(".rf-who").inner_text()
    # Each is read for one thing the other is not: neither box is ticked.
    assert acq.locator("input[data-q]").evaluate_all(
        "els => els.filter(e => e.indeterminate).map(e => e.dataset.q)"
    ) == ["stage", "reporter_signal"]
    # The run's rows say what each embryo is read for, as the roster's do.
    run = page.locator('#op-runspine [data-run-id="e02"] .rp-reads')
    assert run.inner_text() == "reporter signal"
    _shot(page, "read-for-acquisition")


def test_a_question_in_words_is_added_refused_and_dropped_through_the_one_door(page, app):
    panel, _row = _read_for(page, app, pane="acquire", host="#op-readfor")
    row = lambda e: page.locator(f'#op-erail-list [data-embryo="{e}"]')  # noqa: E731
    _pick(panel, "e01")
    asked = panel.locator(".rf-asked .rf-what")
    assert asked.count() == 0

    panel.locator(".rf-add > summary").click()
    assert "model call for every volume" in panel.locator(".rf-note").inner_text()
    # The door refuses a single fixed answer, and its own words are shown.
    panel.get_by_label("The question, in words").fill("Is it twitching?")
    panel.get_by_label("Answers it must choose from").fill("yes")
    panel.get_by_role("button", name="Ask", exact=True).click()
    error = panel.locator(".rf-error")
    error.wait_for(state="visible")
    assert error.inner_text() == "answers must be two or more different words, or left out"
    assert asked.count() == 0
    _shot(page, "read-for-refused")

    panel.get_by_label("Answers it must choose from").fill("yes, no")
    panel.get_by_label("Every Nth timepoint").fill("2")
    panel.get_by_role("button", name="Ask", exact=True).click()
    # It comes back as the embryo list, not from the form.
    panel.locator(".rf-asked").wait_for(timeout=10_000)
    assert asked.all_inner_texts() == ["Is it twitching?"]
    assert "every 2 timepoints" in panel.locator(".rf-asked .rf-meta").inner_text()
    assert not error.is_visible()
    assert panel.get_by_label("The question, in words").input_value() == ""
    assert row("e01").locator(".rp-reads").text_content() == "stage, is it twitching?"
    assert _own(app, "e01") == [
        {
            "name": "is_it_twitching",
            "every": 2,
            "asked": "Is it twitching?",
            "choices": ["yes", "no"],
        }
    ]
    _shot(page, "read-for-own")

    # Another client of the same door (the agent's watch_for goes through the
    # same function): the list follows without a reload.
    status, _ = _call(app, "PUT", "/api/embryos/e01/questions", {"watch": "Is it cut off in z?"})
    assert status == 200
    page.wait_for_function("document.querySelectorAll('#op-readfor .rf-asked').length === 2")
    assert row("e01").locator(".rp-reads").text_content() == "stage, is it twitching? +1"
    # And the tile is told what the embryo is now read for.
    page.locator('nav button[data-tab="embryos"]').click()
    tile = page.locator('.embryo-tile[data-embryo-id="e01"] .tile-answer')
    assert tile.all_inner_texts() == [
        "Is it twitching? no answer yet",
        "Is it cut off in z? no answer yet",
    ]

    page.locator('nav button[data-tab="devices"]').click()
    for words in ("Is it cut off in z?", "Is it twitching?"):
        panel.get_by_role("button", name=f"Stop asking: {words}").click()
        panel.locator(".rf-what", has_text=words).wait_for(state="detached")
    assert asked.count() == 0
    assert _own(app, "e01") is None


# ---- the Embryos page: the selected embryo's panel ----------------------------


def test_the_embryos_panel_has_its_readings_at_three_depths(page, app):
    tile = _tiles(page, app)
    watched = questions.slug(WATCHED)
    tile("e03").click()
    panel = page.locator("#embryo-readings")
    panel.locator(".q-strip").first.wait_for(timeout=20_000)

    # The answer at a glance: a strip per standing question, as on the session's card.
    def strip(name):
        return panel.locator(f'.q-strip[data-q="{name}"]')

    assert panel.locator(".q-strip .q-label").all_inner_texts() == ["Stage", WATCHED, DRIFT]
    assert strip("stage").locator(".q-answer").inner_text() == "hatching"
    assert strip("stage").locator(".q-stable").inner_text().startswith("×")
    assert strip(watched).locator(".q-answer").inner_text() == "yes"
    assert strip(watched).locator(".q-stable").inner_text() == "×2"
    assert strip(watched).locator(".q-note").all_inner_texts() == [
        "every 2 timepoints",
        "paused (budget)",
    ]
    assert strip(questions.slug(DRIFT)).locator(".q-note").all_inner_texts() == ["no longer asked"]
    assert "%" not in panel.inner_text()

    # What it rests on: the stage's readings, read when the list is opened.
    assert strip("stage").locator(".asked-one").count() == 0
    strip("stage").locator(".q-readings > summary").click()
    each = strip("stage").locator(".asked-one")
    each.first.wait_for(timeout=10_000)
    assert each.count() == 12
    assert each.first.locator(".asked-t").inner_text() == "t11"
    assert each.first.locator(".asked-answer").inner_text() == "hatching"
    each.first.locator(":scope > summary").click()
    assert "consistent with hatching" in each.first.locator(".asked-body p").inner_text()
    # The full trail: what it looked at and what it cost.
    cost = each.first.locator(".asked-looks > summary")
    # (As the run keeps them: the model, what the reading cost and how long it took.)
    assert re.fullmatch(r"0 looks · \$0\.\d{3} · \d+ s · seeded-model", cost.inner_text())
    cost.click()
    assert "%" not in panel.inner_text() and "confidence" not in panel.inner_text().lower()
    _shot(page, "embryo-panel")

    # A reading that failed lands: the strip keeps its answer, the list says
    # it failed and why, and what was open stays open.
    strip(watched).locator(".q-readings > summary").click()
    strip(watched).locator(".asked-one").first.wait_for(timeout=10_000)
    assert strip(watched).locator(".asked-one").count() == 6
    FileStore(app["root"]).append_investigation(
        app["sid"],
        "e03",
        questions.reading(
            watched,
            asked=WATCHED,
            answer=None,
            timepoint=11,
            by="run",
            status="failed",
            stated_confidence=0.9,
            trace={"error": "the model did not answer"},
        ),
    )
    page.evaluate(
        "e => ClientEventBus.emit('DETECTOR_EVALUATED', e)",
        {"embryo_id": "e03", "timepoint": 11, "question": watched, "by": "run", "custom": True},
    )
    failed = strip(watched).locator(".asked-one.is-failed")
    failed.wait_for(timeout=10_000)
    assert strip(watched).locator(".asked-one").count() == 7
    assert failed.locator(".asked-answer").inner_text() == "failed: the model did not answer"
    assert strip(watched).locator(".q-answer").inner_text() == "yes"
    assert each.count() == 12
    assert each.first.locator(".asked-body").is_visible()
    failed.scroll_into_view_if_needed()
    _shot(page, "embryo-panel-failed")

    # What was asked of it once is under them, and one that lands now joins it.
    tile("e01").click()
    once = panel.locator(".asked > .asked-one")
    once.first.wait_for(timeout=10_000)
    had = once.count()
    assert panel.locator(".embryo-readings-title").all_inner_texts() == ["READ FOR", "ASKED ONCE"]
    FileStore(app["root"]).append_investigation(
        app["sid"],
        "e01",
        questions.reading("ask", asked="Is it drifting?", answer="No.", timepoint=11, by="agent"),
    )
    page.evaluate(
        "e => ClientEventBus.emit('DETECTOR_EVALUATED', e)",
        {"embryo_id": "e01", "by": "agent", "detector_name": "ask_perception", "question": "ask"},
    )
    page.wait_for_function(
        "n => document.querySelectorAll('#embryo-readings .asked > .asked-one').length === n",
        arg=had + 1,
    )
    assert once.first.locator(".asked-answer").inner_text() == "No."


def test_a_reporters_word_is_never_shown_as_a_stage(page, app):
    tile = _tiles(page, app)
    tile("e02").click()
    # The panel's header: the answer with its question, not "lit up" as a stage.
    said = page.locator("#reasoning-panel .reasoning-sentence").inner_text()
    assert said.startswith("Reporter signal: lit up saturating ×2")
    assert page.locator("#reasoning-panel .stage-jump").count() == 0
    # Its readings are its one question's, drawn as any question's are.
    strip = page.locator("#embryo-readings .q-strip")
    strip.first.wait_for(timeout=10_000)
    assert strip.locator(".q-label").all_inner_texts() == ["Reporter signal"]
    assert strip.locator(".q-answer").inner_text() == "lit up saturating"
    # The timeline's dots and the timepoint's own verdict: the answer with its
    # question, in the question's palette, not on the stage's ramp.
    dots = page.locator("#reasoning-panel .eval-dot")
    assert dots.count() == 12
    assert dots.last.get_attribute("title") == "t11 · Reporter signal: lit up saturating"
    assert "stage-" not in (dots.last.get_attribute("class") or "")
    assert "var(--q-" in dots.last.locator(".eval-dot-swatch").get_attribute("style")
    verdict = page.locator("#reasoning-panel .verdict-stage")
    assert verdict.text_content() == "Reporter signal: lit up saturating"
    assert "var(--q-" in verdict.get_attribute("style")
    _shot(page, "embryo-panel-reporter")
    # A staged embryo keeps the ramp, and nowhere is perception's own
    # confidence said: the seeded predictions each carry one.
    tile("e01").click()
    staged = page.locator("#reasoning-panel .verdict-stage")
    staged.filter(has_text="Hatching").wait_for(timeout=10_000)
    assert "stage-hatching" in page.locator("#reasoning-panel .eval-dot").last.get_attribute(
        "class"
    )
    said = page.locator("#reasoning-panel").inner_text().lower()
    assert "confidence" not in said and "%" not in said
    _shot(page, "embryo-panel-staged")
    # The table: the stage column says the same, and a staged embryo its stage.
    page.locator('#view-switcher button.view-btn[data-view="board"]').click()
    row = page.locator('.board-row[data-embryo-id="e02"] .board-col-stage')
    assert row.inner_text().strip() == "Reporter signal: lit up saturating ×2"
    staged = page.locator('.board-row[data-embryo-id="e01"] .board-col-stage').inner_text()
    assert "Hatching" in staged
    _shot(page, "embryo-table")
    page.locator('#view-switcher button.view-btn[data-view="vitals"]').click()

    def strip(embryo):
        return page.locator(f'.vitals-strip[data-embryo-id="{embryo}"]')

    # A reporter: its question's answers along time, in the strip every page
    # draws; no stage chart, and no judgement of a progress it does not have.
    strip("e02").locator(".q-strip").wait_for(timeout=10_000)
    assert strip("e02").locator(".q-label").inner_text() == "Reporter signal"
    assert strip("e02").locator(".q-answer").inner_text() == "lit up saturating"
    assert (
        strip("e02").locator(".vitals-chart, .vitals-point, .vitals-status, .vitals-stage").count()
        == 0
    )
    # A staged embryo: the chart, how long the stage has held where the
    # confidence word was, the badge; and no strip repeating the stage.
    assert strip("e01").locator(".vitals-point").count() == 12
    held = strip("e01").locator(".vitals-conf").inner_text()
    assert held.startswith("×") and held[1:].isdigit()
    assert strip("e01").locator(".vitals-status").count() == 1
    assert strip("e01").locator(".q-strip").count() == 0
    # Read for the stage and for more: both.
    assert strip("e03").locator(".vitals-point").count() == 12
    assert strip("e03").locator(".q-strip .q-label").all_inner_texts() == [WATCHED, DRIFT]
    # Nothing read yet says so.
    assert strip("e05").locator(".vitals-none").inner_text() == "No readings yet."
    assert strip("e05").locator(".vitals-chart, .vitals-status").count() == 0
    said = page.locator("#view-vitals").inner_text().lower().split()
    assert not {"high", "medium", "low", "confidence"} & set(said)
    _shot(page, "embryo-vitals")


def test_the_film_view_says_each_cell_by_its_question(page, app):
    """Film has no button on the Embryos page any more. It is still the page
    someone opens on who chose it in Settings ("Embryos opens on: Film"), and
    one of the Atrium's views."""
    page.goto(app["url"], wait_until="domcontentloaded")
    page.evaluate("SettingsStore.set('defaultView', 'filmstrip')")
    page.reload(wait_until="domcontentloaded")
    page.locator('nav button[data-tab="embryos"]').click()
    film = page.locator("#view-filmstrip")
    rows = film.locator(".filmstrip-row:not(.filmstrip-bf-row)")
    rows.first.wait_for(timeout=20_000)
    # (The questions' labels come with the embryo list, a moment after the rows.)
    film.locator(".filmstrip-stage", has_text=re.compile("Reporter signal")).wait_for(
        timeout=10_000
    )

    staged, reporter = rows.nth(0), rows.nth(1)
    assert staged.locator(".filmstrip-name").inner_text() == "e01"
    assert staged.locator(".filmstrip-stage").inner_text() == "Hatching"
    cells = staged.locator(".filmstrip-cell")
    assert cells.count() == 12
    assert cells.last.get_attribute("title") == "T11 — Hatching"
    assert cells.last.locator(".filmstrip-stage-label").inner_text() == "Hatching"

    assert (
        reporter.locator(".filmstrip-stage").inner_text() == "Reporter signal: lit up saturating ×2"
    )
    cells = reporter.locator(".filmstrip-cell")
    assert cells.count() == 12
    # A cell's tooltip says the answer with its question; under it, the word.
    assert cells.last.get_attribute("title") == "T11 — Reporter signal: lit up saturating"
    assert cells.last.locator(".filmstrip-stage-label").inner_text() == "lit up saturating"
    # In the question's palette, as its strip has it; a stage on the ramp.
    colour = "e => getComputedStyle(e).color"
    palette = page.evaluate(
        "() => [1,2,3,4,5,6].map(n => { const i = document.createElement('i');"
        " i.style.color = `var(--q-${n})`; document.body.append(i);"
        " const c = getComputedStyle(i).color; i.remove(); return c; })"
    )
    label = cells.last.locator(".filmstrip-stage-label")
    assert label.evaluate(colour) in palette
    assert cells.first.locator(".filmstrip-stage-label").evaluate(colour) in palette
    assert staged.locator(".filmstrip-stage-label").last.evaluate(colour) not in palette
    words = " ".join(
        c.get_attribute("title") for c in film.locator(".filmstrip-cell").all()
    ).lower()
    assert not {"high", "medium", "low", "confidence"} & set(words.replace("—", " ").split())
    _shot(page, "film")


def test_the_budget_running_out_shows_as_paused_at_once(page, app):
    panel, _row = _read_for(page, app, pane="acquire", host="#op-readfor")
    _pick(panel, "e03")
    assert panel.locator(".rf-asked.is-paused").count() == 0

    # What the app's embryo list says once the run has paused them (the
    # orchestrator marks every embryo when the budget is spent).
    def paused(route):
        got = route.fetch().json()
        for e in got["embryos"]:
            for q in e["questions"]:
                if q["custom"]:
                    q["paused"] = "budget"
        route.fulfill(json=got)

    page.route("**/api/embryos/current", paused)
    page.evaluate(
        "e => ClientEventBus.emit('QUESTION_BUDGET_SPENT', e)",
        {"spent_usd": 1.0, "budget_usd": 1.0, "message": "Custom standing questions are paused"},
    )
    asked = panel.locator(".rf-asked.is-paused")
    asked.wait_for(timeout=10_000)
    assert "paused (budget)" in asked.locator(".rf-meta").inner_text()
    _shot(page, "read-for-paused")
    page.locator('nav button[data-tab="embryos"]').click()
    line = page.locator('.embryo-tile[data-embryo-id="e03"] .tile-answer')
    assert line.inner_text().endswith("· paused (budget)")
    # The stage is not paid for from that budget.
    assert page.locator('.embryo-tile[data-embryo-id="e01"] .tile-answer.is-paused').count() == 0
    page.locator('.embryo-tile[data-embryo-id="e03"]').click()
    notes = page.locator(f'#embryo-readings .q-strip[data-q="{questions.slug(WATCHED)}"] .q-note')
    notes.first.wait_for(timeout=10_000)
    assert "paused (budget)" in notes.all_inner_texts()


# ---- a question put once, and a rule that only watches ------------------------


def test_a_one_off_answer_shows_on_the_open_session_without_reopening_it(page, app):
    cards = _cards(page, app)
    assert cards.nth(1).locator(".asked-one").count() == 0
    # The agent asks once: the record lands, and its event arrives.
    FileStore(app["root"]).append_investigation(
        app["sid"],
        "e02",
        questions.reading("ask", asked="Is it in focus?", answer="Yes.", timepoint=11, by="agent"),
    )
    event = {"embryo_id": "e02", "by": "agent", "detector_name": "ask_perception"}
    # Another session's answer is not this page's.
    page.evaluate("e => ClientEventBus.emit('DETECTOR_EVALUATED', e)", {**event, "session_id": "x"})
    page.evaluate(
        "e => ClientEventBus.emit('DETECTOR_EVALUATED', e)", {**event, "session_id": app["sid"]}
    )
    answer = page.locator(".embryo-card").nth(1).locator(".asked-one .asked-answer")
    answer.wait_for(timeout=10_000)
    assert answer.all_inner_texts() == ["Yes."]


def test_a_rule_that_only_watches_says_what_it_would_have_done(page, app):
    page.goto(app["url"], wait_until="domcontentloaded")
    page.locator('nav button[data-tab="experiment"]').click()
    rules = page.locator("#run-root .run-rule")
    rules.first.wait_for(timeout=20_000)
    # The rule is listed with the question and the answer it triggers on, and as watching.
    watching = page.locator("#run-root .run-rule.is-watch")
    assert watching.count() == 1 and rules.count() == 2
    assert watching.locator(".run-watch").inner_text() == "watch only"
    assert "when reporter_signal = lit_up" in watching.inner_text()
    # What it would have done, where the rule that acted says it fired.
    would = page.locator("#run-root .run-fired.is-watch")
    assert would.all_inner_texts() == [
        "would have changed the interval from 120 s to 60 s on e02 at 20:00: nothing changed"
    ]
    acted = page.locator("#run-root .run-fired:not(.is-watch)")
    assert acted.all_inner_texts() == ["fired on e01 at 10:00"]
    assert "fired" not in would.inner_text()
    _shot(page, "watch-only")

    # The event log: the same firing, as it arrives.
    page.evaluate(
        "d => addEventToTable({event_type: 'TRIGGER_FIRED', source: 'timelapse_orchestrator',"
        " timestamp: new Date().toISOString(), data: d})",
        {
            "embryo_id": "e02",
            "rule_name": "test_onset_speedup",
            "watch_only": True,
            "would_have": "changed the interval from 120 s to 60 s",
        },
    )
    row = page.locator("#events-tbody tr").first
    assert row.locator(".event-type-badge.is-watch").inner_text() == "WOULD_HAVE_FIRED"
    assert row.locator(".event-would-have").inner_text() == (
        "would have changed the interval from 120 s to 60 s · watch only, nothing changed"
    )
    # A reading's row in the log: everything of it but perception's own confidence.
    page.evaluate(
        "d => addEventToTable({event_type: 'DETECTOR_EVALUATED', source: 'perception',"
        " timestamp: new Date().toISOString(), data: d})",
        {**_reading("e01", "stage", "comma", 2), "confidence": 0.87, "stated_confidence": 0.87},
    )
    reading = page.locator("#events-tbody tr").first
    assert "question" in reading.text_content() and "confidence" not in reading.text_content()
    # (The log is on another tab: the row is opened without being seen.)
    reading.dispatch_event("click")
    assert "stable_for" in reading.locator("pre").text_content()
    assert "confidence" not in reading.locator("pre").text_content()


# ---- in the dark ---------------------------------------------------------------

_COLOURS = """sel => {
    const probe = v => { const i = document.createElement('i'); i.style.color = v;
        document.body.append(i); const c = getComputedStyle(i).color; i.remove(); return c; };
    const got = {};
    for (const n of [1, 2, 3, 4, 5, 6]) got[`--q-${n}`] = probe(`var(--q-${n})`);
    got['--q-plain'] = probe('var(--q-plain)');
    for (const s of sel) got[s] = getComputedStyle(document.querySelector(s)).color;
    return got;
}"""

# Anything under these that is drawn light, or written dark, was given a colour
# of the light theme's by hand. (A bar's segments are the answers' colours, and
# a checkbox is the browser's own.)
_LEFT_LIGHT = """roots => {
    const lum = c => {
        const m = c.match(/[\\d.]+/g).map(Number);
        if (m.length > 3 && m[3] === 0) return null;
        const [r, g, b] = m.slice(0, 3).map(v => {
            v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const bad = [];
    for (const root of document.querySelectorAll(roots)) {
        for (const n of [root, ...root.querySelectorAll('*')]) {
            if (!n.checkVisibility() || n.closest('.stage-bar')) continue;
            if (n.matches('input[type=checkbox]')) continue;
            const cs = getComputedStyle(n);
            const bg = lum(cs.backgroundColor);
            const says = [...n.childNodes].some(c => c.nodeType === 3 && c.textContent.trim());
            const who = n.className || n.tagName;
            if (bg !== null && bg > 0.5) bad.push(`${who}: background ${cs.backgroundColor}`);
            if (says && lum(cs.color) < 0.15) bad.push(`${who}: text ${cs.color}`);
        }
    }
    return bad;
}"""


def _dark(page, on=True):
    page.evaluate("t => ThemeManager.setTheme(t)", "dark" if on else "light")
    page.wait_for_timeout(700)  # the theme's colours ease in


def test_the_dark_theme_has_its_own_colours_for_what_was_read(page, app):
    tile = _tiles(page, app)
    tile("e03").click()
    panel = page.locator("#embryo-readings")
    panel.locator(".q-strip").first.wait_for(timeout=20_000)
    panel.locator('.q-strip[data-q="stage"] .q-readings > summary').click()
    panel.locator(".asked-one").first.wait_for(timeout=10_000)
    text = [
        "#embryo-readings .q-label",
        "#embryo-readings .q-answer",
        "#embryo-readings .stage-bar-key",
        "#embryo-readings .asked-answer",
        "#embryo-readings .asked-t",
        ".tile-answer",
    ]
    light = page.evaluate(_COLOURS, text)
    # (The check below does see: in the light, the text here is dark.)
    assert page.evaluate(_LEFT_LIGHT, "#embryo-readings")
    _dark(page)
    dark = page.evaluate(_COLOURS, text)
    assert all(light[k] != dark[k] for k in light), (light, dark)
    assert page.evaluate(_LEFT_LIGHT, "#embryo-readings, .tile-answer") == []
    page.locator('#view-switcher button.view-btn[data-view="vitals"]').click()
    page.locator(".vitals-answers .q-strip").first.wait_for(timeout=10_000)
    assert page.evaluate(_LEFT_LIGHT, ".vitals-answers, .vitals-none") == []
    _dark(page, False)

    # The editor, on Acquisition: the catalogue, a mark of where a question
    # comes from, one that cannot be changed.
    editor, _row = _read_for(page, app, pane="acquire", host="#op-readfor")
    _pick(editor, "e01")
    editor.locator(".rf-from").first.wait_for(timeout=10_000)
    text = ["#op-readfor .rf-pick", "#op-readfor .rf-what", "#op-readfor .rf-from"]
    light = page.evaluate(_COLOURS, text)
    _dark(page)
    dark = page.evaluate(_COLOURS, text)
    assert all(light[k] != dark[k] for k in text), (light, dark)
    assert page.evaluate(_LEFT_LIGHT, "#op-readfor, #op-erail-readfor-summary") == []
