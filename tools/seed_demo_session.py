#!/usr/bin/env python3
"""Seed a realistic session so the UI can be designed against real content.

Without hardware every panel renders its empty state, so you cannot judge
layout, density, gauges or legibility — every folded window just says "empty".
This writes a plausible session through the REAL FileStore API, so the result is
indistinguishable from an acquired one: same directory layout, same
projections, same predictions.jsonl, same index.

    GENTLY_STORAGE_PATH=/tmp/gently-dev uv run python tools/seed_demo_session.py
    GENTLY_STORAGE_PATH=/tmp/gently-dev uv run python tools/seed_demo_session.py \
        --embryos 6 --timepoints 24

Not a test fixture and not for CI — a bench for interface work. It only ever
adds a session; it never touches existing ones.

ponytail: synthetic volumes are gaussian blobs on a noise floor, which is enough
for projections, thumbnails and layout. Swap in real TIFFs if perception
behaviour rather than interface behaviour is what you are looking at.
"""

from __future__ import annotations

import argparse
import random
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gently.app.filing import file_session_under  # noqa: E402
from gently.core.file_store import FileStore  # noqa: E402
from gently.harness import questions  # noqa: E402
from gently.harness.memory.file_store import FileContextStore  # noqa: E402
from gently.harness.memory.notebook import Author, Note, NoteKind, NoteStatus  # noqa: E402
from gently.organisms.celegans.stages import STAGES as _STAGES  # noqa: E402
from gently.settings import settings  # noqa: E402

# The stage classifier's own words, in order, so the strips take the stage
# ramp and link to WormBase as an acquired session's do.
STAGES = [s for s in _STAGES if s != "hatched"]
# What each embryo is read for, so every shape of card has one to show: the
# stage alone, a reporter and no stage, the stage and a question in words.
ROLES = ["lineaging", "test", "lineaging", "calibration"]
SIGNAL = ["no_signal", "no_signal", "weak_signal", "lit_up", "lit_up", "lit_up_saturating"]
ASKED = "Has the embryo moved inside the eggshell since the last timepoint?"
ASKED_EVERY = 2
WATCHED = {"name": questions.slug(ASKED), "asked": ASKED, "choices": ["yes", "no", "unclear"]}


def synthetic_volume(
    rng: np.random.Generator, z: int = 12, h: int = 128, w: int = 128, n_cells: int = 4
) -> np.ndarray:
    """A gaussian-blob volume on a noise floor. Enough for projections."""
    vol = rng.normal(180, 25, (z, h, w)).astype(np.float32)
    zz, yy, xx = np.mgrid[0:z, 0:h, 0:w]
    for _ in range(n_cells):
        # clamp so a thin stack (z=1 for a 2D calibration frame) stays valid
        cz = rng.uniform(0, max(z - 1, 1e-3))
        cy = rng.uniform(min(20, h / 4), max(h - 20, h * 3 / 4))
        cx = rng.uniform(min(20, w / 4), max(w - 20, w * 3 / 4))
        r = rng.uniform(8, 18)
        d2 = ((zz - cz) * 2.5) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
        vol += 900 * np.exp(-d2 / (2 * r * r))
    return np.clip(vol, 0, 65535).astype(np.uint16)


def seed(store: FileStore, *, n_embryos: int, n_timepoints: int, seed_val: int) -> str:
    rng = np.random.default_rng(seed_val)
    random.seed(seed_val)

    sid = uuid.uuid4().hex[:8]
    store.create_session(
        sid,
        name="seeded demo",
        description="Synthetic session for interface work. Not acquired data.",
        metadata={"organism": "C. elegans", "seeded": True, "seed": seed_val},
    )
    print(f"session {sid}")

    incoming = Path(settings.storage.base_path) / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)

    run_id = store.create_perception_run(
        session_id=sid,
        name="seeded staging pass",
        method="vlm",
        model_name="seeded-vlm",
        source="seed",
        config={"seeded": True},
    )

    for i in range(n_embryos):
        eid = f"e{i + 1:02d}"
        # positions on a plausible dish, in microns
        px, py = 1400 + i * 190 + rng.uniform(-30, 30), 850 + rng.uniform(-90, 90)
        store.register_embryo(
            session_id=sid,
            embryo_id=eid,
            embryo_uid=f"{sid}-{eid}",
            nickname=None,
            position_x=float(px),
            position_y=float(py),
            position_coarse={"x": float(px), "y": float(py)},
            position_fine={
                "x": float(px + rng.uniform(-4, 4)),
                "y": float(py + rng.uniform(-4, 4)),
                "z": float(rng.uniform(-20, -5)),
            },
            role=ROLES[i % len(ROLES)],
            strain="N2",
            # The third embryo carries a question of its own beside its role's.
            profile=({"questions": [{**WATCHED, "every": ASKED_EVERY}]} if i == 2 else None),
        )
        reporter = ROLES[i % len(ROLES)] == "test"

        # each embryo starts at a different point in development
        start = rng.integers(0, 4)
        for t in range(n_timepoints):
            vol = synthetic_volume(rng, n_cells=min(2 + t // 2, 12))
            tmp = incoming / f"{uuid.uuid4().hex[:12]}.tif"
            try:
                import tifffile

                tifffile.imwrite(tmp, vol)
            except ImportError:
                np.save(tmp.with_suffix(".npy"), vol)
                tmp = tmp.with_suffix(".npy")

            acquired = datetime.now() - timedelta(minutes=(n_timepoints - t) * 4)
            store.register_volume(
                session_id=sid,
                embryo_id=eid,
                timepoint=t,
                incoming_path=tmp,
                metadata={"acquired_at": acquired.isoformat(), "seeded": True},
                volume_data=vol,
            )

            # Written the way the run writes them: a stage is a prediction,
            # every other standing answer a reading in investigations.jsonl.
            if reporter:
                level = SIGNAL[min(t * len(SIGNAL) // n_timepoints, len(SIGNAL) - 1)]
                store.append_investigation(
                    sid,
                    eid,
                    questions.reading(
                        "reporter_signal",
                        answer=level,
                        timepoint=t,
                        by="run",
                        reasoning=f"Signal in the head neurons reads as {level.replace('_', ' ')}.",
                        trace={"detector": "dopaminergic_signal"},
                    ),
                )
            else:
                idx = min(int(start) + t // 2, len(STAGES) - 1)
                reasoning = (
                    f"{'Transitioning: ' if t % 5 == 4 else ''}"
                    f"nuclei count and furrow geometry consistent with {STAGES[idx]}."
                )
                # As the run keeps a stage reading (TimelapseOrchestrator.
                # _keep_trace): a row of predictions.jsonl and, beside it, the
                # trace file with what the reading cost.
                tokens = int(rng.integers(2400, 3200))
                store.store_prediction(
                    run_id=run_id,
                    session_id=sid,
                    embryo_id=eid,
                    timepoint=t,
                    predicted_stage=STAGES[idx],
                    reasoning=reasoning,
                    trace_data={
                        "session_id": sid,
                        "embryo_id": eid,
                        "timepoint": t,
                        "timestamp": acquired.isoformat(timespec="seconds"),
                        "reasoning": reasoning,
                        "trace": {
                            "model": "seeded-model",
                            "calls": 1,
                            "input_tokens": tokens,
                            "output_tokens": 180,
                            "cost_usd": round(tokens * 3e-6 + 180 * 15e-6, 4),
                            "latency_s": round(float(rng.uniform(0.6, 2.2)), 2),
                            "stop_reason": "end_turn",
                            "error": None,
                        },
                        "predicted_stage": STAGES[idx],
                        "stability": 1 + (t % 2 if idx < len(STAGES) - 1 else t),
                    },
                )
            if i == 2 and t % ASKED_EVERY == 0:
                store.append_investigation(
                    sid,
                    eid,
                    questions.reading(
                        questions.slug(ASKED),
                        asked=ASKED,
                        answer="yes" if t >= n_timepoints * 2 // 3 else "no",
                        timepoint=t,
                        by="run",
                        reasoning="Compared with the previous volume.",
                        trace={"model": "seeded", "cost_usd": 0.0, "latency_s": 0.0},
                    ),
                )
        if i == 0:
            # One question put to perception, as ask_perception records it.
            store.append_investigation(
                sid,
                eid,
                {
                    "asked_at": datetime.now().isoformat(timespec="seconds"),
                    "timepoint": n_timepoints - 1,
                    "asked": "is the embryo cut off in z?",
                    "answer": "No: the signal falls to background before either end of the stack.",
                    "reasoning": "The z-profile is a single peak well inside the stack.",
                    "evidence": ["z-profile peaks mid-stack", "end slices sit at background"],
                    "details": {},
                    "looks": [
                        {
                            "tool": "z_profile",
                            "input": {"timepoint": n_timepoints - 1},
                            "why": "where along z is the signal?",
                            "saw": "one peak, mid-stack; both ends at background",
                        }
                    ],
                    "trace": {"model": "seeded", "cost_usd": 0.0, "latency_s": 0.0, "looks": 1},
                },
            )
        print(f"  {eid}: {n_timepoints} timepoints, role={ROLES[i % len(ROLES)]}")

    return sid


NOTES = [
    (
        NoteKind.OBSERVATION,
        "e02 drifts in z after t6",
        "Focus wanders roughly 8 um over four timepoints on e02 only. e01 and e03 "
        "hold. Suspect stage settling rather than the sample.",
    ),
    (
        NoteKind.FINDING,
        "gastrula timing is consistent across the dish",
        "All four embryos reach gastrula within one timepoint of each other, which "
        "argues the thermal gradient across the coverslip is small.",
    ),
    (
        NoteKind.QUESTION,
        "is the 2-fold call reliable at this exposure?",
        "Confidence dips below 0.7 on every 2-fold prediction. Worth checking "
        "against ground truth before trusting the transition.",
    ),
    (
        NoteKind.OBSERVATION,
        "laser at 35% is enough for this strain",
        "No visible photobleaching over 40 timepoints at 35%/40ms.",
    ),
]

CAMPAIGN = (
    "Characterise developmental timing variance across a single coverslip",
    "timing-variance",
    "Do embryos on one dish develop in lockstep, and if not, does position predict the lag?",
)


def seed_context(root: Path, session_id: str, store: FileStore | None = None) -> None:
    """Notebook notes and a campaign, so those windows have something to show."""
    try:
        cs = FileContextStore(root / "agent")
    except Exception as exc:  # pragma: no cover - seeding is best-effort
        print(f"  context store unavailable ({exc}); skipping notes/campaigns")
        return

    nb = getattr(cs, "notebook", None)
    if nb is not None:
        for kind, title, body in NOTES:
            nb.write_note(
                Note(
                    id="",
                    kind=kind,
                    title=title,
                    body=body,
                    author=Author.AGENT,
                    status=NoteStatus.OPEN if kind is NoteKind.QUESTION else NoteStatus.CONFIRMED,
                    sessions=[session_id],
                    embryos=["e02"] if "e02" in title else [],
                    threads=["timing-variance"],
                )
            )
        print(f"  notebook: {len(NOTES)} notes")

    desc, shorthand, summary = CAMPAIGN
    cid = cs.create_campaign(description=desc, shorthand=shorthand, summary=summary)
    # Filed, so the project has a session to show.
    file_session_under(store or FileStore(root), cs, session_id, cid, by="seed")
    print("  campaign: 1, with the session filed under it")


# The ImageStore is IN-MEMORY — the viz server's runtime cache, not the file
# store — so calibration images cannot be written to disk. They arrive over the
# wire during a session. This pushes them to a RUNNING server instead, which is
# the same path the device layer uses.
CAL_TYPES = [
    ("edge_detection", "edge map at galvo {g:+.3f}"),
    ("focus_sweep", "focus sweep, piezo {g:+.1f} um"),
    ("focus_plot", "focus score vs piezo"),
    ("calibration_summary", "two-point transform solved"),
]


def seed_calibration(url: str, embryo_ids: list[str], rng) -> None:
    """Push calibration images to a running server. Best-effort."""
    import base64
    import json
    import urllib.error
    import urllib.request

    pushed = 0
    for eid in embryo_ids:
        for i, (dtype, note) in enumerate(CAL_TYPES):
            g = float(rng.uniform(-0.4, 0.4))
            img = synthetic_volume(rng, z=1, h=96, w=96, n_cells=3)[0].astype("uint8")
            body = json.dumps(
                {
                    "image_b64": base64.b64encode(img.tobytes()).decode(),
                    "uid": f"seed-cal-{eid}-{i}",
                    "shape": list(img.shape),
                    "dtype": "uint8",
                    "data_type": dtype,
                    "metadata": {
                        "embryo_id": eid,
                        "galvo": g,
                        "piezo": float(rng.uniform(-20, 20)),
                        "feature_score": round(float(rng.uniform(0.3, 0.95)), 3),
                        "note": note.format(g=g),
                        "seeded": True,
                    },
                }
            ).encode()
            req = urllib.request.Request(
                f"{url}/api/images",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    if r.status == 200:
                        pushed += 1
            except (urllib.error.URLError, OSError) as exc:
                print(f"  calibration push skipped ({exc}); is the server running at {url}?")
                return
    print(f"  calibration: {pushed} images pushed to {url}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embryos", type=int, default=4)
    ap.add_argument("--timepoints", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--url",
        default="http://localhost:8080",
        help="running server, for calibration images (in-memory only)",
    )
    ap.add_argument("--no-calibration", action="store_true", help="skip the live calibration push")
    args = ap.parse_args()

    root = Path(settings.storage.base_path)
    if not root.is_absolute():
        print(
            f"refusing to seed a relative storage path ({root!r}).\n"
            "Set GENTLY_STORAGE_PATH — see CLAUDE.md on the D:/ trap off-Windows.",
            file=sys.stderr,
        )
        return 2

    store = FileStore(root)
    sid = seed(store, n_embryos=args.embryos, n_timepoints=args.timepoints, seed_val=args.seed)
    seed_context(root, sid, store)
    if not args.no_calibration:
        seed_calibration(
            args.url,
            [f"e{i + 1:02d}" for i in range(args.embryos)],
            np.random.default_rng(args.seed + 1),
        )
    print(f"\nseeded {args.embryos} embryos x {args.timepoints} timepoints into {root}")
    print(f"resume it at http://localhost:8080/?atrium=1  (session {sid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
