"""Background thread that scans + classifies a folder without blocking the GUI.

Pipeline: Tier 1 (fast non-AI pre-filter: dedup/blur/exposure) and the global
content-hash cache run first and cost near-nothing; only images that survive
both are sent to the Tier 3 pool of isolated AI worker processes (CLIP).

Images CLIP labels LOW_IMAGE_QUALITY then get a face check
(_run_low_quality_face_stage): if the largest face, cropped from the
original image, is sharp, CLIP's next answer is used instead.

Last comes the closed-eyes check (_run_eye_stage), run ONLY on images CLIP
labelled PEOPLE. It used to run in Tier 1, before anything knew what an image
showed, so the face detector also fired on painted/drawn faces (a painting
got flagged "closed eyes"). A PEOPLE image with closed eyes is relabelled
CLOSED_EYES - since only PEOPLE images can ever get that label, it already
means "a people image with closed eyes", so each image still has exactly one
label and the UI/sorter/report need no changes.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import (
    ai_worker,
    cache as cache_mod,
    classifier,
    config,
    eye_blink,
    model_manager,
    prefilter,
    report,
    scanner,
)


class WorkerEvent:
    """Tagged message pushed through the progress queue.

    kind is one of: "status", "model_progress", "result", "done", "cancelled", "error".
    """

    def __init__(self, kind: str, **data):
        self.kind = kind
        self.data = data


@dataclass
class _Slot:
    process: mp.Process
    task_queue: "mp.Queue"
    result_queue: "mp.Queue"
    current_task_id: Optional[int] = None
    current_path: Optional[str] = None
    started_at: Optional[float] = None


def _crash_result(path_str: str) -> classifier.ClassificationResult:
    return classifier.ClassificationResult(
        filename=Path(path_str).name,
        path=path_str,
        decision="UNCLASSIFIED",
        reason="AI worker process crashed unexpectedly (e.g. native crash or out-of-memory).",
        error="worker_crashed",
    )


def _timeout_result(path_str: str, timeout_seconds: int) -> classifier.ClassificationResult:
    return classifier.ClassificationResult(
        filename=Path(path_str).name,
        path=path_str,
        decision="UNCLASSIFIED",
        reason=f"Timed out after {timeout_seconds}s and was skipped.",
        error="timeout",
    )


class ClassificationWorker(threading.Thread):
    def __init__(
        self,
        source_folder: Path,
        recursive: bool,
        progress_queue: "queue.Queue[WorkerEvent]",
        results_path: Path,
        resume: bool = False,
        use_cache: bool = True,
    ):
        super().__init__(daemon=True)
        self.source_folder = Path(source_folder)
        self.recursive = recursive
        self.progress_queue = progress_queue
        self.results_path = results_path
        self.resume = resume
        # Whether to consult the global cross-folder/cross-run content-hash
        # cache (see cache.py) when deciding results for this run. Distinct
        # from `resume`: a brand-new folder should still benefit from images
        # already classified elsewhere, but a run the user explicitly chose
        # to start fresh (declined the per-folder resume prompt) must not
        # silently reuse old cached results for files in it - it still
        # WRITES fresh results back to the cache, just doesn't read from it.
        self.use_cache = use_cache
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            self.progress_queue.put(WorkerEvent("error", message=str(exc)))
        finally:
            self._write_margins_csv()

    def _write_margins_csv(self) -> None:
        """Hidden developer diagnostics: after every scan (finished or
        cancelled), dump EVERY image scanned so far, with CLIP's margins,
        to config.DIAGNOSTICS_DIR. Read back from this run's results JSONL,
        which holds every finished image (all categories, shown or not).
        Never allowed to affect the app - any failure is silently ignored."""
        try:
            rows = report.load_jsonl(self.results_path)
            if rows:
                report.export_margins_csv(rows, config.margins_csv_path_for(self.source_folder))
        except Exception:
            pass

    # -- setup ---------------------------------------------------------

    def _run(self) -> None:
        q = self.progress_queue

        q.put(WorkerEvent("status", message="Preparing model..."))
        model_manager.ensure_model_files(
            progress_cb=lambda msg: q.put(WorkerEvent("model_progress", message=msg))
        )

        q.put(WorkerEvent("status", message="Scanning folder..."))
        files = scanner.scan_folder(self.source_folder, recursive=self.recursive)
        total = len(files)

        already_done: dict[str, classifier.ClassificationResult] = {}
        if self.resume:
            for row in report.load_jsonl(self.results_path):
                already_done[row.path] = row

        for row in already_done.values():
            q.put(WorkerEvent("result", row=row, index=len(already_done), total=total))

        remaining = [f for f in files if str(f) not in already_done]
        index = len(already_done)
        durations: list[float] = []

        if not remaining:
            q.put(WorkerEvent("done"))
            return

        # -- Tier 1 + Tier 2: pre-filter and content-hash cache ---------

        q.put(WorkerEvent("status", message=f"Pre-filtering {len(remaining)} image(s)..."))
        # Always call load_cache() itself, even when its result will be
        # discarded below - it also checks whether the classification config
        # has changed since the cache was written and archives it if so (see
        # cache._invalidate_if_config_changed), which must happen regardless
        # of use_cache, or a stale cache file would just sit there and get
        # appended to instead of being cleanly rotated out.
        loaded_cache = cache_mod.load_cache()
        cached = loaded_cache if self.use_cache else {}

        def _tier1_progress(label: str, i: int, n: int) -> None:
            if self._cancel.is_set():
                return
            q.put(
                WorkerEvent(
                    "status",
                    message=f"Pre-filtering {i}/{n}: {label}...",
                    index=index,
                    total=total,
                )
            )

        # One face cache for the whole scan: the blur rescue (Tier 1) and the
        # closed-eyes check (after CLIP) share it, so no image is detected
        # twice. The detector helper only starts if a check actually needs it.
        face_cache = eye_blink.FaceCache()

        triage = prefilter.triage_batch(
            remaining,
            cached,
            face_cache,
            progress_cb=_tier1_progress,
            should_cancel=self._cancel.is_set,
        )

        if self._cancel.is_set():
            q.put(WorkerEvent("cancelled"))
            return

        cache_writer = cache_mod.CacheWriter()
        try:
            for path in remaining:
                key = str(path)
                if key not in triage.decided:
                    continue
                result = triage.decided[key]
                content_hash = triage.hash_by_path.get(key)
                if content_hash and key in triage.new_cache_entries:
                    cache_writer.write(content_hash, result)
                report.append_jsonl(result, self.results_path)
                index += 1
                q.put(WorkerEvent("result", row=result, index=index, total=total))
                q.put(
                    WorkerEvent(
                        "status",
                        message=f"Pre-filtered {index}/{total}: {result.filename} -> {result.decision}",
                        index=index,
                        total=total,
                    )
                )

            if self._cancel.is_set():
                q.put(WorkerEvent("cancelled"))
                return

            # -- Tier 3: isolated worker-process pool for the rest ------

            # PEOPLE results from CLIP are collected here instead of being
            # saved/shown right away - they still need the closed-eyes check
            # below before their final label is known.
            held_people: list[tuple[str, classifier.ClassificationResult]] = []
            # Same for images CLIP labelled LOW_IMAGE_QUALITY: (path, CLIP's
            # result, CLIP's answer with low quality switched off). They
            # need the face check below first.
            held_low_quality: list[
                tuple[str, classifier.ClassificationResult, classifier.ClassificationResult]
            ] = []

            if triage.needs_ai:
                index = self._run_ai_pool(
                    triage.needs_ai,
                    triage.hash_by_path,
                    cache_writer,
                    q,
                    index,
                    total,
                    durations,
                    held_people,
                    triage.rescued,
                    held_low_quality,
                )

            # If the run was cancelled, held results (PEOPLE and CLIP
            # LOW_IMAGE_QUALITY) are deliberately dropped, not saved: saving
            # them unchecked would cache them unchecked forever. They'll
            # simply be re-analyzed next run.

            # -- Face check on CLIP's LOW_IMAGE_QUALITY labels ----------
            # Runs BEFORE the closed-eyes check: an overridden image can
            # turn out to be PEOPLE, and then needs the eye check too.
            if held_low_quality and not self._cancel.is_set():
                index = self._run_low_quality_face_stage(
                    held_low_quality,
                    held_people,
                    face_cache,
                    triage.hash_by_path,
                    cache_writer,
                    q,
                    index,
                    total,
                )

            # -- Closed-eyes check: PEOPLE images only ------------------

            if held_people and not self._cancel.is_set():
                index = self._run_eye_stage(
                    held_people, face_cache, triage.hash_by_path, cache_writer, q, index, total
                )
        finally:
            cache_writer.close()

        if self._cancel.is_set():
            q.put(WorkerEvent("cancelled"))
        else:
            q.put(WorkerEvent("done"))

    # -- Tier 3 supervisor ----------------------------------------------

    def _spawn_slot(self) -> _Slot:
        task_queue: "mp.Queue" = mp.Queue()
        result_queue: "mp.Queue" = mp.Queue()
        process = mp.Process(
            target=ai_worker.worker_process_main,
            args=(task_queue, result_queue),
            daemon=True,
        )
        process.start()
        return _Slot(process=process, task_queue=task_queue, result_queue=result_queue)

    def _terminate_slot(self, slot: _Slot) -> None:
        if slot.process.is_alive():
            try:
                slot.task_queue.put_nowait(ai_worker.SHUTDOWN)
            except Exception:
                pass
            slot.process.join(timeout=5)
            if slot.process.is_alive():
                slot.process.terminate()
                slot.process.join(timeout=5)
            if slot.process.is_alive():
                slot.process.kill()
        self._close_slot_queues(slot)

    @staticmethod
    def _close_slot_queues(slot: _Slot) -> None:
        for q in (slot.task_queue, slot.result_queue):
            try:
                q.close()
            except Exception:
                pass

    def _kill_and_replace(self, slots: list[_Slot], index_in_list: int) -> None:
        old = slots[index_in_list]
        try:
            old.process.terminate()
            old.process.join(timeout=5)
            if old.process.is_alive():
                old.process.kill()
        except Exception:
            pass
        self._close_slot_queues(old)
        slots[index_in_list] = self._spawn_slot()

    def _run_ai_pool(
        self,
        tasks: list[Path],
        hash_by_path: dict[str, str],
        cache_writer: cache_mod.CacheWriter,
        q: "queue.Queue[WorkerEvent]",
        index: int,
        total: int,
        durations: list[float],
        held_people: list[tuple[str, classifier.ClassificationResult]],
        rescued: dict[str, float],
        held_low_quality: list[
            tuple[str, classifier.ClassificationResult, classifier.ClassificationResult]
        ],
    ) -> int:
        worker_count = min(config.detect_worker_count(), len(tasks))
        q.put(
            WorkerEvent(
                "status",
                message=f"Starting {worker_count} AI worker process(es)...",
                index=index,
                total=total,
            )
        )
        slots = [self._spawn_slot() for _ in range(worker_count)]

        pending: deque[tuple[int, str]] = deque(
            (i, str(p)) for i, p in enumerate(tasks)
        )
        task_path_by_id: dict[int, str] = {i: str(p) for i, p in enumerate(tasks)}
        retry_counts: dict[int, int] = {}

        try:
            while pending or any(s.current_task_id is not None for s in slots):
                if self._cancel.is_set():
                    return index

                now = time.time()

                for slot in slots:
                    if slot.current_task_id is None and pending:
                        task_id, path_str = pending.popleft()
                        # Third item: whether the face rescue saved this
                        # image from the blur flag (CLIP then may not label
                        # it LOW_IMAGE_QUALITY).
                        slot.task_queue.put((task_id, path_str, path_str in rescued))
                        slot.current_task_id = task_id
                        slot.current_path = path_str
                        slot.started_at = now
                        q.put(
                            WorkerEvent(
                                "status",
                                message=f"Analyzing: {Path(path_str).name}",
                                index=index,
                                total=total,
                            )
                        )

                for i, slot in enumerate(slots):
                    if slot.current_task_id is None:
                        continue

                    task_id = slot.current_task_id
                    task_started_at = slot.started_at or now
                    result: Optional[classifier.ClassificationResult] = None
                    # CLIP's answer with LOW_IMAGE_QUALITY switched off - only
                    # sent when CLIP said LOW_IMAGE_QUALITY (see ai_worker.py).
                    alternative: Optional[classifier.ClassificationResult] = None

                    try:
                        got_id, got_result, got_alternative = slot.result_queue.get_nowait()
                        if got_id == ai_worker.LOADING:
                            q.put(
                                WorkerEvent(
                                    "status",
                                    message=(
                                        "Loading AI model (one-time per worker "
                                        f"process) to analyze: {Path(slot.current_path).name}..."
                                    ),
                                    index=index,
                                    total=total,
                                )
                            )
                        elif got_id == task_id:
                            result = got_result
                            alternative = got_alternative
                    except queue.Empty:
                        if not slot.process.is_alive():
                            result = _crash_result(slot.current_path)
                            self._kill_and_replace(slots, i)
                        elif now - slot.started_at > config.PER_IMAGE_TIMEOUT_SECONDS:
                            result = _timeout_result(
                                slot.current_path, config.PER_IMAGE_TIMEOUT_SECONDS
                            )
                            self._kill_and_replace(slots, i)

                    if result is None:
                        continue

                    duration = now - task_started_at
                    durations.append(duration)
                    slots[i].current_task_id = None
                    slots[i].current_path = None
                    slots[i].started_at = None

                    # Uses `.error`, not `.decision`, so this only retries a
                    # genuine processing failure (crash/timeout/exception) -
                    # UNCLASSIFIED alone can also mean "processed fine,
                    # just not confident", and CLIP is deterministic, so
                    # retrying that would just waste time reproducing the
                    # same answer.
                    if result.error is not None and retry_counts.get(task_id, 0) < 1:
                        retry_counts[task_id] = retry_counts.get(task_id, 0) + 1
                        pending.appendleft((task_id, task_path_by_id[task_id]))
                        continue

                    # Note the rescue in the explanation, so it's visible why
                    # an image with a low whole-image sharpness wasn't flagged.
                    face_score = rescued.get(task_path_by_id[task_id])
                    if face_score is not None:
                        result.reason += (
                            f" [blur check overridden: largest face sharp, score {face_score:.1f}]"
                        )

                    # PEOPLE images wait for the closed-eyes check (see
                    # _run_eye_stage) - not saved, cached or shown yet.
                    if result.decision == "PEOPLE":
                        held_people.append((task_path_by_id[task_id], result))
                        continue

                    # CLIP said LOW_IMAGE_QUALITY: wait for the face check
                    # (see _run_low_quality_face_stage) - a sharp largest
                    # face overrides CLIP's 224px judgment.
                    if result.decision == "LOW_IMAGE_QUALITY" and alternative is not None:
                        held_low_quality.append((task_path_by_id[task_id], result, alternative))
                        continue

                    index += 1
                    content_hash = hash_by_path.get(task_path_by_id[task_id])
                    if content_hash:
                        cache_writer.write(content_hash, result)
                    report.append_jsonl(result, self.results_path)

                    eta_seconds = None
                    if durations:
                        avg = sum(durations) / len(durations)
                        remaining_ai = len(pending) + sum(
                            1 for s in slots if s.current_task_id is not None
                        )
                        eta_seconds = avg * remaining_ai / max(1, worker_count)

                    q.put(WorkerEvent("result", row=result, index=index, total=total))

                    status_message = f"Analyzed {index}/{total}: {Path(task_path_by_id[task_id]).name}"
                    if eta_seconds:
                        status_message += f"  (est. {int(eta_seconds // 60)}m {int(eta_seconds % 60)}s left)"
                    q.put(
                        WorkerEvent(
                            "status",
                            message=status_message,
                            index=index,
                            total=total,
                            eta_seconds=eta_seconds,
                        )
                    )

                time.sleep(0.2)
        finally:
            for slot in slots:
                self._terminate_slot(slot)

        return index

    # -- Face check on CLIP's LOW_IMAGE_QUALITY labels ---------------------

    def _run_low_quality_face_stage(
        self,
        held_low_quality: list[
            tuple[str, classifier.ClassificationResult, classifier.ClassificationResult]
        ],
        held_people: list[tuple[str, classifier.ClassificationResult]],
        face_cache: eye_blink.FaceCache,
        hash_by_path: dict[str, str],
        cache_writer: cache_mod.CacheWriter,
        q: "queue.Queue[WorkerEvent]",
        index: int,
        total: int,
    ) -> int:
        """Second opinion on images CLIP labelled LOW_IMAGE_QUALITY.

        CLIP sees the image at 224px, where a face is a few dozen pixels, so
        it can call a sharp image "distorted/out of focus" - e.g. small faces
        surrounded by large smooth, low-texture areas. The largest face, cropped
        from the original image, is better evidence: if it's sharp (same
        measurement and threshold as the Tier 1 blur rescue), the low-quality
        label is dropped and CLIP's next answer is used instead (computed
        by ai_worker.py in the same pass). Otherwise LOW_IMAGE_QUALITY stays.

        Faces come from the shared face_cache, detected in ONE batch for
        all these images. Overridden images that turn out to be PEOPLE are
        added to held_people, so they still get the closed-eyes check.
        """
        n = len(held_low_quality)

        def _progress(i: int, count: int) -> None:
            q.put(
                WorkerEvent(
                    "status",
                    message=f"Checking faces {i}/{count} (images CLIP called low quality)...",
                    index=index,
                    total=total,
                )
            )

        q.put(
            WorkerEvent(
                "status",
                message=f"Checking faces in {n} image(s) CLIP called low quality...",
                index=index,
                total=total,
            )
        )
        face_cache.detect_batch(
            [Path(path_str) for path_str, _, _ in held_low_quality],
            progress_cb=_progress,
            should_cancel=self._cancel.is_set,
        )
        if self._cancel.is_set():
            return index

        for path_str, result, alternative in held_low_quality:
            face = prefilter.face_sharpness_for_path(Path(path_str), face_cache.get(path_str))

            if prefilter.face_is_sharp(face) and alternative.error is None:
                result = alternative
                result.reason += (
                    f" [CLIP low-quality label overridden: largest face sharp, "
                    f"score {face.score:.1f}]"
                )
                if result.decision == "PEOPLE":
                    # Final label waits for the closed-eyes check.
                    held_people.append((path_str, result))
                    continue
            else:
                if face is None:
                    note = "no usable face"
                else:
                    note = (
                        f"largest face {face.score:.1f} below face threshold "
                        f"{config.BLUR_FACE_VARIANCE_THRESHOLD:.0f}"
                    )
                result.reason += f" [face check: {note}]"

            index += 1
            content_hash = hash_by_path.get(path_str)
            if content_hash:
                cache_writer.write(content_hash, result)
            report.append_jsonl(result, self.results_path)
            q.put(WorkerEvent("result", row=result, index=index, total=total))

        return index

    # -- Closed-eyes check (after CLIP, PEOPLE only) ---------------------

    def _run_eye_stage(
        self,
        held_people: list[tuple[str, classifier.ClassificationResult]],
        face_cache: eye_blink.FaceCache,
        hash_by_path: dict[str, str],
        cache_writer: cache_mod.CacheWriter,
        q: "queue.Queue[WorkerEvent]",
        index: int,
        total: int,
    ) -> int:
        """Runs the MediaPipe eye check on every image CLIP labelled PEOPLE.
        Faces come from the shared face_cache: images already detected in
        Tier 1 (blur rescue) are reused, and the rest are detected in ONE
        batch (starting the helper costs ~1s, so once, not once per image).
        An image with a closed-eyes face becomes CLOSED_EYES; every other one
        stays PEOPLE. Then each image is saved, cached and shown, exactly
        like any other finished result."""
        n = len(held_people)

        def _progress(i: int, count: int) -> None:
            q.put(
                WorkerEvent(
                    "status",
                    message=f"Checking eyes {i}/{count} (people images)...",
                    index=index,
                    total=total,
                )
            )

        q.put(
            WorkerEvent(
                "status",
                message=f"Checking eyes in {n} people image(s)...",
                index=index,
                total=total,
            )
        )
        face_cache.detect_batch(
            [Path(path_str) for path_str, _ in held_people],
            progress_cb=_progress,
            should_cancel=self._cancel.is_set,
        )
        if self._cancel.is_set():
            return index

        for path_str, result in held_people:
            eye_info = face_cache.get(path_str)
            closed_face = eye_blink.closed_eyes_face(eye_info)
            if closed_face is not None:
                n_faces = len(eye_info.get("faces", []))
                result = classifier.ClassificationResult(
                    filename=result.filename,
                    path=result.path,
                    image_type="closed-eyes image",
                    decision="CLOSED_EYES",
                    reason=(
                        f"People image; eye-blink score {closed_face['blink_score']:.2f} "
                        f"at/above threshold (eyes closed) for 1 of {n_faces} detected face(s)"
                    ),
                    # Keep CLIP's diagnostic margins (hidden CSV) and the
                    # head's score (head.py; CLOSED_EYES is exempt from its
                    # veto, but the score is still recorded).
                    margin_top2=result.margin_top2,
                    margin_show=result.margin_show,
                    head_score=result.head_score,
                )

            index += 1
            content_hash = hash_by_path.get(path_str)
            if content_hash:
                cache_writer.write(content_hash, result)
            report.append_jsonl(result, self.results_path)
            q.put(WorkerEvent("result", row=result, index=index, total=total))

        q.put(
            WorkerEvent(
                "status",
                message=f"Checked eyes in {n} people image(s).",
                index=index,
                total=total,
            )
        )
        return index
