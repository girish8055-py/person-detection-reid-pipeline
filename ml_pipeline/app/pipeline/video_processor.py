"""
pipeline/video_processor.py

Same processing logic as your main.py, refactored into a callable function
so it can be triggered from the web app (Flask) instead of only running as
a standalone script. No cv2.imshow / waitKey here -- this runs headless on
a server, so no GUI window.

Model loading (YOLO detector + DINOv2 ReID extractor) happens ONCE per
VideoProcessor instance and is reused across videos, since loading these
models is the expensive part. person_manager and screenshot_manager are
created fresh per video, since their state (appearances, durations) belongs
to a single video/job, not the whole app.
"""

import logging
import os
import shutil
import time

import cv2

from pipeline.detector import PersonDetector
from pipeline.job_metrics import describe_device, ollama_device
from pipeline.person_manager import PersonManager
from pipeline.json_writer import JsonWriter
from pipeline.screenshot_manager import ScreenshotManager
from pipeline.identity_manager import IdentityManager
from pipeline.reid.utils import crop_person
from pipeline.reid.config import ReIDConfig, prefix_for_class
from pipeline.reid.reid_model import UniversalReIDExtractor
from pipeline.telemetry import TelemetryReader
from pipeline.utils import format_time, get_severity_from_label, resolve_severity, ensure_detailed_suggested_action, limit_text_words
from pipeline.vlm_verifier import verify_object_class

logger = logging.getLogger(__name__)

# A VLM "background"/"noise" verdict may not delete a track YOLO saw at least this
# often with at least this mean confidence; it is kept and marked UNVERIFIED.
STRONG_TRACK_MIN_HITS = int(os.getenv("STRONG_TRACK_MIN_HITS", "10"))
STRONG_TRACK_MIN_CONF = float(os.getenv("STRONG_TRACK_MIN_CONF", "0.60"))


def _rename_identity(persons, old_id, new_id, p_data, output_folder):
    """
    Re-key a person entry so its ID matches its (corrected) class, and move
    the on-disk evidence folder (screenshots / behavior clip / keyframes)
    to the new name.
    """
    if old_id == new_id or old_id not in persons:
        return old_id

    # Rebuild dict preserving insertion order with the new key
    rebuilt = {}
    for k, v in persons.items():
        if k == old_id:
            v["person_id"] = new_id
            rebuilt[new_id] = v
        else:
            rebuilt[k] = v
    persons.clear()
    persons.update(rebuilt)

    # Move evidence folder (screenshot_manager and behavior clips share it)
    old_folder = os.path.join(output_folder, str(old_id).lower())
    new_folder = os.path.join(output_folder, str(new_id).lower())
    if os.path.isdir(old_folder) and old_folder != new_folder:
        try:
            os.rename(old_folder, new_folder)
        except OSError as exc:
            logger.warning("Could not rename %s -> %s: %s", old_folder, new_folder, exc)
            return new_id

    def _fix_path(path):
        if not path:
            return path
        path = str(path)
        if os.path.basename(os.path.dirname(path)) == str(old_id).lower():
            return os.path.join(new_folder, os.path.basename(path))
        return path

    p_data["behavior_clip"] = _fix_path(p_data.get("behavior_clip"))
    p_data["keyframes"] = [_fix_path(kp) for kp in p_data.get("keyframes", [])]
    return new_id


class VideoProcessor:

    def __init__(self, model_path: str, reid_weights_path: str, confidence: float = 0.25, target_fps: int = 10):
        """
        Loads YOLO + DINOv2 once. Reuse this instance across multiple videos
        so you don't pay model-loading cost per job.
        """
        self.confidence = confidence
        self.reid_weights_path = reid_weights_path
        self.target_fps = target_fps
        # ReID network is loaded once and shared by every job.
        self.reid_extractor = UniversalReIDExtractor(weights_path=reid_weights_path, device=ReIDConfig().device)
        # The default model is optional at startup: tasks may supply their own
        # model, which process_video() loads on demand.
        if model_path and os.path.exists(model_path):
            self.detector = PersonDetector(model_path=model_path, confidence=confidence)
            self._current_model_path = model_path
        else:
            logger.warning("Default detection model not found at %s; will load per task.", model_path)
            self.detector = None
            self._current_model_path = None

    def process_video(
        self,
        video_path: str,
        output_folder: str,
        progress_callback=None,
        teledata_csv_path: str = None,
        model_path: str = None,
        model_name: str = None,
        telemetry_data: list = None,
        video_start_epoch: float = None,
        metrics=None,
        allowed_classes: list = None,
    ):
        """
        Runs the full detection + ReID pipeline on a video file.

        Args:
            video_path: absolute path to source MP4/AVI file.
            output_folder: folder where bounding box crops & results will be saved.
            progress_callback: optional function(pct: float, msg: str) for status updates.
            teledata_csv_path: optional path to CSV containing telemetry (GPS) data.
                If provided AND valid, entry/exit location metadata is populated.
                If missing or invalid, pipeline processes normally and GPS
                fields are simply omitted (backward compatible).
            telemetry_data: optional in-memory telemetry data list.
            video_start_epoch: unix timestamp marking when the VIDEO started
                recording. Passed to TelemetryReader.
            metrics: optional JobMetrics that receives the device used per stage.

        Returns:
            dict: {person_id: person_data} -- same shape as person_manager.get_persons()
        """
        if model_path is not None:
            if self._current_model_path != model_path:
                logger.info("Reloading detector model from: %s", model_path)
                confidence = self.detector.confidence if self.detector else self.confidence
                self.detector = PersonDetector(model_path=model_path, confidence=confidence)
                self._current_model_path = model_path

        if self.detector is None:
            raise RuntimeError("No object detection model loaded. Please specify a valid model path.")

        # Print the model name being used for detection
        file_name = os.path.basename(self._current_model_path) if self._current_model_path else "default"
        display_name = f"{model_name} ({file_name})" if model_name else file_name
        print(f"\n[DETECTION ENGINE] Active model being used for detection: {display_name}\n")
        logger.info("[DETECTION ENGINE] Active model being used for detection: %s", display_name)

        identity_manager = IdentityManager(weights_path=self.reid_weights_path, extractor=self.reid_extractor)
        person_manager = PersonManager()
        json_writer = JsonWriter(output_folder=output_folder)
        screenshot_manager = ScreenshotManager(output_folder=output_folder)

        telemetry_reader = None
        if telemetry_data is not None or teledata_csv_path:
            try:
                telemetry_reader = TelemetryReader(
                    teledata_csv_path=teledata_csv_path,
                    telemetry_data=telemetry_data,
                    video_start_epoch=video_start_epoch
                )
                if telemetry_data is not None:
                    logger.info("Telemetry loaded: %d GPS samples from in-memory data", len(telemetry_reader.samples))
                else:
                    logger.info("Telemetry loaded: %d GPS samples from %s", len(telemetry_reader.samples), teledata_csv_path)
            except Exception:
                logger.exception("Failed to load telemetry -- continuing without GPS tagging")
                telemetry_reader = None

        if not os.path.exists(video_path):
            raise RuntimeError(f"Video file does not exist at path: {video_path}")

        file_size = os.path.getsize(video_path)
        if file_size == 0:
            raise RuntimeError(f"Video file is empty (0 bytes): {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file ({file_size} bytes, potentially corrupted or unsupported format): {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        skip_interval = max(1, int(video_fps / self.target_fps))

        frame_count = 0
        detections = []
        timings = dict.fromkeys(("decode", "detect", "reid", "evidence", "keyframes", "vlm"), 0.0)
        t_job = time.perf_counter()

        def report(pct, msg):
            if progress_callback:
                progress_callback(pct, msg)
            logger.info("[%.1f%%] %s", pct, msg)

        report(0.0, "Starting video processing")

        # Tracklet persistence gate (min_hits >= 2 to catch small/brief targets while avoiding 1-frame glitches)
        track_hits = {}
        MIN_HITS = 2
        history = {}       # target id -> [(0-based frame index, bbox, confidence)]
        verify_crops = {}  # target id -> [(confidence, time, crop)], best two
        frame_detections = {}
        while True:
            # grab() decodes; retrieve() (BGR conversion) only for frames sent to detection.
            t0 = time.perf_counter()
            if not cap.grab():
                break

            timings["decode"] += time.perf_counter() - t0
            frame_count += 1
            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

            if frame_count % skip_interval == 0:
                t0 = time.perf_counter()
                ret, frame = cap.retrieve()
                if not ret:
                    break
                timings["decode"] += time.perf_counter() - t0
                
                # Enforce real-world flight data boundaries if telemetry exists
                if telemetry_reader is not None and getattr(telemetry_reader, 'samples', None):
                    rw_ts = telemetry_reader.video_start_epoch + current_time
                    flight_start_ts = telemetry_reader.samples[0][0]
                    flight_end_ts = telemetry_reader.samples[-1][0]
                    
                    # Skip frames before the flight data starts or after it ends
                    if rw_ts < flight_start_ts or rw_ts > flight_end_ts:
                        continue

                t0 = time.perf_counter()
                raw_detections = self.detector.detect(frame, allowed_classes=allowed_classes)
                timings["detect"] += time.perf_counter() - t0

                # Maintain Frame-Hit Counter across frames for all tracked objects
                for det in raw_detections:
                    tid = det["track_id"]
                    track_hits[tid] = track_hits.get(tid, 0) + 1

                # Temporal Tracklet Persistence Gate: only emit/record confirmed tracks (min_hits >= 5)
                # If track_hits[track_id] < 5, treat the track as unconfirmed/tentative and suppress it
                detections = [det for det in raw_detections if track_hits.get(det["track_id"], 0) >= MIN_HITS]

                if len(detections) > 0:
                    track_ids = [det["track_id"] for det in detections]
                    bboxes = [det["bbox"] for det in detections]
                    confidences = [det["confidence"] for det in detections]

                    crops = [crop_person(frame, bbox, pad_ratio=0.05) for bbox in bboxes]

                    t0 = time.perf_counter()
                    person_ids = identity_manager.resolve_batch(
                        track_ids=track_ids,
                        crops_bgr=crops,
                        bboxes=bboxes,
                        confidences=confidences,
                        timestamp=current_time,
                        classes=[det.get("class", "person") for det in detections],
                    )
                    timings["reid"] += time.perf_counter() - t0

                    for det, person_id in zip(detections, person_ids):
                        det["person_id"] = person_id
                        det["frame_num"] = frame_count

                        if telemetry_reader is not None:
                            position = telemetry_reader.get_position(
                                current_time,
                                bbox=det.get("bbox"),
                                frame_size=(width, height),
                                obj_class=det.get("class", "person"),
                            )
                            if position:
                                det["lat"] = position["lat"]
                                det["lon"] = position["lon"]
                                det["alt"] = position["alt"]
                                det["distance"] = position["distance"]
                                det["heading"] = position["yaw"]
                                det["detection_time"] = position["iso_time"]

                    detections = person_manager.update(detections, current_time)

                    frame_detections[frame_count] = [
                        {
                            "person_id": det.get("person_id"),
                            "bbox": det.get("bbox"),
                            "confidence": det.get("confidence", 0.0),
                        }
                        for det in detections
                    ]

                    det_info = [
                        f"Track #{det['track_id']} ({det.get('person_id', 'N/A')}): class='{det.get('class', 'person')}' (conf={det['confidence']:.2f})"
                        for det in detections
                    ]
                    time_str = f"{current_time:.2f}s"
                    if telemetry_reader is not None and getattr(telemetry_reader, 'video_start_epoch', None) is not None:
                        from datetime import datetime, timezone
                        try:
                            rw_ts = telemetry_reader.video_start_epoch + current_time
                            rw_time_str = datetime.fromtimestamp(rw_ts, tz=timezone.utc).strftime('%H:%M:%S')
                            time_str = f"{rw_time_str} ({current_time:.2f}s)"
                        except Exception:
                            pass

                    print(f"[DETECTION] Frame {frame_count} @ {time_str} | {len(detections)} detection(s): {', '.join(det_info)}")

                    t0 = time.perf_counter()
                    for det in detections:
                        target_id = det.get("target_id") or det.get("person_id")
                        history.setdefault(target_id, []).append((frame_count - 1, det["bbox"], det["confidence"]))
                        _keep_verify_crop(verify_crops.setdefault(target_id, []), frame, det, current_time)
                        # Evidence images are saved in Pass 2 only for VLM-verified targets
                    timings["evidence"] += time.perf_counter() - t0

            if total_frames > 0 and frame_count % 300 == 0:
                pct = min(99.0, 100.0 * frame_count / total_frames)
                report(pct, f"Processed frame {frame_count}/{int(total_frames)}")

        cap.release()

        final_time = frame_count / video_fps if video_fps > 0 else time.time()
        person_manager.finalize(final_time)

        all_persons = person_manager.get_persons()
        
        # Step 2: Per-Class Temporal Duration Gate
        # Real drones move fast across frames -> min duration 0.25s
        # Persons and vehicles persist -> min duration 1.0s / 1.2s to eliminate 1-frame glitches
        MIN_DURATIONS = {
            "drone": 0.25,
            "person": 1.00,
            "vehicle": 1.00,
        }
        persons = {}
        for p_id, p_data in all_persons.items():
            obj_cls = p_data.get("class", "person")
            req_dur = MIN_DURATIONS.get(obj_cls, 1.00)
            dur = p_data.get("total_duration", 0)
            if dur >= req_dur:
                persons[p_id] = p_data
            else:
                logger.info(
                    "Filtered out short track %s (class=%s, duration=%.2fs < %.2fs)",
                    p_id, obj_cls, dur, req_dur
                )

        # Extract context keyframes (for the VLM) for each detected person
        t0 = time.perf_counter()
        keyframe_targets = []
        for p_id, p_data in persons.items():
            appearances = p_data.get("appearances", [])
            best_app = max(appearances, key=lambda x: x.get("duration", 0), default=None)
            if best_app:
                overall_entry = appearances[0]["entry_time"] if appearances else best_app["entry_time"]
                overall_exit = appearances[-1]["exit_time"] if appearances else best_app["exit_time"]
                best_time = (best_app["entry_time"] + best_app["exit_time"]) / 2

                keyframe_targets.append(dict(
                    person_id=p_id, best_time=best_time, entry_time=overall_entry,
                    exit_time=overall_exit, history=history.get(p_id, []),
                ))

        if keyframe_targets:
            # One decode pass for all targets (previously one pass + mp4 clip per target).
            kf_by_id = extract_keyframes_single_pass(video_path, video_fps, output_folder, keyframe_targets)
            for p_id, kf_paths in kf_by_id.items():
                persons[p_id]["behavior_clip"] = None
                persons[p_id]["keyframes"] = kf_paths
                _write_verify_crops(os.path.join(output_folder, str(p_id).lower()), verify_crops.get(p_id, []))
        timings["keyframes"] = time.perf_counter() - t0


        # ------------------------------------------------------------------
        # VLM behavior analysis: description, suggested action and SEVERITY
        # are decided by the VLM from the keyframes. Severity is NOT derived
        # from the ReID count anymore -- the VLM is the single source of truth.
        # ------------------------------------------------------------------
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("\n" + "=" * 70)
        print("[VLM THREAT ANALYSIS] Assessing description/action/severity via VLM...")
        print("=" * 70)

        from worker.worker import get_vlm_behavior_description_and_action

        t_vlm = time.perf_counter()
        model_classes = self.detector.get_model_classes() if self.detector else None

        # Track objects rejected by VLM as background or noise
        rejected_target_ids = set()
        final_persons = {}

        if not persons:
            print("[VLM THREAT ANALYSIS] No tracked objects detected in this video to analyze.")
        for p_id, p_data in persons.items():
            kf_paths = p_data.get("keyframes", [])
            appearances = p_data.get("appearances", [])

            # First, perform VLM class verification constrained to the requested/model classes
            verified_class = verify_object_class(
                keyframe_paths=kf_paths,
                target_id=str(p_id),
                fallback_class=p_data.get("class", "person"),
                allowed_classes=allowed_classes or model_classes
            )
            # Step 4: VLM Negative Rejection Gate with Tiny-Object Protection
            unverified = False
            if verified_class in ("background", "noise"):
                track_hist = history.get(p_id, [])
                confs = [h[2] for h in track_hist]
                areas = [(h[1][2] - h[1][0]) * (h[1][3] - h[1][1]) for h in track_hist if h[1]]
                mean_conf = sum(confs) / len(confs) if confs else 0.0
                avg_area = sum(areas) / len(areas) if areas else 0.0

                is_tiny_valid = (avg_area < 2500) and (len(confs) >= 3) and (mean_conf >= 0.30)
                if not is_tiny_valid:
                    shutil.rmtree(os.path.join(output_folder, str(p_id).lower()), ignore_errors=True)
                    logger.info(
                        "[VLM REJECT] Target %s rejected as '%s' by VLM (area=%.0f, hits=%d, conf=%.2f) — dropping.",
                        p_id, verified_class, avg_area, len(confs), mean_conf,
                    )
                    print(f"[VLM REJECT] Target {p_id} rejected as '{verified_class}' by VLM — dropping.")
                    rejected_target_ids.add(p_id)
                    continue

                logger.info(
                    "[TINY OBJECT KEPT] Target %s kept as '%s' despite VLM '%s' (area=%.0f, hits=%d, conf=%.2f).",
                    p_id, p_data.get("class", "person"), verified_class, avg_area, len(confs), mean_conf,
                )
                p_data["vlm_rejected"] = True
                verified_class = p_data.get("class", "person")

            if verified_class:
                p_data["class"] = verified_class

            # Save / Rename evidence frames for VLM-verified targets only:
            # Name format: vlm_verified_<class>_first.jpg, vlm_verified_<class>_best.jpg, vlm_verified_<class>_last.jpg
            target_ev_folder = os.path.join(output_folder, str(p_id).lower())
            if os.path.isdir(target_ev_folder):
                cls_slug = verified_class.lower()
                ev_prefix = p_data.get("evidence_prefix", "vlm_verified")
                evidence_renames = {
                    "first_detection.jpg": f"{ev_prefix}_{cls_slug}_first.jpg",
                    "middle_detection.jpg": f"{ev_prefix}_{cls_slug}_middle.jpg",
                    "best_detection.jpg": f"{ev_prefix}_{cls_slug}_best.jpg",
                    "last_detection.jpg": f"{ev_prefix}_{cls_slug}_last.jpg",
                }
                for old_f, new_f in evidence_renames.items():
                    src_p = os.path.join(target_ev_folder, old_f)
                    dst_p = os.path.join(target_ev_folder, new_f)
                    if os.path.isfile(src_p):
                        try:
                            os.rename(src_p, dst_p)
                        except Exception as e:
                            logger.warning("Could not rename evidence %s to %s: %s", src_p, dst_p, e)

            pseudo_result = {
                "id_number": str(p_id),
                "class": p_data.get("class", "person"),
                "total_duration": p_data.get("total_duration", 0),
                "entry_time": format_time(
                    appearances[0]["entry_time"] if appearances else p_data.get("current_entry", 0)
                ),
                "exit_time": format_time(
                    appearances[-1]["exit_time"] if appearances else p_data.get("last_seen", 0)
                ),
                "reidentification_count": p_data.get("reidentification_count", 0),
                "appearances": appearances,
            }
            description, suggest_action, vlm_class, vlm_severity = (
                get_vlm_behavior_description_and_action(pseudo_result, kf_paths)
            )
            if unverified:
                description = f"UNVERIFIED: {description}"
            p_data["description"] = limit_text_words(description, 30)

            reid_cnt = p_data.get("reidentification_count", 0)
            sev_level, sev_label = resolve_severity(vlm_severity, reid_cnt)
            p_data["severity_level"], p_data["severity"] = sev_level, sev_label
            p_data["suggest_action"] = ensure_detailed_suggested_action(
                suggest_action,
                sev_label,
                str(p_id),
                p_data.get("total_duration", 0),
                reid_cnt
            )
            print(
                f"[VLM ANALYSIS] Target {p_id} ({p_data['class']}): "
                f"Severity = Level {sev_level} ({sev_label}) | Action = {p_data['suggest_action']}"
            )
            final_persons[p_id] = p_data

        persons = final_persons

        print("=" * 70 + "\n")

        json_writer.write(persons)

        # ------------------------------------------------------------------
        # End of VLM Threat Analysis
        # ------------------------------------------------------------------
        persons = final_persons

        print("=" * 70 + "\n")
        timings["vlm"] = time.perf_counter() - t_vlm

        json_writer.write(persons)

        # Render VLM-verified annotated video (only VLM-verified targets with corrected classes)
        verified_video_path = os.path.join(output_folder, "verified_detection.mp4")
        raw_video_path = os.path.join(output_folder, "verified_detection_raw.mp4")
        cap_out = cv2.VideoCapture(video_path)
        if cap_out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            cv_writer = cv2.VideoWriter(raw_video_path, fourcc, video_fps, (width, height))
            sampled_frames = sorted(frame_detections.keys())
            s_ptr = 0
            f_idx = 0
            while True:
                ret, frm = cap_out.read()
                if not ret:
                    break
                f_idx += 1
                while s_ptr + 1 < len(sampled_frames) and sampled_frames[s_ptr + 1] <= f_idx:
                    s_ptr += 1

                is_sampled = f_idx in frame_detections
                # Boxes are held only between detector samples. A sampled frame with
                # no detections clears them, otherwise they stay on empty background.
                if f_idx % skip_interval == 0:
                    last_dets = frame_detections.get(f_idx, [])
                raw_frm = frm.copy() if is_sampled else None

                if is_sampled:
                    draw_dets = frame_detections[f_idx]
                elif sampled_frames and sampled_frames[s_ptr] < f_idx and s_ptr + 1 < len(sampled_frames):
                    f_prev = sampled_frames[s_ptr]
                    f_next = sampled_frames[s_ptr + 1]
                    alpha = (f_idx - f_prev) / float(f_next - f_prev)
                    next_map = {d["person_id"]: d for d in frame_detections[f_next]}
                    draw_dets = []
                    for d_prev in frame_detections[f_prev]:
                        pid = d_prev.get("person_id")
                        if pid in next_map and d_prev.get("bbox") and next_map[pid].get("bbox"):
                            b1 = d_prev["bbox"]
                            b2 = next_map[pid]["bbox"]
                            interp_bbox = [b1[k] + alpha * (b2[k] - b1[k]) for k in range(4)]
                            draw_dets.append({
                                "person_id": pid,
                                "bbox": interp_bbox,
                                "confidence": d_prev.get("confidence", 0.0),
                            })
                else:
                    draw_dets = []

                for det in draw_dets:
                    pid = det.get("person_id")
                    if pid not in persons:
                        continue
                    if persons[pid].get("vlm_rejected"):
                        continue
                    bbox = det.get("bbox")
                    if bbox and len(bbox) >= 4:
                        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
                        cls_label = persons[pid].get("class", "object")
                        if is_sampled and raw_frm is not None:
                            screenshot_manager.save_detection_evidence(
                                raw_frm, pid, {"bbox": [x1, y1, x2, y2], "class": cls_label}
                            )
                        label = f"{cls_label} ({pid}) {det.get('confidence', 0.0):.2f}"
                        cv2.rectangle(frm, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frm, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                if cv_writer.isOpened():
                    cv_writer.write(frm)

            cap_out.release()
            cv_writer.release()

            # Rename Pass 2 evidence images to vlm_verified_<class>_*.jpg
            for p_id, p_data in persons.items():
                cls_slug = str(p_data.get("class", "object")).strip().lower()
                ev_prefix = p_data.get("evidence_prefix", "vlm_verified")
                raw_id = str(p_id).lower()
                v_folder = f"{cls_slug}_{raw_id.split('_', 1)[1]}" if "_" in raw_id else f"{cls_slug}_{raw_id}"
                target_ev_folder = os.path.join(output_folder, v_folder)
                if not os.path.isdir(target_ev_folder):
                    target_ev_folder = os.path.join(output_folder, raw_id)
                if os.path.isdir(target_ev_folder):
                    for old_f, new_f in {
                        "first_detection.jpg": f"{ev_prefix}_{cls_slug}_first.jpg",
                        "middle_detection.jpg": f"{ev_prefix}_{cls_slug}_middle.jpg",
                        "best_detection.jpg": f"{ev_prefix}_{cls_slug}_best.jpg",
                        "last_detection.jpg": f"{ev_prefix}_{cls_slug}_last.jpg",
                    }.items():
                        src_p = os.path.join(target_ev_folder, old_f)
                        dst_p = os.path.join(target_ev_folder, new_f)
                        if os.path.isfile(src_p):
                            try:
                                os.replace(src_p, dst_p)
                            except Exception as e:
                                logger.warning("Could not rename evidence %s to %s: %s", src_p, dst_p, e)

            # Re-encode to H.264 MP4 (+faststart) so the video plays in browsers (Chrome)
            try:
                import subprocess
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", raw_video_path,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        verified_video_path,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                if os.path.exists(raw_video_path):
                    os.remove(raw_video_path)
            except Exception as ff_err:
                logger.warning("ffmpeg H.264 transcode failed (%s); keeping mp4v output.", ff_err)
                if os.path.exists(raw_video_path):
                    os.replace(raw_video_path, verified_video_path)

            logger.info("Saved VLM-verified annotated video to: %s", verified_video_path)

        total = time.perf_counter() - t_job
        logger.info(
            "[TIMING] %d frames (%.0fs video, %d sampled) | total %.1fs | %s",
            frame_count, frame_count / video_fps if video_fps else 0, frame_count // skip_interval, total,
            " ".join(f"{k}={v:.1f}s" for k, v in timings.items()),
        )
        devices = {
            "decode": "CPU",
            "detect": describe_device(self.detector.device) if self.detector.device else "not run",
            "reid": describe_device(self.reid_extractor.device) if timings["reid"] else "not run",
            "evidence/keyframes": "CPU",
            "vlm": ollama_device("qwen2.5vl:7b") if (persons or rejected_target_ids) else "not run",
        }
        logger.info("[DEVICE] %s", " | ".join(f"{k}={v}" for k, v in devices.items()))
        if metrics is not None:
            metrics.devices.update(devices)
            metrics.video_seconds = frame_count / video_fps if video_fps else 0.0

        print("\n" + "=" * 70)
        print("[DETECTION OUTPUT SUMMARY]")
        print(f"Total Unique Persons Detected: {len(persons)}")
        for p_id, p_data in persons.items():
            reid_count = p_data.get("reidentification_count", 0)
            print(
                f"  -> {p_id}: Total Duration = {p_data.get('total_duration', 0):.2f}s | "
                f"Appearances = {len(p_data.get('appearances', []))} | "
                f"ReID Count = {reid_count} | "
                f"Severity = {p_data.get('severity') or 'N/A (no VLM decision)'}"
            )
        print("=" * 70 + "\n")

        report(100.0, f"Done. {len(persons)} unique person(s) detected.")
        return persons


def _keep_verify_crop(kept, frame, det, t, top=2, min_gap=1.0):
    """Keep the `top` most confident crops of a target, at least min_gap seconds apart."""
    conf = det["confidence"]
    near = next((k for k in kept if abs(k[1] - t) < min_gap), None)
    rival = near or (min(kept, key=lambda k: k[0]) if len(kept) >= top else None)
    if rival is not None:
        if conf <= rival[0]:
            return
        kept[:] = [k for k in kept if k is not rival]
    kept.append((conf, t, _make_verify_crop(frame, det["bbox"])))


def _make_verify_crop(frame, bbox, min_side=96, out_side=512):
    """Padded, enlarged crop with a thin red box just outside the target and no text."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    side = max(2 * max(x2 - x1, y2 - y1), min_side)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left, top = max(0, cx - side // 2), max(0, cy - side // 2)
    crop = frame[top:min(fh, cy + side // 2), left:min(fw, cx + side // 2)]
    scale = out_side / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    pad = 4
    p1 = (int((x1 - left) * scale) - pad, int((y1 - top) * scale) - pad)
    p2 = (int((x2 - left) * scale) + pad, int((y2 - top) * scale) + pad)
    cv2.rectangle(crop, p1, p2, (0, 0, 255), 2)
    return crop


def _write_verify_crops(folder, kept):
    if not kept:
        return
    os.makedirs(folder, exist_ok=True)
    for i, (_, _, crop) in enumerate(sorted(kept, key=lambda k: -k[0]), 1):
        cv2.imwrite(os.path.join(folder, f"verify_crop_{i}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _annotate_context_frame(frame, bbox, pid):
    """
    Draw a prominent red bounding box around the target object in the frame,
    providing full environmental context while clearly identifying the target.
    """
    if bbox is None:
        return frame
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    except (TypeError, ValueError, IndexError):
        return frame

    annotated = frame.copy()
    # Draw red bounding box (3px thick) around the target
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)

    label = f"Target {pid}"
    cv2.putText(
        annotated,
        label,
        (x1, max(y1 - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )
    return annotated


def extract_keyframes_single_pass(video_path: str, fps: float, output_folder: str, targets: list) -> dict:
    """
    Writes the context keyframes used by the VLM
    (1 frame every 2 s across each target's span, plus its last frame, with the
    target's red box) for ALL targets in a single sequential pass, without
    writing behavior clips.

    targets: list of dicts with person_id, best_time, entry_time, exit_time, history
    (history: [(0-based frame index, bbox, confidence)] -- each keyframe is snapped to the
    nearest frame the target was detected in, so its box is the box from that frame).
    Returns {person_id: [keyframe paths]}.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Could not open video to extract keyframes: %s", video_path)
        return {t["person_id"]: [] for t in targets}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_sec = total_frames / fps if fps > 0 else 0
    sample_step = max(1, int(round(fps * 2.0)))

    wanted = {}   # absolute frame index -> [(path, bbox, person_id)]
    planned = {}  # person_id -> [paths]
    for t in targets:
        entry_time, exit_time = t["entry_time"], t["exit_time"]
        if entry_time is None or exit_time is None:
            start_time = max(0.0, t["best_time"] - 2.0)
            end_time = min(total_sec, start_time + 5.0)
        else:
            start_time = max(0.0, entry_time)
            end_time = min(total_sec, max(exit_time, entry_time + 1.0))
        start_frame = int(start_time * fps)
        last_frame = min(int(end_time * fps), total_frames - 1)

        pid_str = str(t["person_id"]).lower()
        # Same folder as the evidence images, for every class (drone_001, person_001, ...)
        person_folder = os.path.join(output_folder, pid_str)
        os.makedirs(person_folder, exist_ok=True)

        paths = []
        n = last_frame - start_frame + 1
        if n > 0:
            idxs = list(range(0, n, sample_step))
            if idxs[-1] != n - 1:
                idxs.append(n - 1)
            boxes = {h[0]: h[1] for h in t["history"]}
            if boxes:
                idxs = sorted({min(boxes, key=lambda f: abs(f - (start_frame + i))) - start_frame for i in idxs})
            for seq_num, f_idx in enumerate(idxs, 1):
                path = os.path.join(person_folder, f"context_frame_{seq_num:02d}_{f_idx / fps if fps > 0 else 0:.1f}s.jpg")
                wanted.setdefault(start_frame + f_idx, []).append((path, boxes.get(start_frame + f_idx), t["person_id"]))
                paths.append(path)
        planned[t["person_id"]] = paths

    # Sequential decode (grab is cheap); convert only the frames we need.
    pos = 0
    for f_idx in sorted(wanted):
        while pos < f_idx and cap.grab():
            pos += 1
        if pos < f_idx:
            break
        ok, frame = cap.read()
        pos += 1
        if not ok:
            break
        for path, bbox, pid in wanted[f_idx]:
            # Annotated twice on purpose: the old path drew the box/label on the clip
            # frame and again on save, and OpenCV 5's anti-aliased text darkens on
            # a second pass. Keeps the VLM's keyframe images byte-identical.
            annotated = _annotate_context_frame(_annotate_context_frame(frame, bbox, pid), bbox, pid)
            cv2.imwrite(path, annotated)
    cap.release()

    return {pid: [p for p in paths if os.path.exists(p)] for pid, paths in planned.items()}
