"""Milestone 7.3 End-to-End Scenario Tests & Demonstration Verification (S1-S5)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import unittest
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from app.core.config import YOLO_FRAMES_DIR  # noqa: E402
from app.core.state import (  # noqa: E402
    ACTIVITY_FILE,
    CROSS_MODAL_HISTORY_FILE,
    SETTINGS_FILE,
    VIDEO_ANALYSES_FILE,
    _read_json,
    _write_json,
    get_cross_modal_history,
    get_video_analyses,
)
from app.main import app  # noqa: E402
from app.services import video_service  # noqa: E402
from app.utils.rate_limiter import heavy_inference_limiter  # noqa: E402


class Milestone73ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def setUp(self) -> None:
        heavy_inference_limiter.reset()
        self._orig_analyses = get_video_analyses()
        self._orig_history = get_cross_modal_history()
        self._orig_activity = _read_json(ACTIVITY_FILE, [])
        self._orig_settings_existed = SETTINGS_FILE.exists()
        self._orig_settings = SETTINGS_FILE.read_text(encoding="utf-8") if self._orig_settings_existed else None
        self._before_yolo_dirs = (
            {p.name for p in YOLO_FRAMES_DIR.iterdir() if p.is_dir()}
            if YOLO_FRAMES_DIR.exists()
            else set()
        )

    def tearDown(self) -> None:
        _write_json(VIDEO_ANALYSES_FILE, self._orig_analyses)
        _write_json(CROSS_MODAL_HISTORY_FILE, self._orig_history)
        _write_json(ACTIVITY_FILE, self._orig_activity)
        if self._orig_settings_existed and self._orig_settings is not None:
            SETTINGS_FILE.write_text(self._orig_settings, encoding="utf-8")
        elif SETTINGS_FILE.exists():
            SETTINGS_FILE.unlink(missing_ok=True)
        if YOLO_FRAMES_DIR.exists():
            for p in list(YOLO_FRAMES_DIR.iterdir()):
                if p.is_dir() and p.name not in self._before_yolo_dirs:
                    shutil.rmtree(p, ignore_errors=True)

    def _login(self, client: TestClient | None = None) -> None:
        c = client or self.client
        resp = c.post(
            "/api/auth/login",
            json={
                "identifier": "demo@beyondvision.ai",
                "password": "BeyondVision@123",
                "remember_me": True,
            },
        )
        self.assertEqual(resp.status_code, 200)

    def _assert_grounded_claims(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Verify every claim citation points to a retrieved EvidenceItem with source, locator, and excerpt."""
        ev_items = body.get("evidence_items") or []
        valid_map = {
            (str(it.get("source_label")), str(it.get("source_locator"))): str(it.get("excerpt") or "").strip()
            for it in ev_items
        }
        all_citations: list[dict[str, Any]] = []
        for claim in body.get("evidence_claims") or []:
            for cit in claim.get("citations") or []:
                key = (str(cit.get("source_label")), str(cit.get("source_locator")))
                self.assertIn(key, valid_map, f"Unregistered claim citation: {key}")
                self.assertTrue(valid_map[key], f"Empty evidence excerpt for citation: {key}")
                all_citations.append(cit)
        return all_citations

    def test_s1_lab_ppe_real_checkpoint_and_osha_cross_modal(self) -> None:
        test_img_dir = video_service.PPE_DATASET_DIR / "test" / "images"
        if (
            importlib.util.find_spec("cv2") is None
            or importlib.util.find_spec("ultralytics") is None
            or not video_service.PPE_YOLO_WEIGHTS.exists()
            or not test_img_dir.exists()
        ):
            self.skipTest("Optional cv2 / ultralytics / PPE checkpoint or prepared dataset missing.")

        imgs = sorted(test_img_dir.glob("*.jpg"))
        if not imgs:
            self.skipTest("No prepared PPE test images available.")

        self._login()

        # 1. Run genuine Lab PPE YOLOv11n analysis on an existing prepared test sample
        r_ppe = self.client.post(
            "/api/video/analyze-dataset-image",
            json={
                "rel_path": f"test/{imgs[0].name}",
                "model_type": "ppe",
                "include_osha_guidance": True,
            },
        )
        self.assertEqual(r_ppe.status_code, 200)
        ppe_body = r_ppe.json()
        self.assertEqual(ppe_body["model_type"], "ppe")
        self.assertEqual(ppe_body["enhancement_summary"]["enhance_mode"], "off")
        assessment = ppe_body["ppe_assessment"]
        self.assertIn(
            assessment["overall_status"],
            {"Detected PPE", "Possible PPE Concern", "Uncertain / Insufficient Evidence"},
        )
        lim_text = " ".join(assessment.get("limitations") or []).lower()
        self.assertIn("no gloves", lim_text)

        # Verify OSHA 3404 citations carry authentic document name, valid page number, and excerpt
        osha_cits = (ppe_body.get("osha_guidance") or {}).get("citations") or []
        self.assertTrue(osha_cits, "Expected OSHA 3404 citations from Text RAG for PPE assessment.")
        for cit in osha_cits:
            self.assertEqual(cit["document_name"], "OSHA 3404 Laboratory Safety Guidance")
            self.assertRegex(str(cit["page_number"]).strip(), r"^\d+(?:-\d+)?$")
            self.assertTrue(str(cit.get("excerpt") or "").strip())

        # Verify Video QA over the stored analysis preserves advisory language
        r_vid_ask = self.client.post(
            "/api/video/ask",
            json={
                "question": "Summarize the PPE detections, limitations, and OSHA references.",
                "analysis_id": ppe_body["analysis_id"],
            },
        )
        self.assertEqual(r_vid_ask.status_code, 200)
        self.assertIn("Advisory PPE Assessment", r_vid_ask.json()["answer"])

        # Add a deterministic multi-class PPE record alongside the real run so Shoes, Mask & No Gloves safeguards
        # are always exercised regardless of which detections appear in imgs[0]
        fixture_ppe = {
            "analysis_id": "m73_ppe_safeguard",
            "source_type": "dataset_image",
            "model_type": "ppe",
            "model_label": "Lab PPE YOLOv11n (Epoch 15)",
            "video_name": "001_m73_safeguard_check.jpg",
            "frames_analyzed": 1,
            "unique_classes": ["Person", "Shoes", "Mask", "No Gloves"],
            "class_counts": {"Person": 1, "Shoes": 2, "Mask": 1, "No Gloves": 1},
            "person_count": 1,
            "ppe_assessment": {
                "overall_status": "Possible PPE Concern",
                "summary": "No Gloves visual cue detected alongside Shoes and Mask.",
                "conflict_resolutions": [],
                "uncertainty_warnings": ["Experimental Epoch 15 checkpoint; No Gloves has 0 unseen eval targets."],
                "limitations": [
                    "No Gloves has 0 unseen validation/test targets.",
                    "Shoes does not verify protective lab footwear compliance.",
                    "Mask does not prove respirator certification.",
                ],
            },
            "osha_guidance": ppe_body["osha_guidance"],
            "created_at": "2026-12-22T00:00:00+00:00",
        }
        _write_json(VIDEO_ANALYSES_FILE, get_video_analyses() + [fixture_ppe])

        # 2. Retrieve PPE assessment + OSHA 3404 via Cross-Modal AI
        r_cm = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Compare stored Lab PPE YOLO observations (gloves, mask, shoes) with referenced OSHA 3404 laboratory safety guidance.",
                "modalities": ["video", "text"],
            },
        )
        self.assertEqual(r_cm.status_code, 200)
        cm = r_cm.json()

        ev_items = cm.get("evidence_items") or []
        ppe_items = [it for it in ev_items if it["evidence_kind"] == "yolo_detection" and (it.get("metadata") or {}).get("model_type") == "ppe"]
        osha_items = [it for it in ev_items if it["modality"] == "text" and it.get("source_label") == "OSHA 3404 Laboratory Safety Guidance"]
        self.assertTrue(ppe_items, "Expected stored PPE YOLO EvidenceItem in Cross-Modal response.")
        self.assertTrue(osha_items, "Expected OSHA 3404 Laboratory Safety Guidance EvidenceItem.")
        for oi in osha_items:
            self.assertRegex(str(oi.get("source_locator")), r"p\.\s*\d+")
            self.assertTrue(str(oi.get("excerpt") or "").strip())

        self._assert_grounded_claims(cm)
        joined_notes = " ".join(c["summary"] for c in cm.get("conflicts_or_gaps") or []).lower()
        self.assertIn("not a confirmed regulatory finding", joined_notes)
        self.assertIn("unsynchronized", joined_notes)
        self.assertIn("epoch 15", joined_notes)
        self.assertIn("no gloves", joined_notes)
        self.assertIn("shoes detection confirms shoe presence only", joined_notes)
        self.assertIn("mask detection confirms face covering presence only", joined_notes)

        ans_low = cm["answer"].lower()
        self.assertNotIn("verified protective footwear", ans_low)
        self.assertNotIn("proves certified respirator", ans_low)

    def test_s2_audio_and_text_cross_modal_non_synchronized(self) -> None:
        self._login()
        r_aud_ov = self.client.get("/api/audio/overview")
        self.assertEqual(r_aud_ov.status_code, 200)
        self.assertGreaterEqual(r_aud_ov.json()["counts"]["transcripts"], 1)

        r_cm = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance.",
                "modalities": ["audio", "text"],
            },
        )
        self.assertEqual(r_cm.status_code, 200)
        cm = r_cm.json()
        ev_items = cm.get("evidence_items") or []

        aud_items = [it for it in ev_items if it["modality"] == "audio"]
        txt_items = [it for it in ev_items if it["modality"] == "text"]
        self.assertTrue(aud_items, "Expected real Audio transcript evidence item.")
        self.assertTrue(txt_items, "Expected real indexed Text document evidence item.")

        for ai in aud_items:
            self.assertEqual(ai["evidence_kind"], "transcript_excerpt")
            self.assertTrue(str(ai.get("source_label") or "").strip())
            self.assertRegex(str(ai.get("source_locator")), r"\[\d{2}:\d{2}:\d{2}\s*-\s*\d{2}:\d{2}:\d{2}\]")
            self.assertTrue(str(ai.get("excerpt") or "").strip())

        for ti in txt_items:
            self.assertIn(ti["evidence_kind"], {"document_chunk", "ocr_document_chunk"})
            self.assertIn(
                ti["source_label"],
                {"OSHA 3404 Laboratory Safety Guidance", "CDC Heads Up Concussion in Youth Sports", "MIT 6.0001 Lecture 1 — What is Computation", "MIT 6.0001 Lecture 2 — Branching & Iteration"},
            )
            self.assertRegex(str(ti.get("source_locator")), r"p\.\s*\d+")
            self.assertTrue(str(ti.get("excerpt") or "").strip())

        cits = self._assert_grounded_claims(cm)
        self.assertTrue(cits)
        rel_text = " ".join(c["summary"] for c in cm.get("conflicts_or_gaps") or []).lower()
        self.assertTrue(
            "separate sources" in rel_text or "separate recordings" in rel_text,
            f"Expected explicit independent-source disclosure in: {rel_text}",
        )

    def test_s3_sensor_and_text_historical_provenance_and_prediction(self) -> None:
        self._login()
        r_sen_ov = self.client.get("/api/sensor/overview", params={"test_pct": 20})
        self.assertEqual(r_sen_ov.status_code, 200)
        self.assertGreater(r_sen_ov.json()["counts"]["total_records"], 10000)

        r_pred = self.client.post(
            "/api/sensor/predict",
            json={
                "temp_avg": 26.8,
                "light_avg": 180.0,
                "sound_avg": 1.8,
                "S5_CO2": 950.0,
                "S5_CO2_Slope": 2.5,
                "pir_any": True,
                "hour": 11,
            },
        )
        self.assertEqual(r_pred.status_code, 200)
        self.assertIn(r_pred.json()["label"], {"Occupied", "Empty"})

        r_cm = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 laboratory safety guidance.",
                "modalities": ["sensor", "text"],
            },
        )
        self.assertEqual(r_cm.status_code, 200)
        cm = r_cm.json()
        ev_items = cm.get("evidence_items") or []

        sen_items = [it for it in ev_items if it["modality"] == "sensor"]
        txt_items = [it for it in ev_items if it["modality"] == "text"]
        self.assertTrue(sen_items, "Expected Sensor dataset evidence items.")
        self.assertTrue(txt_items, "Expected OSHA 3404 Text evidence items.")

        for si in sen_items:
            self.assertEqual(si["source_label"], "Occupancy_Estimation.csv")
            self.assertIn(si["evidence_kind"], {"dataset_statistic", "recorded_measurement"})
            meta = si.get("metadata") or {}
            self.assertEqual(meta.get("origin"), "sensor_dataset")
            self.assertIs(meta.get("synchronized"), False)
            self.assertRegex(str(si.get("source_locator")), r"201[78]-\d{2}-\d{2}")

        self.assertTrue(any(ti["source_label"] == "OSHA 3404 Laboratory Safety Guidance" for ti in txt_items))
        self._assert_grounded_claims(cm)

        notes = " ".join(c["summary"] for c in cm.get("conflicts_or_gaps") or []).lower()
        self.assertIn("not synchronized", notes)
        self.assertIn("historical environmental logs", notes)

    def test_s4_insufficient_and_contradictory_evidence_guards(self) -> None:
        self._login()

        # Subcase A: Completely unsupported premise -> strict insufficient verdict, zero invented evidence
        r_unsup = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "How do you bake a chocolate souffle on Mars permafrost?",
                "modalities": ["audio", "video", "text", "sensor"],
            },
        )
        self.assertEqual(r_unsup.status_code, 200)
        unsup = r_unsup.json()
        self.assertEqual(unsup["evidence_sufficiency"]["status"], "insufficient")
        self.assertEqual(unsup["evidence_items"], [])
        self.assertIn("insufficient", unsup["synthesis"].lower())

        # Subcase B: Deterministic 0-person EmptyLab YOLO fixture vs Sensor occupancy=1..3 -> unsynchronized potential_conflict
        _write_json(
            VIDEO_ANALYSES_FILE,
            [
                {
                    "analysis_id": "m73_emptylab_zero",
                    "source_type": "upload",
                    "model_type": "sports",
                    "video_name": "EmptyLab_clip.mp4",
                    "duration_sec": 4.0,
                    "fps": 30.0,
                    "frames_analyzed": 2,
                    "unique_classes": [],
                    "class_counts": {},
                    "person_count": 0,
                    "summary": "Detected 0 object(s) across 2 sampled frames in EmptyLab_clip.mp4.",
                    "frames": [{"frame_index": 0, "timestamp": "00:00.0", "detections": []}],
                    "created_at": "2026-12-22T00:00:00+00:00",
                }
            ],
        )
        r_zero_vs_sen = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?",
                "modalities": ["video", "sensor"],
            },
        )
        self.assertEqual(r_zero_vs_sen.status_code, 200)
        z_body = r_zero_vs_sen.json()
        self.assertEqual(z_body["evidence_sufficiency"]["status"], "partial")
        conflicts = [c for c in z_body.get("conflicts_or_gaps") or [] if c["type"] == "potential_conflict"]
        self.assertTrue(conflicts, "Expected potential_conflict between 0-person YOLO clip and occupied sensor log.")
        self.assertIn("0 'person'", conflicts[0]["summary"].lower())
        self.assertIn("unsynchronized", conflicts[0]["summary"].lower())

        # Subcase C: Capitalized "Person": 1 PPE fixture vs Sensor peak ambient sound + occupancy -> must NOT falsely claim 0 persons
        _write_json(
            VIDEO_ANALYSES_FILE,
            [
                {
                    "analysis_id": "m73_cap_person_1",
                    "source_type": "dataset_image",
                    "model_type": "ppe",
                    "video_name": "001_cap_person.jpg",
                    "frames_analyzed": 1,
                    "unique_classes": ["Person", "Gloves"],
                    "class_counts": {"Person": 1, "Gloves": 2},
                    "person_count": 1,
                    "ppe_assessment": {"overall_status": "Detected PPE"},
                    "summary": "Detected 1 Person and 2 Gloves.",
                    "created_at": "2026-12-22T00:00:00+00:00",
                }
            ],
        )
        r_one_vs_peak0 = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Compare the person detected in video with sensor peak ambient sound and occupancy logs.",
                "modalities": ["video", "sensor"],
            },
        )
        self.assertEqual(r_one_vs_peak0.status_code, 200)
        one_body = r_one_vs_peak0.json()
        joined_one = " ".join(c["summary"] for c in one_body.get("conflicts_or_gaps") or []).lower()
        self.assertNotIn("0 'person'", joined_one)
        self.assertIn("not synchronized", joined_one)
        self.assertIn("cause is unverified from telemetry alone", joined_one)
        self._assert_grounded_claims(one_body)

    def test_s5_unified_workflow_auth_search_settings_and_media(self) -> None:
        anon = TestClient(app)
        for protected_path in ("/api/overview", "/api/settings", "/api/search?q=python"):
            self.assertEqual(anon.get(protected_path).status_code, 401)

        self._login(anon)

        # Overview + all four modality overviews + settings
        ov = anon.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.json()
        self.assertFalse(ov_data["settings_status"]["wired_to_inference"])

        for ep in (
            "/api/audio/overview",
            "/api/video/overview",
            "/api/text/overview",
            "/api/sensor/overview?test_pct=20",
            "/api/settings",
        ):
            r = anon.get(ep)
            self.assertEqual(r.status_code, 200, f"Endpoint failed: {ep}")

        # Global Search across all 4 modalities + provenance + zero noise
        _write_json(
            VIDEO_ANALYSES_FILE,
            [
                {
                    "analysis_id": "m73_wf_ppe",
                    "source_type": "dataset_image",
                    "model_type": "ppe",
                    "video_name": "001_ppe_wf.jpg",
                    "frames_analyzed": 1,
                    "unique_classes": ["Person", "Lab Coat", "Glasses"],
                    "class_counts": {"Person": 1, "Lab Coat": 1, "Glasses": 1},
                    "person_count": 1,
                    "ppe_assessment": {"overall_status": "Detected PPE"},
                    "summary": "Detected Person wearing Lab Coat and Glasses.",
                    "created_at": "2026-12-22T00:00:00+00:00",
                }
            ],
        )
        s_ppe = anon.get("/api/search", params={"q": "lab coat ppe"}).json()
        self.assertTrue(s_ppe["video_detections"])
        self.assertEqual(s_ppe["video_detections"][0]["source_type"], "video_detection")
        self.assertIn("not live or temporally synchronized", s_ppe["provenance_note"].lower())

        s_aud = anon.get("/api/search", params={"q": "Excel"}).json()
        self.assertTrue(s_aud["audio"])
        self.assertEqual(s_aud["audio"][0]["source_type"], "transcript")

        s_txt = anon.get("/api/search", params={"q": "OSHA laboratory safety"}).json()
        self.assertTrue(s_txt["text"])
        self.assertEqual(s_txt["text"][0]["source_type"], "indexed_document")

        s_sen = anon.get("/api/search", params={"q": "CO2 room occupancy"}).json()
        self.assertTrue(s_sen["sensor"])
        self.assertEqual(s_sen["sensor"][0]["source_type"], "dataset_statistic")

        # Media security + range + logout invalidation
        media_url = "/media/yolo_plots/ppe_detection/ppe_evaluation_report.json"
        if (Path(__file__).resolve().parents[2] / "BeyondVision_video_trained" / "runs" / "detect" / "BeyondVision" / "ppe_detection" / "ppe_evaluation_report.json").exists():
            r_rng = anon.get(media_url, headers={"Range": "bytes=0-31"})
            self.assertEqual(r_rng.status_code, 206)
            self.assertEqual(r_rng.headers.get("cache-control"), "no-store")

        self.assertEqual(anon.post("/api/auth/logout").status_code, 200)
        self.assertEqual(anon.get("/api/overview").status_code, 401)
        if (Path(__file__).resolve().parents[2] / "BeyondVision_video_trained" / "runs" / "detect" / "BeyondVision" / "ppe_detection" / "ppe_evaluation_report.json").exists():
            r_post_logout = anon.get(media_url)
            self.assertEqual(r_post_logout.status_code, 401)
            self.assertEqual(r_post_logout.headers.get("cache-control"), "no-store")


if __name__ == "__main__":
    unittest.main(verbosity=2)
