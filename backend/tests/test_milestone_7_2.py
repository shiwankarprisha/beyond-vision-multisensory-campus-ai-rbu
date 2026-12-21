"""Milestone 7.2 tests: Global Overview, 4-Modality Global Search, PPE Artifacts, and Media Cache/Range Security."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from app.core.state import VIDEO_ANALYSES_FILE, _write_json, get_video_analyses  # noqa: E402
from app.main import app  # noqa: E402
from app.utils.rate_limiter import heavy_inference_limiter  # noqa: E402


class Milestone72Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def setUp(self) -> None:
        heavy_inference_limiter.reset()

    def _login(self, client: TestClient | None = None) -> None:
        c = client or self.client
        resp = c.post(
            "/api/auth/login",
            json={"identifier": "demo@beyondvision.ai", "password": "BeyondVision@123", "remember_me": True},
        )
        self.assertEqual(resp.status_code, 200)

    def test_01_overview_includes_sports_and_ppe_models_without_fabricating(self) -> None:
        self._login()
        resp = self.client.get("/api/overview")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        for mod in ("audio", "video", "text", "sensor"):
            self.assertIn(mod, body["modalities"])

        vid = body["modalities"]["video"]
        self.assertIn("sports_map50", vid)
        self.assertIn("ppe_available", vid)
        self.assertIn("ppe_eval_images", vid)
        self.assertIn("ppe_checkpoint_note", vid)
        self.assertIn("ppe_metrics", vid)

        if vid["ppe_available"]:
            model_names = [m["name"] for m in body["available_models"]]
            self.assertTrue(
                any("Lab PPE" in name and "Epoch 15" in name for name in model_names),
                f"Expected Lab PPE Epoch 15 entry in available_models: {model_names}",
            )
            self.assertAlmostEqual(vid["ppe_val_map50"], 0.8373, places=3)
            self.assertAlmostEqual(vid["ppe_test_map50"], 0.8049, places=3)
            self.assertEqual(vid["ppe_eval_images"], 74)

        settings_status = body.get("settings_status") or {}
        self.assertFalse(settings_status.get("wired_to_inference", True))
        self.assertIn("whisper_model", settings_status.get("note", ""))

    def test_02_global_search_covers_all_four_modalities_with_source_labels_and_filters_noise(self) -> None:
        self._login()
        orig_analyses = get_video_analyses()
        try:
            fixtures = [
                {
                    "analysis_id": "m72_sports_rec",
                    "source_type": "dataset_image",
                    "model_type": "sports",
                    "model_label": "Sports YOLOv11n",
                    "video_name": "sports_skateboard_72.jpg",
                    "frames_analyzed": 1,
                    "unique_classes": ["person", "skateboard"],
                    "class_counts": {"person": 1, "skateboard": 1},
                    "person_count": 1,
                    "summary": "Detected person on skateboard.",
                    "created_at": "2026-12-22T00:00:00+00:00",
                },
                {
                    "analysis_id": "m72_ppe_rec",
                    "source_type": "dataset_image",
                    "model_type": "ppe",
                    "model_label": "Lab PPE YOLOv11n (Epoch 15)",
                    "video_name": "001_ppe_gloves_72.jpg",
                    "frames_analyzed": 1,
                    "unique_classes": ["Person", "Gloves", "Shoes"],
                    "class_counts": {"Person": 1, "Gloves": 2, "Shoes": 2},
                    "person_count": 1,
                    "ppe_assessment": {
                        "overall_status": "Detected PPE",
                        "summary": "Gloves and Shoes detected (visual observation only).",
                    },
                    "summary": "PPE cues detected in laboratory corridor.",
                    "created_at": "2026-12-22T00:00:00+00:00",
                },
            ]
            _write_json(VIDEO_ANALYSES_FILE, orig_analyses + fixtures)

            # 1) Audio transcript search
            r_aud = self.client.get("/api/search", params={"q": "Excel"})
            self.assertEqual(r_aud.status_code, 200)
            d_aud = r_aud.json()
            self.assertTrue(d_aud["audio"], "Expected Audio hits for 'Excel'")
            self.assertEqual(d_aud["audio"][0]["source_type"], "transcript")
            self.assertIn("not live or temporally synchronized", d_aud.get("provenance_note", "").lower())

            # 2) Video lecture search
            r_vid = self.client.get("/api/search", params={"q": "python"})
            self.assertEqual(r_vid.status_code, 200)
            d_vid = r_vid.json()
            self.assertTrue(d_vid["video"], "Expected Video lecture hits for 'python'")
            self.assertEqual(d_vid["video"][0]["source_type"], "transcript")

            # 3) Video detection search (both Sports and PPE)
            r_det_sports = self.client.get("/api/search", params={"q": "skateboard"})
            self.assertEqual(r_det_sports.status_code, 200)
            sports_hits = r_det_sports.json()["video_detections"]
            self.assertTrue(any(h["analysis_id"] == "m72_sports_rec" for h in sports_hits))
            self.assertEqual(sports_hits[0]["source_type"], "video_detection")

            r_det_ppe = self.client.get("/api/search", params={"q": "gloves PPE"})
            self.assertEqual(r_det_ppe.status_code, 200)
            ppe_hits = r_det_ppe.json()["video_detections"]
            self.assertTrue(any(h["analysis_id"] == "m72_ppe_rec" and h["model_type"] == "ppe" for h in ppe_hits))
            self.assertEqual(ppe_hits[0]["source_type"], "video_detection")

            # 4) Text document search
            r_txt = self.client.get("/api/search", params={"q": "OSHA laboratory safety"})
            self.assertEqual(r_txt.status_code, 200)
            txt_hits = r_txt.json()["text"]
            self.assertTrue(txt_hits, "Expected indexed Text document hits for OSHA query")
            self.assertEqual(txt_hits[0]["source_type"], "indexed_document")

            # 5) Sensor dataset statistic / anomaly search (explicit historical scope)
            r_sen = self.client.get("/api/search", params={"q": "CO2 room occupancy"})
            self.assertEqual(r_sen.status_code, 200)
            sen_hits = r_sen.json()["sensor"]
            self.assertTrue(sen_hits, "Expected Sensor dataset_statistic hits for CO2 occupancy query")
            self.assertEqual(sen_hits[0]["source_type"], "dataset_statistic")
            self.assertIn("not live telemetry", sen_hits[0]["scope_note"].lower())

            # 6) Unrelated gibberish returns zero matches (no padding weak results)
            r_noise = self.client.get("/api/search", params={"q": "zxqvknonsense991"})
            self.assertEqual(r_noise.status_code, 200)
            dn = r_noise.json()
            self.assertEqual(dn["audio"], [])
            self.assertEqual(dn["video"], [])
            self.assertEqual(dn["video_detections"], [])
            self.assertEqual(dn["text"], [])
            self.assertEqual(dn["sensor"], [])
        finally:
            _write_json(VIDEO_ANALYSES_FILE, orig_analyses)

    def test_03_media_cache_control_no_store_range_and_logout(self) -> None:
        media_url = "/media/yolo_plots/ppe_detection/ppe_evaluation_report.json"
        if not (Path(__file__).resolve().parents[2] / "BeyondVision_video_trained" / "runs" / "detect" / "BeyondVision" / "ppe_detection" / "ppe_evaluation_report.json").exists():
            self.skipTest("PPE evaluation report artifact not present.")

        anon = TestClient(app)
        # 1. Unauthenticated blocked with Cache-Control: no-store
        r_unauth = anon.get(media_url)
        self.assertEqual(r_unauth.status_code, 401)
        self.assertEqual(r_unauth.headers.get("cache-control"), "no-store")

        # 2. Authenticated access returns 200 + Cache-Control: no-store
        self._login(anon)
        r_ok = anon.get(media_url)
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.headers.get("cache-control"), "no-store")

        # 3. Authenticated HTTP 206 Byte-Range seeking preserved alongside Cache-Control: no-store
        r_range = anon.get(media_url, headers={"Range": "bytes=0-63"})
        self.assertEqual(r_range.status_code, 206)
        self.assertIn("bytes 0-63/", r_range.headers.get("content-range", ""))
        self.assertEqual(r_range.headers.get("cache-control"), "no-store")
        self.assertEqual(len(r_range.content), 64)

        # 4. Logout invalidates session so cached/reused browser session is rejected with no-store
        r_out = anon.post("/api/auth/logout")
        self.assertEqual(r_out.status_code, 200)
        r_after = anon.get(media_url)
        self.assertEqual(r_after.status_code, 401)
        self.assertEqual(r_after.headers.get("cache-control"), "no-store")


if __name__ == "__main__":
    unittest.main(verbosity=2)
