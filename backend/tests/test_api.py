"""Comprehensive backend API + Authentication/OTP tests using FastAPI TestClient."""

from __future__ import annotations

import io
import json
import sys
import time
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from app.api.routes import auth as auth_routes  # noqa: E402
from app.main import app  # noqa: E402
from app.services import auth_service  # noqa: E402
from app.utils.rate_limiter import SlidingWindowLimiter, heavy_inference_limiter  # noqa: E402


class BeyondVisionAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def setUp(self) -> None:
        heavy_inference_limiter.reset()

    def _login_demo(self, identifier: str = "demo@beyondvision.ai", password: str = "BeyondVision@123", remember_me: bool = True):
        return self.client.post(
            "/api/auth/login",
            json={"identifier": identifier, "password": password, "remember_me": remember_me},
        )

    def test_00_auth_protected_routes_and_login_flows(self) -> None:
        # 1. Public health works; protected dashboard routes reject unauthenticated calls
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/api/overview").status_code, 401)
        self.assertEqual(self.client.post("/api/text/ask", json={"question": "test", "top_k": 3}).status_code, 401)

        # 2. Invalid credentials (wrong password / unknown account) return generic 401
        bad_pw = self._login_demo("demo@beyondvision.ai", "WrongPass@999")
        self.assertEqual(bad_pw.status_code, 401)
        bad_user = self._login_demo("nobody_user", "BeyondVision@123")
        self.assertEqual(bad_user.status_code, 401)
        self.assertEqual(bad_pw.json()["detail"], bad_user.json()["detail"])

        # 3. Login via email
        ok_email = self._login_demo("DEMO@BEYONDVISION.AI", "BeyondVision@123", remember_me=True)
        self.assertEqual(ok_email.status_code, 200)
        self.assertEqual(ok_email.json()["user"]["username"], "beyondvision")
        self.assertEqual(self.client.get("/api/auth/me").status_code, 200)

        # 4. Logout clears session and blocks /api/auth/me
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

        # 5. Login via username
        ok_user = self._login_demo("beyondvision", "BeyondVision@123", remember_me=False)
        self.assertEqual(ok_user.status_code, 200)
        self.assertEqual(ok_user.json()["user"]["email"], "demo@beyondvision.ai")
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)

    def test_00b_forgot_password_otp_and_reset_flows(self) -> None:
        # Reset limiters and challenge state for deterministic test
        auth_routes.otp_request_limiter.reset()
        auth_routes.otp_verify_limiter.reset()
        auth_routes.login_limiter.reset()
        auth_service.OTP_FILE.unlink(missing_ok=True)

        # 1. Invalid email format -> 422
        bad_email = self.client.post("/api/auth/forgot-password", json={"email": "not-an-email"})
        self.assertEqual(bad_email.status_code, 422)

        # 2. Unknown email -> neutral response with NO demo_otp leaked
        unk = self.client.post("/api/auth/forgot-password", json={"email": "unknown@campus.edu"})
        self.assertEqual(unk.status_code, 200)
        self.assertIsNone(unk.json().get("demo_otp"))

        # 3. Valid email -> demo OTP returned + no-email notice
        fp = self.client.post("/api/auth/forgot-password", json={"email": "demo@beyondvision.ai"})
        self.assertEqual(fp.status_code, 200)
        fp_body = fp.json()
        self.assertTrue(fp_body["demo_mode"])
        self.assertIn("No actual email was sent", fp_body["demo_notice"])
        otp = fp_body["demo_otp"]
        self.assertEqual(len(otp), 6)
        self.assertTrue(otp.isdigit())

        # 4. Immediate resend blocked by 30s cooldown -> 429
        resend_fast = self.client.post("/api/auth/forgot-password", json={"email": "demo@beyondvision.ai"})
        self.assertEqual(resend_fast.status_code, 429)

        # 5. Wrong OTP increments attempts and locks after 5 tries -> 429
        for attempt in range(4):
            bad_otp = self.client.post(
                "/api/auth/verify-otp",
                json={"email": "demo@beyondvision.ai", "otp": "000000" if otp != "000000" else "999999"},
            )
            self.assertEqual(bad_otp.status_code, 400)
        locked = self.client.post(
            "/api/auth/verify-otp",
            json={"email": "demo@beyondvision.ai", "otp": "000000" if otp != "000000" else "999999"},
        )
        self.assertEqual(locked.status_code, 429)

        # 6. Simulate expired OTP in state file -> 400 expired
        ch = json.loads(auth_service.OTP_FILE.read_text(encoding="utf-8"))
        ch["demo@beyondvision.ai"]["attempts"] = 0
        ch["demo@beyondvision.ai"]["expires_at"] = time.time() - 5
        auth_service.OTP_FILE.write_text(json.dumps(ch), encoding="utf-8")
        exp_resp = self.client.post("/api/auth/verify-otp", json={"email": "demo@beyondvision.ai", "otp": otp})
        self.assertEqual(exp_resp.status_code, 400)
        self.assertIn("expired", exp_resp.json()["detail"].lower())

        # 7. Simulate cooldown elapsed -> Resend OTP succeeds and issues fresh OTP
        ch["demo@beyondvision.ai"]["last_sent_at"] = time.time() - 40
        auth_service.OTP_FILE.write_text(json.dumps(ch), encoding="utf-8")
        fp2 = self.client.post("/api/auth/forgot-password", json={"email": "demo@beyondvision.ai"})
        self.assertEqual(fp2.status_code, 200)
        otp2 = fp2.json()["demo_otp"]

        # 8. Valid OTP verification -> returns single-use reset_token
        ver = self.client.post("/api/auth/verify-otp", json={"email": "demo@beyondvision.ai", "otp": otp2})
        self.assertEqual(ver.status_code, 200)
        reset_token = ver.json()["reset_token"]
        self.assertTrue(ver.json()["verified"])

        # 9. Log in with old password before reset so we can verify session invalidation
        old_session = TestClient(app)
        self.assertEqual(
            old_session.post(
                "/api/auth/login",
                json={"identifier": "demo@beyondvision.ai", "password": "BeyondVision@123", "remember_me": False},
            ).status_code,
            200,
        )
        self.assertEqual(old_session.get("/api/auth/me").status_code, 200)

        # 10. Password mismatch -> 400
        mismatch = self.client.post(
            "/api/auth/reset-password",
            json={
                "email": "demo@beyondvision.ai",
                "reset_token": reset_token,
                "new_password": "NewCampus@2026",
                "confirm_password": "Different@2026",
            },
        )
        self.assertEqual(mismatch.status_code, 400)

        # 11. Valid password reset succeeds
        rst = self.client.post(
            "/api/auth/reset-password",
            json={
                "email": "demo@beyondvision.ai",
                "reset_token": reset_token,
                "new_password": "NewCampus@2026",
                "confirm_password": "NewCampus@2026",
            },
        )
        self.assertEqual(rst.status_code, 200)
        self.assertTrue(rst.json()["reset"])

        # 12. Old session cookie was invalidated by token_version bump -> 401
        self.assertEqual(old_session.get("/api/auth/me").status_code, 401)

        # 13. Reuse of consumed reset token blocked -> 400
        reuse = self.client.post(
            "/api/auth/reset-password",
            json={
                "email": "demo@beyondvision.ai",
                "reset_token": reset_token,
                "new_password": "Another@2026",
                "confirm_password": "Another@2026",
            },
        )
        self.assertEqual(reuse.status_code, 400)

        # 14. Old password rejected, new password works
        self.assertEqual(self._login_demo("demo@beyondvision.ai", "BeyondVision@123").status_code, 401)
        self.assertEqual(self._login_demo("beyondvision", "NewCampus@2026").status_code, 200)

        # Restore demo account back to BeyondVision@123 for clean local demo state
        auth_service.OTP_FILE.unlink(missing_ok=True)
        auth_service.USERS_FILE.unlink(missing_ok=True)
        auth_routes.login_limiter.reset()
        self.client.post("/api/auth/logout")

    def test_01_health_and_settings(self) -> None:
        self.assertEqual(self._login_demo().status_code, 200)
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        s = self.client.get("/api/settings")
        self.assertEqual(s.status_code, 200)
        data = s.json()
        self.assertIn("whisper_model", data)

        u = self.client.post("/api/settings", json=data)
        self.assertEqual(u.status_code, 200)

    def test_02_overview_and_search(self) -> None:
        self.assertEqual(self._login_demo().status_code, 200)
        r = self.client.get("/api/overview")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for mod in ("audio", "video", "text", "sensor"):
            self.assertIn(mod, body["modalities"])
        self.assertGreater(body["modalities"]["text"]["chunks"], 200)
        self.assertGreater(body["modalities"]["sensor"]["records"], 10000)

        sr = self.client.get("/api/search", params={"q": "python"})
        self.assertEqual(sr.status_code, 200)
        sdata = sr.json()
        self.assertEqual(sdata["query"], "python")
        self.assertIn("text", sdata)
        self.assertIn("video", sdata)

    def test_03_sensor_endpoints_and_validation(self) -> None:
        self.assertEqual(self._login_demo().status_code, 200)
        ov = self.client.get("/api/sensor/overview", params={"test_pct": 20})
        self.assertEqual(ov.status_code, 200)
        d = ov.json()
        self.assertGreater(d["evaluation"]["accuracy"], 0.9)
        self.assertEqual(len(d["evaluation"]["confusion_matrix"]), 2)

        pred = self.client.post(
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
        self.assertEqual(pred.status_code, 200)
        p = pred.json()
        self.assertIn(p["label"], ("Occupied", "Empty"))
        self.assertIn("count_probabilities", p)

        bad = self.client.post(
            "/api/sensor/predict",
            json={
                "temp_avg": 25.0,
                "light_avg": 0.0,
                "sound_avg": 0.1,
                "S5_CO2": 400.0,
                "S5_CO2_Slope": 0.0,
                "pir_any": False,
                "hour": 99,
            },
        )
        self.assertEqual(bad.status_code, 422)

    def test_04_audio_endpoints_and_validation(self) -> None:
        from app.core.config import AUDIO_PROCESSED_DIR, AUDIO_UPLOAD_DIR

        # Unauthenticated streaming access must fail
        unauth_client = TestClient(app)
        self.assertEqual(unauth_client.get("/api/audio/media/Interview_Audio").status_code, 401)

        self.assertEqual(self._login_demo().status_code, 200)
        ov = self.client.get("/api/audio/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.json()
        self.assertGreaterEqual(ov_data["counts"]["transcripts"], 4)
        self.assertTrue(ov_data["models"]["faster_whisper_installed"])
        self.assertTrue(ov_data["models"]["noisereduce_installed"])

        det = self.client.get("/api/audio/recordings/Interview_Audio")
        self.assertEqual(det.status_code, 200)
        det_json = det.json()
        self.assertIsNotNone(det_json["transcript"])
        self.assertIsNotNone(det_json["raw_media_url"])
        self.assertIsNotNone(det_json["processed_media_url"])

        # Authenticated media playback & strict directory/non-audio blocking
        self.assertEqual(
            self.client.get("/api/audio/media/Interview_Audio", params={"kind": "raw"}).status_code,
            200,
        )
        self.assertEqual(
            self.client.get("/api/audio/media/Interview_Audio", params={"kind": "processed"}).status_code,
            200,
        )
        for bad_target in (
            "..%2Fconfig",
            "bad$name",
            "auth_users",
            "..%2Fstate%2Fauth_users",
            "..%2Fmeta%2FInterview_Audio",
            "Interview_Audio.json",
            "meta",
            "transcripts",
        ):
            self.assertIn(
                self.client.get(f"/api/audio/media/{bad_target}", params={"kind": "processed"}).status_code,
                (400, 403, 404),
            )

        # Verify unit-level guard blocks runtime non-audio_16k files (meta/transcripts)
        from unittest.mock import patch
        from fastapi import HTTPException
        from app.services import audio_service

        fake_meta = AUDIO_PROCESSED_DIR / "meta" / "Interview_Audio.json"
        fake_meta.parent.mkdir(parents=True, exist_ok=True)
        was_meta = fake_meta.exists()
        if not was_meta:
            fake_meta.write_text("{}", encoding="utf-8")
        try:
            with patch.object(audio_service, "_find_preprocessed_wav", return_value=fake_meta):
                with self.assertRaises(HTTPException) as ctx:
                    audio_service.get_audio_media_path("Interview_Audio", kind="processed")
                self.assertEqual(ctx.exception.status_code, 403)
        finally:
            if not was_meta:
                fake_meta.unlink(missing_ok=True)

        # Upload & preprocess clean vs 50 Hz-hummed temporary clips testing 'auto' hum detection
        import numpy as np
        import soundfile as sf

        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)

        clean_buf = io.BytesIO()
        clean_sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        sf.write(clean_buf, clean_sig, sr, format="WAV", subtype="PCM_16")
        clean_buf.seek(0)

        hum_buf = io.BytesIO()
        hum_sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.12 * np.sin(2.0 * np.pi * 50.0 * t)
        sf.write(hum_buf, hum_sig, sr, format="WAV", subtype="PCM_16")
        hum_buf.seek(0)

        clean_stem = "phase1_clean_clip"
        tmp_stem = "phase1_test_clip"
        try:
            # 1) Clean clip with hum_freq_hz="auto" must NOT trigger notch filtering
            self.assertEqual(
                self.client.post(
                    "/api/audio/upload",
                    files={"file": (f"{clean_stem}.wav", clean_buf, "audio/wav")},
                ).status_code,
                200,
            )
            c_proc = self.client.post(
                "/api/audio/process",
                json={
                    "stem": clean_stem,
                    "model_name": "tiny",
                    "highpass_hz": 85,
                    "hum_freq_hz": "auto",
                    "denoise_mode": "off",
                    "vad_filter": True,
                    "steps": ["preprocess"],
                    "force": True,
                },
            )
            self.assertEqual(c_proc.status_code, 200)
            c_info = c_proc.json()["preprocess_info"]
            self.assertIsNone(c_info["hum_detected_hz"])
            self.assertIn("hum_auto_none", c_info["filters_applied"])
            self.assertFalse(any("notch_" in f for f in c_info["filters_applied"]))

            # 2) 50 Hz-hummed clip with hum_freq_hz="auto" must detect 50 Hz & apply notch
            up = self.client.post(
                "/api/audio/upload",
                files={"file": (f"{tmp_stem}.wav", hum_buf, "audio/wav")},
            )
            self.assertEqual(up.status_code, 200)

            proc = self.client.post(
                "/api/audio/process",
                json={
                    "stem": tmp_stem,
                    "model_name": "tiny",
                    "highpass_hz": 85,
                    "hum_freq_hz": "auto",
                    "denoise_mode": "light",
                    "vad_filter": True,
                    "steps": ["preprocess", "transcribe"],
                    "force": True,
                },
            )
            self.assertEqual(proc.status_code, 200)
            pdata = proc.json()
            self.assertEqual(pdata["status"], "ok")
            self.assertEqual(pdata["preprocess_info"]["hum_detected_hz"], 50)
            self.assertIn("highpass_85Hz", pdata["preprocess_info"]["filters_applied"])
            self.assertIn("auto_notch_50Hz", pdata["preprocess_info"]["filters_applied"])
            self.assertIn("noisereduce_light", pdata["preprocess_info"]["filters_applied"])

            self.assertEqual(
                self.client.get(f"/api/audio/media/{tmp_stem}", params={"kind": "raw"}).status_code,
                200,
            )
            self.assertEqual(
                self.client.get(f"/api/audio/media/{tmp_stem}", params={"kind": "processed"}).status_code,
                200,
            )
            # Confirm saved meta file in runtime/audio_processed/meta/ cannot be fetched via media endpoint
            self.assertIn(
                self.client.get(f"/api/audio/media/{tmp_stem}.json", params={"kind": "processed"}).status_code,
                (400, 403, 404),
            )
        finally:
            for s_name in (clean_stem, tmp_stem):
                (AUDIO_UPLOAD_DIR / f"{s_name}.wav").unlink(missing_ok=True)
                (AUDIO_PROCESSED_DIR / "audio_16k" / f"{s_name}.wav").unlink(missing_ok=True)
                (AUDIO_PROCESSED_DIR / "meta" / f"{s_name}.json").unlink(missing_ok=True)
                (AUDIO_PROCESSED_DIR / "transcripts" / f"{s_name}.json").unlink(missing_ok=True)
                (AUDIO_PROCESSED_DIR / "transcripts" / f"{s_name}.txt").unlink(missing_ok=True)

        wer_res = self.client.post(
            "/api/audio/evaluate-wer",
            json={"stem": "Interview_Audio", "start": 0, "end": 90},
        )
        self.assertEqual(wer_res.status_code, 200)
        self.assertLess(wer_res.json()["wer_percent"], 10.0)

        ask = self.client.post(
            "/api/audio/ask",
            json={"stem": "Interview_Audio", "question": "What degree did Ayesha complete?", "top_k": 3},
        )
        self.assertEqual(ask.status_code, 200)
        self.assertIn("answer", ask.json())

        exp = self.client.get("/api/audio/export/Interview_Audio", params={"fmt": "txt"})
        self.assertEqual(exp.status_code, 200)

        bad_up = self.client.post(
            "/api/audio/upload",
            files={"file": ("malware.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
        )
        self.assertEqual(bad_up.status_code, 400)

    def test_05_video_endpoints_and_media(self) -> None:
        from unittest.mock import patch
        from fastapi import HTTPException
        from app.services import video_service

        self.assertEqual(self._login_demo().status_code, 200)
        ov = self.client.get("/api/video/overview")
        self.assertEqual(ov.status_code, 200)
        d = ov.json()
        self.assertEqual(d["counts"]["processed_lectures"], 3)
        self.assertGreater(len(d["yolo_metrics"]["history"]), 0)
        self.assertIn("enhancement_ready", d["models"])

        ask = self.client.post(
            "/api/video/ask",
            json={"question": "What is a variable in Python?", "lecture": "Lecture_01", "k": 3},
        )
        self.assertEqual(ask.status_code, 200)
        self.assertEqual(ask.json()["mode"], "lecture_rag")
        self.assertTrue(len(ask.json()["sources"]) > 0)

        plot = self.client.get("/media/yolo_plots/sports_detection/results.png")
        self.assertEqual(plot.status_code, 200)

        bad_up = self.client.post(
            "/api/video/upload",
            files={"file": ("bad.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        self.assertEqual(bad_up.status_code, 400)

        # Environment-safe mocked 503 test when optional CV libraries are missing
        with patch.object(video_service, "_get_yolo_model", side_effect=HTTPException(status_code=503, detail="CV missing")):
            r_503 = self.client.post(
                "/api/video/analyze-dataset-image",
                json={"rel_path": "test/nonexistent_or_mocked.jpg", "enhance_mode": "auto"},
            )
            self.assertIn(r_503.status_code, (404, 503))

        # Mocked unit test for API contract across enhance_mode values
        mock_payload = {
            "analysis_id": "yolo_mock01",
            "source": "mock.jpg",
            "summary": "mock summary",
            "class_counts": {"person": 1},
            "total_detections": 1,
            "enhancement_summary": {"enhance_mode": "auto", "frames_total": 1, "frames_enhanced": 0, "frames_skipped": 1},
            "frames": [{"frame_index": 0, "timestamp": "Image", "original_url": "/media/yolo_frames/yolo_mock01/orig_frame_000.jpg", "enhanced_url": None, "annotated_url": "/media/yolo_frames/yolo_mock01/frame_000.jpg", "detections": [], "enhancement_applied": False, "skip_reason": "already_sharp"}],
        }
        with patch.object(video_service, "analyze_yolo_media", return_value=mock_payload) as mock_fn:
            rm = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "mock.jpg", "enhance_mode": "auto", "clahe": True, "deblur_mild": True},
            )
            self.assertEqual(rm.status_code, 200)
            self.assertEqual(rm.json()["frames"][0]["skip_reason"], "already_sharp")
            mock_fn.assert_called_once()

    def test_05b_video_real_yolo_and_enhancement(self) -> None:
        import hashlib
        import importlib.util
        import shutil
        from app.core.config import VIDEO_UPLOAD_DIR, YOLO_FRAMES_DIR
        from app.core.state import STATE_DIR
        from app.services import video_service

        if (
            importlib.util.find_spec("cv2") is None
            or importlib.util.find_spec("ultralytics") is None
            or not video_service.YOLO_WEIGHTS.exists()
        ):
            self.skipTest("Optional cv2 / ultralytics / best.pt not available in environment.")

        import cv2
        import numpy as np

        self.assertEqual(self._login_demo().status_code, 200)

        # Build synthetic test images in memory: sharp checkerboard+edges, mild blur, dark, severe blur
        rng = np.random.default_rng(7)
        sharp = np.full((320, 320, 3), 180, dtype=np.uint8)
        for y in range(20, 300, 40):
            for x in range(20, 300, 40):
                if ((x + y) // 40) % 2 == 0:
                    cv2.rectangle(sharp, (x, y), (x + 36, y + 36), (25, 45, 90), -1)
        cv2.putText(sharp, "BEYOND VISION", (28, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
        sharp = np.clip(sharp.astype(np.int16) + rng.integers(-3, 4, size=sharp.shape), 0, 255).astype(np.uint8)

        mild_blur = cv2.GaussianBlur(sharp, (9, 9), 2.2)
        dark_img = np.clip(sharp.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
        severe_blur = cv2.GaussianBlur(sharp, (21, 21), 6.0)

        cases = [
            ("phase2_sharp.png", sharp),
            ("phase2_blur.png", mild_blur),
            ("phase2_dark.png", dark_img),
            ("phase2_severe.png", severe_blur),
        ]
        created_analyses: list[str] = []
        uploaded_names: list[str] = []
        hashes_before: dict[str, str] = {}

        try:
            for fname, arr in cases:
                ok, enc = cv2.imencode(".png", arr)
                self.assertTrue(ok)
                raw_bytes = enc.tobytes()
                up = self.client.post(
                    "/api/video/upload",
                    files={"file": (fname, io.BytesIO(raw_bytes), "image/png")},
                )
                self.assertEqual(up.status_code, 200)
                uploaded_names.append(fname)
                hashes_before[fname] = hashlib.sha256(
                    (VIDEO_UPLOAD_DIR / fname).read_bytes()
                ).hexdigest()

            # 1) Enhancement disabled ("off") on blurry image -> enhancement_applied=False, enhanced_url=None
            r_off = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "phase2_blur.png", "enhance_mode": "off"},
            )
            self.assertEqual(r_off.status_code, 200)
            d_off = r_off.json()
            created_analyses.append(d_off["analysis_id"])
            f_off = d_off["frames"][0]
            self.assertFalse(f_off["enhancement_applied"])
            self.assertEqual(f_off["skip_reason"], "disabled")
            self.assertIsNone(f_off["enhanced_url"])
            self.assertIsNotNone(f_off["original_url"])

            # 2) Enhancement enabled ("always") on blurry image -> applied + original bytes untouched
            r_on = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "phase2_blur.png", "enhance_mode": "always", "clahe": True, "deblur_mild": True},
            )
            self.assertEqual(r_on.status_code, 200)
            d_on = r_on.json()
            created_analyses.append(d_on["analysis_id"])
            f_on = d_on["frames"][0]
            self.assertTrue(f_on["enhancement_applied"])
            self.assertIsNotNone(f_on["enhanced_url"])
            self.assertIn("lab_clahe", f_on["operations"])
            self.assertIn("wiener_deblur_mild", f_on["operations"])
            self.assertGreater(f_on["quality_after"]["laplacian_var"], f_on["quality_before"]["laplacian_var"])
            self.assertEqual(
                hashlib.sha256((VIDEO_UPLOAD_DIR / "phase2_blur.png").read_bytes()).hexdigest(),
                hashes_before["phase2_blur.png"],
            )

            # 3) Already-sharp image with "auto" -> skips enhancement cleanly
            r_sharp = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "phase2_sharp.png", "enhance_mode": "auto"},
            )
            self.assertEqual(r_sharp.status_code, 200)
            d_sharp = r_sharp.json()
            created_analyses.append(d_sharp["analysis_id"])
            f_sharp = d_sharp["frames"][0]
            self.assertFalse(f_sharp["enhancement_applied"])
            self.assertEqual(f_sharp["skip_reason"], "already_sharp")

            # 4) Dark image with "auto" -> triggers CLAHE & increases brightness
            r_dark = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "phase2_dark.png", "enhance_mode": "auto", "clahe": True},
            )
            self.assertEqual(r_dark.status_code, 200)
            d_dark = r_dark.json()
            created_analyses.append(d_dark["analysis_id"])
            f_dark = d_dark["frames"][0]
            self.assertTrue(f_dark["enhancement_applied"])
            self.assertIn("lab_clahe", f_dark["operations"])
            self.assertGreater(f_dark["quality_after"]["brightness_mean"], f_dark["quality_before"]["brightness_mean"])

            # 5) Severe blur with "auto" -> flags severe_blur_warning cleanly
            r_sev = self.client.post(
                "/api/video/analyze-yolo",
                json={"filename": "phase2_severe.png", "enhance_mode": "auto"},
            )
            self.assertEqual(r_sev.status_code, 200)
            d_sev = r_sev.json()
            created_analyses.append(d_sev["analysis_id"])
            f_sev = d_sev["frames"][0]
            self.assertTrue(f_sev["severe_blur_warning"])
            self.assertEqual(f_sev["quality_before"]["quality_label"], "Severe Blur")

            # 6) Real dataset image detection smoke check
            ov = self.client.get("/api/video/overview").json()
            first_rel = ov["yolo_dataset"]["sample_images"][0]["rel_path"]
            r_ds = self.client.post(
                "/api/video/analyze-dataset-image",
                json={"rel_path": first_rel, "enhance_mode": "auto"},
            )
            self.assertEqual(r_ds.status_code, 200)
            created_analyses.append(r_ds.json()["analysis_id"])
        finally:
            for fname in uploaded_names:
                (VIDEO_UPLOAD_DIR / fname).unlink(missing_ok=True)
            for aid in created_analyses:
                shutil.rmtree(YOLO_FRAMES_DIR / aid, ignore_errors=True)
            va_file = STATE_DIR / "video_analyses.json"
            if va_file.exists():
                import json as _json
                rows = [r for r in _json.loads(va_file.read_text(encoding="utf-8")) if r.get("analysis_id") not in set(created_analyses)]
                va_file.write_text(_json.dumps(rows, indent=2), encoding="utf-8")

    def test_06_text_endpoints_and_upload(self) -> None:
        self.assertEqual(self._login_demo().status_code, 200)
        ov = self.client.get("/api/text/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertGreaterEqual(ov.json()["counts"]["dataset_documents"], 5)

        det = self.client.get("/api/text/document", params={"name": "OSHA 3404 Laboratory Safety Guidance"})
        self.assertEqual(det.status_code, 200)
        self.assertGreater(len(det.json()["keywords"]), 0)

        ask = self.client.post(
            "/api/text/ask",
            json={"question": "What should a coach do if an athlete has a possible concussion?", "top_k": 3},
        )
        self.assertEqual(ask.status_code, 200)
        self.assertTrue(len(ask.json()["citations"]) > 0)

        cross = self.client.post(
            "/api/text/cross-reason",
            json={"question": "Compare laboratory safety precautions with sports safety precautions."},
        )
        self.assertEqual(cross.status_code, 200)
        self.assertGreaterEqual(len(cross.json()["supporting_documents"]), 2)

        bad_up = self.client.post(
            "/api/text/upload",
            files={"file": ("script.bat", io.BytesIO(b"echo hi"), "text/plain")},
        )
        self.assertEqual(bad_up.status_code, 400)

    def test_06b_phase3_ocr_extract_review_and_index(self) -> None:
        from unittest.mock import patch
        from app.core.config import TEXT_UPLOAD_DIR
        from app.services import ocr_service, text_service

        # Auth guard on new Phase 3 endpoints
        anon = TestClient(app)
        self.assertEqual(
            anon.post(
                "/api/text/ocr-extract",
                files={"file": ("a.png", io.BytesIO(b"fake"), "image/png")},
            ).status_code,
            401,
        )
        self.assertEqual(
            anon.post(
                "/api/text/index-reviewed",
                json={"document_name": "Test", "pages": [{"page_number": 1, "text": "hello"}]},
            ).status_code,
            401,
        )

        self.assertEqual(self._login_demo().status_code, 200)

        # Mocked 503 when RapidOCR engine is unavailable
        import numpy as np
        import cv2
        blank = np.full((80, 320, 3), 255, dtype=np.uint8)
        ok_enc, png_buf = cv2.imencode(".png", blank)
        self.assertTrue(ok_enc)
        png_bytes = png_buf.tobytes()

        with patch.object(ocr_service, "_get_rapidocr", side_effect=RuntimeError("RapidOCR unavailable")):
            r_unavail = self.client.post(
                "/api/text/ocr-extract",
                files={"file": ("scan_mock.png", io.BytesIO(png_bytes), "image/png")},
                data={"ocr_mode": "auto"},
            )
            self.assertEqual(r_unavail.status_code, 503)

        # Invalid ocr_mode and ocr_mode=off on image upload
        self.assertEqual(
            self.client.post(
                "/api/text/ocr-extract",
                files={"file": ("bad_mode.png", io.BytesIO(png_bytes), "image/png")},
                data={"ocr_mode": "bogus_mode"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/text/ocr-extract",
                files={"file": ("off_mode.png", io.BytesIO(png_bytes), "image/png")},
                data={"ocr_mode": "off"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/text/index-reviewed",
                json={"document_name": "Empty Reviewed", "pages": [{"page_number": 1, "text": "   "}]},
            ).status_code,
            400,
        )

        if not ocr_service.is_rapidocr_available():
            self.skipTest("rapidocr-onnxruntime not installed; live OCR review test skipped.")

        import pymupdf

        existing_uploads = {p.name for p in TEXT_UPLOAD_DIR.iterdir()} if TEXT_UPLOAD_DIR.exists() else set()
        rt_chunks_existed = text_service.RUNTIME_CHUNKS_FILE.exists()
        rt_chunks_orig = text_service.RUNTIME_CHUNKS_FILE.read_text(encoding="utf-8") if rt_chunks_existed else None
        rt_meta_existed = text_service.RUNTIME_META_DOCS_FILE.exists()
        rt_meta_orig = text_service.RUNTIME_META_DOCS_FILE.read_text(encoding="utf-8") if rt_meta_existed else None

        try:
            # Build a 2-page mixed PDF: Page 1 native digital text, Page 2 rasterized image-only scanned text
            img_p2 = np.full((340, 1100, 3), 245, dtype=np.uint8)
            cv2.putText(img_p2, "PAGE TWO SCANNED LAB NOTICE", (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(img_p2, "Emergency eyewash stations must be", (40, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (25, 25, 25), 2, cv2.LINE_AA)
            cv2.putText(img_p2, "flushed weekly for 15 minutes.", (40, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (25, 25, 25), 2, cv2.LINE_AA)
            ok_p2, p2_png = cv2.imencode(".png", img_p2)
            self.assertTrue(ok_p2)

            pdf_doc = pymupdf.open()
            pg1 = pdf_doc.new_page(width=792, height=612)
            pg1.insert_text(
                (50, 80),
                "Native Page One Protocol\nCampus biosafety cabinets require annual HEPA airflow certification before opening.",
                fontsize=14,
            )
            pg2 = pdf_doc.new_page(width=792, height=612)
            pg2.insert_image(pymupdf.Rect(30, 60, 760, 320), stream=p2_png.tobytes())
            mixed_pdf_bytes = pdf_doc.tobytes()
            pdf_doc.close()

            # Step 1: Preview extraction without indexing
            ext_res = self.client.post(
                "/api/text/ocr-extract",
                files={"file": ("Mixed_Lab_Notice_OCR.pdf", io.BytesIO(mixed_pdf_bytes), "application/pdf")},
                data={"doc_type": "safety_guidance", "ocr_mode": "auto", "enhance_ocr": "true"},
            )
            self.assertEqual(ext_res.status_code, 200, ext_res.text)
            ext_body = ext_res.json()
            self.assertEqual(ext_body["page_count"], 2)
            self.assertEqual(ext_body["native_pages_count"], 1)
            self.assertEqual(ext_body["ocr_pages_count"], 1)
            self.assertEqual(ext_body["pages"][0]["extraction_source"], "native_pdf")
            self.assertEqual(ext_body["pages"][1]["extraction_source"], "rapidocr_printed")
            self.assertGreater(ext_body["pages"][1]["mean_confidence"], 0.6)
            self.assertIn("HEPA", ext_body["pages"][0]["text"])
            self.assertIn("eyewash", ext_body["pages"][1]["text"].lower())

            # Confirm preview alone did NOT index into FAISS yet
            pre_docs = {d["document_name"] for d in self.client.get("/api/text/overview").json()["documents"]}
            self.assertNotIn(ext_body["document_name"], pre_docs)

            # Step 2: Simulate user editing page 2 text in UI and clicking Confirm & Index
            edited_pages = list(ext_body["pages"])
            edited_pages[1] = {
                **edited_pages[1],
                "text": edited_pages[1]["text"] + "\nVerify ANSI Z358 tepid water flow compliance.",
            }
            idx_res = self.client.post(
                "/api/text/index-reviewed",
                json={
                    "document_name": ext_body["document_name"],
                    "doc_type": "safety_guidance",
                    "file_name": ext_body["file_name"],
                    "ocr_mode": "auto",
                    "pages": edited_pages,
                },
            )
            self.assertEqual(idx_res.status_code, 200, idx_res.text)
            idx_body = idx_res.json()
            self.assertEqual(idx_body["page_count"], 2)
            self.assertEqual(idx_body["ocr_pages_count"], 1)
            self.assertEqual(idx_body["native_pages_count"], 1)
            self.assertGreaterEqual(idx_body["chunks_created"], 2)

            # Step 3: Query FAISS and verify page 2 citation accuracy
            ask_res = self.client.post(
                "/api/text/ask",
                json={"question": "How long must emergency eyewash stations be flushed weekly and what standard applies?", "top_k": 5},
            )
            self.assertEqual(ask_res.status_code, 200)
            cites = ask_res.json()["citations"]
            matched = [c for c in cites if c["document_name"] == ext_body["document_name"] and str(c["page_number"]) == "2"]
            self.assertTrue(len(matched) > 0, f"Expected page 2 citation for indexed OCR doc, got {cites}")
        finally:
            if TEXT_UPLOAD_DIR.exists():
                for f in TEXT_UPLOAD_DIR.iterdir():
                    if f.name not in existing_uploads:
                        f.unlink(missing_ok=True)
            if rt_chunks_existed and rt_chunks_orig is not None:
                text_service.RUNTIME_CHUNKS_FILE.write_text(rt_chunks_orig, encoding="utf-8")
            else:
                text_service.RUNTIME_CHUNKS_FILE.unlink(missing_ok=True)
            if rt_meta_existed and rt_meta_orig is not None:
                text_service.RUNTIME_META_DOCS_FILE.write_text(rt_meta_orig, encoding="utf-8")
            else:
                text_service.RUNTIME_META_DOCS_FILE.unlink(missing_ok=True)
            with text_service._LOCK:
                text_service._ENGINE_CACHE.clear()

    def test_07_cross_modal_assistant(self) -> None:
        self.assertEqual(self._login_demo().status_code, 200)
        res = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Compare room CO2 levels with OSHA laboratory safety guidance.",
                "modalities": ["sensor", "text"],
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["role"], "assistant")
        self.assertIn("sensor", body["sources"])
        self.assertIn("text", body["sources"])

        hist = self.client.get("/api/cross-modal/history")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json()), 2)

        clr = self.client.delete("/api/cross-modal/history")
        self.assertEqual(clr.status_code, 200)
        self.assertTrue(clr.json()["cleared"])

    def test_08_rate_limiter_enforces_429(self) -> None:
        limiter = SlidingWindowLimiter(max_requests=2, window_seconds=60)
        limiter.check("127.0.0.1")
        limiter.check("127.0.0.1")
        with self.assertRaises(HTTPException) as ctx:
            limiter.check("127.0.0.1")
        self.assertEqual(ctx.exception.status_code, 429)

    def test_09_phase4_user_rate_limit_and_media_auth_range(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.core.config import VIDEO_UPLOAD_DIR
        from app.utils.rate_limiter import enforce_heavy_rate_limit, heavy_inference_limiter

        heavy_inference_limiter.reset()
        try:
            # 1) Media routes reject unauthenticated requests (401)
            anon = TestClient(app)
            self.assertEqual(anon.get("/media/yolo_plots/results.png").status_code, 401)

            VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            range_probe = VIDEO_UPLOAD_DIR / "phase4_range_probe.mp4"
            probe_bytes = b"\x00\x00\x00\x18ftypmp42" + (b"BVDATA" * 32)
            range_probe.write_bytes(probe_bytes)
            try:
                self.assertEqual(
                    anon.get(
                        f"/media/video_uploads/{range_probe.name}",
                        headers={"Range": "bytes=0-15"},
                    ).status_code,
                    401,
                )

                # 2) Authenticated media access + HTTP 206 byte-range video seeking preserved
                self.assertEqual(self._login_demo().status_code, 200)
                r_full = self.client.get(f"/media/video_uploads/{range_probe.name}")
                self.assertEqual(r_full.status_code, 200)
                self.assertEqual(r_full.content, probe_bytes)

                r_range = self.client.get(
                    f"/media/video_uploads/{range_probe.name}",
                    headers={"Range": "bytes=0-15"},
                )
                self.assertEqual(r_range.status_code, 206)
                self.assertEqual(r_range.headers.get("accept-ranges"), "bytes")
                self.assertTrue(r_range.headers.get("content-range", "").startswith("bytes 0-15/"))
                self.assertEqual(r_range.content, probe_bytes[:16])

                # Also verify dataset thumbnail route when present
                ov = self.client.get("/api/video/overview").json()
                samples = ov.get("yolo_dataset", {}).get("sample_images", [])
                if samples:
                    self.assertEqual(self.client.get(samples[0]["url"]).status_code, 200)
            finally:
                range_probe.unlink(missing_ok=True)

            # 3) Authenticated heavy rate limits isolate users sharing the same client IP
            req_shared_ip = SimpleNamespace(
                client=SimpleNamespace(host="10.20.30.40"),
                cookies={},
                headers={},
            )
            with patch.object(heavy_inference_limiter, "max_requests", 2):
                with patch("app.utils.rate_limiter.auth_service.get_user_from_session", return_value={"id": "user_a"}):
                    enforce_heavy_rate_limit(req_shared_ip)
                    enforce_heavy_rate_limit(req_shared_ip)
                    with self.assertRaises(HTTPException) as ctx_a:
                        enforce_heavy_rate_limit(req_shared_ip)
                    self.assertEqual(ctx_a.exception.status_code, 429)

                # Different authenticated user on the exact same IP must not be blocked by user_a
                with patch("app.utils.rate_limiter.auth_service.get_user_from_session", return_value={"id": "user_b"}):
                    enforce_heavy_rate_limit(req_shared_ip)

            # 4) Live endpoint 429 check on newly rate-limited OCR / upload / ask routes
            heavy_inference_limiter.reset()
            with patch.object(heavy_inference_limiter, "max_requests", 1):
                # Wait: unauthenticated request hits 401 before exhausting quota
                self.assertEqual(
                    anon.post("/api/video/ask", json={"question": "What happened?", "k": 2}).status_code,
                    401,
                )
                r1 = self.client.post("/api/text/index-reviewed", json={"document_name": "Bad", "pages": [{"page_number": 1, "text": "   "}]})
                self.assertEqual(r1.status_code, 400)
                r2 = self.client.post("/api/text/ocr-extract", files={"file": ("x.bat", io.BytesIO(b"hi"), "text/plain")})
                self.assertEqual(r2.status_code, 429)
        finally:
            heavy_inference_limiter.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
