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

    def test_10_milestone_5_1_normalized_evidence_retrieval(self) -> None:
        from unittest.mock import patch
        from app.services import audio_service, cross_modal_service, sensor_service, text_service, video_service

        required_fields = {
            "modality",
            "evidence_kind",
            "source_label",
            "source_locator",
            "score",
            "score_type",
            "excerpt",
            "metadata",
        }

        # 1) Relevant vs irrelevant Audio retrieval
        aud_rel = audio_service.search_audio_transcripts("cyber bullying reporting precautions presentation", top_k=3)
        self.assertTrue(len(aud_rel) > 0)
        self.assertEqual(aud_rel[0]["recording_id"], "Presentation_Audio")
        self.assertIn("score_type", aud_rel[0])
        self.assertEqual(audio_service.search_audio_transcripts("bake chocolate souffle in convection oven", top_k=3), [])

        # 2) Relevant vs irrelevant Video lecture retrieval
        vid_rel = video_service.retrieve_lecture_chunks("while loop branching MIT lecture 2", k=3)
        self.assertTrue(len(vid_rel) > 0)
        self.assertEqual(vid_rel[0]["lecture"], "Lecture_02")
        self.assertIn("score_type", vid_rel[0])
        self.assertEqual(video_service.retrieve_lecture_chunks("coach athlete concussion safety helmet", k=3), [])
        self.assertEqual(video_service.retrieve_lecture_chunks("bake chocolate souffle in convection oven", k=3), [])

        # 3) Read-only YOLO analysis retrieval (isolated sample fixture)
        sample_analyses = [
            {
                "analysis_id": "yolo_demo_p5",
                "source": "Football_clip.mp4",
                "created_at": "2026-12-20T12:00:00Z",
                "summary": "Detected 3 object(s) across 4 sampled frames in Football_clip.mp4.",
                "class_counts": {"person": 2, "sports_ball": 1},
                "total_detections": 3,
                "enhancement_summary": {"frames_total": 4, "frames_enhanced": 1, "severe_blur_frames": 0},
                "frames": [
                    {"frame_index": 0, "timestamp": "00:00.0", "detections": [{"label": "person"}]},
                    {"frame_index": 1, "timestamp": "00:02.0", "detections": [{"label": "sports_ball"}]},
                ],
            }
        ]
        with patch.object(video_service, "get_video_analyses", return_value=sample_analyses):
            yolo_rel = video_service.search_yolo_analyses("How many person and sports ball detections in football video?", top_k=3)
            self.assertEqual(len(yolo_rel), 1)
            self.assertEqual(yolo_rel[0]["analysis_id"], "yolo_demo_p5")
            self.assertEqual(yolo_rel[0]["score_type"], "yolo_metadata_match")
            self.assertEqual(video_service.search_yolo_analyses("bake chocolate souffle in oven", top_k=3), [])

            # Combined Video + Sensor + Audio + Text cross-modal retrieval check
            ev_bundle = cross_modal_service.retrieve_cross_modal_evidence(
                "Compare sports ball football video detections with concussion safety guidance and CO2 occupancy.",
                modalities=["audio", "video", "text", "sensor"],
            )
            self.assertEqual(len(ev_bundle["by_modality"]["audio"]), 0)
            self.assertEqual(ev_bundle["retrieval_diagnostics"]["audio"]["status"], "below_threshold")
            self.assertTrue(any(it["evidence_kind"] == "yolo_detection" for it in ev_bundle["by_modality"]["video"]))
            self.assertTrue(any(it["evidence_kind"] == "document_chunk" for it in ev_bundle["by_modality"]["text"]))
            self.assertTrue(any(it["evidence_kind"] == "dataset_statistic" for it in ev_bundle["by_modality"]["sensor"]))
            self.assertTrue(any(it["evidence_kind"] == "recorded_measurement" for it in ev_bundle["by_modality"]["sensor"]))

            for it in ev_bundle["evidence_items"]:
                self.assertTrue(required_fields.issubset(it.keys()))

        # 4) Sensor filtering rejects unrelated query & preserves prediction vs measurement kinds
        sen_irrel = cross_modal_service.retrieve_cross_modal_evidence(
            "What is a while loop in MIT lecture 2?",
            modalities=["sensor"],
        )
        self.assertEqual(sen_irrel["by_modality"]["sensor"], [])
        self.assertEqual(sen_irrel["retrieval_diagnostics"]["sensor"]["status"], "not_relevant")

        sen_pred = cross_modal_service.retrieve_cross_modal_evidence(
            "What is the Random Forest occupancy prediction model accuracy and peak CO2?",
            modalities=["sensor"],
        )
        kinds_sen = {it["evidence_kind"] for it in sen_pred["by_modality"]["sensor"]}
        self.assertIn("model_prediction", kinds_sen)
        self.assertIn("recorded_measurement", kinds_sen)

        # 5) Text OCR chunk provenance preserved cleanly + ask_cross_modal skips FLAN-T5 single-doc Q&A
        mock_ocr_chunk = [
            {
                "document_name": "Scanned Lab Note",
                "document_type": "safety_guidance",
                "page_number": "2",
                "section": "Page 2",
                "topic": "Reviewed OCR / Uploaded document",
                "chunk_id": "scan_p2_001",
                "extraction_source": "rapidocr_printed",
                "ocr_confidence": 0.91,
                "excerpt": "Flush emergency eyewash stations weekly for 15 minutes.",
                "text": "Flush emergency eyewash stations weekly for 15 minutes.",
                "score": 0.84,
                "score_type": "dense_bge_cosine",
            }
        ]
        with patch.object(text_service, "search_chunks", return_value=mock_ocr_chunk), patch.object(
            text_service, "ask_documents", side_effect=AssertionError("ask_documents should not run inside retrieval!")
        ):
            ocr_ret = cross_modal_service.retrieve_cross_modal_evidence("eyewash flushing interval", modalities=["text"])
            self.assertEqual(ocr_ret["by_modality"]["text"][0]["evidence_kind"], "ocr_document_chunk")
            self.assertEqual(ocr_ret["by_modality"]["text"][0]["metadata"]["ocr_confidence"], 0.91)
            self.assertEqual(ocr_ret["by_modality"]["text"][0]["source_locator"], "p. 2 · Page 2")

        # 6) Missing / unavailable modality fallback diagnostics & global /api/search compatibility
        with patch.object(audio_service, "search_audio_transcripts", side_effect=RuntimeError("audio store locked")), patch.object(
            sensor_service, "get_cross_modal_evidence", return_value={"available": False, "error": "missing model", "summary_findings": []}
        ):
            unavail = cross_modal_service.retrieve_cross_modal_evidence("OSHA PPE guidance", modalities=["audio", "sensor", "text"])
            self.assertEqual(unavail["retrieval_diagnostics"]["audio"]["status"], "unavailable")
            self.assertEqual(unavail["retrieval_diagnostics"]["sensor"]["status"], "unavailable")
            self.assertTrue(len(unavail["by_modality"]["text"]) > 0)
            self.assertTrue(any("Audio unavailable" in n for n in unavail["unavailable_notes"]))
            self.assertTrue(any("Sensor data unavailable" in n for n in unavail["unavailable_notes"]))

        self.assertEqual(self._login_demo().status_code, 200)
        gsearch = self.client.get("/api/search", params={"q": "concussion"})
        self.assertEqual(gsearch.status_code, 200)
        self.assertTrue(len(gsearch.json()["text"]) > 0)
        cm_resp = self.client.post(
            "/api/cross-modal/ask",
            json={"question": "Compare room CO2 levels with OSHA laboratory safety guidance.", "modalities": ["sensor", "text"]},
        )
        self.assertEqual(cm_resp.status_code, 200)
        cm_body = cm_resp.json()
        self.assertIn("evidence_items", cm_body)
        self.assertIn("retrieval_diagnostics", cm_body)
        self.assertIn("synthesis", cm_body)
        self.assertIn("supporting_sources", cm_body)
        self.assertIn("conflicts_or_gaps", cm_body)
        self.assertIn("not synchronized", cm_body["content"])
        self.client.delete("/api/cross-modal/history")

    def test_11_milestone_5_2_two_stage_synthesis_and_conflicts(self) -> None:
        from unittest.mock import patch
        from app.core.state import get_shared_minilm
        from app.services import audio_service, cross_modal_service, text_service, video_service

        self.assertEqual(self._login_demo().status_code, 200)

        # 1) Shared MiniLM singleton across Audio and Video
        m_shared = get_shared_minilm(local_files_only=True)
        audio_service.search_audio_transcripts("warmup query", top_k=1)
        video_service.retrieve_lecture_chunks("while loop", k=1)
        self.assertIs(video_service._LECTURE_INDEX_CACHE.get("model"), m_shared)

        # 2) Sensor + Text synthesis (natural phrasing + 512-token compliance + label provenance)
        r_st = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "How does indoor air quality CO2 peak data compare with OSHA laboratory safety guidance?",
                "modalities": ["sensor", "text"],
            },
        )
        self.assertEqual(r_st.status_code, 200)
        b_st = r_st.json()
        self.assertTrue(len(b_st["synthesis"]) > 10)
        tb = b_st["retrieval_diagnostics"]["token_budget"]
        self.assertTrue(tb["within_budget"])
        self.assertLessEqual(tb["prompt_tokens"], 512)
        self.assertEqual(set(tb["active_modalities"]), {"text", "sensor"})
        cats = {s["kind_category"] for s in b_st["supporting_sources"]}
        self.assertIn("Observed Data", cats)
        self.assertIn("Document Guidance", cats)
        self.assertTrue(any(c["type"] == "supporting" for c in b_st["conflicts_or_gaps"]))
        self.assertTrue(any(c["type"] == "scope_difference" for c in b_st["conflicts_or_gaps"]))

        # Every cited source must map strictly to a retrieved EvidenceItem
        ev_locs = {(it["source_label"], it["source_locator"]) for it in b_st["evidence_items"]}
        for sup in b_st["supporting_sources"]:
            self.assertIn((sup["source_label"], sup["source_locator"]), ev_locs)

        # 3) Video (YOLO 0 persons) + Sensor occupancy -> cautious potential_conflict with unsynchronized caveat
        empty_yolo = [
            {
                "analysis_id": "yolo_p5_empty",
                "source": "EmptyRoom_demo.mp4",
                "created_at": "2026-12-20T15:00:00Z",
                "summary": "Detected 0 object(s) across 2 sampled frames in EmptyRoom_demo.mp4.",
                "class_counts": {},
                "total_detections": 0,
                "enhancement_summary": {"frames_total": 2, "frames_enhanced": 0, "severe_blur_frames": 0},
                "frames": [{"frame_index": 0, "timestamp": "00:00.0", "detections": []}],
            }
        ]
        with patch.object(video_service, "get_video_analyses", return_value=empty_yolo):
            r_vs = self.client.post(
                "/api/cross-modal/ask",
                json={
                    "question": "Check video person detections versus sensor room occupancy readings.",
                    "modalities": ["video", "sensor"],
                },
            )
            self.assertEqual(r_vs.status_code, 200)
            b_vs = r_vs.json()
            self.assertTrue(any(c["type"] == "potential_conflict" for c in b_vs["conflicts_or_gaps"]))
            conflict_txt = " ".join(c["summary"] for c in b_vs["conflicts_or_gaps"] if c["type"] == "potential_conflict")
            self.assertIn("unsynchronized", conflict_txt.lower())
            self.assertIn("Model Prediction", {s["kind_category"] for s in b_vs["supporting_sources"]})

        # 4) All-4 modalities token-budget check (never drops downstream Sensor/Text)
        r_4 = self.client.post(
            "/api/cross-modal/ask",
            json={
                "question": "Connect Excel analytical skills interview audio, Python while loops video lectures, lecture slides, and indoor CO2 sensor peaks.",
                "modalities": ["audio", "video", "text", "sensor"],
            },
        )
        self.assertEqual(r_4.status_code, 200)
        b_4 = r_4.json()
        tb_4 = b_4["retrieval_diagnostics"]["token_budget"]
        self.assertTrue(tb_4["within_budget"])
        self.assertLessEqual(tb_4["prompt_tokens"], 512)
        self.assertEqual(set(tb_4["active_modalities"]), {"audio", "video", "text", "sensor"})
        for m in ("audio", "video", "text", "sensor"):
            self.assertGreater(tb_4["per_modality_tokens"][m], 0)

        # 5) Unanswerable query -> skips LLM and returns insufficient-evidence message
        with patch.object(text_service._get_components()["rag"].llm, "generate", side_effect=AssertionError("LLM should skip on empty evidence")):
            r_un = self.client.post(
                "/api/cross-modal/ask",
                json={"question": "bake chocolate souffle on mars", "modalities": ["audio", "video", "text", "sensor"]},
            )
            self.assertEqual(r_un.status_code, 200)
            b_un = r_un.json()
            self.assertEqual(b_un["evidence_items"], [])
            self.assertIn("Insufficient grounded evidence", b_un["synthesis"])
            self.assertTrue(b_un["retrieval_diagnostics"]["token_budget"]["llm_skipped"])

        self.client.delete("/api/cross-modal/history")

    def test_11b_milestone_5_2_quality_stabilization_regressions(self) -> None:
        from unittest.mock import patch
        from app.services import audio_service, cross_modal_service, text_service

        # 1) Tightened Audio lexical bonus rejects generic-word false positives while keeping relevant multi-clause hits
        self.assertEqual(
            audio_service.search_audio_transcripts(
                "What safety precautions should campus students follow when people work in a chemical laboratory?",
                top_k=3,
            ),
            [],
        )
        self.assertEqual(
            audio_service.search_audio_transcripts(
                "What should people tell students when they talk about good work time?",
                top_k=3,
            ),
            [],
        )
        self.assertEqual(
            audio_service.search_audio_transcripts(
                "Compare room ventilation air quality and people count from indoor sensors.",
                top_k=3,
            ),
            [],
        )
        rel_multi = audio_service.search_audio_transcripts(
            "Connect MIT 6.0001 variables lecture video, lecture slides, MS Excel interview skills audio, and indoor CO2 air quality readings.",
            top_k=3,
        )
        self.assertTrue(len(rel_multi) > 0)
        self.assertEqual(rel_multi[0]["recording_id"], "Interview_Audio")

        # 2) Poor FLAN-T5 outputs trigger readable deterministic fallback with intact citations & labels
        self.assertEqual(
            cross_modal_service._detect_generation_defect(
                "Notes: - Document note (OSHA): Workers must wear goggles.",
                cross_modal_service._strip_prompt_echoes("Notes: - Document note (OSHA): Workers must wear goggles. - Sensor note (CSV): peak 1270 ppm."),
            ),
            "prompt_echo",
        )
        self.assertEqual(
            cross_modal_service._detect_generation_defect(
                "BRANCHING, ITERATION, STRING MANIPULATION, GUESS AND CHECK.",
                "BRANCHING, ITERATION, STRING MANIPULATION, GUESS AND CHECK.",
            ),
            "uppercase_slide_noise",
        )
        self.assertEqual(
            cross_modal_service._detect_generation_defect(
                "Repeat phrase here repeat phrase here repeat phrase here.",
                "Repeat phrase here repeat phrase here repeat phrase here.",
            ),
            "repeated_phrase",
        )
        self.assertEqual(
            cross_modal_service._detect_generation_defect(
                "Cyberbullying will not stop until bullying does not. is actually the bullies.",
                "Cyberbullying will not stop until bullying does not. is actually the bullies.",
            ),
            "fragmented_or_incomplete",
        )
        self.assertEqual(
            cross_modal_service._detect_generation_defect(
                "OSHA standard requires hearing PPE above 85 dBA. In addition, when workers.",
                "OSHA standard requires hearing PPE above 85 dBA. In addition, when workers.",
            ),
            "fragmented_or_incomplete",
        )

        # End-to-end API fallback verification: broken LLM output -> readable fallback + full citation traceability
        self.assertEqual(self._login_demo().status_code, 200)
        llm = text_service._get_components()["rag"].llm
        try:
            broken_gen = (
                'Notes: - Document note (OSHA 3404): "Assure healthful working conditions and healt - '
                'Sensor note (Occupancy_Estimation.csv): CO2 peak.'
            )
            with patch.object(llm, "generate", return_value=broken_gen):
                r_fb = self.client.post(
                    "/api/cross-modal/ask",
                    json={
                        "question": "Compare room air quality CO2 peaks from the sensor logs with OSHA 3404 laboratory safety guidance.",
                        "modalities": ["sensor", "text"],
                    },
                )
                self.assertEqual(r_fb.status_code, 200)
                b_fb = r_fb.json()
                tb_fb = b_fb["retrieval_diagnostics"]["token_budget"]
                self.assertTrue(tb_fb["synthesis_fallback"])
                self.assertIsNotNone(tb_fb["fallback_reason"])
                self.assertIn("Sensor (observed data, Occupancy_Estimation.csv", b_fb["synthesis"])
                self.assertIn("Text (document guidance, OSHA 3404 Laboratory Safety Guidance", b_fb["synthesis"])
                self.assertNotIn("- Sensor note", b_fb["synthesis"])
                ev_locs = {(it["source_label"], it["source_locator"]) for it in b_fb["evidence_items"]}
                self.assertTrue(len(b_fb["supporting_sources"]) > 0)
                for sup in b_fb["supporting_sources"]:
                    self.assertIn((sup["source_label"], sup["source_locator"]), ev_locs)

            # Good multi-source LLM output is preserved with relation note and provenance
            coherent_gen = (
                "OSHA 3404 Laboratory Safety Guidance outlines workplace chemical and air-quality practices, "
                "while Occupancy_Estimation.csv records historical CO2 levels peaking at 1270.0 ppm."
            )
            with patch.object(llm, "generate", return_value=coherent_gen):
                r_ok = self.client.post(
                    "/api/cross-modal/ask",
                    json={
                        "question": "Compare room air quality CO2 peaks from the sensor logs with OSHA 3404 laboratory safety guidance.",
                        "modalities": ["sensor", "text"],
                    },
                )
                self.assertEqual(r_ok.status_code, 200)
                b_ok = r_ok.json()
                self.assertFalse(b_ok["retrieval_diagnostics"]["token_budget"]["synthesis_fallback"])
                self.assertIn("Occupancy_Estimation.csv records historical CO2 levels", b_ok["synthesis"])
                self.assertIn("OSHA 3404", b_ok["synthesis"])
        finally:
            self.client.delete("/api/cross-modal/history")

    def test_12_milestone_5_3_real_evidence_and_sensor_precision(self) -> None:
        import importlib.util
        import shutil
        from unittest.mock import patch
        from app.core.config import VIDEO_MODULE_DIR, YOLO_FRAMES_DIR
        from app.core.state import _LOCK, VIDEO_ANALYSES_FILE, _write_json, get_video_analyses
        from app.services import audio_service, cross_modal_service, video_service

        # 1) Misleading keyword overlap must NOT pull Sensor or Audio evidence on unrelated queries
        for misleading_q in (
            "What safety precautions prevent noise-induced hearing loss in a chemistry lab?",
            "How did people in the presentation sound while discussing random forest algorithms in a room?",
            "What noise precautions apply inside a chemistry lab when people discuss blurry microscope slide frames and random forest trees?",
            "Compare microscope slide blurry image frames in a classroom lab.",
        ):
            res_sen = cross_modal_service.retrieve_cross_modal_evidence(misleading_q, modalities=["sensor"])
            self.assertEqual(res_sen["by_modality"]["sensor"], [], f"False Sensor match on: {misleading_q}")
            self.assertEqual(res_sen["retrieval_diagnostics"]["sensor"]["status"], "not_relevant")

        # 2) Genuine Sensor queries match occupancy, temperature, CO2 (+slope), light, sound, and RF prediction accurately
        s_sound = cross_modal_service.retrieve_cross_modal_evidence(
            "Compare room ambient sound levels and lighting brightness with occupancy logs.",
            modalities=["sensor"],
        )
        sound_items = s_sound["by_modality"]["sensor"]
        self.assertTrue(any("mean light" in it["excerpt"] and "mean sound" in it["excerpt"] for it in sound_items))
        self.assertTrue(any("High Ambient Sound" in it["excerpt"] for it in sound_items))
        # Verify full HH:MM:SS timestamp preserved in recorded_measurement source_locator
        peak_sound = next(it for it in sound_items if it["evidence_kind"] == "recorded_measurement")
        self.assertRegex(peak_sound["source_locator"], r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}$")

        s_slope = cross_modal_service.retrieve_cross_modal_evidence(
            "Were there rapid CO2 slope spikes in the room sensor dataset?",
            modalities=["sensor"],
        )
        self.assertTrue(any("Rapid CO2 Rise" in it["excerpt"] for it in s_slope["by_modality"]["sensor"]))

        s_temp = cross_modal_service.retrieve_cross_modal_evidence(
            "Check indoor room temperature readings.",
            modalities=["sensor"],
        )
        self.assertTrue(any("temperature mean" in it["excerpt"] for it in s_temp["by_modality"]["sensor"]))
        self.assertFalse(any("mean sound" in it["excerpt"] for it in s_temp["by_modality"]["sensor"]))

        # 3) Empty video_analyses.json explicitly surfaces stored_yolo_count == 0 without fabricating detections
        with patch.object(video_service, "get_video_analyses", return_value=[]):
            v_empty = cross_modal_service.retrieve_cross_modal_evidence(
                "How many person detections appeared in YOLO bounding boxes?",
                modalities=["video"],
            )
            self.assertEqual(v_empty["by_modality"]["video"], [])
            self.assertEqual(v_empty["retrieval_diagnostics"]["video"]["stored_yolo_count"], 0)
            self.assertEqual(v_empty["retrieval_diagnostics"]["video"]["status"], "unavailable")
            self.assertTrue(any("video_analyses.json is empty" in n for n in v_empty["unavailable_notes"]))

        # 4) YOLO retrieval preserves confidence stats, frame refs, origin & rejects misleading visual noise
        stored_sample = [
            {
                "analysis_id": "yolo_realshape1",
                "source": "dataset/test/football_match.jpg",
                "summary": "YOLOv11n on football_match.jpg: 3 detection(s).",
                "class_counts": {"person": 2, "sports_ball": 1},
                "total_detections": 3,
                "enhancement_summary": {"frames_total": 1, "frames_enhanced": 1, "severe_blur_frames": 0},
                "frames": [
                    {
                        "frame_index": 0,
                        "timestamp": "football_match.jpg",
                        "annotated_url": "/media/yolo_frames/yolo_realshape1/frame_000.jpg",
                        "detections": [
                            {"label": "person", "confidence": 0.91},
                            {"label": "person", "confidence": 0.79},
                            {"label": "sports_ball", "confidence": 0.84},
                        ],
                    }
                ],
            }
        ]
        with patch.object(video_service, "get_video_analyses", return_value=stored_sample):
            # Misleading visual words with zero label/source match must NOT hit
            self.assertEqual(
                video_service.search_yolo_analyses("Check blurry campus microscopy slide frames", top_k=3),
                [],
            )
            hits_y = video_service.search_yolo_analyses("How many people and sports balls were detected?", top_k=3)
            self.assertEqual(len(hits_y), 1)
            self.assertEqual(hits_y[0]["origin"], "stored_yolo_analysis")
            self.assertIsNone(hits_y[0]["created_at"])  # Never fabricates created_at when absent
            self.assertEqual(hits_y[0]["class_confidences"]["person"]["max_conf"], 0.91)
            self.assertEqual(hits_y[0]["class_confidences"]["person"]["mean_conf"], 0.85)
            self.assertIn("max 91%", hits_y[0]["excerpt"])
            self.assertEqual(hits_y[0]["frame_refs"], ["/media/yolo_frames/yolo_realshape1/frame_000.jpg"])

            # Verify cross_modal_service preserves confidence & origin metadata in EvidenceItem
            ev_y = cross_modal_service.retrieve_cross_modal_evidence(
                "How many people and sports balls were detected?",
                modalities=["video"],
            )
            y_item = next(it for it in ev_y["evidence_items"] if it["evidence_kind"] == "yolo_detection")
            self.assertEqual(y_item["metadata"]["class_confidences"]["sports_ball"]["max_conf"], 0.84)
            self.assertEqual(y_item["metadata"]["origin"], "stored_yolo_analysis")

        # 5) Real Audio + Video retrieval on actual stored datasets
        av_ret = cross_modal_service.retrieve_cross_modal_evidence(
            "Connect MS Excel analytical interview skills from audio recordings with Python programming basics in MIT 6.0001 Lecture 1 video.",
            modalities=["audio", "video"],
        )
        self.assertTrue(len(av_ret["by_modality"]["audio"]) > 0)
        self.assertTrue(len(av_ret["by_modality"]["video"]) > 0)

        # 6) Optional end-to-end real YOLOv11n integration check on a real stored dataset image (restoring state)
        test_img_dir = VIDEO_MODULE_DIR / "dataset" / "images" / "test"
        if (
            importlib.util.find_spec("cv2") is not None
            and importlib.util.find_spec("ultralytics") is not None
            and video_service.YOLO_WEIGHTS.exists()
            and test_img_dir.exists()
        ):
            imgs = sorted(p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if imgs:
                orig_yolo = get_video_analyses()
                created_id = None
                try:
                    rec = video_service.analyze_dataset_image(f"test/{imgs[0].name}", conf=0.35, enhance_mode="auto")
                    created_id = rec["analysis_id"]
                    ev_real = cross_modal_service.retrieve_cross_modal_evidence(
                        "How many person or sports ball YOLO detections are in the dataset image?",
                        modalities=["video"],
                    )
                    yolo_evs = [it for it in ev_real["evidence_items"] if it["evidence_kind"] == "yolo_detection"]
                    self.assertTrue(len(yolo_evs) > 0)
                    self.assertEqual(yolo_evs[0]["metadata"]["origin"], "stored_yolo_analysis")
                    self.assertEqual(yolo_evs[0]["metadata"]["analysis_id"], created_id)
                finally:
                    with _LOCK:
                        _write_json(VIDEO_ANALYSES_FILE, orig_yolo)
                    if created_id:
                        shutil.rmtree(YOLO_FRAMES_DIR / created_id, ignore_errors=True)

    def test_13_milestone_5_4_sufficiency_and_claim_grounding(self) -> None:
        from unittest.mock import patch
        from app.services import cross_modal_service, text_service

        self.assertEqual(self._login_demo().status_code, 200)
        llm = text_service._get_components()["rag"].llm

        try:
            # 1) Single-modality query emits sufficient verdict, single_modality_scope note, and claim-level citations
            r_single = self.client.post(
                "/api/cross-modal/ask",
                json={
                    "question": "What does OSHA 3404 say about hearing conservation and PPE at 85 dBA?",
                    "modalities": ["text"],
                },
            )
            self.assertEqual(r_single.status_code, 200)
            b_s = r_single.json()
            self.assertEqual(b_s["evidence_sufficiency"]["status"], "sufficient")
            self.assertTrue(any(c["type"] == "single_modality_scope" for c in b_s["conflicts_or_gaps"]))
            self.assertTrue(len(b_s["evidence_claims"]) > 0)
            self.assertTrue(all("citations" in c and "support_status" in c for c in b_s["evidence_claims"]))
            self.assertEqual(b_s["retrieval_diagnostics"]["grounding"]["unsupported_claims"], 0)
            self.assertEqual(b_s["retrieval_diagnostics"]["grounding"]["claim_citation_accuracy"], 1.0)

            # 2) Weak-only / low-OCR retrieval refuses confident conclusion -> status == "insufficient"
            weak_ocr = [
                {
                    "document_name": "Blurry_OCR_Note",
                    "document_type": "safety_guidance",
                    "page_number": "1",
                    "section": "Scanned Page 1",
                    "chunk_id": "ocr_w1",
                    "extraction_source": "rapidocr_printed",
                    "ocr_confidence": 0.41,
                    "text": "General notice regarding facility hallway signage.",
                    "score": 0.655,
                    "score_type": "dense_bge_cosine",
                }
            ]
            with patch.object(text_service, "search_chunks", return_value=weak_ocr), patch.object(
                llm, "generate", side_effect=AssertionError("LLM must skip on insufficient weak-only evidence")
            ):
                r_weak = self.client.post(
                    "/api/cross-modal/ask",
                    json={
                        "question": "What fume hood face velocity is mandatory inside Biology Lab B?",
                        "modalities": ["text"],
                    },
                )
                self.assertEqual(r_weak.status_code, 200)
                b_w = r_weak.json()
                self.assertEqual(b_w["evidence_sufficiency"]["status"], "insufficient")
                self.assertIn("Insufficient grounded evidence", b_w["synthesis"])
                self.assertTrue(b_w["retrieval_diagnostics"]["token_budget"]["llm_skipped"])

            # 3) Audio (cyberbullying) + Text (OSHA lab biosafety) separates distinct topics honestly
            r_dist = self.client.post(
                "/api/cross-modal/ask",
                json={
                    "question": "Compare cyberbullying reporting precautions from presentation audio with OSHA laboratory biosafety guidance.",
                    "modalities": ["audio", "text"],
                },
            )
            self.assertEqual(r_dist.status_code, 200)
            b_d = r_dist.json()
            self.assertTrue(any(c["type"] == "distinct_topics" for c in b_d["conflicts_or_gaps"]))

            # 4) Injected unsupported LLM claim -> rejected cleanly by unsupported_claim_guard & replaced with grounded fallback
            hallucinated_llm = "OSHA 3404 confirms Lab Room 402 CO2 spiked to 2500 ppm during nuclear centrifuge tests."
            with patch.object(llm, "generate", return_value=hallucinated_llm):
                r_guard = self.client.post(
                    "/api/cross-modal/ask",
                    json={
                        "question": "Compare room air quality CO2 peaks with OSHA 3404 safety guidance.",
                        "modalities": ["sensor", "text"],
                    },
                )
                self.assertEqual(r_guard.status_code, 200)
                b_g = r_guard.json()
                tb_g = b_g["retrieval_diagnostics"]["token_budget"]
                gr_g = b_g["retrieval_diagnostics"]["grounding"]
                self.assertTrue(tb_g["synthesis_fallback"])
                self.assertEqual(tb_g["fallback_reason"], "unsupported_claim_guard")
                self.assertTrue(len(gr_g["rejected_llm_claims"]) >= 1)
                self.assertNotIn("2500 ppm", b_g["synthesis"])
                self.assertEqual(gr_g["unsupported_claims"], 0)
                self.assertEqual(gr_g["claim_citation_accuracy"], 1.0)

            # 5) Direct unit verification of _verify_answer_claims on an unsupported statement without items
            ver_unit = cross_modal_service._verify_answer_claims(
                "Lab Room 402 reported 2500 ppm CO2 at midnight.",
                evidence_items=[],
                conflicts_or_gaps=[],
            )
            self.assertEqual(ver_unit["claims"][0]["support_status"], "unsupported")
            self.assertEqual(ver_unit["claims"][0]["citations"], [])
            self.assertEqual(ver_unit["metrics"]["unsupported_claims"], 1)
            self.assertEqual(ver_unit["metrics"]["unsupported_claim_rate"], 1.0)
        finally:
            self.client.delete("/api/cross-modal/history")

    def test_14_milestone_5_5_comparative_synthesis_and_hardened_grounding(self) -> None:
        from unittest.mock import patch
        from app.services import cross_modal_service, sensor_service, text_service, video_service

        self.assertEqual(self._login_demo().status_code, 200)
        llm = text_service._get_components()["rag"].llm

        try:
            # 1) Comparative OSHA vs CDC Text query preserves both distinct documents and synthesizes both facets
            r_cmp = self.client.post(
                "/api/cross-modal/ask",
                json={
                    "question": "Compare laboratory PPE precautions in OSHA 3404 with sports concussion precautions in CDC HEADS UP.",
                    "modalities": ["text"],
                },
            )
            self.assertEqual(r_cmp.status_code, 200)
            b_cmp = r_cmp.json()
            txt_docs = {it["source_label"] for it in b_cmp["evidence_items"] if it["modality"] == "text"}
            self.assertGreaterEqual(len(txt_docs), 2)
            self.assertEqual(b_cmp["retrieval_diagnostics"]["grounding"]["unsupported_claims"], 0)
            self.assertEqual(b_cmp["retrieval_diagnostics"]["grounding"]["claim_citation_accuracy"], 1.0)
            # Internal _full_text buffer must be stripped before API response / persistence
            self.assertTrue(all("_full_text" not in it for it in b_cmp["evidence_items"]))
            self.assertIn("stage_latency_sec", b_cmp["retrieval_diagnostics"])

            # 2) Unrelated light-only Sensor + OSHA fire passage must NOT be labeled supporting without shared concept
            mock_light_sensor = {
                "available": True,
                "stats": {"light_avg": {"mean": 110.2}},
                "summary_findings": ["UCI Room Occupancy dataset (2017-12-22 to 2017-12-26): mean light 110.2."],
            }
            with patch.object(sensor_service, "get_cross_modal_evidence", return_value=mock_light_sensor):
                ret_unrel = cross_modal_service.retrieve_cross_modal_evidence(
                    "Compare ambient light levels in UCI sensors with fire exit rules in OSHA 3404.",
                    modalities=["sensor", "text"],
                )
                ana_unrel = cross_modal_service._analyze_cross_modal_evidence(
                    "Compare ambient light levels in UCI sensors with fire exit rules in OSHA 3404.",
                    ret_unrel,
                )
                sen_txt_rels = [
                    c for c in ana_unrel["conflicts_or_gaps"] if set(c.get("modalities") or []) == {"sensor", "text"}
                ]
                self.assertTrue(any(c["type"] == "distinct_topics" for c in sen_txt_rels))

            # 3) Dual-Video (MIT lecture + stored YOLO fixture) retains BOTH facets in synthesis facets
            dual_yolo_fixture = [
                {
                    "analysis_id": "yolo_dual_55",
                    "source": "football_demo.jpg",
                    "created_at": "2026-12-21T08:00:00Z",
                    "is_fixture": True,
                    "summary": "Detected 2 sports_ball object(s) in football_demo.jpg.",
                    "class_counts": {"sports_ball": 2},
                    "total_detections": 2,
                    "enhancement_summary": {"frames_total": 1, "frames_enhanced": 0, "severe_blur_frames": 0},
                    "frames": [{"frame_index": 0, "timestamp": "football_demo.jpg", "detections": [{"label": "sports_ball", "confidence": 0.88}]}],
                }
            ]
            with patch.object(video_service, "get_video_analyses", return_value=dual_yolo_fixture):
                r_dv = self.client.post(
                    "/api/cross-modal/ask",
                    json={
                        "question": "Compare Python variables in MIT 6.0001 Lecture 1 video with sports ball YOLO detections.",
                        "modalities": ["video"],
                    },
                )
                self.assertEqual(r_dv.status_code, 200)
                b_dv = r_dv.json()
                v_kinds = {it["evidence_kind"] for it in b_dv["evidence_items"]}
                self.assertEqual(v_kinds, {"lecture_transcript", "yolo_detection"})

            # 4) Adversarial negation-flip & entity-swap unit + E2E rejection
            sample_evs = [
                {
                    "modality": "text",
                    "evidence_kind": "document_chunk",
                    "support_strength": "direct",
                    "source_label": "OSHA 3404",
                    "source_locator": "p. 14",
                    "score": 0.82,
                    "score_type": "dense_bge_cosine",
                    "excerpt": "Laboratory workers must wear protective eye goggles and lab coats during chemical handling.",
                },
                {
                    "modality": "sensor",
                    "evidence_kind": "recorded_measurement",
                    "support_strength": "direct",
                    "source_label": "Occupancy_Estimation.csv",
                    "source_locator": "2017-12-22 10:15:00",
                    "score": 0.85,
                    "score_type": "sensor_keyword_match",
                    "excerpt": "CO2 Anomaly: peak 1270 ppm at 2017-12-22 10:15:00 (occupancy=3).",
                },
            ]
            neg_ver = cross_modal_service._verify_answer_claims(
                "OSHA 3404 confirms protective eye goggles and lab coats are not required during chemical handling.",
                sample_evs,
                [],
            )
            self.assertEqual(neg_ver["claims"][0]["support_status"], "unsupported")

            swap_ver = cross_modal_service._verify_answer_claims(
                "Protective chemical goggles caused sensor room occupancy peak 1270 ppm yesterday.",
                sample_evs,
                [],
            )
            self.assertEqual(swap_ver["claims"][0]["support_status"], "unsupported")

            with patch.object(
                llm,
                "generate",
                return_value="OSHA 3404 confirms protective eye goggles are not required in laboratories.",
            ):
                r_neg = self.client.post(
                    "/api/cross-modal/ask",
                    json={"question": "What PPE does OSHA 3404 recommend for laboratories?", "modalities": ["text"]},
                )
                self.assertEqual(r_neg.status_code, 200)
                b_neg = r_neg.json()
                self.assertEqual(b_neg["retrieval_diagnostics"]["token_budget"]["fallback_reason"], "unsupported_claim_guard")
                self.assertNotIn("not required", b_neg["synthesis"].lower())
                self.assertEqual(b_neg["retrieval_diagnostics"]["grounding"]["unsupported_claims"], 0)
        finally:
            self.client.delete("/api/cross-modal/history")

    def test_15_ppe_model_cache_defaults_and_auth_media(self) -> None:
        from unittest.mock import MagicMock, patch
        from app.services import video_service

        # Verify model defaults preserve sports compatibility and apply PPE empirical defaults
        self.assertEqual(video_service._resolve_model_defaults(None, None, None), ("sports", 0.4, "auto"))
        self.assertEqual(video_service._resolve_model_defaults("sports", None, None), ("sports", 0.4, "auto"))
        self.assertEqual(video_service._resolve_model_defaults("ppe", None, None), ("ppe", 0.25, "off"))

        # Verify independent lazy caching for sports vs ppe models
        orig_cache = dict(video_service._YOLO_CACHE)
        video_service._YOLO_CACHE.clear()
        fake_sports = MagicMock(name="SportsModel")
        fake_ppe = MagicMock(name="PpeModel")
        try:
            with (
                patch("importlib.util.find_spec", return_value=object()),
                patch("pathlib.Path.exists", return_value=True),
                patch("ultralytics.YOLO", side_effect=[fake_sports, fake_ppe]) as yolo_ctor,
            ):
                m_sports = video_service._get_yolo_model("sports")
                self.assertIs(m_sports, fake_sports)
                self.assertEqual(set(video_service._YOLO_CACHE.keys()), {"sports"})
                m_ppe = video_service._get_yolo_model("ppe")
                self.assertIs(m_ppe, fake_ppe)
                self.assertEqual(set(video_service._YOLO_CACHE.keys()), {"sports", "ppe"})
                # Subsequent calls reuse cache without reloading
                self.assertIs(video_service._get_yolo_model(), fake_sports)
                self.assertIs(video_service._get_yolo_model("ppe"), fake_ppe)
                self.assertEqual(yolo_ctor.call_count, 2)
        finally:
            video_service._YOLO_CACHE.clear()
            video_service._YOLO_CACHE.update(orig_cache)

        # Verify PPE media routes remain gated behind authentication using a fresh unauthenticated client
        with TestClient(app) as anon:
            self.assertEqual(
                anon.get("/media/yolo_plots/ppe_detection/ppe_evaluation_report.json").status_code,
                401,
            )
            self.assertEqual(
                anon.get("/media/ppe_dataset/data.yaml").status_code,
                401,
            )
        self.assertEqual(self._login_demo().status_code, 200)
        ov = self.client.get("/api/video/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.json()
        self.assertIn("ppe_weights_present", ov_data["models"])
        self.assertIn("ppe_metrics", ov_data)
        self.assertIn("ppe_dataset", ov_data)
        if video_service.PPE_EVAL_REPORT_JSON.exists():
            r_eval = self.client.get("/media/yolo_plots/ppe_detection/ppe_evaluation_report.json")
            self.assertEqual(r_eval.status_code, 200)
        if (video_service.PPE_DATASET_DIR / "data.yaml").exists():
            r_ppe_yaml = self.client.get("/media/ppe_dataset/data.yaml")
            self.assertEqual(r_ppe_yaml.status_code, 200)

    def test_16_ppe_assessment_conflicts_uncertainty_and_association(self) -> None:
        from app.services import video_service

        allowed = {"Detected PPE", "Possible PPE Concern", "Uncertain / Insufficient Evidence"}

        # 1) Conflict resolution + footwear/mask wording + missing gloves never infer violations
        frames_conflict = [
            {
                "frame_index": 0,
                "timestamp": "Image",
                "detections": [
                    {"label": "Person", "confidence": 0.92, "bbox": [100.0, 50.0, 400.0, 600.0]},
                    {"label": "Lab Coat", "confidence": 0.78, "bbox": [140.0, 180.0, 360.0, 460.0]},
                    {"label": "No Lab Coat", "confidence": 0.69, "bbox": [145.0, 185.0, 355.0, 450.0]},
                    {"label": "Glasses", "confidence": 0.61, "bbox": [210.0, 75.0, 290.0, 110.0]},
                    {"label": "No Glasses", "confidence": 0.42, "bbox": [212.0, 76.0, 288.0, 108.0]},
                    {"label": "Mask", "confidence": 0.88, "bbox": [215.0, 105.0, 285.0, 150.0]},
                    {"label": "Shoes", "confidence": 0.91, "bbox": [180.0, 540.0, 320.0, 595.0]},
                ],
            }
        ]
        ass = video_service.assess_ppe_frames(frames_conflict, {"severe_blur_frames": 1, "dark_frames": 1})
        self.assertIn(ass["overall_status"], allowed)
        for cat in ass["categories"].values():
            self.assertIn(cat["status"], allowed)
        self.assertEqual(ass["categories"]["coat"]["status"], "Uncertain / Insufficient Evidence")
        self.assertEqual(ass["categories"]["eye"]["status"], "Uncertain / Insufficient Evidence")
        self.assertEqual(ass["categories"]["hand"]["status"], "Uncertain / Insufficient Evidence")
        self.assertEqual(ass["categories"]["respiratory"]["status"], "Detected PPE")
        self.assertIn("respirator", ass["categories"]["respiratory"]["detail"].lower())
        self.assertEqual(ass["categories"]["footwear"]["status"], "Detected PPE")
        self.assertFalse(ass["categories"]["footwear"]["protective_suitability_verified"])
        self.assertIn("unverified", ass["categories"]["footwear"]["detail"].lower())
        self.assertEqual(len(ass["conflict_resolutions"]), 2)
        self.assertTrue(any("Severe blur" in w for w in ass["uncertainty_warnings"]))
        self.assertTrue(any("Low-light" in w for w in ass["uncertainty_warnings"]))

        # 2) Unassociated bench PPE (outside Person) and No Gloves experimental safeguard
        frames_unassoc = [
            {
                "frame_index": 0,
                "timestamp": "00:02",
                "detections": [
                    {"label": "Person", "confidence": 0.90, "bbox": [300.0, 50.0, 550.0, 600.0]},
                    {"label": "Glasses", "confidence": 0.80, "bbox": [20.0, 300.0, 90.0, 340.0]},
                    {"label": "No Gloves", "confidence": 0.65, "bbox": [340.0, 320.0, 410.0, 370.0]},
                ],
            }
        ]
        ass2 = video_service.assess_ppe_frames(frames_unassoc, {"severe_blur_frames": 0})
        self.assertEqual(ass2["categories"]["eye"]["status"], "Uncertain / Insufficient Evidence")
        self.assertEqual(ass2["categories"]["hand"]["status"], "Possible PPE Concern")
        self.assertIn("experimental", ass2["categories"]["hand"]["detail"].lower())
        self.assertEqual(len(ass2["unassociated_detections"]), 1)

    def test_17_ppe_osha_guidance_grounding_and_empty_handling(self) -> None:
        from unittest.mock import patch
        from app.services import text_service, video_service

        mock_assessment = {
            "categories": {
                "coat": {"status": "Detected PPE"},
                "eye": {"status": "Possible PPE Concern"},
                "respiratory": {"status": "Uncertain / Insufficient Evidence"},
                "hand": {"status": "Uncertain / Insufficient Evidence"},
                "footwear": {"status": "Detected PPE"},
            }
        }
        # Only OSHA 3404 chunks above threshold should be retained (non-OSHA filtered out)
        mixed_hits = [
            {
                "document_name": "CDC HEADS UP: Concussion Safety Guide for Youth Sports Coaches",
                "page_number": 4,
                "section": "Sports",
                "chunk_id": "cdc_1",
                "text": "Unrelated sports document.",
                "score": 0.91,
                "score_type": "dense_bge_cosine",
            },
            {
                "document_name": "OSHA 3404 Laboratory Safety Guidance",
                "page_number": "8",
                "section": "Eye and Face Protection",
                "chunk_id": "osha_eye_1",
                "text": "29 CFR 1910.133 requires eye or face protection when exposed to liquid chemicals.",
                "score": 0.72,
                "score_type": "dense_bge_cosine",
            },
        ]
        with patch.object(text_service, "search_chunks", return_value=mixed_hits):
            osha = video_service.retrieve_osha_guidance_for_ppe(mock_assessment, include_osha_guidance=True)
            self.assertEqual(osha["status"], "ok")
            self.assertEqual(len(osha["citations"]), 1)
            self.assertEqual(osha["citations"][0]["document_name"], "OSHA 3404 Laboratory Safety Guidance")
            self.assertEqual(osha["citations"][0]["page_number"], "8")
            self.assertIn("Model Observation", osha["observation_vs_guidance_note"])
            self.assertIn("Human supervisor verification", osha["disclaimer"])
            # Footwear should not invent a 1910.136 query
            self.assertTrue(all(q["category"] != "footwear" for q in osha["queries_used"]))

        # Empty retrieval result must return empty citations cleanly without inventing guidance
        with patch.object(text_service, "search_chunks", return_value=[]):
            osha_empty = video_service.retrieve_osha_guidance_for_ppe(mock_assessment, include_osha_guidance=True)
            self.assertEqual(osha_empty["status"], "no_relevant_guidance_found")
            self.assertEqual(osha_empty["citations"], [])

    def test_18_ppe_real_checkpoint_and_api_flow(self) -> None:
        import importlib.util
        import shutil
        from app.core.config import YOLO_FRAMES_DIR
        from app.core.state import VIDEO_ANALYSES_FILE, _write_json, get_video_analyses
        from app.services import video_service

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

        self.assertEqual(self._login_demo().status_code, 200)
        orig_analyses = get_video_analyses()
        created_id = None
        try:
            r = self.client.post(
                "/api/video/analyze-dataset-image",
                json={"rel_path": f"test/{imgs[0].name}", "model_type": "ppe", "include_osha_guidance": True},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            created_id = body["analysis_id"]
            self.assertEqual(body["model_type"], "ppe")
            self.assertEqual(body["enhancement_summary"]["enhance_mode"], "off")
            self.assertEqual(body["enhancement_summary"]["frames_enhanced"], 0)
            self.assertIn("ppe_assessment", body)
            self.assertIn(
                body["ppe_assessment"]["overall_status"],
                {"Detected PPE", "Possible PPE Concern", "Uncertain / Insufficient Evidence"},
            )
            self.assertIn("osha_guidance", body)
            for cit in body["osha_guidance"].get("citations", []):
                self.assertEqual(cit["document_name"], "OSHA 3404 Laboratory Safety Guidance")

            r_ask = self.client.post(
                "/api/video/ask",
                json={"question": "Summarize the PPE detections and OSHA references.", "analysis_id": created_id},
            )
            self.assertEqual(r_ask.status_code, 200)
            self.assertEqual(r_ask.json()["mode"], "yolo_detections")
            self.assertIn("Advisory PPE Assessment", r_ask.json()["answer"])
        finally:
            _write_json(VIDEO_ANALYSES_FILE, orig_analyses)
            if created_id:
                shutil.rmtree(YOLO_FRAMES_DIR / created_id, ignore_errors=True)

    def test_19_milestone_7_1_cross_modal_ppe_integration(self):
        import shutil
        from app.core.config import YOLO_FRAMES_DIR
        from app.core.state import VIDEO_ANALYSES_FILE, _write_json, get_video_analyses
        from app.services import cross_modal_service, video_service

        self.assertEqual(self._login_demo().status_code, 200)

        # 1. Case-insensitive Person / person counts
        self.assertEqual(video_service._count_person_detections({"Person": 2, "Gloves": 1}), 2)
        self.assertEqual(video_service._count_person_detections({"person": 1, "Person": 1}), 2)
        self.assertEqual(video_service._count_person_detections({}), 0)

        orig_analyses = get_video_analyses()
        created_id: str | None = None
        synthetic_id = "ppe_7_1_test_rec"
        try:
            # Prefer real Epoch 15 checkpoint analysis if available locally; augment with fixture for multi-class safeguard checks
            ppe_root = video_service.PPE_DATASET_DIR / "test" / "images"
            if video_service.PPE_YOLO_WEIGHTS.exists() and ppe_root.exists():
                imgs = sorted(ppe_root.glob("*.jpg"))
                if imgs:
                    r_vid = self.client.post(
                        "/api/video/analyze-dataset-image",
                        json={"rel_path": f"test/{imgs[0].name}", "model_type": "ppe", "include_osha_guidance": True},
                    )
                    self.assertEqual(r_vid.status_code, 200)
                    created_id = r_vid.json()["analysis_id"]

            # Add deterministic PPE analysis fixture exercising Shoes, Mask, No Gloves, conflict suppression, blur uncertainty & capitalized Person
            fixture_rec = {
                "analysis_id": synthetic_id,
                "source_type": "dataset_image",
                "model_type": "ppe",
                "model_label": "Lab PPE YOLOv11n (Epoch 15)",
                "video_name": "001_0001_ppe_test.jpg",
                "duration_sec": 0.0,
                "fps": 0.0,
                "frames_analyzed": 1,
                "unique_classes": ["Person", "Shoes", "Mask", "No Gloves", "Gloves"],
                "class_counts": {"Person": 1, "Shoes": 2, "Mask": 1, "No Gloves": 1, "Gloves": 1},
                "person_count": 1,
                "top_objects": [
                    {"label": "Person", "count": 1},
                    {"label": "Shoes", "count": 2},
                    {"label": "Mask", "count": 1},
                    {"label": "No Gloves", "count": 1},
                    {"label": "Gloves", "count": 1},
                ],
                "quality_summary": {
                    "blur_counts": {"clear": 0, "moderate_blur": 1, "blurry": 0},
                    "exposure_counts": {"normal": 1},
                    "mean_blur_score": 45.0,
                },
                "enhancement_summary": {"enhance_mode": "off", "frames_enhanced": 0},
                "ppe_assessment": {
                    "overall_status": "Uncertain / Insufficient Evidence",
                    "summary": "Positive and negative cues co-occur for gloves; suppressed to Uncertain / Insufficient Evidence.",
                    "positive_items": ["Gloves", "Mask", "Shoes"],
                    "concern_items": [],
                    "uncertain_items": ["Gloves (conflicting cues)"],
                    "conflict_resolutions": [
                        {
                            "category": "gloves",
                            "resolution": "Conflicting Gloves and No Gloves cues detected; marked Uncertain / Insufficient Evidence.",
                        }
                    ],
                    "uncertainty_warnings": [
                        "Moderate frame blur (blur score 45.0) reduces reliability of small PPE boundary detections."
                    ],
                    "limitations": [
                        "No Gloves has 0 evaluation targets in prepared valid/test splits.",
                        "Shoes does not verify chemical resistance or closed-toe lab compliance.",
                        "Mask does not prove certified respirator fit/compliance.",
                    ],
                },
                "osha_guidance": {
                    "status": "available",
                    "note": "OSHA guidance is retrieved from indexed PDF documents and is not synchronized with this frame.",
                    "citations": [
                        {
                            "document_name": "OSHA 3404 Laboratory Safety Guidance",
                            "page_number": 12,
                            "section": "Personal Protective Equipment",
                            "excerpt": "Appropriate gloves, protective eyewear, and laboratory coats must be worn when handling hazardous chemicals.",
                            "score": 0.62,
                        }
                    ],
                },
                "created_at": "2026-12-22T00:00:00+00:00",
            }
            cur_list = get_video_analyses()
            _write_json(VIDEO_ANALYSES_FILE, cur_list + [fixture_rec])

            # 2. PPE synonym & multi-word label retrieval in search_yolo_analyses
            for q in (
                "What goggles, gloves, lab coat, respirator mask, or shoes PPE detections exist?",
                "Check lab footwear and eye protection PPE safety findings",
            ):
                hits = video_service.search_yolo_analyses(q, top_k=5)
                self.assertTrue(hits, f"Expected YOLO hits for PPE query: {q}")
                fixture_hit = next((h for h in hits if h["analysis_id"] == synthetic_id), None)
                self.assertIsNotNone(fixture_hit, f"Expected synthetic PPE hit for query: {q}")
                self.assertEqual(fixture_hit["model_type"], "ppe")
                self.assertEqual(fixture_hit["person_count"], 1)
                self.assertIn("ppe_assessment", fixture_hit)
                self.assertIn("osha_guidance", fixture_hit)
                self.assertIn("not a regulatory finding", fixture_hit["excerpt"].lower())

            # 3. Cross-Modal retrieval preserves PPE metadata & safeguards
            retrieved = cross_modal_service.retrieve_cross_modal_evidence(
                "What do lab PPE detections for gloves, mask, and shoes indicate under OSHA guidance?",
                ["video", "text"],
                include_full_text=True,
            )
            vid_yolos = [it for it in retrieved["evidence_items"] if it["evidence_kind"] == "yolo_detection"]
            self.assertTrue(vid_yolos)
            top_ppe = next((it for it in vid_yolos if (it.get("metadata") or {}).get("analysis_id") == synthetic_id), vid_yolos[0])
            meta = top_ppe["metadata"]
            self.assertEqual(meta["model_type"], "ppe")
            self.assertEqual(meta["person_count"], 1)
            self.assertIn("ppe_assessment", meta)
            self.assertIn("osha_guidance", meta)

            # 4. Capitalized Person occupancy comparison with Sensor occupancy=0 peak
            fake_sen = {
                "modality": "sensor",
                "evidence_kind": "recorded_measurement",
                "source_label": "UCI Occupancy Sensor Log",
                "source_locator": "window #0 (2015-02-02 14:19:00)",
                "score": 0.65,
                "score_type": "sensor_query_relevance",
                "support_strength": "direct",
                "excerpt": "Sound peak recorded while logged occupancy=0.",
                "full_excerpt": "Sound peak recorded while logged occupancy=0.",
                "metadata": {"occupancy_at_peak": 0},
            }
            analysis_vs_sen = cross_modal_service._analyze_cross_modal_evidence(
                "Compare detected person in video with sensor occupancy.",
                {
                    "modalities_requested": ["video", "sensor"],
                    "by_modality": {"video": [top_ppe], "sensor": [fake_sen]},
                    "unavailable_notes": [],
                    "retrieval_diagnostics": {},
                },
            )
            occ_conflicts = [c for c in analysis_vs_sen["conflicts_or_gaps"] if c["type"] == "potential_conflict"]
            self.assertTrue(occ_conflicts, "Expected person vs occupancy=0 potential_conflict using Person=1")
            self.assertIn("detected 1 person(s)", occ_conflicts[0]["summary"].lower())

            # 5. Video(PPE) + Text(OSHA) safeguards & overclaim blocker
            txt_items = [it for it in retrieved["evidence_items"] if it["modality"] == "text"]
            self.assertTrue(txt_items, "Expected OSHA/safety text items to pair with PPE detections")
            analysis_ppe_osha = cross_modal_service._analyze_cross_modal_evidence(
                "What do lab PPE detections for gloves, mask, and shoes indicate under OSHA guidance?",
                {
                    "modalities_requested": ["video", "text"],
                    "by_modality": {"video": [top_ppe], "text": txt_items},
                    "unavailable_notes": [],
                    "retrieval_diagnostics": {},
                },
            )
            summaries_joined = " ".join(c["summary"] for c in analysis_ppe_osha["conflicts_or_gaps"]).lower()
            self.assertIn("no gloves", summaries_joined)
            self.assertIn("0 unseen", summaries_joined)
            self.assertIn("shoes", summaries_joined)
            self.assertIn("mask", summaries_joined)
            self.assertIn("not definitive violations", summaries_joined)
            self.assertIn("unsynchronized", summaries_joined)

            # Overclaim rejection test
            overclaim_res = cross_modal_service._verify_answer_claims(
                (
                    "The detected shoes confirm verified protective footwear. "
                    "The detected mask proves certified respirator compliance. "
                    "This is a definitive OSHA violation."
                ),
                [top_ppe] + txt_items,
                analysis_ppe_osha["conflicts_or_gaps"],
            )
            self.assertGreaterEqual(overclaim_res["metrics"]["unsupported_claims"], 1)

            # 6. End-to-end /api/cross-modal/ask with PPE + OSHA
            r_cm = self.client.post(
                "/api/cross-modal/ask",
                json={
                    "question": "Compare lab PPE detections (gloves, mask, shoes) with OSHA laboratory guidance.",
                    "modalities": ["video", "text"],
                },
            )
            self.assertEqual(r_cm.status_code, 200)
            cm_body = r_cm.json()
            self.assertIn("answer", cm_body)
            ans_low = cm_body["answer"].lower()
            self.assertNotIn("verified protective footwear", ans_low)
            self.assertNotIn("proves certified respirator", ans_low)
            self.assertIn("evidence_sufficiency", cm_body)
            self.assertTrue(cm_body.get("evidence_items"))
            self.assertTrue(cm_body.get("supporting_sources"))
            all_claim_cits = [
                cit
                for cl in (cm_body.get("evidence_claims") or [])
                for cit in (cl.get("citations") or [])
            ]
            self.assertTrue(all_claim_cits)
        finally:
            self.client.delete("/api/cross-modal/history")
            _write_json(VIDEO_ANALYSES_FILE, orig_analyses)
            if created_id:
                shutil.rmtree(YOLO_FRAMES_DIR / created_id, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
