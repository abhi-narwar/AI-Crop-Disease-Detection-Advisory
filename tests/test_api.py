"""
Automated End-to-End API, Preprocessing & Advisory Integration Tests
AI-Enabled Crop Disease Detection and Advisory System

Run with:
    python -m unittest tests/test_api.py -v
or (if pytest is installed):
    pytest tests/test_api.py -v
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from backend.utils import preprocess_image_bytes


class TestCropDiseaseAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()
        cls.test_dir = PROJECT_ROOT / "dataset" / "processed" / "test"
        with open(PROJECT_ROOT / "saved_models" / "class_names.json", "r", encoding="utf-8") as f:
            cls.class_names_data = json.load(f)
        with open(PROJECT_ROOT / "backend" / "advisory.json", "r", encoding="utf-8") as f:
            cls.advisory_data = json.load(f)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_frontend_routes_served(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("AgriCure", resp.text)
        self.assertIn("/static/app.js", resp.text)
        self.assertIn("/static/style.css", resp.text)

        css_resp = self.client.get("/static/style.css")
        self.assertEqual(css_resp.status_code, 200)
        js_resp = self.client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_ready"])
        self.assertTrue(data["model_exists"])
        self.assertIsNone(data["model_error"])
        self.assertEqual(data["classes_count"], 15)
        self.assertEqual(data["supported_crops"], ["Bell Pepper", "Potato", "Tomato"])

    def test_classes_endpoint(self) -> None:
        resp = self.client.get("/classes")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["total_classes"], 15)
        self.assertEqual(sorted(data["crops"]), ["Bell Pepper", "Potato", "Tomato"])
        self.assertEqual(len(data["classes_by_crop"]["Bell Pepper"]), 2)
        self.assertEqual(len(data["classes_by_crop"]["Potato"]), 3)
        self.assertEqual(len(data["classes_by_crop"]["Tomato"]), 10)
        returned_names = [item["class_name"] for item in data["classes"]]
        self.assertEqual(returned_names, self.class_names_data["class_names"])

    def test_advisories_endpoint_all_15_classes(self) -> None:
        resp = self.client.get("/advisories")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["total"], 15)
        advisories = data["advisories"]
        self.assertEqual(set(advisories.keys()), set(self.class_names_data["class_names"]))

        required_fields = (
            "class_name",
            "crop",
            "disease_name",
            "condition",
            "severity",
            "pathogen_type",
            "scientific_name",
            "short_description",
            "summary",
            "visible_symptoms",
            "visual_symptoms",
            "favorable_conditions",
            "prevention_measures",
            "preventive_measures",
            "management_recommendations",
            "immediate_actions",
            "organic_control",
            "chemical_control",
            "when_to_consult_expert",
            "disclaimer",
        )
        self.assertIn("disclaimer", data)
        self.assertIn("preliminary", data["disclaimer"].lower())
        for cname, adv in advisories.items():
            for field in required_fields:
                self.assertIn(field, adv, f"Missing '{field}' in advisory for {cname}")
            self.assertTrue(len(adv["visible_symptoms"]) > 0)
            self.assertTrue(len(adv["prevention_measures"]) > 0)
            self.assertTrue(len(adv["management_recommendations"]) > 0)
            self.assertTrue(len(adv["when_to_consult_expert"]) > 0)
            self.assertIn("preliminary", adv["disclaimer"].lower())

    def test_model_info_real_metrics(self) -> None:
        resp = self.client.get("/model-info")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["model_ready"])
        self.assertTrue(data["evaluated"])
        self.assertEqual(data["input_shape"], [224, 224, 3])
        self.assertEqual(data["num_classes"], 15)
        metrics = data["metrics"]
        self.assertEqual(metrics["test_samples"], 3091)
        self.assertGreater(metrics["test_accuracy"], 0.85)
        self.assertGreater(metrics["top3_accuracy"], 0.95)
        self.assertEqual(len(metrics["confusion_matrix"]), 15)
        self.assertEqual(len(metrics["confusion_matrix"][0]), 15)
        cal = data.get("calibration")
        self.assertIsNotNone(cal)
        self.assertGreater(cal["temperature"], 1.0)
        self.assertLess(cal["val_metrics"]["ece_calibrated"], cal["val_metrics"]["ece_raw"])

    def test_dataset_stats_endpoint(self) -> None:
        resp = self.client.get("/dataset-stats")
        self.assertEqual(resp.status_code, 200)
        totals = resp.json()["totals"]
        self.assertEqual(totals["num_classes"], 15)
        self.assertEqual(totals["raw_total_files"], 20639)
        self.assertEqual(totals["invalid_excluded"], 1)
        self.assertEqual(totals["duplicates_removed"], 14)
        self.assertEqual(totals["clean_unique"], 20624)
        self.assertEqual(totals["train"], 14438)
        self.assertEqual(totals["val"], 3095)
        self.assertEqual(totals["test"], 3091)

    def test_rgba_png_preprocessing_range(self) -> None:
        buf = io.BytesIO()
        Image.new("RGBA", (180, 180), (40, 180, 60, 128)).save(buf, format="PNG")
        tensor = preprocess_image_bytes(buf.getvalue())
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertGreaterEqual(float(tensor.min()), -1.0001)
        self.assertLessEqual(float(tensor.max()), 1.0001)

    def test_predict_valid_multi_crop_leaf_images(self) -> None:
        sample_classes = [
            "Pepper__bell___Bacterial_spot",
            "Pepper__bell___healthy",
            "Potato___Early_blight",
            "Potato___Late_blight",
            "Tomato_Bacterial_spot",
            "Tomato_Late_blight",
            "Tomato__Tomato_YellowLeaf__Curl_Virus",
            "Tomato_healthy",
        ]
        for expected_class in sample_classes:
            sample_img = sorted((self.test_dir / expected_class).iterdir())[0]
            with open(sample_img, "rb") as f:
                resp = self.client.post(
                    "/predict",
                    files={"file": (sample_img.name, f, "image/jpeg")},
                )
            self.assertEqual(resp.status_code, 200, f"Failed for {sample_img}: {resp.text}")
            body = resp.json()
            self.assertEqual(body["status"], "success")
            self.assertIn("crop", body)
            self.assertIn("disease", body)
            self.assertGreater(body["confidence_percent"], 0.0)
            self.assertLessEqual(body["confidence_percent"], 100.0)
            self.assertTrue(body["calibrated"])
            self.assertFalse(body["ood_warning"])
            self.assertEqual(len(body["top_predictions"]), 3)
            self.assertLessEqual(
                round(sum(item["confidence_percent"] for item in body["top_predictions"]), 2),
                100.0,
            )
            pred = body["prediction"]
            self.assertEqual(pred["class_name"], expected_class)
            self.assertEqual(body["advisory"]["class_name"], expected_class)
            self.assertIn("disclaimer", body)
            self.assertTrue(len(body["advisory"]["management_recommendations"]) > 0)
            self.assertTrue(len(body["advisory"]["prevention_measures"]) > 0)
            self.assertTrue(len(body["advisory"]["when_to_consult_expert"]) > 0)

    def test_predict_invalid_and_corrupted_files_return_400(self) -> None:
        resp_corrupt = self.client.post(
            "/predict",
            files={"file": ("corrupt.jpg", b"not_a_real_jpeg_payload_12345", "image/jpeg")},
        )
        self.assertEqual(resp_corrupt.status_code, 400)

        resp_empty = self.client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(resp_empty.status_code, 400)

        resp_text = self.client.post(
            "/predict",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(resp_text.status_code, 400)

        resp_bin = self.client.post(
            "/predict",
            files={"file": ("svn-r6Yb5c", b"\x00\x01\x02\x03", "application/octet-stream")},
        )
        self.assertEqual(resp_bin.status_code, 400)

        # Tiny image below 32x32 minimum resolution
        tiny_buf = io.BytesIO()
        Image.new("RGB", (16, 16), (0, 128, 0)).save(tiny_buf, format="PNG")
        resp_tiny = self.client.post(
            "/predict",
            files={"file": ("tiny.png", tiny_buf.getvalue(), "image/png")},
        )
        self.assertEqual(resp_tiny.status_code, 400)

        # Disguised GIF image renamed with .jpg extension
        gif_buf = io.BytesIO()
        Image.new("RGB", (64, 64), (0, 128, 0)).save(gif_buf, format="GIF")
        resp_gif = self.client.post(
            "/predict",
            files={"file": ("disguised.jpg", gif_buf.getvalue(), "image/jpeg")},
        )
        self.assertEqual(resp_gif.status_code, 400)

    def test_predict_oversized_file_returns_413(self) -> None:
        oversized_payload = b"\xff\xd8\xff" + (b"\x00" * (15 * 1024 * 1024 + 1024))
        resp = self.client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized_payload, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 413)

    def test_swagger_docs_and_cors_headers(self) -> None:
        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)
        self.assertIn("Swagger UI", docs_resp.text)

        openapi_resp = self.client.get("/openapi.json")
        self.assertEqual(openapi_resp.status_code, 200)
        schema = openapi_resp.json()
        self.assertIn("/health", schema["paths"])
        self.assertIn("/classes", schema["paths"])
        self.assertIn("/predict", schema["paths"])

        cors_resp = self.client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(cors_resp.status_code, 200)
        self.assertEqual(cors_resp.headers.get("access-control-allow-origin"), "*")
        self.assertNotEqual(cors_resp.headers.get("access-control-allow-credentials"), "true")

    def test_predict_rejects_non_leaf_ood_inputs_with_422(self) -> None:
        import numpy as np

        probes = []
        # 1. Exact audit failure case: solid blue non-leaf PNG
        blue_buf = io.BytesIO()
        Image.new("RGB", (224, 224), (30, 80, 220)).save(blue_buf, format="PNG")
        probes.append(("non_leaf_blue_square.png", blue_buf.getvalue(), "image/png"))

        # 2. Blank white canvas
        white_buf = io.BytesIO()
        Image.new("RGB", (224, 224), (255, 255, 255)).save(white_buf, format="PNG")
        probes.append(("white_blank.png", white_buf.getvalue(), "image/png"))

        # 3. Synthetic Gaussian noise
        rng = np.random.default_rng(42)
        noise_arr = np.clip(rng.normal(128, 50, (224, 224, 3)), 0, 255).astype(np.uint8)
        noise_buf = io.BytesIO()
        Image.fromarray(noise_arr).save(noise_buf, format="PNG")
        probes.append(("gaussian_noise.png", noise_buf.getvalue(), "image/png"))

        # 4. Black/white checkerboard texture (high contrast non-leaf)
        chk = np.where((np.indices((224, 224)).sum(axis=0) // 16) % 2 == 0, 240, 20).astype(np.uint8)
        chk_buf = io.BytesIO()
        Image.fromarray(chk).convert("RGB").save(chk_buf, format="PNG")
        probes.append(("checkerboard.png", chk_buf.getvalue(), "image/png"))

        # 5. Human portrait / selfie probes (blue shirt & green shirt) & skin closeup
        from PIL import ImageDraw, ImageFilter

        for label, shirt_rgb, wall_rgb in [
            ("selfie_blue_shirt.jpg", (35, 65, 130), (210, 205, 195)),
            ("selfie_green_shirt.jpg", (45, 135, 55), (220, 215, 205)),
        ]:
            base = np.full((224, 224, 3), wall_rgb, dtype=np.float32) + rng.normal(0, 8, (224, 224, 3))
            im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.pieslice([15, 145, 209, 310], 180, 360, fill=shirt_rgb)
            d.ellipse([60, 24, 164, 132], fill=(28, 22, 20))
            d.ellipse([68, 36, 156, 140], fill=(195, 145, 115))
            d.ellipse([86, 72, 98, 80], fill=(250, 250, 250))
            d.ellipse([126, 72, 138, 80], fill=(250, 250, 250))
            sb = io.BytesIO()
            im.filter(ImageFilter.GaussianBlur(0.8)).save(sb, format="JPEG")
            probes.append((label, sb.getvalue(), "image/jpeg"))

        for fname, payload, ctype in probes:
            resp = self.client.post("/predict", files={"file": (fname, payload, ctype)})
            self.assertEqual(resp.status_code, 422, f"Expected 422 for {fname}, got {resp.status_code}: {resp.text}")
            detail = resp.json().get("detail", "").lower()
            self.assertTrue("out-of-distribution" in detail or "uniform" in detail or "non-leaf" in detail)

        # Verify opt-out diagnostics flag returns calibrated prediction WITH ood_warning=True
        resp_diag = self.client.post(
            "/predict?reject_ood=false",
            files={"file": ("checkerboard.png", chk_buf.getvalue(), "image/png")},
        )
        self.assertEqual(resp_diag.status_code, 200)
        body = resp_diag.json()
        self.assertTrue(body["ood_warning"])
        self.assertIsNotNone(body["advisory"]["confidence_note"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
