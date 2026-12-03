import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import EXAMPLE, ROOT, app


class FraudAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict("os.environ", {"BAF_API_KEY": "test-api-key"})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.client = TestClient(app).__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)
        cls.headers = {"x-api-key": "test-api-key"}

    def test_real_artifact_prediction(self):
        result = self.client.post("/predict", json=EXAMPLE, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        data = result.json()
        self.assertEqual(set(data), {"model_name", "model_version", "fraud_score", "is_fraud", "threshold"})
        self.assertEqual(data["model_name"], "fraud-hgb")
        self.assertRegex(data["model_version"], r"^[0-9a-f]{12}$")
        self.assertAlmostEqual(data["fraud_score"], 0.0013332042866937232, places=9)
        self.assertAlmostEqual(data["threshold"], 0.03007527707298322, places=12)
        self.assertFalse(data["is_fraud"])

    def test_api_key_is_required(self):
        for headers in ({}, {"x-api-key": "wrong"}):
            with self.subTest(headers=headers):
                result = self.client.post("/predict", json=EXAMPLE, headers=headers)
                self.assertEqual(result.status_code, 401)

    def test_all_29_features_are_required(self):
        for feature in EXAMPLE:
            with self.subTest(feature=feature):
                payload = {key: value for key, value in EXAMPLE.items() if key != feature}
                result = self.client.post("/predict", json=payload, headers=self.headers)
                self.assertEqual(result.status_code, 422)

    def test_rejects_extra_columns_and_wrong_types(self):
        for payload in ({**EXAMPLE, "fraud_bool": 1}, {**EXAMPLE, "customer_age": "40"}):
            with self.subTest(payload=payload):
                result = self.client.post("/predict", json=payload, headers=self.headers)
                self.assertEqual(result.status_code, 422)

    def test_openapi_and_postman(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        spec = self.client.get("/openapi.json").json()
        schema = spec["components"]["schemas"]["ApplicationFeatures"]
        self.assertEqual(set(schema["required"]), set(EXAMPLE))
        self.assertEqual(schema["examples"], [EXAMPLE])
        self.assertIn({"APIKeyHeader": []}, spec["paths"]["/predict"]["post"]["security"])
        self.assertEqual(spec["components"]["securitySchemes"]["APIKeyHeader"]["name"], "x-api-key")

        collection_path = ROOT / "postman" / "Bank_Account_Fraud.postman_collection.json"
        collection = json.loads(collection_path.read_text())
        cases = collection["item"]
        self.assertEqual(json.loads(cases[0]["request"]["body"]["raw"]), EXAMPLE)
        for item, expected in zip(cases, (200, 401, 422), strict=True):
            request = item["request"]
            result = self.client.post(
                request["url"].removeprefix("{{base_url}}"),
                json=json.loads(request["body"]["raw"]),
                headers={} if request.get("auth") else self.headers,
            )
            self.assertEqual(result.status_code, expected)
