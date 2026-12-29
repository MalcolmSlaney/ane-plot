import string
import unittest
from unittest.mock import patch

import torch

import app as app_module


class FakeEmbedder:
    def __init__(self, subwords, values):
        self.model = type("Model", (), {"subword_to_idx": dict.fromkeys(subwords)})()
        self.values = values
        self.inputs = []

    def get_embedding(self, text):
        self.inputs.append(text)
        return torch.tensor([self.values])


class EmbeddingApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not app_module.FLAGS.is_parsed():
            app_module.FLAGS(["test"])

    def setUp(self):
        self.grapheme = FakeEmbedder(string.ascii_uppercase + " ", [1.0, 2.0])
        self.phone = FakeEmbedder(["HH", "AH0", "L", "OW1"], [3.0, 4.0])
        self.backend = app_module.NNSearchBackend.__new__(app_module.NNSearchBackend)
        self.backend.device = app_module.device
        self.backend.models = {
            "2": {
                "grapheme_embedder": self.grapheme,
                "phone_embedder": self.phone,
                "grapheme_embeddings": torch.tensor(
                    [
                        [1.0, 2.0],
                        [1.01, 2.0],
                        [1.1, 2.0],
                        [1.02, 2.0],
                        [1.2, 2.0],
                    ]
                ),
                "phone_embeddings": torch.tensor(
                    [
                        [1.0, 2.0],
                        [1.01, 2.0],
                        [1.1, 2.0],
                        [1.02, 2.0],
                        [1.2, 2.0],
                    ]
                ),
            }
        }
        self.backend.cmudict = {
            "HELLO": ["HH", "AH0", "L", "OW1"],
            "WORLD": ["W", "ER1", "L", "D"],
            "WORDS": ["W", "ER1", "D", "Z"],
        }
        self.backend.strings = ["HELLO", "NONDICT1", "WORLD", "NONDICT2", "WORDS"]
        self.backend.cmudict_indices = [0, 2, 4]
        self.client = app_module.app.test_client()
        self.backend_patch = patch.object(app_module, "get_backend", return_value=self.backend)
        self.backend_patch.start()
        self.addCleanup(self.backend_patch.stop)

    def test_word_embedding_uses_requested_dimension(self):
        response = self.client.get("/api/embedding", query_string={"word": "hello", "dim": "2"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "query": "HELLO", "embed_type": "grapheme", "dim": 2, "embedding": [1.0, 2.0]
        })
        self.assertEqual(self.grapheme.inputs, [["HELLO"]])
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], "*")

    def test_phonemes_are_normalized_and_passed_to_phone_model(self):
        response = self.client.get(
            "/api/embedding", query_string={"phonemes": "hh  ah0 l ow1", "dim": "2"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "query": "HH AH0 L OW1", "phonemes": ["HH", "AH0", "L", "OW1"],
            "embed_type": "phone", "dim": 2, "embedding": [3.0, 4.0],
        })
        self.assertEqual(self.phone.inputs, [[["HH", "AH0", "L", "OW1"]]])

    def test_word_phone_embedding_uses_dictionary_pronunciation(self):
        response = self.client.get(
            "/api/embedding", query_string={"word": "hello", "embed_type": "phone", "dim": "2"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["phonemes"], ["HH", "AH0", "L", "OW1"])
        self.assertEqual(self.phone.inputs, [[["HH", "AH0", "L", "OW1"]]])

    def test_invalid_requests_are_rejected_without_fallback(self):
        cases = [
            ({}, "exactly one"),
            ({"word": "hello", "phonemes": "HH"}, "exactly one"),
            ({"word": "hello", "dim": "64"}, "not loaded"),
            ({"word": "hello", "dim": "bad"}, "not loaded"),
            ({"word": "hello", "dim": "2", "embed_type": "other"}, "embed_type"),
            ({"phonemes": "HH", "dim": "2", "embed_type": "grapheme"}, "require"),
            ({"phonemes": "HH BAD", "dim": "2"}, "BAD"),
            ({"word": "hello!", "dim": "2"}, "Unsupported graphemes"),
            ({"word": "unknown", "embed_type": "phone", "dim": "2"}, "No CMUdict"),
        ]
        for params, error in cases:
            with self.subTest(params=params):
                response = self.client.get("/api/embedding", query_string=params)
                self.assertEqual(response.status_code, 400)
                self.assertIn(error, response.json["error"])
        self.assertEqual(self.grapheme.inputs, [])
        self.assertEqual(self.phone.inputs, [])

    def test_default_and_alias_dimension(self):
        default_dim = str(app_module.FLAGS.embedding_dim)
        default_embedder = FakeEmbedder(string.ascii_uppercase, [1.0] * int(default_dim))
        self.backend.models[default_dim] = {
            "grapheme_embedder": default_embedder, "phone_embedder": self.phone
        }
        response = self.client.get("/api/embedding?word=hello")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["embedding"]), int(default_dim))
        self.assertEqual(response.json["dim"], int(default_dim))
        self.assertEqual(
            self.client.get("/api/embedding?word=hello&embedding_dim=2").json["dim"], 2
        )

    def test_model_failure_returns_server_error(self):
        with patch.object(self.grapheme, "get_embedding", side_effect=ValueError("model failed")):
            with self.assertLogs(app_module.app.logger, level="ERROR"):
                response = self.client.get("/api/embedding?word=hello&dim=2")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json, {"error": "Failed to compute embedding."})

    def test_neighbors_can_be_restricted_to_cmudict(self):
        original_flag = app_module.FLAGS.cmudict_only_neighbors
        app_module.FLAGS.cmudict_only_neighbors = True
        try:
            response = self.client.get(
                "/api/neighbors", query_string={"word": "hello", "n": "2", "dim": "2"}
            )
        finally:
            app_module.FLAGS.cmudict_only_neighbors = original_flag
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [neighbor["word"] for neighbor in response.json["neighbors"]], ["WORLD", "WORDS"]
        )

    def test_neighbors_are_unrestricted_by_default(self):
        original_flag = app_module.FLAGS.cmudict_only_neighbors
        app_module.FLAGS.cmudict_only_neighbors = False
        try:
            response = self.client.get(
                "/api/neighbors", query_string={"word": "hello", "n": "2", "dim": "2"}
            )
        finally:
            app_module.FLAGS.cmudict_only_neighbors = original_flag
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [neighbor["word"] for neighbor in response.json["neighbors"]],
            ["NONDICT1", "NONDICT2"],
        )


if __name__ == "__main__":
    unittest.main()
