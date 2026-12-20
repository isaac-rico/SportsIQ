import os
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from database import open_database
from index_notes import copy_index, index_changed
from saved_answers import router


class CloudTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch("database.QdrantClient")
    def test_require_complete_secure_configuration(self, client):
        open_database()
        client.assert_called_once_with(path=".qdrant")
        os.environ["QDRANT_API_KEY"] = "example"
        with self.assertRaises(ValueError):
            open_database()
        os.environ["QDRANT_URL"] = "http://example.test"
        with self.assertRaises(ValueError):
            open_database()
        os.environ["QDRANT_URL"] = "https://example.test:6333/"
        open_database()
        client.assert_called_with(url="https://example.test:6333", api_key="example", timeout=30)

    def test_migration_retries_and_rejects_conflicts(self):
        source = QdrantClient(":memory:")
        target = QdrantClient(":memory:")
        self.addCleanup(source.close)
        self.addCleanup(target.close)
        notes = [dict(id="one", title="First", text="Example")]
        index_changed(notes, source, lambda text: [0.1, 0.3])
        self.assertEqual(copy_index(source, target, notes), 1)
        self.assertEqual(copy_index(source, target, notes), 0)
        index_changed([dict(notes[0], text="Changed")], target, lambda text: [0.1, 0.3])
        with self.assertRaises(ValueError):
            copy_index(source, target, notes)


class SavedTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.http = self.enterContext(TestClient(app))
        self.headers = {"Authorization": "Bearer user-token"}
        self.enterContext(patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test",
        }))

    @patch("saved_answers.httpx.request")
    def test_owner_comes_from_token(self, send):
        self.assertEqual(self.http.get("/saved").status_code, 401)
        data = dict(question="Q", answer="A", citation_ids=["note"])
        forged = self.http.post("/saved", headers=self.headers, json=dict(data, user_id="other"))
        self.assertEqual(forged.status_code, 422)
        send.assert_not_called()
        response = self.http.post("/saved", headers=self.headers, json=data)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(send.call_args.kwargs["json"], data)
        self.assertEqual(send.call_args.kwargs["headers"]["Authorization"], "Bearer user-token")
        send.return_value.json.return_value = [data]
        self.assertEqual(self.http.get("/saved", headers=self.headers).json(), [data])
        path = "/saved/00000000-0000-0000-0000-000000000001"
        self.assertEqual(self.http.delete(path, headers=self.headers).status_code, 204)

    @patch("saved_answers.httpx.request")
    def test_expired_session(self, send):
        send.return_value = httpx.Response(401, request=httpx.Request("GET", "https://example.test"))
        self.assertEqual(self.http.get("/saved", headers=self.headers).status_code, 401)
