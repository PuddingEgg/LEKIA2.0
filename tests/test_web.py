import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import agent
from frontend.webui import app as web
from frontend.webui import chat
from persona_graph import PersonaTree


class WebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        for mocked in (
            patch.object(web, "conversation_manager", chat.ConversationManager()),
            patch.object(chat, "MEMORY_ENABLED", False),
            patch.object(web.asr_service, "_auto_download", False),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_asset_free_checkout(self):
        self.assertEqual((await self.client.get("/api/health")).json(), {"status": "ok"})
        self.assertIn("journeyPanel", (await self.client.get("/")).text)
        self.assertEqual((await self.client.get("/static/app.js")).status_code, 200)
        with tempfile.TemporaryDirectory() as folder, patch.object(web, "LIVE2D_CORE_DIR", Path(folder)):
            config = (await self.client.get("/api/model-config")).json()
        self.assertFalse(config["model_url"])
        self.assertEqual(config["expression_assets"], {})
        self.assertFalse(config["asr"]["auto_download"])

    async def test_chat_and_reset(self):
        session = (await self.client.post("/api/reset", json={})).json()
        with (
            patch.object(agent, "_create_cbt_llm", return_value=(object(), None)),
            patch.object(agent, "_invoke_structured_output", return_value=agent.AffectReply(
                reply="Hello!", affect="warm"
            )),
            patch.object(web.tts_service, "synthesize") as speak,
        ):
            result = (await self.client.post("/api/chat", json={**session, "message": "Hi"})).json()
            speak.assert_not_called()
        self.assertEqual(result["reply"], "Hello!")
        self.assertEqual(result["stage"], "assessment")
        self.assertEqual(result["affect"], "warm")
        self.assertEqual(result["session_id"], session["session_id"])
        self.assertIn("education_soft_ready=false", result["stage_decision_blockers"])
        new_session = (await self.client.post("/api/reset", json=session)).json()
        self.assertNotEqual(new_session["session_id"], session["session_id"])

    async def test_reject_empty_chat(self):
        response = await self.client.post("/api/chat", json={"message": "   "})
        self.assertEqual(response.status_code, 400)

    async def test_memory_is_opt_in(self):
        tree = PersonaTree()
        tree.case_formulation.narrative_profile = "Example only"
        state = dict(user_id="example", session_id="one", persona_tree=tree)
        with tempfile.TemporaryDirectory() as folder, patch.object(chat, "MEMORY_DIR", Path(folder)):
            chat._persist_long_memory(state)
            self.assertEqual(list(Path(folder).iterdir()), [])
            with patch.object(chat, "MEMORY_ENABLED", True):
                chat._persist_long_memory(state)
                self.assertEqual(chat._load_long_profile_summary("example"), "Example only")
            self.assertEqual(chat._load_long_profile_summary("example"), "")
