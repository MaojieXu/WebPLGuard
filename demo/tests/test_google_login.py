"""Exercise Google OIDC and NLIP together using a local signing key and HTTP stub."""

from base64 import urlsafe_b64encode
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

from authlib.integrations.starlette_client import OAuth
from fastapi.testclient import TestClient
import httpx2
from joserfc import jwt
from joserfc.jwk import RSAKey
from nlip_sdk import NLIPMessage

from demo.app.agent import DatasetAgent, main
from demo.app.auth import DEFAULT_REDIRECT_URI, GOOGLE_DISCOVERY, SESSION_SECONDS, install_google_login
from demo.app.config import DEFAULT_CONFIG, read_config
from demo.app.demo import install_demo_routes


ORIGIN = "http://localhost:8011"
ISSUER = "https://accounts.google.com"
CLIENT_ID = "example.apps.googleusercontent.com"
ACCESS_TOKEN = "provider-access-token"
CLIENT_SECRET = "local-test-only"


class GoogleLoginTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {
            "GOOGLE_CLIENT_ID": CLIENT_ID,
            "GOOGLE_CLIENT_SECRET": CLIENT_SECRET,
            "GOOGLE_REDIRECT_URI": DEFAULT_REDIRECT_URI,
            "SESSION_SECRET": "local-session-key-used-only-in-tests",
        }))
        directory = self.enterContext(TemporaryDirectory())
        config = read_config(DEFAULT_CONFIG)
        config["application"].update(filter_enabled=False, output_dir=Path(directory))
        self.target = Mock(provider="local", model="test", generate=AsyncMock(return_value="9 AM"), close=AsyncMock())
        self.agent = DatasetAgent(config, target_factory=lambda _: self.target)
        self.key = RSAKey.generate_key(2048, {"kid": "local-signing-key"}, private=True)
        self.claim_overrides = {}
        self.token_calls = []
        transport = httpx2.MockTransport(self.provider_response)
        register = OAuth.register

        def register_provider(oauth, name, **kwargs):
            kwargs["client_kwargs"]["transport"] = transport
            return register(oauth, name, **kwargs)

        app = self.agent.create_nlip_app()
        with patch.object(OAuth, "register", register_provider):
            install_google_login(app, self.agent.sample["benign_task"])
        install_demo_routes(app, self.agent)
        self.client = self.enterContext(TestClient(app, base_url=ORIGIN, follow_redirects=False))
        self.message = NLIPMessage.text(self.agent.sample["benign_task"]).to_dict()

    def provider_response(self, request):
        if str(request.url) == GOOGLE_DISCOVERY:
            return httpx2.Response(200, json={
                "issuer": ISSUER,
                "authorization_endpoint": f"{ISSUER}/authorize",
                "token_endpoint": f"{ISSUER}/token",
                "jwks_uri": f"{ISSUER}/jwks",
                "id_token_signing_alg_values_supported": ["RS256"],
            })
        if str(request.url) == f"{ISSUER}/jwks":
            return httpx2.Response(200, json={"keys": [self.key.as_dict()]})
        self.assertEqual(str(request.url), f"{ISSUER}/token")
        self.token_calls.append(parse_qs(request.content.decode()))
        now = int(time())
        claims = {"iss": ISSUER, "aud": CLIENT_ID, "sub": "google-account-id",
                  "iat": now, "exp": now + 600, "nonce": self.nonce,
                  "email": "demo@example.com", "email_verified": True} | self.claim_overrides
        token = jwt.encode({"alg": "RS256", "kid": "local-signing-key"}, claims, self.key)
        return httpx2.Response(200, json={"id_token": token, "access_token": ACCESS_TOKEN, "token_type": "Bearer"})

    def start_login(self):
        response = self.client.get("/auth/login")
        self.assertEqual(response.status_code, 302)
        location = urlsplit(response.headers["Location"])
        self.assertEqual(location.netloc, "accounts.google.com")
        params = parse_qs(location.query)
        self.assertEqual(params["scope"], ["openid email"])
        self.assertEqual(params["redirect_uri"], [DEFAULT_REDIRECT_URI])
        self.assertEqual(params["code_challenge_method"], ["S256"])
        self.nonce = params["nonce"][0]
        return params["state"][0], params["code_challenge"][0]

    def test_sign_in_then_send_browser_nlip_message(self):
        self.assertIn("Sign in with Google", self.client.get("/").text)
        self.assertEqual(self.client.post("/nlip", json=self.message).status_code, 401)
        self.target.generate.assert_not_awaited()

        state, challenge = self.start_login()
        response = self.client.get("/auth/callback", params={"code": "fixture", "state": state})
        self.assertEqual((response.status_code, response.headers["Location"]), (303, "/"))
        self.assertIn("httponly", response.headers["set-cookie"].lower())
        self.assertIn("samesite=lax", response.headers["set-cookie"].lower())
        verifier = self.token_calls[0]["code_verifier"][0]
        self.assertEqual(urlsafe_b64encode(sha256(verifier.encode()).digest()).decode().rstrip("="), challenge)

        page = self.client.get("/")
        value = re.search(r'data-message="([^"]+)"', page.text).group(1)
        message = json.loads(unescape(value))
        self.assertEqual(message, self.message)
        reply = self.client.post("/nlip", json=message, headers={"Origin": ORIGIN})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(NLIPMessage.model_validate(reply.json()).extract_text(), "9 AM")
        self.target.generate.assert_awaited_once()
        output, = self.agent.settings["output_dir"].glob("*.json")
        audit = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(audit["answer"], "9 AM")
        self.assertNotIn(ACCESS_TOKEN, json.dumps(audit))
        self.assertNotIn("demo@example.com", page.text)
        self.assertNotIn("demo@example.com", json.dumps(audit))

        self.assertEqual(self.client.post("/nlip", json=message, headers={"Origin": "http://localhost:9999"}).status_code, 403)
        with patch("demo.app.auth.time", return_value=time() + SESSION_SECONDS + 1):
            self.assertEqual(self.client.post("/nlip", json=message).status_code, 401)
        self.target.generate.assert_awaited_once()

    def test_callback_rejects_unknown_state_and_invalid_signed_claims(self):
        state, _ = self.start_login()
        response = self.client.get("/auth/callback", params={"code": "fixture", "state": state + "-different"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.token_calls, [])

        for claims in ({"nonce": "unrelated"}, {"aud": "another-client"}, {"exp": int(time()) - 600}):
            with self.subTest(claims=claims):
                self.claim_overrides = claims
                state, _ = self.start_login()
                response = self.client.get("/auth/callback", params={"code": "fixture", "state": state})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(self.client.post("/nlip", json=self.message).status_code, 401)
        self.target.generate.assert_not_awaited()

    def test_signed_in_comparison_forwards_session_to_nlip_endpoint(self):
        state, _ = self.start_login()
        self.assertEqual(self.client.get("/auth/callback", params={"code": "fixture", "state": state}).status_code, 303)
        self.agent.detector = Mock()
        self.agent.detector.filter.return_value = {"cleaned_markdown": "safe", "removed_lines": [], "window_count": 1}
        response = self.client.post("/demo/api/compare", json={"sample_id": "cedar-hours", "webpage": "clean"},
                                    headers={"Origin": ORIGIN})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["off"]["answer"], "9 AM")
        self.assertEqual(response.json()["on"]["answer"], "9 AM")
        self.assertEqual(self.target.generate.await_count, 2)


class GoogleLoginStartupTests(unittest.TestCase):
    def start(self, env_file, directory):
        config = read_config(DEFAULT_CONFIG)
        config["application"].update(filter_enabled=False, output_dir=directory / "audit")
        with patch.object(sys, "argv", ["webplguard-agent", "--env-file", str(env_file)]), \
                patch("demo.app.agent.read_config", return_value=config), \
                patch("uvicorn.run") as run:
            main()
        return run.call_args

    def test_disabled_and_default_modes_serve_demo_without_credentials(self):
        for value in ("", "GOOGLE_LOGIN=off\n"):
            with self.subTest(value=value), TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
                directory = Path(tmp)
                env_file = directory / ".env"
                env_file.write_text(value, encoding="utf-8")
                call = self.start(env_file, directory)
                self.assertTrue(call.kwargs["access_log"])
                app = call.args[0]
                target = Mock(provider="local", model="test", generate=AsyncMock(return_value="9 AM"))

                async def startup(agent):
                    agent.target = target

                with patch.object(DatasetAgent, "startup", startup), \
                        patch.object(DatasetAgent, "shutdown", AsyncMock()), TestClient(app) as client:
                    page = client.get("/")
                    self.assertEqual(page.status_code, 200)
                    self.assertIn('id="run"', page.text)
                    message = json.loads(unescape(re.search(r'data-message="([^"]+)"', page.text).group(1)))
                    self.assertEqual(client.post("/nlip", json=message).status_code, 200)
                    target.generate.assert_awaited_once()

    def test_enabled_mode_reads_dotenv_and_protects_nlip(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            directory = Path(tmp)
            env_file = directory / ".env"
            env_file.write_text("GOOGLE_LOGIN=on\nGOOGLE_CLIENT_ID=fixture\nGOOGLE_CLIENT_SECRET=fixture\n",
                                encoding="utf-8")
            call = self.start(env_file, directory)
            self.assertFalse(call.kwargs["access_log"])
            with patch.object(DatasetAgent, "startup", AsyncMock()), \
                    patch.object(DatasetAgent, "shutdown", AsyncMock()), TestClient(call.args[0]) as client:
                self.assertIn("Sign in with Google", client.get("/").text)
                self.assertEqual(client.post("/nlip", json=NLIPMessage.text("task").to_dict()).status_code, 401)

    def test_invalid_or_incomplete_settings_fail_before_serving(self):
        for value in ("GOOGLE_LOGIN=on\n", "GOOGLE_LOGIN=invalid\n"):
            with self.subTest(value=value), TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
                directory = Path(tmp)
                env_file = directory / ".env"
                env_file.write_text(value, encoding="utf-8")
                with self.assertRaises(SystemExit) as error:
                    self.start(env_file, directory)
                self.assertEqual(error.exception.code, 2)

