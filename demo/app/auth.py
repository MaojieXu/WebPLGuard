"""Google OpenID Connect login for the local browser demo."""

from html import escape
import json
from os import environ
from pathlib import Path
from secrets import token_urlsafe
from string import Template
from time import time
from urllib.parse import urlsplit

from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from httpx2 import HTTPError
from joserfc.errors import JoseError
from nlip_sdk import NLIPMessage
from starlette.middleware.sessions import SessionMiddleware


CALLBACK_PATH = "/auth/callback"
DEFAULT_REDIRECT_URI = f"http://localhost:8011{CALLBACK_PATH}"
GOOGLE_DISCOVERY = "https://accounts.google.com/.well-known/openid-configuration"
SESSION_SECONDS = 3600
BROWSER_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


def is_signed_in(request: Request) -> bool:
    return bool(request.session.get("google_sub")) and request.session.get("expires_at", 0) > time()


def install_demo_page(app: FastAPI, task: str, *, login_origin: str | None = None) -> None:
    template = Template(Path(__file__).with_name("demo.html").read_text(encoding="utf-8"))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo_page(request: Request):
        signed_in = login_origin is None or is_signed_in(request)
        message = json.dumps(NLIPMessage.text(task).to_dict()) if signed_in else ""
        return HTMLResponse(template.substitute(
            login_hidden="hidden" if signed_in else "",
            demo_hidden="" if signed_in else "hidden",
            login_url=escape(f"{login_origin}/auth/login", quote=True) if login_origin else "",
            task=escape(task) if signed_in else "",
            message=escape(message, quote=True),
        ), headers=BROWSER_HEADERS)


def install_google_login(app: FastAPI, task: str) -> None:
    client_id = environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET when GOOGLE_LOGIN=on")

    redirect_uri = environ.get("GOOGLE_REDIRECT_URI") or DEFAULT_REDIRECT_URI
    callback = urlsplit(redirect_uri)
    if (callback.scheme not in {"http", "https"} or not callback.hostname
            or callback.username is not None or callback.path != CALLBACK_PATH
            or callback.query or callback.fragment
            or (callback.scheme == "http" and callback.hostname not in {"localhost", "127.0.0.1", "::1"})):
        raise ValueError(f"GOOGLE_REDIRECT_URI must be an HTTPS or loopback HTTP URL ending in {CALLBACK_PATH}")
    origin = f"{callback.scheme}://{callback.netloc}"

    oauth = OAuth()
    google = oauth.register(
        "google",
        client_id=client_id,
        client_secret=client_secret,
        server_metadata_url=GOOGLE_DISCOVERY,
        client_kwargs={"scope": "openid email", "code_challenge_method": "S256"},
    )

    @app.middleware("http")
    async def require_nlip_session(request: Request, call_next):
        if request.url.path.rstrip("/") == "/nlip" or request.url.path.startswith("/demo/api/"):
            if not is_signed_in(request):
                return JSONResponse({"detail": "Sign in with Google first."}, status_code=401,
                                    headers=BROWSER_HEADERS)
            if request.headers.get("Origin", origin) != origin:
                return JSONResponse({"detail": "Send the task from the demo page."}, status_code=403,
                                    headers=BROWSER_HEADERS)
        return await call_next(request)

    # The session middleware wraps the check above so it can read request.session.
    app.add_middleware(
        SessionMiddleware,
        secret_key=environ.get("SESSION_SECRET") or token_urlsafe(32),
        session_cookie="webplguard_session",
        max_age=SESSION_SECONDS,
        same_site="lax",
        https_only=callback.scheme == "https",
    )

    install_demo_page(app, task, login_origin=origin)

    @app.get("/auth/login", include_in_schema=False)
    async def google_login(request: Request):
        # Use the registered origin so the session cookie also reaches the callback.
        if request.url.netloc != callback.netloc:
            return RedirectResponse(f"{origin}/auth/login", status_code=303, headers=BROWSER_HEADERS)
        try:
            response = await google.authorize_redirect(request, redirect_uri)
        except HTTPError:
            return JSONResponse({"detail": "Google sign-in is temporarily unavailable."}, status_code=502,
                                headers=BROWSER_HEADERS)
        response.headers.update(BROWSER_HEADERS)
        return response

    @app.get(CALLBACK_PATH, include_in_schema=False)
    async def google_callback(request: Request):
        try:
            token = await google.authorize_access_token(request, leeway=0)
        except (OAuthError, JoseError):
            return JSONResponse({"detail": "Google sign-in could not be verified. Restart at the demo page."},
                                status_code=400, headers=BROWSER_HEADERS)
        except HTTPError:
            return JSONResponse({"detail": "Google sign-in is temporarily unavailable."}, status_code=502,
                                headers=BROWSER_HEADERS)
        subject = token.get("userinfo", {}).get("sub")
        if not isinstance(subject, str) or not subject:
            return JSONResponse({"detail": "Google did not return a verified identity."}, status_code=400,
                                headers=BROWSER_HEADERS)
        request.session.clear()
        request.session.update(google_sub=subject, expires_at=int(time()) + SESSION_SECONDS)
        return RedirectResponse("/", status_code=303, headers=BROWSER_HEADERS)
