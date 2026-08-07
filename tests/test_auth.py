"""
test_auth.py -- Authentication providers, the require_auth decorator,
                and the credential endpoints.
====================================================================

The security-critical property this file exists to protect:

    Unauthenticated access must be impossible unless the operator has
    explicitly asked for it AND the platform is in a mode that cannot
    place real orders.

If you change provider selection, these tests should fail first.

Also covers:
  * local provider signup/login/verify round-trip
  * resistance to user enumeration (same response for unknown user
    and wrong password)
  * rate limiting on credential endpoints
"""

import pytest
from flask import Flask, jsonify, request

from core.webapp.auth import (
    AuthError,
    NoAuthProvider,
    get_provider,
    require_auth,
    reset_provider,
)
from core.webapp.auth.local import LocalAuthProvider

_STRONG_SECRET = "test-secret-key-that-is-long-enough-to-pass-validation"
_STRONG_PASSWORD = "correct-horse-battery-staple"


@pytest.fixture(autouse=True)
def _clean_provider():
    """Provider selection is process-wide and cached; reset around each test."""
    reset_provider()
    yield
    reset_provider()


@pytest.fixture
def app():
    app = Flask(__name__)

    @app.route("/protected")
    @require_auth
    def protected():
        return jsonify({"user": getattr(request, "user", None)}), 200

    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def local_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
    return LocalAuthProvider(
        secret_key=_STRONG_SECRET, db_path=str(tmp_path / "auth.db")
    )


# ═════════════════════════════════════════════════════════════════
# Provider selection — the security gate
# ═════════════════════════════════════════════════════════════════

class TestProviderSelection:

    def test_defaults_to_local(self, monkeypatch):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.delenv("DEMO_AUTH_BYPASS", raising=False)
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local"

    def test_no_auth_requires_explicit_safe_trading_mode(self, monkeypatch):
        """AUTH_PROVIDER=none with TRADING_MODE unset must NOT disable auth."""
        monkeypatch.setenv("AUTH_PROVIDER", "none")
        monkeypatch.delenv("TRADING_MODE", raising=False)
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local"

    @pytest.mark.parametrize("mode", ["paper", "backtest", "PAPER", "Paper"])
    def test_no_auth_allowed_in_safe_modes(self, monkeypatch, mode):
        monkeypatch.setenv("AUTH_PROVIDER", "none")
        monkeypatch.setenv("TRADING_MODE", mode)
        assert get_provider().name == "none"

    def test_no_auth_refused_in_live_mode(self, monkeypatch):
        """The invariant: no-auth can never front a live-money deployment."""
        monkeypatch.setenv("AUTH_PROVIDER", "none")
        monkeypatch.setenv("TRADING_MODE", "live")
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local"

    def test_demo_bypass_alias_still_works(self, monkeypatch):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.setenv("DEMO_AUTH_BYPASS", "1")
        monkeypatch.setenv("TRADING_MODE", "paper")
        assert get_provider().name == "none"

    def test_demo_bypass_alone_does_not_disable_auth(self, monkeypatch):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.setenv("DEMO_AUTH_BYPASS", "1")
        monkeypatch.delenv("TRADING_MODE", raising=False)
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local"

    def test_demo_bypass_in_live_mode_does_not_disable_auth(self, monkeypatch):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.setenv("DEMO_AUTH_BYPASS", "1")
        monkeypatch.setenv("TRADING_MODE", "live")
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local"

    @pytest.mark.parametrize("val", ["true", "yes", "on", "0", "", " "])
    def test_only_literal_one_enables_the_alias(self, monkeypatch, val):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.setenv("TRADING_MODE", "paper")
        monkeypatch.setenv("DEMO_AUTH_BYPASS", val)
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert get_provider().name == "local", (
            f"auth incorrectly disabled for DEMO_AUTH_BYPASS={val!r}"
        )

    def test_unknown_provider_raises(self, monkeypatch):
        monkeypatch.setenv("AUTH_PROVIDER", "definitely-not-a-provider")
        with pytest.raises(RuntimeError, match="Unknown AUTH_PROVIDER"):
            get_provider()

    def test_no_auth_provider_direct_construction_refuses_live(self, monkeypatch):
        monkeypatch.setenv("TRADING_MODE", "live")
        with pytest.raises(RuntimeError, match="Refusing to disable authentication"):
            NoAuthProvider()


# ═════════════════════════════════════════════════════════════════
# require_auth — end to end
# ═════════════════════════════════════════════════════════════════

class TestRequireAuth:

    def test_rejects_without_token_by_default(self, client, monkeypatch):
        monkeypatch.delenv("AUTH_PROVIDER", raising=False)
        monkeypatch.delenv("DEMO_AUTH_BYPASS", raising=False)
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert client.get("/protected").status_code == 401

    def test_rejects_malformed_header(self, client, monkeypatch):
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        resp = client.get("/protected", headers={"Authorization": "Basic abc"})
        assert resp.status_code == 401

    def test_rejects_garbage_token(self, client, monkeypatch):
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        resp = client.get("/protected", headers={"Authorization": "Bearer nope"})
        assert resp.status_code == 401

    def test_allows_when_auth_disabled(self, client, monkeypatch):
        monkeypatch.setenv("AUTH_PROVIDER", "none")
        monkeypatch.setenv("TRADING_MODE", "paper")
        resp = client.get("/protected")
        assert resp.status_code == 200
        user = resp.get_json()["user"]
        assert user["email"] == "demo@local"
        assert user["user_id"] == "demo-user"

    def test_rejects_in_live_mode_even_with_demo_flag(self, client, monkeypatch):
        monkeypatch.setenv("DEMO_AUTH_BYPASS", "1")
        monkeypatch.setenv("TRADING_MODE", "live")
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        assert client.get("/protected").status_code == 401

    def test_accepts_a_valid_local_token(self, client, monkeypatch, tmp_path):
        monkeypatch.setenv("AUTH_PROVIDER", "local")
        monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path))

        provider = get_provider()
        provider.signup("alice", _STRONG_PASSWORD, "alice@example.com", "Alice")
        tokens = provider.login("alice", _STRONG_PASSWORD)

        resp = client.get(
            "/protected",
            headers={"Authorization": f"Bearer {tokens.access_token}"},
        )
        assert resp.status_code == 200
        assert resp.get_json()["user"]["email"] == "alice@example.com"


# ═════════════════════════════════════════════════════════════════
# Local provider
# ═════════════════════════════════════════════════════════════════

class TestLocalProvider:

    def test_signup_then_login_round_trip(self, local_provider):
        result = local_provider.signup(
            "bob", _STRONG_PASSWORD, "bob@example.com", "Bob"
        )
        assert result["userSub"]

        tokens = local_provider.login("bob", _STRONG_PASSWORD)
        user = local_provider.verify(tokens.id_token)
        assert user.email == "bob@example.com"
        assert user.username == "bob"
        assert user.user_id == result["userSub"]

    def test_login_by_email_also_works(self, local_provider):
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        tokens = local_provider.login("bob@example.com", _STRONG_PASSWORD)
        assert local_provider.verify(tokens.access_token).username == "bob"

    def test_wrong_password_rejected(self, local_provider):
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        with pytest.raises(AuthError) as exc:
            local_provider.login("bob", "wrong-password-entirely")
        assert exc.value.status == 401

    def test_unknown_user_and_wrong_password_are_indistinguishable(self, local_provider):
        """No user-enumeration oracle on the login endpoint."""
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")

        with pytest.raises(AuthError) as wrong_pw:
            local_provider.login("bob", "wrong-password-entirely")
        with pytest.raises(AuthError) as no_user:
            local_provider.login("ghost", "wrong-password-entirely")

        assert wrong_pw.value.message == no_user.value.message
        assert wrong_pw.value.status == no_user.value.status

    def test_duplicate_signup_does_not_confirm_which_field_collided(self, local_provider):
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")

        with pytest.raises(AuthError) as same_user:
            local_provider.signup("bob", _STRONG_PASSWORD, "other@example.com", "B")
        with pytest.raises(AuthError) as same_email:
            local_provider.signup("other", _STRONG_PASSWORD, "bob@example.com", "B")

        assert same_user.value.message == same_email.value.message
        assert same_user.value.status == 409

    def test_short_password_rejected(self, local_provider):
        with pytest.raises(AuthError) as exc:
            local_provider.signup("bob", "short", "bob@example.com", "Bob")
        assert exc.value.status == 400
        assert exc.value.code == "weak_password"

    def test_password_is_not_stored_in_plaintext(self, local_provider):
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        with local_provider._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username='bob'").fetchone()
        assert _STRONG_PASSWORD.encode() not in bytes(row["password_hash"])
        assert row["salt"]

    def test_same_password_yields_different_hashes(self, local_provider):
        """Per-user salt: identical passwords must not collide."""
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        local_provider.signup("carol", _STRONG_PASSWORD, "carol@example.com", "Carol")
        with local_provider._connect() as conn:
            rows = conn.execute("SELECT password_hash FROM users").fetchall()
        assert bytes(rows[0]["password_hash"]) != bytes(rows[1]["password_hash"])

    def test_token_signed_with_another_key_is_rejected(self, local_provider, tmp_path):
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        tokens = local_provider.login("bob", _STRONG_PASSWORD)

        impostor = LocalAuthProvider(
            secret_key="a-completely-different-secret-key-value-here",
            db_path=str(tmp_path / "auth.db"),
        )
        with pytest.raises(AuthError):
            impostor.verify(tokens.id_token)

    def test_refuses_to_sign_without_secret_key(self, tmp_path):
        provider = LocalAuthProvider(
            secret_key="change-me-in-production", db_path=str(tmp_path / "a.db")
        )
        provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        with pytest.raises(AuthError) as exc:
            provider.login("bob", _STRONG_PASSWORD)
        assert exc.value.status == 500

    def test_health_reports_user_count(self, local_provider):
        assert local_provider.health()["users"] == 0
        local_provider.signup("bob", _STRONG_PASSWORD, "bob@example.com", "Bob")
        assert local_provider.health()["users"] == 1

    def test_password_reset_is_not_supported(self, local_provider):
        with pytest.raises(AuthError) as exc:
            local_provider.forgot_password("bob")
        assert exc.value.code == "not_supported"


# ═════════════════════════════════════════════════════════════════
# Credential endpoints
# ═════════════════════════════════════════════════════════════════

@pytest.fixture
def api_client(monkeypatch, tmp_path):
    from core.webapp.api.auth import auth_bp, reset_rate_limits

    monkeypatch.setenv("AUTH_PROVIDER", "local")
    monkeypatch.setenv("SECRET_KEY", _STRONG_SECRET)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
    reset_rate_limits()

    app = Flask(__name__)
    app.register_blueprint(auth_bp, url_prefix="/api")
    return app.test_client()


class TestAuthEndpoints:

    def test_config_advertises_provider_capabilities(self, api_client):
        resp = api_client.get("/api/auth/config")
        assert resp.status_code == 200
        data = resp.get_json()["data"]
        assert data["provider"] == "local"
        assert data["supports_signup"] is True
        assert data["requires_email_confirmation"] is False

    def test_signup_then_login(self, api_client):
        resp = api_client.post("/api/auth/signup", json={
            "username": "dave", "password": _STRONG_PASSWORD,
            "email": "dave@example.com", "name": "Dave",
        })
        assert resp.status_code == 201

        resp = api_client.post("/api/auth/login", json={
            "username": "dave", "password": _STRONG_PASSWORD,
        })
        assert resp.status_code == 200
        assert resp.get_json()["data"]["tokens"]["accessToken"]

    def test_legacy_proxy_paths_still_route(self, api_client):
        resp = api_client.post("/api/proxy/signup", json={
            "username": "eve", "password": _STRONG_PASSWORD,
            "email": "eve@example.com", "name": "Eve",
        })
        assert resp.status_code == 201

    def test_missing_body_is_400(self, api_client):
        assert api_client.post("/api/auth/login").status_code == 400

    def test_missing_fields_is_400(self, api_client):
        resp = api_client.post("/api/auth/login", json={"username": "x"})
        assert resp.status_code == 400

    def test_forgot_password_does_not_reveal_account_existence(self, api_client):
        """Local provider has no reset flow, but must not leak either way."""
        resp = api_client.post("/api/auth/forgot-password",
                               json={"username": "nobody@example.com"})
        assert resp.status_code in (200, 501)

    def test_login_is_rate_limited(self, api_client):
        payload = {"username": "ghost", "password": "wrong-password-here"}
        statuses = [
            api_client.post("/api/auth/login", json=payload).status_code
            for _ in range(15)
        ]
        assert 429 in statuses, "login endpoint is not rate limited"
        assert statuses.count(429) >= 4

    def test_signup_is_rate_limited(self, api_client):
        statuses = []
        for i in range(15):
            statuses.append(api_client.post("/api/auth/signup", json={
                "username": f"u{i}", "password": _STRONG_PASSWORD,
                "email": f"u{i}@example.com", "name": "U",
            }).status_code)
        assert 429 in statuses, "signup endpoint is not rate limited"
