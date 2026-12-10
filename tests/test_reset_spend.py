"""Tests for `cswap reset`: spend one limit reset. Mocks only: a real call
spends a reset and cannot be undone."""

from __future__ import annotations

import json
import re
import sys
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from claude_swap import cli, oauth
from claude_swap.exceptions import AccountNotFoundError
from claude_swap.usage_store import FetchRecord

ORG = "11111111-2222-3333-4444-555555555555"
RESET_URL = f"https://api.anthropic.com/api/organizations/{ORG}/reset_rate_limits"
OK_BODY = {"result": "ok", "reason": None, "resets_left": 0,
           "cleared": ["five_hour", "seven_day"], "weekly_resets_at": "2026-12-15T04:00:00+00:00"}


def _response(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(body).encode()
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(RESET_URL, code, "x", {}, None)


def _grant(gid="full-reset-2611", left=1, usable=True) -> dict:
    return {"id": gid, "resets_left": left, "resets_total": 1, "usable_now": usable,
            "type": "full", "clears": ["five_hour", "seven_day"]}


class TestRequestUsageDataKeepsResetsToken:
    def test_resets_read_keeps_the_token_it_used(self, monkeypatch):
        monkeypatch.setattr(oauth, "WANT_RESETS", True)
        monkeypatch.setattr(oauth, "LAST_RESETS_TOKEN", None)
        with patch("claude_swap.oauth.urllib.request.urlopen", return_value=_response({})):
            oauth.request_usage_data("tok-1")
        assert oauth.LAST_RESETS_TOKEN == "tok-1"

    def test_normal_read_keeps_nothing(self, monkeypatch):
        monkeypatch.setattr(oauth, "WANT_RESETS", False)
        monkeypatch.setattr(oauth, "LAST_RESETS_TOKEN", None)
        with patch("claude_swap.oauth.urllib.request.urlopen", return_value=_response({})):
            oauth.request_usage_data("tok-1")
        assert oauth.LAST_RESETS_TOKEN is None

    def test_failed_read_keeps_nothing(self, monkeypatch):
        monkeypatch.setattr(oauth, "WANT_RESETS", True)
        monkeypatch.setattr(oauth, "LAST_RESETS_TOKEN", None)
        with patch("claude_swap.oauth.urllib.request.urlopen", side_effect=_http_error(401)), \
             pytest.raises(urllib.error.HTTPError):
            oauth.request_usage_data("tok-1")
        assert oauth.LAST_RESETS_TOKEN is None


class TestPostLimitReset:
    def test_posts_url_body_and_cli_headers(self):
        with patch("claude_swap.oauth.urllib.request.urlopen",
                   return_value=_response(OK_BODY)) as urlopen:
            err, body = oauth.post_limit_reset("tok", ORG, "full-reset-2611", "rid1")
        assert (err, body) == (None, OK_BODY)
        assert urlopen.call_count == 1
        req = urlopen.call_args[0][0]
        assert urlopen.call_args.kwargs["timeout"] == 25
        assert req.get_method() == "POST"
        assert req.full_url == RESET_URL
        assert json.loads(req.data) == {
            "program": "cedar_ember", "grant_id": "full-reset-2611", "request_id": "rid1"}
        assert req.get_header("Authorization") == "Bearer tok"
        assert req.get_header("Anthropic-beta") == oauth.OAUTH_BETA_HEADER
        assert req.get_header("Content-type") == "application/json"
        assert req.get_header("User-agent") == "claude-cli/2.1.332 (external, cli)"
        assert req.get_header("X-app") == "cli"

    @pytest.mark.parametrize("code,kind", [(429, "http-429"), (401, "auth_error"),
                                           (403, "auth_error"), (500, "http-500")])
    def test_http_errors_map_to_kinds_without_retry(self, code, kind):
        with patch("claude_swap.oauth.urllib.request.urlopen",
                   side_effect=_http_error(code)) as urlopen:
            assert oauth.post_limit_reset("tok", ORG, "g", "r") == (kind, None)
        assert urlopen.call_count == 1

    def test_timeout_maps_to_timeout(self):
        with patch("claude_swap.oauth.urllib.request.urlopen", side_effect=TimeoutError()):
            assert oauth.post_limit_reset("tok", ORG, "g", "r") == ("timeout", None)

    def test_non_object_answer_is_bad_response(self):
        with patch("claude_swap.oauth.urllib.request.urlopen", return_value=_response([1])):
            assert oauth.post_limit_reset("tok", ORG, "g", "r") == ("bad-response", None)


@pytest.fixture
def switcher(monkeypatch):
    monkeypatch.setattr(oauth, "WANT_RESETS", False)
    monkeypatch.setattr(oauth, "LAST_RESETS_TOKEN", None)
    sw = MagicMock()
    sw.resolve_account.return_value = ("3", "x@example.com", ORG)
    sw._build_accounts_info.return_value = [
        (1, "a@example.com", "", "other-org", False, "{}", ""),
        (3, "x@example.com", "", ORG, True, "{}", ""),
    ]
    sw.grants = [_grant()]
    sw.fetched = []

    def fetch(infos):
        sw.fetched.append((oauth.WANT_RESETS, [i[0] for i in infos]))
        oauth.LAST_RESETS_TOKEN = "live-tok"
        return {"3": FetchRecord(usage=oauth.build_usage_result({"cedar_ember": {
            "eligible": True, "ineligible_reason": None, "grants": sw.grants}}))}

    sw._run_usage_fetches.side_effect = fetch
    with patch("claude_swap.cli.ClaudeAccountSwitcher", return_value=sw), \
         patch("claude_swap.cli._guard_root"):
        yield sw


def _run(argv: list[str]) -> int:
    with patch.object(sys, "argv", ["cswap", *argv]), pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def _post(body=OK_BODY, **kw):
    return patch("claude_swap.oauth.urllib.request.urlopen", return_value=_response(body), **kw)


class TestResetCommand:
    def test_good_call_posts_once_and_prints_contract(self, switcher, capsys):
        with _post() as urlopen:
            code = _run(["reset", "3", "full-reset-2611", "--json"])
        assert code == 0
        assert switcher.fetched == [(True, [3])]
        assert urlopen.call_count == 1
        req = urlopen.call_args[0][0]
        assert req.full_url == RESET_URL
        assert req.get_header("Authorization") == "Bearer live-tok"
        body = json.loads(req.data)
        assert body["grant_id"] == "full-reset-2611"
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", body["request_id"])
        assert json.loads(capsys.readouterr().out) == {
            "schemaVersion": 1, "account": 3, "grantId": "full-reset-2611", "error": None,
            "result": "ok", "reason": None, "resetsLeft": 0,
            "cleared": ["five_hour", "seven_day"],
            "weeklyResetsAt": "2026-12-15T04:00:00+00:00"}

    def test_each_run_has_its_own_request_id(self, switcher):
        ids = []
        for _ in range(2):
            with _post() as urlopen:
                _run(["reset", "3", "full-reset-2611", "--json"])
            ids.append(json.loads(urlopen.call_args[0][0].data)["request_id"])
        assert ids[0] != ids[1]

    @pytest.mark.parametrize("grants", [
        [_grant("other-grant")],          # missing
        [_grant(left=0)],                 # used
        [_grant(usable=False)],           # not usable now
    ], ids=["missing", "used", "not-usable"])
    def test_guard_refuses_without_post(self, switcher, capsys, grants):
        switcher.grants = grants
        with _post() as urlopen:
            code = _run(["reset", "3", "full-reset-2611", "--json"])
        assert code == 1
        urlopen.assert_not_called()
        out = json.loads(capsys.readouterr().out)
        assert (out["error"], out["result"]) == ("not-offered", None)

    def test_failed_guard_read_refuses_with_its_kind(self, switcher, capsys):
        switcher._run_usage_fetches.side_effect = lambda infos: {
            "3": FetchRecord(error="http-429")}
        with _post() as urlopen:
            code = _run(["reset", "3", "full-reset-2611", "--json"])
        assert code == 1
        urlopen.assert_not_called()
        assert json.loads(capsys.readouterr().out)["error"] == "http-429"

    def test_429_on_post_is_http_429(self, switcher, capsys):
        with patch("claude_swap.oauth.urllib.request.urlopen",
                   side_effect=_http_error(429)) as urlopen:
            code = _run(["reset", "3", "full-reset-2611", "--json"])
        assert code == 1
        assert urlopen.call_count == 1
        out = json.loads(capsys.readouterr().out)
        assert (out["error"], out["result"], out["account"]) == ("http-429", None, 3)

    @pytest.mark.parametrize("gid", ["Full-Reset", "a" * 41, "bad id", "x/../y", ""])
    def test_bad_grant_id_refused_before_any_network(self, switcher, capsys, gid):
        with _post() as urlopen:
            code = _run(["reset", "3", gid, "--json"])
        assert code == 2
        urlopen.assert_not_called()
        switcher._run_usage_fetches.assert_not_called()
        assert json.loads(capsys.readouterr().out)["error"] == "bad-grant-id"

    def test_unknown_account(self, switcher, capsys):
        switcher.resolve_account.side_effect = AccountNotFoundError("nope")
        with _post() as urlopen:
            code = _run(["reset", "9", "full-reset-2611", "--json"])
        assert code == 1
        urlopen.assert_not_called()
        out = json.loads(capsys.readouterr().out)
        assert (out["error"], out["account"]) == ("unknown-account", None)

    def test_text_mode_prints_one_line(self, switcher, capsys):
        with _post():
            assert _run(["reset", "3", "full-reset-2611"]) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 1
        assert "#3" in lines[0] and "full-reset-2611" in lines[0] and "ok" in lines[0]

    def test_text_mode_refusal_line(self, switcher, capsys):
        switcher.grants = []
        with _post():
            assert _run(["reset", "3", "full-reset-2611"]) == 1
        assert "not-offered" in capsys.readouterr().out

    def test_missing_arguments_exit_2(self, switcher):
        assert _run(["reset", "3"]) == 2
