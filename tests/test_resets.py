"""Tests for `cswap resets`: the limit-reset offers (``cedar_ember``)."""

from __future__ import annotations

import json
import re
import sys
from unittest.mock import MagicMock, patch

import pytest

from claude_swap import cli, oauth
from claude_swap.usage_store import FetchRecord

FULL_GRANT = {
    "id": "full-reset-2611", "label": "One full limit reset (November 2026)",
    "resets_total": 1, "resets_left": 0,
    "starts_at": "2026-11-10T21:30:00+00:00", "ends_at": "2026-12-10T22:00:00+00:00",
    "clears": ["five_hour", "seven_day", "seven_day_overage_included"], "paused": False,
    "usable_now": False, "use_requires_limit": False, "percent_used": {"five_hour": 18},
    "blocking": [], "arm": None, "type": "full", "unavailable_reason": "unavailable",
    "gives_back_weekly": False,
}
FABLE_GRANT = {
    "id": "launch-2610-fable", "label": "New model launch: one Fable reset",
    "resets_total": 1, "resets_left": 1, "ends_at": "2027-03-09T07:59:00+00:00",
    "clears": ["five_hour", "seven_day_overage_included"], "usable_now": True,
    "type": "full", "unavailable_reason": None, "gives_back_weekly": True,
}


def _response(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(body).encode()
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


class TestBuildUsageResultResets:
    def test_cedar_ember_becomes_compact_resets(self):
        data = {"cedar_ember": {
            "eligible": True, "ineligible_reason": None, "at_limit": False,
            "grants": [FULL_GRANT, FABLE_GRANT], "next_grant_id": "launch-2610-fable",
        }}
        result = oauth.build_usage_result(data)
        assert result["resets"] == {
            "eligible": True,
            "ineligibleReason": None,
            "grants": [
                {"id": "full-reset-2611", "label": "One full limit reset (November 2026)",
                 "type": "full", "left": 0, "total": 1, "endsAt": "2026-12-10T22:00:00+00:00",
                 "usableNow": False,
                 "clears": ["five_hour", "seven_day", "seven_day_overage_included"],
                 "givesBackWeekly": False},
                {"id": "launch-2610-fable", "label": "New model launch: one Fable reset",
                 "type": "full", "left": 1, "total": 1, "endsAt": "2027-03-09T07:59:00+00:00",
                 "usableNow": True, "clears": ["five_hour", "seven_day_overage_included"],
                 "givesBackWeekly": True},
            ],
        }

    def test_malformed_grants_are_skipped(self):
        data = {"cedar_ember": {
            "eligible": True, "ineligible_reason": None,
            "grants": ["junk", None, {"label": "no id"}, FABLE_GRANT],
        }}
        grants = oauth.build_usage_result(data)["resets"]["grants"]
        assert [g["id"] for g in grants] == ["launch-2610-fable"]

    def test_grants_not_a_list_gives_no_grants(self):
        data = {"cedar_ember": {"eligible": False, "ineligible_reason": "tenure", "grants": None}}
        assert oauth.build_usage_result(data)["resets"] == {
            "eligible": False, "ineligibleReason": "tenure", "grants": [],
        }

    def test_no_cedar_ember_means_no_resets_key(self):
        data = {"five_hour": {"utilization": 10.0}}
        assert "resets" not in oauth.build_usage_result(data)

    def test_cedar_ember_not_a_dict_is_ignored(self):
        data = {"five_hour": {"utilization": 10.0}, "cedar_ember": "nope"}
        assert "resets" not in oauth.build_usage_result(data)


class TestRequestUsageDataResetsMode:
    def _request(self, monkeypatch, want_resets: bool):
        monkeypatch.setattr(oauth, "WANT_RESETS", want_resets)
        with patch("claude_swap.oauth.urllib.request.urlopen",
                   return_value=_response({})) as urlopen:
            oauth.request_usage_data("tok")
        return urlopen.call_args[0][0]

    def test_resets_mode_sends_query_and_cli_identity(self, monkeypatch):
        req = self._request(monkeypatch, True)
        assert req.full_url == (
            "https://api.anthropic.com/api/oauth/usage?cedar_ember=1&skip_spend=1"
        )
        assert req.get_header("User-agent") == "claude-cli/2.1.332 (external, cli)"
        assert req.get_header("X-app") == "cli"
        assert req.get_header("Authorization") == "Bearer tok"
        assert req.get_header("Anthropic-beta") == oauth.OAUTH_BETA_HEADER
        assert req.get_header("Content-type") == "application/json"

    def test_normal_mode_is_unchanged(self, monkeypatch):
        req = self._request(monkeypatch, False)
        assert req.full_url == "https://api.anthropic.com/api/oauth/usage"
        assert req.get_header("User-agent") == "claude-swap/1.0"
        assert req.get_header("X-app") is None

    def test_flag_is_off_by_default(self):
        assert oauth.WANT_RESETS is False


def _info(num: int, email: str) -> tuple:
    return (num, email, "", "", False, "{}", "")


@pytest.fixture
def fake_switcher(monkeypatch):
    monkeypatch.setattr(oauth, "WANT_RESETS", False)
    switcher = MagicMock()
    switcher._build_accounts_info.return_value = [
        _info(3, "ok@example.com"), _info(1, "fail@example.com"), _info(2, "no@example.com"),
    ]
    switcher._run_usage_fetches.return_value = {
        "3": FetchRecord(usage=oauth.build_usage_result({"cedar_ember": {
            "eligible": True, "ineligible_reason": None, "grants": [FABLE_GRANT]}})),
        "1": FetchRecord(error="http-429", retry_after_s=30.0),
        "2": FetchRecord(usage=oauth.build_usage_result({"cedar_ember": {
            "eligible": False, "ineligible_reason": "tenure", "grants": []}})),
    }
    with patch("claude_swap.cli.ClaudeAccountSwitcher", return_value=switcher), \
         patch("claude_swap.cli._guard_root"):
        yield switcher


def _run(argv: list[str]) -> None:
    with patch.object(sys, "argv", ["cswap", *argv]):
        cli.main()


class TestResetsCommand:
    def test_json_prints_the_contract(self, fake_switcher, capsys):
        _run(["resets", "--json"])
        out = json.loads(capsys.readouterr().out)
        assert out["schemaVersion"] == 1
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", out["checkedAt"])
        assert out["accounts"] == [
            {"number": 1, "email": "fail@example.com", "error": "http-429",
             "eligible": None, "ineligibleReason": None, "grants": []},
            {"number": 2, "email": "no@example.com", "error": None,
             "eligible": False, "ineligibleReason": "tenure", "grants": []},
            {"number": 3, "email": "ok@example.com", "error": None,
             "eligible": True, "ineligibleReason": None,
             "grants": [{"id": "launch-2610-fable", "label": "New model launch: one Fable reset",
                         "type": "full", "left": 1, "total": 1,
                         "endsAt": "2027-03-09T07:59:00+00:00", "usableNow": True,
                         "clears": ["five_hour", "seven_day_overage_included"],
                         "givesBackWeekly": True}]},
        ]

    def test_fetch_runs_in_resets_mode(self, fake_switcher):
        seen = []
        fake_switcher._run_usage_fetches.side_effect = (
            lambda infos: seen.append(oauth.WANT_RESETS) or {}
        )
        _run(["resets", "--json"])
        assert seen == [True]

    def test_text_prints_one_line_per_account(self, fake_switcher, capsys):
        _run(["resets"])
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 3
        assert lines[0].startswith("#1 fail@example.com") and "http-429" in lines[0]
        assert lines[1].startswith("#2 no@example.com") and "tenure" in lines[1]
        assert lines[2].startswith("#3 ok@example.com") and "1/1 left" in lines[2]

    def test_switcher_error_exits_non_zero(self, capsys):
        from claude_swap.exceptions import ClaudeSwitchError
        with patch("claude_swap.cli.ClaudeAccountSwitcher",
                   side_effect=ClaudeSwitchError("boom")), \
             pytest.raises(SystemExit) as exc:
            _run(["resets", "--json"])
        assert exc.value.code == 1
        assert capsys.readouterr().out == ""
