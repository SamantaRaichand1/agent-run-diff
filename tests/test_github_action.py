"""Tests for the GitHub Action wrapper (action.yml + comment script)."""

import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import post_pr_comment  # noqa: E402


class FakeResponse(io.BytesIO):
    def __init__(self, payload):
        super().__init__(json.dumps(payload).encode())
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class FakeGitHub:
    """Records requests and serves canned comment listings."""

    def __init__(self, comments):
        self.comments = comments
        self.requests = []

    def __call__(self, req):
        body = json.loads(req.data) if req.data else None
        self.requests.append((req.get_method(), req.full_url, body))
        if req.get_method() == "GET":
            return FakeResponse(self.comments)
        return FakeResponse({"id": 99})


def make_client(fake):
    return post_pr_comment.GitHubClient("test-token", opener=fake)


class CommentBodyTests(unittest.TestCase):
    def test_marker_prepended_once(self):
        body = post_pr_comment.build_comment_body("## verdict\n")
        self.assertTrue(body.startswith(post_pr_comment.MARKER))
        self.assertEqual(body.count(post_pr_comment.MARKER), 1)
        self.assertIn("## verdict", body)

    def test_find_marker_comment(self):
        comments = [{"id": 1, "body": "hi"}, {"id": 2, "body": None},
                    {"id": 3, "body": f"{post_pr_comment.MARKER}\nold"}]
        self.assertEqual(post_pr_comment.find_marker_comment(comments)["id"], 3)
        self.assertIsNone(post_pr_comment.find_marker_comment(comments[:2]))


class UpsertTests(unittest.TestCase):
    def test_creates_when_no_marker_comment(self):
        fake = FakeGitHub([{"id": 1, "body": "unrelated"}])
        action = make_client(fake).upsert_comment("o/r", 7, "body")
        self.assertEqual(action, "created")
        method, url, payload = fake.requests[-1]
        self.assertEqual(method, "POST")
        self.assertTrue(url.endswith("/repos/o/r/issues/7/comments"))
        self.assertEqual(payload, {"body": "body"})

    def test_updates_existing_marker_comment(self):
        fake = FakeGitHub(
            [{"id": 42, "body": f"{post_pr_comment.MARKER}\nstale"}]
        )
        action = make_client(fake).upsert_comment("o/r", 7, "fresh")
        self.assertEqual(action, "updated")
        method, url, payload = fake.requests[-1]
        self.assertEqual(method, "PATCH")
        self.assertTrue(url.endswith("/repos/o/r/issues/comments/42"))
        self.assertEqual(payload, {"body": "fresh"})

    def test_pagination_lists_all_pages(self):
        page_one = [{"id": i, "body": "x"} for i in range(100)]
        fake = FakeGitHub(page_one)
        calls = {"n": 0}
        original = fake.__call__

        def paged(req):
            calls["n"] += 1
            if calls["n"] == 2:
                fake.comments = [{"id": 100, "body": post_pr_comment.MARKER}]
            return original(req)

        client = post_pr_comment.GitHubClient("t", opener=paged)
        comments = client.list_issue_comments("o/r", 7)
        self.assertEqual(len(comments), 101)
        self.assertIn("page=2", fake.requests[-1][1])


class ActionYamlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "action.yml").read_text(encoding="utf-8")

    def test_composite_with_required_inputs(self):
        self.assertIn("using: composite", self.text)
        for name in ("before:", "after:", "max-cost-increase-pct:",
                     "max-token-increase-pct:", "max-latency-increase-pct:",
                     "allow-new-errors:", "comment:", "fail-on-regression:"):
            self.assertIn(name, self.text)

    def test_inputs_passed_via_env_not_interpolated_into_run(self):
        # Direct ${{ inputs.* }} interpolation inside run: scripts is a
        # script-injection risk; inputs must reach bash through env:.
        in_run = False
        for line in self.text.splitlines():
            stripped = line.strip()
            if stripped.startswith("run:"):
                in_run = True
                continue
            if in_run:
                self.assertNotIn("${{ inputs.", line)
                if stripped and not line.startswith("        "):
                    in_run = False

    def test_regression_exit_code_fails_step_after_comment(self):
        self.assertIn("steps.diff.outputs.exit-code == '2'", self.text)
        self.assertLess(self.text.index("post_pr_comment.py"),
                        self.text.index("Fail on regression"))

    def test_comment_only_on_pull_requests(self):
        self.assertIn("github.event_name == 'pull_request'", self.text)


if __name__ == "__main__":
    unittest.main()
