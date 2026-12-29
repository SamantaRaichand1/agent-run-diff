#!/usr/bin/env python3
"""Post or update the agent-run-diff report as a pull-request comment.

Used by the composite GitHub Action in ``action.yml``. The comment is
identified by an HTML marker so re-runs update the same comment instead
of spamming the PR. Standard library only.

Environment:
    GH_TOKEN or GITHUB_TOKEN  token with pull-requests: write
    GITHUB_REPOSITORY         "owner/repo" (set by GitHub Actions)
    PR_NUMBER                 pull request number
    GITHUB_API_URL            API base (defaults to https://api.github.com)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

MARKER = "<!-- agent-run-diff -->"


def build_comment_body(report: str) -> str:
    return f"{MARKER}\n{report.strip()}\n"


def find_marker_comment(comments: list[dict]) -> dict | None:
    for comment in comments:
        if MARKER in (comment.get("body") or ""):
            return comment
    return None


class GitHubClient:
    """Minimal GitHub REST client; ``opener`` is injectable for tests."""

    def __init__(self, token: str, api_url: str = "https://api.github.com",
                 opener=None):
        self.token = token
        self.api_url = api_url.rstrip("/")
        self._opener = opener or urllib.request.urlopen

    def request(self, method: str, path: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.api_url}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        with self._opener(req) as response:
            body = response.read()
            headers = dict(response.headers.items())
        return (json.loads(body) if body else None), headers

    def list_issue_comments(self, repo: str, pr_number: int) -> list[dict]:
        comments: list[dict] = []
        page = 1
        while True:
            batch, _ = self.request(
                "GET",
                f"/repos/{repo}/issues/{pr_number}/comments"
                f"?per_page=100&page={page}",
            )
            comments.extend(batch or [])
            if not batch or len(batch) < 100:
                return comments
            page += 1

    def upsert_comment(self, repo: str, pr_number: int, body: str) -> str:
        """Create the marker comment, or update it if one exists.

        Returns "created" or "updated".
        """
        existing = find_marker_comment(self.list_issue_comments(repo, pr_number))
        if existing is not None:
            self.request(
                "PATCH",
                f"/repos/{repo}/issues/comments/{existing['id']}",
                {"body": body},
            )
            return "updated"
        self.request(
            "POST",
            f"/repos/{repo}/issues/{pr_number}/comments",
            {"body": body},
        )
        return "created"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: post_pr_comment.py <report.md>", file=sys.stderr)
        return 1
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    pr_number = os.environ.get("PR_NUMBER")
    if not token or not repo or not pr_number:
        print(
            "GH_TOKEN, GITHUB_REPOSITORY and PR_NUMBER must be set",
            file=sys.stderr,
        )
        return 1
    with open(argv[0], encoding="utf-8") as fh:
        body = build_comment_body(fh.read())
    client = GitHubClient(
        token, api_url=os.environ.get("GITHUB_API_URL", "https://api.github.com")
    )
    try:
        action = client.upsert_comment(repo, int(pr_number), body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        print(f"GitHub API error {exc.code}: {detail}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"could not reach GitHub API: {exc.reason}", file=sys.stderr)
        return 1
    print(f"agent-run-diff PR comment {action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
