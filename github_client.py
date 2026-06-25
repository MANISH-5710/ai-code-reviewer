import base64
import hashlib
import hmac
import logging
import httpx
from config import settings

log = logging.getLogger(__name__)

BASE = "https://api.github.com"
HEADERS = {
    "Authorization": f"Bearer {settings.github_token}",
    "Accept": "application/vnd.github.v3+json",
    "X-GitHub-Api-Version": "2022-11-28",
}


def verify_signature(payload: bytes, signature: str) -> bool:
    expected = "sha256=" + hmac.new(
        settings.github_webhook_secret.encode(), payload, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def get_authenticated_user() -> str:
    """Return the login of the account that owns the token (i.e., the bot's owner)."""
    url = f"{BASE}/user"
    with httpx.Client() as client:
        resp = client.get(url, headers=HEADERS)
        resp.raise_for_status()
        return resp.json()["login"]


def get_pr_diff(owner: str, repo: str, pr_number: int) -> str:
    url = f"{BASE}/repos/{owner}/{repo}/pulls/{pr_number}"
    with httpx.Client() as client:
        resp = client.get(url, headers={**HEADERS, "Accept": "application/vnd.github.v3.diff"})
        resp.raise_for_status()
        return resp.text


def get_pr_files(owner: str, repo: str, pr_number: int) -> list[dict]:
    """List the files changed in a PR (filename, status, etc.)."""
    url = f"{BASE}/repos/{owner}/{repo}/pulls/{pr_number}/files"
    with httpx.Client() as client:
        resp = client.get(url, headers=HEADERS, params={"per_page": 100})
        resp.raise_for_status()
        return resp.json()


def get_file_content(owner: str, repo: str, path: str, ref: str) -> str:
    """Fetch a file's text content at a given ref (commit SHA or branch)."""
    url = f"{BASE}/repos/{owner}/{repo}/contents/{path}"
    with httpx.Client() as client:
        resp = client.get(url, headers=HEADERS, params={"ref": ref})
        resp.raise_for_status()
        data = resp.json()
    if isinstance(data, dict) and data.get("encoding") == "base64" and data.get("content"):
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
    return ""


def post_review(owner: str, repo: str, pr_number: int, body: str, comments: list[dict], commit_sha: str) -> None:
    url = f"{BASE}/repos/{owner}/{repo}/pulls/{pr_number}/reviews"
    payload = {
        "commit_id": commit_sha,
        "body": body,
        "event": "COMMENT",
        "comments": comments,
    }
    with httpx.Client() as client:
        resp = client.post(url, headers=HEADERS, json=payload)
        if resp.status_code == 422 and comments:
            # GitHub rejects the entire review with 422 if any inline comment
            # targets a line that isn't in the diff (the model can hallucinate
            # line numbers). Retry with the summary only so feedback still posts.
            log.warning(
                "Inline comments rejected (422) for PR #%s; posting summary only", pr_number
            )
            payload["comments"] = []
            resp = client.post(url, headers=HEADERS, json=payload)
        resp.raise_for_status()


def post_issue_comment(owner: str, repo: str, issue_number: int, body: str) -> None:
    """Post a conversation-level comment on a PR (PRs are issues in the API)."""
    url = f"{BASE}/repos/{owner}/{repo}/issues/{issue_number}/comments"
    with httpx.Client() as client:
        resp = client.post(url, headers=HEADERS, json={"body": body})
        resp.raise_for_status()


def reply_to_review_comment(owner: str, repo: str, pr_number: int, comment_id: int, body: str) -> None:
    """Reply to an inline review comment so the answer stays in that line's thread."""
    url = f"{BASE}/repos/{owner}/{repo}/pulls/{pr_number}/comments/{comment_id}/replies"
    with httpx.Client() as client:
        resp = client.post(url, headers=HEADERS, json={"body": body})
        resp.raise_for_status()
