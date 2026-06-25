import logging
import os
import re

import uvicorn
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request

from config import settings
from github_client import (
    get_authenticated_user,
    get_file_content,
    get_pr_diff,
    get_pr_files,
    post_issue_comment,
    post_review,
    reply_to_review_comment,
    verify_signature,
)
from reviewer import answer_question, build_github_comments, build_summary, review_diff
from scanners import run_bandit, scan_dependencies

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="AI Code Review Assistant")


@app.get("/health")
def health():
    return {"status": "ok"}


# Mention this to summon the bot; the marker is hidden in the bot's own replies
# so it never answers itself (loop guard that works even when the bot posts
# under your own account).
BOT_TRIGGER = "@reviewbot"
BOT_MARKER = "<!-- reviewbot:answer -->"

_OWNER_CACHE: str | None = None


def allowed_logins() -> set[str] | None:
    """Logins permitted to trigger the bot, or None meaning 'everyone'.

    If ALLOWED_USERS is set, use that list. Otherwise lock to the token owner
    (fail closed) — a bot acting with your credentials should only obey you.
    """
    configured = {u.strip().lower() for u in settings.allowed_users.split(",") if u.strip()}
    if configured:
        return configured
    global _OWNER_CACHE
    if _OWNER_CACHE is None:
        try:
            _OWNER_CACHE = get_authenticated_user().lower()
        except Exception:
            log.warning("Couldn't resolve token owner; leaving the allow-list open this request")
            return None
    return {_OWNER_CACHE}


def is_allowed(login: str) -> bool:
    allowed = allowed_logins()
    return allowed is None or login.lower() in allowed


def process_pr(
    owner: str, repo_name: str, pr_number: int, commit_sha: str, title: str, body: str
) -> None:
    """Fetch the diff, run the AI review, and post results.

    Runs as a FastAPI background task. Because it's a sync function, Starlette
    executes it in a threadpool, so the blocking httpx/OpenAI calls never block
    the event loop. Each step is guarded so one failure doesn't crash the worker.
    """
    try:
        diff = get_pr_diff(owner, repo_name, pr_number)
    except Exception:
        log.exception("Failed to fetch diff for PR #%s", pr_number)
        return

    if not diff.strip():
        log.info("PR #%s: empty diff, skipping", pr_number)
        return

    # Truncate very large diffs to avoid token limits
    if len(diff) > 50_000:
        diff = diff[:50_000] + "\n... [diff truncated]"

    try:
        review = review_diff(diff, title, body)
    except Exception:
        log.exception("AI review failed for PR #%s", pr_number)
        return

    # Deterministic scanners (verified findings). Guarded so a scanner failure
    # never blocks the AI review from posting.
    bandit_findings: list[dict] = []
    dep_findings: list[dict] = []
    try:
        py_files: dict[str, str] = {}
        req_text = ""
        for f in get_pr_files(owner, repo_name, pr_number):
            if f.get("status") == "removed":
                continue
            name = f.get("filename", "")
            if name.endswith(".py"):
                content = get_file_content(owner, repo_name, name, commit_sha)
                if content:
                    py_files[name] = content
            elif os.path.basename(name) == "requirements.txt":
                req_text += get_file_content(owner, repo_name, name, commit_sha) + "\n"
        bandit_findings = run_bandit(py_files)
        if req_text.strip():
            dep_findings = scan_dependencies(req_text)
    except Exception:
        log.exception("Scanner step failed for PR #%s", pr_number)

    inline = build_github_comments(review.get("inline_comments", []))
    summary = build_summary(review, bandit_findings, dep_findings)

    try:
        post_review(owner, repo_name, pr_number, summary, inline, commit_sha)
    except Exception:
        log.exception("Failed to post review to PR #%s", pr_number)
        return

    log.info(
        "Posted review to PR #%s: %s inline, %s Bandit, %s dep findings",
        pr_number, len(inline), len(bandit_findings), len(dep_findings),
    )


def _comment_fields(event: str, data: dict):
    """Pull (owner, repo, pr_number, body, comment_id, author) from a comment event.

    Returns None if it isn't a freshly created comment on a pull request.
    comment_id is None for conversation comments, or the id for inline ones.
    """
    if data.get("action") != "created":
        return None
    repo = data["repository"]
    owner = repo["owner"]["login"]
    repo_name = repo["name"]
    comment = data["comment"]
    body = comment.get("body", "")
    author = comment.get("user", {}).get("login", "")
    if event == "issue_comment":
        issue = data["issue"]
        if "pull_request" not in issue:
            return None  # a plain issue, not a PR
        return owner, repo_name, issue["number"], body, None, author
    # pull_request_review_comment — an inline comment on a line of the diff
    return owner, repo_name, data["pull_request"]["number"], body, comment["id"], author


def answer_pr_question(owner: str, repo_name: str, pr_number: int, question: str, comment_id) -> None:
    """Answer an @mention question on a PR. Advisory only — it never changes code."""
    try:
        diff = get_pr_diff(owner, repo_name, pr_number)
    except Exception:
        log.exception("Failed to fetch diff for PR #%s", pr_number)
        return

    if len(diff) > 50_000:
        diff = diff[:50_000] + "\n... [diff truncated]"

    clean_q = re.sub(re.escape(BOT_TRIGGER), "", question, flags=re.IGNORECASE).strip()
    try:
        answer = answer_question(diff, clean_q)
    except Exception:
        log.exception("Failed to answer question on PR #%s", pr_number)
        return

    reply = f"{BOT_MARKER}\n🤖 **Review bot** (advisory — I never change your code):\n\n{answer}"
    try:
        if comment_id is not None:
            reply_to_review_comment(owner, repo_name, pr_number, comment_id, reply)
        else:
            post_issue_comment(owner, repo_name, pr_number, reply)
    except Exception:
        log.exception("Failed to post answer on PR #%s", pr_number)
        return

    log.info("Answered @mention on PR #%s", pr_number)


@app.post("/webhook")
async def webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_github_event: str = Header(None),
    x_hub_signature_256: str = Header(None),
):
    payload = await request.body()

    if not x_hub_signature_256 or not verify_signature(payload, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid signature")

    data = await request.json()

    # --- New PRs (and pushes to them): run the full automated review ---
    if x_github_event == "pull_request":
        action = data.get("action")
        if action not in ("opened", "synchronize", "reopened"):
            return {"status": "ignored", "action": action}

        pr = data["pull_request"]
        author = pr.get("user", {}).get("login", "")
        if not is_allowed(author):
            log.info("Ignoring PR #%s opened by %s (not on allow-list)", pr.get("number"), author)
            return {"status": "ignored", "reason": "user not allowed"}
        repo = data["repository"]
        owner = repo["owner"]["login"]
        repo_name = repo["name"]
        pr_number = pr["number"]
        commit_sha = pr["head"]["sha"]

        # Queue the slow work and ack immediately — GitHub redelivers webhooks
        # that don't respond within ~10s, which would cause duplicate reviews.
        log.info("Queued review for PR #%s in %s/%s", pr_number, owner, repo_name)
        background_tasks.add_task(
            process_pr, owner, repo_name, pr_number, commit_sha, pr["title"], pr.get("body", "")
        )
        return {"status": "accepted", "pr": pr_number}

    # --- Comments that @mention the bot: answer the question (advisory only) ---
    if x_github_event in ("issue_comment", "pull_request_review_comment"):
        fields = _comment_fields(x_github_event, data)
        if not fields:
            return {"status": "ignored"}
        owner, repo_name, pr_number, body, comment_id, author = fields
        # Only respond when summoned (case-insensitive), and never to our own
        # answers (loop guard).
        if BOT_TRIGGER not in body.lower() or BOT_MARKER in body:
            return {"status": "ignored", "reason": "no question for the bot"}
        if not is_allowed(author):
            log.info("Ignoring @mention from %s on PR #%s (not on allow-list)", author, pr_number)
            return {"status": "ignored", "reason": "user not allowed"}
        log.info("Queued answer for @mention on PR #%s in %s/%s", pr_number, owner, repo_name)
        background_tasks.add_task(answer_pr_question, owner, repo_name, pr_number, body, comment_id)
        return {"status": "accepted", "pr": pr_number}

    return {"status": "ignored", "event": x_github_event}


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=True)
