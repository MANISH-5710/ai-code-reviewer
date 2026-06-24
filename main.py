import logging
import re
from pathlib import Path

import uvicorn
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from config import settings
from github_client import (
    get_pr,
    get_pr_diff,
    post_issue_comment,
    post_review,
    reply_to_review_comment,
    verify_signature,
)
from reviewer import answer_question, build_github_comments, build_summary, review_diff

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="AI Code Review Assistant")


@app.get("/health")
def health():
    return {"status": "ok"}


STATIC_DIR = Path(__file__).parent / "static"
PR_URL_RE = re.compile(r"github\.com/([^/\s]+)/([^/\s]+)/pull/(\d+)")

# Mention this to summon the bot; the marker is hidden in the bot's own replies
# so it never answers itself (loop guard that works even when the bot posts
# under your own account).
BOT_TRIGGER = "@reviewbot"
BOT_MARKER = "<!-- reviewbot:answer -->"


class ReviewRequest(BaseModel):
    diff: str
    title: str = "Untitled PR"
    description: str = ""


class PRRequest(BaseModel):
    url: str


def _severity_counts(review: dict) -> dict:
    counts = {"critical": 0, "major": 0, "minor": 0}
    for c in review.get("inline_comments", []):
        sev = c.get("severity", "minor")
        if sev in counts:
            counts[sev] += 1
    return counts


def _run_review(diff: str, title: str, description: str) -> dict:
    """Shared review path for the web UI endpoints. Sync so FastAPI runs it in a
    threadpool, keeping the blocking OpenAI call off the event loop."""
    if not diff.strip():
        raise HTTPException(status_code=400, detail="Diff is empty.")

    # Truncate very large diffs to avoid token limits
    if len(diff) > 50_000:
        diff = diff[:50_000] + "\n... [diff truncated]"

    try:
        review = review_diff(diff, title, description)
    except Exception as e:
        log.exception("Review failed")
        raise HTTPException(status_code=502, detail=f"AI review failed: {e}")

    return {
        "summary": review.get("summary", ""),
        "counts": _severity_counts(review),
        "inline_comments": review.get("inline_comments", []),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/api/review")
def api_review(req: ReviewRequest):
    return _run_review(req.diff, req.title, req.description)


@app.post("/api/review-pr")
def api_review_pr(req: PRRequest):
    match = PR_URL_RE.search(req.url)
    if not match:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid GitHub PR URL, e.g. https://github.com/owner/repo/pull/123",
        )

    owner, repo_name, number = match.group(1), match.group(2), int(match.group(3))
    try:
        pr = get_pr(owner, repo_name, number)
        diff = get_pr_diff(owner, repo_name, number)
    except Exception as e:
        log.exception("Failed to fetch PR")
        raise HTTPException(status_code=502, detail=f"Could not fetch PR from GitHub: {e}")

    result = _run_review(diff, pr.get("title") or f"PR #{number}", pr.get("body") or "")
    result["pr"] = {"title": pr.get("title", ""), "number": number, "repo": f"{owner}/{repo_name}"}
    return result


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

    inline = build_github_comments(review.get("inline_comments", []))
    summary = build_summary(review)

    try:
        post_review(owner, repo_name, pr_number, summary, inline, commit_sha)
    except Exception:
        log.exception("Failed to post review to PR #%s", pr_number)
        return

    log.info("Posted review to PR #%s: %s inline comments", pr_number, len(inline))


def _comment_fields(event: str, data: dict):
    """Pull (owner, repo, pr_number, body, comment_id) from a comment event.

    Returns None if it isn't a freshly created comment on a pull request.
    comment_id is None for conversation comments, or the id for inline ones.
    """
    if data.get("action") != "created":
        return None
    repo = data["repository"]
    owner = repo["owner"]["login"]
    repo_name = repo["name"]
    body = data["comment"].get("body", "")
    if event == "issue_comment":
        issue = data["issue"]
        if "pull_request" not in issue:
            return None  # a plain issue, not a PR
        return owner, repo_name, issue["number"], body, None
    # pull_request_review_comment — an inline comment on a line of the diff
    return owner, repo_name, data["pull_request"]["number"], body, data["comment"]["id"]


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
        owner, repo_name, pr_number, body, comment_id = fields
        # Only respond when summoned (case-insensitive), and never to our own
        # answers (loop guard).
        if BOT_TRIGGER not in body.lower() or BOT_MARKER in body:
            return {"status": "ignored", "reason": "no question for the bot"}
        log.info("Queued answer for @mention on PR #%s in %s/%s", pr_number, owner, repo_name)
        background_tasks.add_task(answer_pr_question, owner, repo_name, pr_number, body, comment_id)
        return {"status": "accepted", "pr": pr_number}

    return {"status": "ignored", "event": x_github_event}


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=True)
