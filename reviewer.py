import json
from openai import OpenAI
from config import settings

client = OpenAI(api_key=settings.openai_api_key)

SYSTEM_PROMPT = """You are a senior software engineer performing a pull request code review.
Analyze the diff provided and return structured feedback in three categories:
1. security — vulnerabilities, secrets, injection risks, OWASP top 10
2. architecture — coupling, abstraction violations, design pattern misuse, scalability concerns
3. suggestions — naming, logic clarity, missing edge cases, performance opportunities

Return ONLY valid JSON in this exact shape:
{
  "summary": "2-3 sentence overall assessment",
  "inline_comments": [
    {
      "path": "relative/file/path.py",
      "line": <line number in the diff>,
      "category": "security|architecture|suggestion",
      "severity": "critical|major|minor",
      "comment": "specific actionable feedback",
      "owasp": "OWASP Top 10 (2021) category for security findings, e.g. 'A03:2021 Injection'; empty string otherwise",
      "cwe": "the CWE id for security findings, e.g. 'CWE-89'; empty string otherwise"
    }
  ]
}

Rules:
- Only comment on lines that actually appear in the diff (additions or context lines)
- Be specific and actionable, not generic
- critical = must fix before merge, major = should fix, minor = nice to have
- For every security finding, ALWAYS set the correct "owasp" (2021 list) and "cwe". Leave both "" for non-security findings.
- Maximum 15 inline comments — prioritize by severity"""


def review_diff(diff: str, pr_title: str, pr_description: str) -> dict:
    pr_context = f"PR: {pr_title}\n{pr_description or 'No description provided.'}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=4096,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{pr_context}\n\n<diff>\n{diff}\n</diff>"},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("OpenAI returned an empty response")
    return json.loads(content)


QA_SYSTEM_PROMPT = """You are a senior engineer answering a developer's question about a specific pull request.
You are a consultant, not an editor: explain, advise, and suggest concrete improvements, but never claim to
change, commit, or merge anything yourself — the developer always decides and acts.
Ground your answer in the diff provided and reference specific files/lines when relevant.
Keep it focused (under ~200 words) and use markdown. If the diff lacks the info to answer, say so."""


def answer_question(diff: str, question: str) -> str:
    """Answer a developer's free-text question about a PR. Advisory only — returns text, takes no action."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=800,
        messages=[
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": f"<diff>\n{diff}\n</diff>\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content or "Sorry, I couldn't generate an answer."


def build_github_comments(inline_comments: list[dict]) -> list[dict]:
    label = {"critical": "🔴 Critical", "major": "🟡 Major", "minor": "🔵 Minor"}
    category_tag = {"security": "**[Security]**", "architecture": "**[Architecture]**", "suggestion": "**[Suggestion]**"}

    comments = []
    for c in inline_comments:
        # path and line are required by the GitHub API; skip malformed entries
        # rather than raising on a missing key.
        path = c.get("path")
        line = c.get("line")
        if not path or line is None:
            continue
        sev = label.get(c.get("severity"), "")
        cat = category_tag.get(c.get("category"), "")
        header = f"{sev} {cat}".strip()
        # Append OWASP/CWE tags for security findings (the model leaves them "" otherwise)
        tags = " · ".join(t for t in (c.get("cwe", ""), c.get("owasp", "")) if t)
        if tags:
            header += f"\n`{tags}`"
        comments.append(
            {
                "path": path,
                "line": line,
                "body": f"{header}\n\n{c.get('comment', '')}",
                "side": "RIGHT",
            }
        )
    return comments


def security_score(inline_comments: list[dict]) -> tuple[int, str]:
    """Score 0-100 from the security findings (lower = riskier), with a risk label."""
    weights = {"critical": 25, "major": 10, "minor": 3}
    penalty = sum(
        weights.get(c.get("severity"), 0)
        for c in inline_comments
        if c.get("category") == "security"
    )
    score = max(0, 100 - penalty)
    if score >= 90:
        risk = "🟢 Low risk"
    elif score >= 70:
        risk = "🟡 Moderate risk"
    elif score >= 50:
        risk = "🟠 Elevated risk"
    elif score >= 25:
        risk = "🔴 High risk"
    else:
        risk = "🔴 Critical risk"
    return score, risk


def build_summary(
    review: dict,
    bandit_findings: list[dict] | None = None,
    dep_findings: list[dict] | None = None,
) -> str:
    inline = review.get("inline_comments", [])
    counts = {"critical": 0, "major": 0, "minor": 0}
    owasp_counts: dict[str, int] = {}
    for c in inline:
        sev = c.get("severity", "minor")
        if sev in counts:
            counts[sev] += 1
        if c.get("category") == "security" and c.get("owasp"):
            owasp_counts[c["owasp"]] = owasp_counts.get(c["owasp"], 0) + 1

    score, risk = security_score(inline)

    lines = [
        "## AI Code Review",
        "",
        review.get("summary", ""),
        "",
        f"**🛡️ Security score: {score}/100 — {risk}**",
    ]
    if owasp_counts:
        breakdown = ", ".join(f"{n}× {name}" for name, n in sorted(owasp_counts.items()))
        lines.append(f"OWASP findings: {breakdown}")
    lines += [
        "",
        "| Severity | Count |",
        "|----------|-------|",
        f"| 🔴 Critical | {counts['critical']} |",
        f"| 🟡 Major | {counts['major']} |",
        f"| 🔵 Minor | {counts['minor']} |",
    ]

    if bandit_findings:
        emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🔵"}
        lines += ["", f"### 🔧 Static analysis (Bandit) — {len(bandit_findings)} verified finding(s)"]
        for f in bandit_findings[:15]:
            tag = " ".join(t for t in (f.get("test_id", ""), f.get("cwe", "")) if t)
            lines.append(
                f"- {emoji.get(f.get('severity'), '')} `{f.get('path')}:{f.get('line')}` — {f.get('text')} ({tag})"
            )

    if dep_findings:
        lines += ["", f"### 📦 Vulnerable dependencies — {len(dep_findings)} found"]
        for d in dep_findings[:15]:
            lines.append(f"- `{d.get('package')}=={d.get('version')}` — **{d.get('id')}**: {d.get('summary')}")

    lines += ["", "*Generated by AI Code Review Assistant*"]
    return "\n".join(lines)
