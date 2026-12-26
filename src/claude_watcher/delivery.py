"""Discord webhook and email delivery for digests."""

import asyncio
import html
import re
from datetime import UTC, datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import aiosmtplib
import httpx
import structlog

from claude_watcher.config import Settings
from claude_watcher.differ import DiffResult

logger = structlog.get_logger()

# Discord embed color codes
COLOR_BREAKING = 0xED4245  # Red — breaking changes or security
COLOR_FEATURES = 0x5865F2  # Blurple — new features
COLOR_DOCS = 0x57F287  # Green — documentation updates

# Discord embeds have a 4096 char description limit
DISCORD_MAX_DESCRIPTION = 4000

# Discord webhooks rate-limit at roughly 5 requests per 2 seconds.
DISCORD_POST_INTERVAL_S = 0.5

# A 429 is retried for the part that drew it, after the wait Discord asks for.
# Both bounds are explicit so a hostile or confused `Retry-After` cannot park
# the scheduler: past either one, delivery fails and the snapshot is kept.
DISCORD_MAX_RETRIES_PER_PART = 3
DISCORD_MAX_TOTAL_RETRY_WAIT_S = 60.0
# Used when a 429 carries no parseable wait at all.
DISCORD_DEFAULT_RETRY_WAIT_S = 1.0

# Hard cap on parts per digest. The worst realistic digest is the fallback page
# list with every tracked page changed: 1,602 pages, 24 parts, measured
# 2026-12-26. So this only binds if an upstream bound (model max_tokens, index
# size) moves.
DISCORD_MAX_PARTS = 30
# The email carries the raw diff under the digest, up to this many characters.
EMAIL_MAX_DIFF_CHARS = 50_000

_OMITTED_NOTICE = (
    "*{n} more part(s) omitted — this digest exceeded the {cap}-part Discord cap.*"
)

# A heading the model or this service writes: `## X`, or a line that is only
# bold text, with an optional count or reason: `**New Pages** (12)`.
_HEADER = r"(?:#{1,6} [^\n]*|\*\*[^*\n]+\*\*:?(?: \([^)\n]*\))?[ \t]*)$"
_RULE = r"-{3,}[ \t]*$"

# Places a digest may be cut, best first. All zero-width, so a cut on its own
# drops nothing.
_SECTION_START = re.compile(rf"^(?={_HEADER}|{_RULE})", re.MULTILINE)
_PARAGRAPH_START = re.compile(r"(?<=\n\n)(?=\S)")
_LINE_START = re.compile(r"(?<=\n)(?=.)")
_WORD_START = re.compile(r"(?<=\s)(?=\S)")

# Header lines with nothing under them at the end of a part.
_ORPHAN_HEADERS = re.compile(rf"(?:^{_HEADER}\s*)+\Z", re.MULTILINE)
# `---` lines at either edge of a part, where they separate nothing.
_LEADING_RULES = re.compile(rf"\A\s*(?:^{_RULE}\s*)+", re.MULTILINE)
_TRAILING_RULES = re.compile(rf"\s*(?:^{_RULE}\s*)+\Z", re.MULTILINE)

# A line that opens or closes a code block. A one-line "```x```" does neither.
_FENCE_LINE = re.compile(r"^[ \t]*```([\w+-]{0,20})[^`\n]*$", re.MULTILINE)
_FENCE_CLOSE = "\n```"


def _pick_color(summary: str) -> int:
    """Choose embed color based on digest content severity."""
    lower = summary.lower()
    if "breaking" in lower or "security" in lower:
        return COLOR_BREAKING
    if "new feature" in lower or "new page" in lower:
        return COLOR_FEATURES
    return COLOR_DOCS


def _today_label() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d")


def _footer_text(diff: DiffResult) -> str:
    """Compact page-change counts, or '' when the diff carries none.

    The drift path delivers with an empty DiffResult, so this is routinely
    empty and the footer is then omitted entirely.
    """
    parts: list[str] = []
    if diff.new_pages:
        parts.append(f"+{len(diff.new_pages)} new")
    if diff.modified_pages:
        parts.append(f"~{len(diff.modified_pages)} modified")
    if diff.removed_pages:
        parts.append(f"-{len(diff.removed_pages)} removed")
    return " · ".join(parts)


def _open_fence(text: str) -> str | None:
    """The line that reopens the code block `text` ends inside, or None."""
    fences = _FENCE_LINE.findall(text)
    return f"```{fences[-1]}\n" if len(fences) % 2 else None


def _cut_point(text: str, limit: int) -> int:
    """Where to end a part that may hold at most `limit` characters of `text`.

    Takes the last section start that leaves the part at least half full, then
    the last paragraph, line, or word that does. Only a single unbroken run of
    text is cut mid-word. A header is never left as the last line of a part.
    """
    for boundary in (_SECTION_START, _PARAGRAPH_START, _LINE_START, _WORD_START):
        cuts = [m.start() for m in boundary.finditer(text, 0, limit + 1)]
        if boundary in (_SECTION_START, _PARAGRAPH_START):
            # A `# comment` or a blank line inside a code block is not a break.
            cuts = [c for c in cuts if _open_fence(text[:c]) is None]
        if cuts and cuts[-1] >= limit // 2:
            cut = cuts[-1]
            break
    else:
        cut = limit

    orphan = _ORPHAN_HEADERS.search(text[:cut])
    if orphan and text[: orphan.start()].strip() and _open_fence(text[:cut]) is None:
        return orphan.start()
    return cut


async def _sleep(seconds: float) -> None:
    """Indirection so tests can observe waits without patching asyncio itself."""
    await asyncio.sleep(seconds)


def _split_digest(
    summary: str,
    max_chars: int = DISCORD_MAX_DESCRIPTION,
    max_parts: int = DISCORD_MAX_PARTS,
) -> list[str]:
    """Split a digest into ordered parts, each at most `max_chars`.

    Below `max_parts` no content is dropped. Two things differ from the input:
    a `---` left at the edge of a part is removed, and a code block that spans
    parts is closed and reopened. Above `max_parts`, the tail is replaced by one
    part that says how many parts were omitted, so a cut digest never reads as a
    complete one.
    """
    if not summary.strip():
        return []
    if len(summary) <= max_chars:
        return [summary]

    limit = max(1, max_chars - len(_FENCE_CLOSE))
    parts: list[str] = []
    rest = _LEADING_RULES.sub("", summary)
    while rest.strip():
        cut = len(rest) if len(rest) <= limit else _cut_point(rest, limit)
        part, rest = rest[:cut], rest[cut:]
        reopen = _open_fence(part)
        if reopen is not None:
            part = part.removesuffix("\n") + _FENCE_CLOSE
            closing = _FENCE_LINE.match(rest)
            # A bare fence ends the block right here, so reopening it adds nothing.
            if closing and not closing[1]:
                rest = rest[closing.end() :]
                reopen = None
        if reopen is None:
            part = _TRAILING_RULES.sub("", part)
            rest = _LEADING_RULES.sub("", rest)
        elif rest.strip():
            rest = reopen + rest
        if part.strip():
            parts.append(part)
    return _cap_parts(parts, max_parts)


def _cap_parts(chunks: list[str], max_parts: int) -> list[str]:
    """Keep the first `max_parts - 1` parts and state how many were dropped."""
    if max_parts < 1 or len(chunks) <= max_parts:
        return chunks
    kept = max(max_parts - 1, 0)
    omitted = len(chunks) - kept
    logger.warning(
        "Digest exceeds the Discord part cap; omitting the tail.",
        parts=len(chunks),
        cap=max_parts,
        omitted=omitted,
    )
    return [*chunks[:kept], _OMITTED_NOTICE.format(n=omitted, cap=max_parts)]


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """The wait a 429 asks for, in seconds, or None when it names none.

    Discord sends both a `Retry-After` header and a `retry_after` JSON field,
    each in (possibly fractional) seconds. Header first; body as a fallback.
    """
    raw: object = response.headers.get("Retry-After")
    if raw is None:
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            raw = body.get("retry_after")
    if raw is None:
        return None
    try:
        wait = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    # NaN fails every comparison, so it would sail through the budget check.
    if wait != wait or wait < 0:
        return None
    return wait


def _build_embeds(summary: str, diff: DiffResult) -> list[dict]:
    """Build the ordered Discord embeds for a digest — one per part."""
    chunks = _split_digest(summary)
    if not chunks:
        return []

    base_title = f"Claude Code Digest — {_today_label()}"
    # Color is a property of the whole digest, not of the part it landed in.
    color = _pick_color(summary)
    footer_text = _footer_text(diff)
    total = len(chunks)

    embeds: list[dict] = []
    for n, chunk in enumerate(chunks, start=1):
        embed: dict = {
            "title": base_title if total == 1 else f"{base_title} ({n}/{total})",
            "description": chunk,
            "color": color,
        }
        if n == total and footer_text:
            embed["footer"] = {"text": footer_text}
        embeds.append(embed)
    return embeds


async def deliver_discord(
    summary: str,
    diff: DiffResult,
    settings: Settings,
) -> bool:
    """Send digest to Discord via webhook. Returns True only if ALL parts posted."""
    if not settings.discord_enabled:
        logger.info("Discord delivery skipped, no webhook configured.")
        return True

    embeds = _build_embeds(summary, diff)
    if not embeds:
        # Zero parts would make "every part posted" vacuously true: nothing is
        # POSTed, delivery reports success, main.py commits the snapshot, and
        # the day's real changes are consumed for a digest nobody received.
        logger.error("Discord delivery failed: the digest is empty.")
        return False

    total = len(embeds)
    retry_wait_spent = 0.0
    async with httpx.AsyncClient() as client:
        # Sequential by construction — out-of-order parts are worse than the
        # truncation this replaced, so never gather these.
        for n, embed in enumerate(embeds, start=1):
            retries = 0
            while True:
                try:
                    response = await client.post(
                        settings.discord_webhook_url, json={"embeds": [embed]}
                    )
                    if response.status_code == 429:
                        wait = _retry_after_seconds(response)
                        if wait is None:
                            wait = DISCORD_DEFAULT_RETRY_WAIT_S
                        over_budget = (
                            retry_wait_spent + wait > DISCORD_MAX_TOTAL_RETRY_WAIT_S
                        )
                        if retries < DISCORD_MAX_RETRIES_PER_PART and not over_budget:
                            # Retry THIS part only. Parts already delivered are
                            # never re-posted within a run.
                            retries += 1
                            retry_wait_spent += wait
                            logger.warning(
                                "Discord rate-limited a part; waiting to retry it.",
                                part=n,
                                of=total,
                                retry=retries,
                                wait_s=wait,
                            )
                            await _sleep(wait)
                            continue
                        logger.error(
                            "Discord rate limit outlasted the retry budget.",
                            part=n,
                            of=total,
                            retries=retries,
                            requested_wait_s=wait,
                            waited_s=retry_wait_spent,
                        )
                    response.raise_for_status()
                except httpx.HTTPError as exc:
                    # NOT `str(exc)`: httpx renders the full request URL in its
                    # message, and the webhook URL IS the credential — anyone
                    # holding it can post to the channel as this bot.
                    logger.error(
                        "Discord delivery failed part-way; digest is incomplete.",
                        part=n,
                        of=total,
                        error_type=type(exc).__name__,
                        status_code=getattr(
                            getattr(exc, "response", None), "status_code", None
                        ),
                    )
                    return False
                break
            if n < total:
                await _sleep(DISCORD_POST_INTERVAL_S)

    logger.info("Delivered digest to Discord.", parts=total)
    return True


async def deliver_email(
    summary: str,
    diff: DiffResult,
    settings: Settings,
) -> bool:
    """Send digest via email. Returns True on success."""
    if not settings.email_enabled:
        logger.info("Email delivery skipped, no SMTP configured.")
        return True

    subject = f"Claude Code Digest — {_today_label()}"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = settings.email_from
    msg["To"] = ", ".join(settings.email_to)

    # Plain text version
    msg.attach(MIMEText(summary, "plain"))

    # HTML version with diff in pre block. Both interpolations are escaped:
    # `summary` is model output and `raw_diff` is upstream page content, so a
    # doc page carrying `</pre><a href=...>` would otherwise land as live
    # markup in the recipient's mail client.
    # Named `html_body`, not `html` — a local named `html` would shadow the
    # module and make `html.escape` inside this very f-string an
    # UnboundLocalError.
    safe_summary = html.escape(summary)
    safe_diff = html.escape(diff.raw_diff[:EMAIL_MAX_DIFF_CHARS])
    left_out = len(diff.raw_diff) - EMAIL_MAX_DIFF_CHARS
    if left_out > 0:
        safe_diff += f"\n\n[{left_out:,} more characters of diff not shown]"
    html_body = f"""\
<html>
<body>
<h2>{subject}</h2>
<div style="white-space: pre-wrap; font-family: sans-serif;">{safe_summary}</div>
<hr>
<h3>Raw Diff</h3>
<pre style="background: #f4f4f4; padding: 12px; overflow-x: auto;
font-size: 12px;">{safe_diff}</pre>
</body>
</html>"""
    msg.attach(MIMEText(html_body, "html"))

    try:
        await aiosmtplib.send(
            msg,
            recipients=settings.email_to,
            hostname=settings.smtp_host,
            port=settings.smtp_port,
            username=settings.smtp_username,
            password=settings.smtp_password,
            start_tls=True,
        )
        logger.info("Delivered digest via email.", recipients=len(settings.email_to))
        return True
    except aiosmtplib.SMTPException as exc:
        logger.error("Email delivery failed.", error=str(exc))
        return False


async def deliver(summary: str, diff: DiffResult, settings: Settings) -> bool:
    """Deliver digest to all configured channels. True only if ALL succeeded.

    The caller commits the snapshot on True, consuming the diff — so "either
    channel worked" is the wrong bar. A partial Discord post that reported
    success would lose the missing parts permanently. An unconfigured channel
    returns True, so this still means "everything configured got everything".
    """
    discord_ok = await deliver_discord(summary, diff, settings)
    email_ok = await deliver_email(summary, diff, settings)

    if not (discord_ok and email_ok):
        logger.error(
            "Delivery incomplete; snapshot must not be committed.",
            discord_ok=discord_ok,
            email_ok=email_ok,
        )
        return False

    return True
