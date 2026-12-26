"""Replay whole runs on long input: pages change, a digest arrives in parts.

Everything between the two ends is the real code: fetch, git diff, summarize,
split, deliver, commit. Only the outside world is fake. `Upstream` answers for
the docs sites, the model, and Discord, and the SMTP send is captured, so a
replay sends nothing.

The page text is generated here. It has the shape of the real docs (long bullet
lists, inline code, code blocks, `---` lines) without copying them.
"""

import json
import re
import subprocess
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from pytest_httpx import HTTPXMock

from claude_watcher import delivery, llm
from claude_watcher import main as main_module
from claude_watcher.config import Settings
from claude_watcher.delivery import DISCORD_MAX_DESCRIPTION, DISCORD_MAX_PARTS

WEBHOOK = "https://discord.example/api/webhooks/replay"
DOCS = "https://docs.example/docs"
API_DOCS = "https://api.example"

CATEGORIES = (
    "Breaking Changes",
    "Security & Permissions",
    "New Features",
    "Plugin/Hook/Skill Developer Impact",
    "Power User Changes",
    "Documentation Updates",
)


def _bullet(name: str, n: int) -> str:
    """One digest line: names a file, and is long enough to straddle a cut."""
    detail = "so a hook that relied on the old default must now set it " * (n % 4)
    return f"- `{name}`: `--flag-{n}` now reads `WATCHER_KEY_{n}` first, {detail}⚠️"


def _page(title: str, revision: int, lines: int = 40) -> str:
    body = "\n".join(
        f"- `setting-{i}` controls step {i} of {title} (revision {revision})."
        for i in range(lines)
    )
    return (
        f"---\ntitle: {title}\n---\n\n# {title}\n\n{body}\n\n---\n\n"
        f'```json\n{{"revision": {revision}}}\n```\n'
    )


@dataclass
class Upstream:
    """Every remote service a run talks to."""

    pages: dict[str, str] = field(default_factory=dict)  # url -> markdown
    down: set[str] = field(default_factory=set)  # model calls that fail
    digest_style: str = "bold"
    discord: list[dict] = field(default_factory=list)
    emails: list[Message] = field(default_factory=list)

    def respond(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == WEBHOOK:
            self.discord.append(json.loads(request.content)["embeds"][0])
            return httpx.Response(204)
        if url.endswith("/llms.txt"):
            base = url.removesuffix("/llms.txt")
            urls = [u for u in self.pages if u.startswith(base)]
            return httpx.Response(200, text="\n".join(f"- [p]({u})" for u in urls))
        return httpx.Response(200, text=self.pages[url])

    async def complete(self, *, messages: list[dict], **_kwargs: object) -> object:
        """Stands in for the SDK's `chat.completions.create`."""
        system, user = messages[0]["content"], messages[1]["content"]
        if "single documentation file" in system:
            group, text = "map", "- one\n- two"
        elif "changelog entries" in system:
            group, text = "changelog", self._changelog_reply()
        else:
            group, text = "doc", self._doc_reply(user)
        if group in self.down:
            raise openai.OpenAIError("model down")
        choice = SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=text)
        )
        return SimpleNamespace(choices=[choice], usage=None)

    def _doc_reply(self, user: str) -> str:
        """A long digest in the layout `_SYNTHESIS_PROMPT` asks for."""
        names = re.findall(r"^### (\S+)$", user, re.MULTILINE)
        header = {"bold": "**{}**\n", "heading": "## {}\n\n"}[self.digest_style]
        groups = [
            header.format(category)
            + "\n".join(_bullet(name, i) for i, name in enumerate(names[c::6]))
            for c, category in enumerate(CATEGORIES)
        ]
        settings_block = (
            "```json\n{\n"
            + "\n\n".join(f'  "key_{i}": "{"v" * 80}",' for i in range(60))
            + "\n}\n```"
        )
        return "\n\n".join(["Many defaults moved this week.", *groups, settings_block])

    def _changelog_reply(self) -> str:
        lines = [f"- **2.1.{n}** {_bullet('CHANGELOG', n)[2:]}" for n in range(30)]
        return "Thirty releases.\n\n" + "\n".join(lines)


@pytest.fixture
def upstream(httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch) -> Upstream:
    fake = Upstream()
    httpx_mock.add_callback(fake.respond, is_reusable=True)

    async def no_sleep(_seconds: float) -> None:
        return None

    async def capture_email(message: Message, **_kwargs: object) -> None:
        fake.emails.append(message)

    completions = SimpleNamespace(create=fake.complete)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(llm, "_get_client", lambda _settings: client)
    monkeypatch.setattr(delivery, "_sleep", no_sleep)
    monkeypatch.setattr(delivery.aiosmtplib, "send", capture_email)
    return fake


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict = {
        "discord_webhook_url": WEBHOOK,
        "smtp_host": "smtp.example",
        "email_to": ["reader@example.com"],
        "email_from": "watcher@example.com",
        "llm_api_key": "replay",
        "docs_base_url": DOCS,
        "api_docs_base_url": API_DOCS,
        "snapshots_dir": tmp_path / "snapshots",
        # Explicit, so a real remote in the environment is never pushed to.
        "git_remote_url": "",
        "drift_check_enabled": False,
        **overrides,
    }
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def _doc_url(n: int) -> str:
    return f"{DOCS}/en/guides/topic-{n:03}.md"


async def _seed_then_change(
    upstream: Upstream, settings: Settings, docs: int = 90
) -> None:
    """Commit a baseline, then edit every page, add a few, and drop a few."""
    upstream.pages = {_doc_url(n): _page(f"Topic {n}", 1) for n in range(docs)}
    upstream.pages[f"{DOCS}/en/changelog.md"] = _page("Changelog", 1)
    upstream.pages[f"{API_DOCS}/docs/en/api/messages.md"] = _page("Messages", 1)
    await main_module._seed_baseline(settings)
    assert upstream.discord == []

    for url in upstream.pages:
        upstream.pages[url] = _page(url.rsplit("/", 1)[-1], 2)
    for n in range(3):
        del upstream.pages[_doc_url(n)]
    for n in range(docs, docs + 5):
        upstream.pages[_doc_url(n)] = _page(f"Topic {n}", 1)


def _email_digest(message: Message) -> str:
    plain = message.get_payload(0)
    assert isinstance(plain, Message)
    return plain.get_payload(decode=True).decode()  # type: ignore[union-attr]


def _lines(text: str) -> list[str]:
    """The lines that carry content: no blanks, rules, or fence markers."""
    return [
        line
        for line in text.splitlines()
        if line.strip() and line.strip() != "---" and not line.startswith("```")
    ]


def _assert_clean_parts(upstream: Upstream) -> None:
    """The Discord parts read as one whole digest, the one the email carries."""
    embeds = upstream.discord
    digest = _email_digest(upstream.emails[-1])
    total = len(embeds)
    assert total > 1, "the replay must be long enough to split"

    for n, embed in enumerate(embeds, start=1):
        text = embed["description"]
        where = f"part {n}/{total}"
        assert embed["title"].endswith(f"({n}/{total})")
        assert ("footer" in embed) is (n == total), where
        assert len(text) <= DISCORD_MAX_DESCRIPTION, where
        assert "truncated" not in text and "omitted" not in text, where

        lines = [line for line in text.splitlines() if line.strip()]
        assert lines[0].strip() != "---", f"{where} opens with a bare rule"
        assert lines[-1].strip() != "---", f"{where} ends with a bare rule"
        assert not re.fullmatch(r"#+ .*|\*\*[^*]+\*\*", lines[-1]), (
            f"{where} ends with a header and nothing under it"
        )
        fences = [line for line in lines if line.startswith("```")]
        assert len(fences) % 2 == 0, f"{where} leaves a code block open"
        assert "```json\n```" not in text, f"{where} has an empty code block"

    # Every line arrives whole, once, and in order.
    sent = [line for embed in embeds for line in _lines(embed["description"])]
    assert sent == _lines(digest)


def _commits(settings: Settings) -> int:
    count = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=settings.snapshots_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return int(count.stdout)


@pytest.mark.parametrize("style", ["bold", "heading"])
async def test_long_digest_arrives_clean(
    upstream: Upstream, tmp_path: Path, style: str
) -> None:
    settings = _settings(tmp_path)
    upstream.digest_style = style
    await _seed_then_change(upstream, settings)
    before = _commits(settings)

    await main_module.check_docs(settings)

    _assert_clean_parts(upstream)
    assert (
        upstream.discord[-1]["footer"]["text"] == "+5 new · ~89 modified · -3 removed"
    )
    assert _commits(settings) == before + 1

    # The changes are consumed: the next run has nothing to say.
    sent = len(upstream.discord)
    await main_module.check_docs(settings)
    assert len(upstream.discord) == sent


async def test_long_deferred_list_arrives_clean(
    upstream: Upstream, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, summarizer_max_files=12)
    await _seed_then_change(upstream, settings, docs=200)

    await main_module.check_docs(settings)

    _assert_clean_parts(upstream)
    assert "**Deferred" in _email_digest(upstream.emails[-1])


async def test_failed_group_is_named_not_dropped(
    upstream: Upstream, tmp_path: Path
) -> None:
    """The changelog half ships, and the pages the doc half lost are listed."""
    settings = _settings(tmp_path)
    upstream.down = {"doc"}
    await _seed_then_change(upstream, settings)

    await main_module.check_docs(settings)

    _assert_clean_parts(upstream)
    text = "\n".join(embed["description"] for embed in upstream.discord)
    assert "Thirty releases." in text
    assert "not summarized (API error): 96 file(s)" in text
    assert "`docs__en__guides__topic-000.md`" in text


async def test_model_down_with_every_page_changed_arrives_clean(
    upstream: Upstream, tmp_path: Path
) -> None:
    """The page list for a full-index change: the longest digest there is."""
    settings = _settings(tmp_path, llm_api_key="")
    names = [
        f"{API_DOCS}/docs/en/build-with-claude/section-{n // 40}/page-{n:04}.md"
        for n in range(1600)
    ]
    upstream.pages = {f"{DOCS}/en/overview.md": "one\n"}
    upstream.pages |= {url: f"page {url}\n" for url in names}
    await main_module._seed_baseline(settings)
    upstream.pages = {url: text + "changed\n" for url, text in upstream.pages.items()}

    await main_module.check_docs(settings)

    _assert_clean_parts(upstream)
    assert len(upstream.discord) < DISCORD_MAX_PARTS


async def test_long_diff_in_the_email_says_it_was_cut(
    upstream: Upstream, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    await _seed_then_change(upstream, settings)

    await main_module.check_docs(settings)

    html_part = upstream.emails[-1].get_payload(1)
    assert isinstance(html_part, Message)
    body = html_part.get_payload(decode=True).decode()  # type: ignore[union-attr]
    assert re.search(r"\[[\d,]+ more characters of diff not shown\]", body)
