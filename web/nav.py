"""The table of contents: one place that defines every page, section number and anchor.

The sidebar, the page headings and the cross-references all read it, so a section
can be renamed or moved without breaking a link.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    """One page of the site: its module, address, number, title, icon and sections."""

    key: str  # module name in views/
    url: str  # url path ("" for the home page)
    number: int
    title: str
    icon: str
    sections: tuple[tuple[str, str], ...]  # (anchor, title)


PAGES: tuple[Page, ...] = (
    Page(
        "intro",
        "",
        1,
        "Introduction",
        ":material/home:",
        (
            ("s1-1", "The problem"),
            ("s1-2", "Why it matters"),
            ("s1-3", "Our approach"),
            ("s1-4", "The answer in one figure"),
            ("s1-5", "Contributions"),
        ),
    ),
    Page(
        "tasks",
        "tasks",
        2,
        "Model & tasks",
        ":material/database:",
        (
            ("s2-1", "The model"),
            ("s2-2", "Needle-in-a-haystack tasks"),
            ("s2-3", "Validation and test"),
            ("s2-4", "Real text and perplexity"),
            ("s2-5", "Checking our engine"),
        ),
    ),
    Page(
        "methods",
        "methods",
        3,
        "Methods",
        ":material/science:",
        (
            ("s3-1", "What the cache stores"),
            ("s3-2", "Forgetting the oldest: sliding window"),
            ("s3-3", "Following attention: heavy hitters"),
            ("s3-4", "Asking the question first: SnapKV"),
            ("s3-5", "Rounding instead of forgetting: quantization"),
            ("s3-6", "Watch a method choose"),
        ),
    ),
    Page(
        "results",
        "results",
        4,
        "Results",
        ":material/insights:",
        (
            ("s4-1", "Accuracy against memory"),
            ("s4-2", "Key observations"),
            ("s4-3", "Where the needle was"),
            ("s4-4", "Ablations"),
            ("s4-5", "Real text and perplexity"),
            ("s4-6", "Against vLLM"),
            ("s4-7", "Speed"),
            ("s4-8", "Interpretation"),
        ),
    ),
    Page(
        "demo",
        "demo",
        5,
        "Try it",
        ":material/play_circle:",
        (("s5-1", "Ask a document a question"),),
    ),
    Page(
        "errors",
        "errors",
        6,
        "Error analysis",
        ":material/travel_explore:",
        (
            ("s6-1", "Five kinds of mistakes"),
            ("s6-2", "Mistakes by method"),
            ("s6-3", "Read the wrong answers"),
            ("s6-4", "Checking the categories"),
        ),
    ),
    Page(
        "decisions",
        "decisions",
        7,
        "Decisions",
        ":material/fact_check:",
        (
            ("s7-1", "Choices by stage"),
            ("s7-2", "How the project evolved"),
            ("s7-3", "Decision log"),
        ),
    ),
    Page(
        "method",
        "method",
        8,
        "Method & limits",
        ":material/functions:",
        (
            ("s8-1", "Notation"),
            ("s8-2", "Memory and quantization formulas"),
            ("s8-3", "Statistics"),
            ("s8-4", "Limits"),
            ("s8-5", "Ethics"),
            ("s8-6", "Reproduce every number"),
        ),
    ),
    Page("report", "report", 9, "Report", ":material/description:", (("s9-1", "The written report"),)),
)

BY_KEY = {p.key: p for p in PAGES}


def section_title(key: str, anchor: str) -> str:
    """Numbered title of a section, e.g. "4.2 Key observations"."""
    page = BY_KEY[key]
    for i, (a, title) in enumerate(page.sections, 1):
        if a == anchor:
            return f"{page.number}.{i} {title}"
    raise KeyError(anchor)


def link(key: str, anchor: str | None = None) -> str:
    """A relative link to a page, optionally to one of its sections."""
    page = BY_KEY[key]
    href = f"/{page.url}" if page.url else "/"
    return href + (f"#{anchor}" if anchor else "")
