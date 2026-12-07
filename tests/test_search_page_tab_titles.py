"""Browser tab titles: the search text comes first, so one search tab can
be told from another."""

from __future__ import annotations

import pytest

from imsg.search_page import html as views


def test_search_title_leads_with_the_search_text() -> None:
    assert views.search_tab_title("mario sent me videos") == "mario sent me videos · Messages"


def test_search_by_filters_alone_is_titled_search() -> None:
    assert views.search_tab_title("") == "Search · Messages"
    assert views.search_tab_title("   ") == "Search · Messages"


def test_long_titles_are_cut_with_an_ellipsis() -> None:
    title = views.tab_title("word " * 40)
    subject = title.removesuffix(" · Messages")
    assert len(subject) <= views.TAB_TITLE_CHARS
    assert subject.endswith("…")


def test_whitespace_in_a_title_is_collapsed() -> None:
    assert views.tab_title("Alice,\n  Bob") == "Alice, Bob · Messages"
    assert views.tab_title("") == "Messages"


def test_titles_are_escaped_in_the_page() -> None:
    ctx = views.PageContext(csrf_token="", timezone="UTC", title=views.search_tab_title("<b>x</b>"))
    assert "<title>&lt;b&gt;x&lt;/b&gt; · Messages</title>" in views.layout(ctx, "")


FAMILY = "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466"
"""Four people joined by three zero-width joiners: one emoji, seven characters."""


@pytest.mark.parametrize(
    "cluster",
    [
        FAMILY,
        "\U0001f1fa\U0001f1f8",  # flag: two regional indicators
        "\U0001f44d\U0001f3fd",  # thumbs up with a skin-tone modifier
        "e\u0301",  # e with a combining accent
        "1\ufe0f\u20e3",  # keycap
    ],
)
def test_a_cut_never_splits_an_emoji_or_accent(cluster: str) -> None:
    """Slide the cluster across the cut point: the kept text never ends
    with a part of it, only with all of it or none of it."""
    cut_somewhere_inside = False
    for padding in range(48, 62):
        title = views.tab_title("a" * padding + cluster + " " + "z" * 40)
        kept = title.removesuffix(" \u00b7 Messages").removesuffix("\u2026")
        assert kept.startswith("a" * 40)
        for size in range(1, len(cluster)):
            assert not kept.endswith(cluster[:size]), (padding, size, ascii(kept))
        cut_somewhere_inside |= padding + len(cluster) > views.TAB_TITLE_CHARS - 1 > padding
    assert cut_somewhere_inside  # the sweep did put the cut point inside the cluster


def test_a_flag_is_not_cut_into_one_regional_indicator() -> None:
    flags = "\U0001f1fa\U0001f1f8" * 3
    title = views.tab_title("a" * 58 + flags)
    kept = title.removesuffix(" \u00b7 Messages").removesuffix("\u2026")
    assert len([c for c in kept if "\U0001f1e6" <= c <= "\U0001f1ff"]) % 2 == 0
