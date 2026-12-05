"""Browser tab titles: the search text or the conversation's name comes
first, so one search-page tab can be told from another."""

from __future__ import annotations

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
