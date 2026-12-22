"""The results site in docs/ is hand-written HTML: check that its pages hold together."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

DOCS = Path(__file__).parents[1] / "docs"
PAGES = sorted(path.name for path in DOCS.glob("*.html"))


class Page(HTMLParser):
    def __init__(self, name: str):
        super().__init__()
        self.ids: list[str] = []
        self.refs: list[str] = []
        self.nav: list[str] = []
        self.current: list[str] = []
        self.cards: list[str] = []
        self.images: list[dict] = []
        self.headings: list[int] = []
        self._in_games_nav = False
        self._in_cards = False
        self.feed((DOCS / name).read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.refs += [attrs[key] for key in ("href", "src") if key in attrs]
        if tag == "nav":
            self._in_games_nav = attrs.get("aria-label") == "Games"
        elif tag == "ul":
            self._in_cards = attrs.get("class") == "cards"
        elif tag == "a":
            if self._in_cards:
                self.cards.append(attrs["href"])
            if self._in_games_nav:
                self.nav.append(attrs["href"])
                if "aria-current" in attrs:
                    self.current.append(attrs["href"])
        elif tag == "img":
            self.images.append(attrs)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.headings.append(int(tag[1]))

    def handle_endtag(self, tag):
        if tag == "nav":
            self._in_games_nav = False
        elif tag == "ul":
            self._in_cards = False


@pytest.mark.parametrize("name", PAGES)
def test_relative_links_anchors_and_pictures_exist(name):
    for ref in Page(name).refs:
        url = urlsplit(ref)
        if url.scheme in {"http", "https"}:
            continue
        assert not url.scheme and not url.netloc and not url.path.startswith("/"), ref
        target = DOCS / (unquote(url.path) or name)
        assert target.is_file(), ref
        if url.fragment:
            assert url.fragment in Page(target.name).ids, ref


@pytest.mark.parametrize("name", PAGES)
def test_pictures_have_alt_text_and_headings_are_in_order(name):
    page = Page(name)
    assert all(image.get("alt") for image in page.images)
    assert page.headings[0] == 1 and page.headings.count(1) == 1
    assert all(b <= a + 1 for a, b in zip(page.headings, page.headings[1:], strict=False))
    assert len(page.ids) == len(set(page.ids))


@pytest.mark.parametrize("name", PAGES)
def test_every_page_has_the_same_links_between_games(name):
    page = Page(name)
    assert page.nav == Page("index.html").nav
    assert sorted(page.nav) == PAGES
    assert page.current == [name]


def test_home_page_has_a_card_for_every_game_and_keeps_the_old_anchors():
    home = Page("index.html")
    assert sorted(home.cards) == [name for name in PAGES if name != "index.html"]
    assert {"pac-man", "donkey-kong"} <= set(home.ids)
