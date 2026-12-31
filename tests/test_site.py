"""The results site in docs/ is hand-written HTML: check that its pages hold together."""

import json
import re
import struct
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

DOCS = Path(__file__).parents[1] / "docs"
PAGES = sorted(path.name for path in DOCS.glob("*.html"))
PUBLIC_GAMES = ["pac-man.html", "donkey-kong.html"]
HIDDEN_GAMES = sorted(set(PAGES) - set(PUBLIC_GAMES) - {"index.html"})


class Page(HTMLParser):
    def __init__(self, name: str):
        super().__init__()
        self.ids: list[str] = []
        self.refs: list[str] = []
        self.nav: list[str] = []
        self.current: list[str] = []
        self.menus: list[dict] = []
        self.menu_links: list[str] = []
        self.menu_label = ""
        self.link_names: dict[str, str] = {}
        self.h1 = ""
        self.cards: list[str] = []
        self.images: list[dict] = []
        self.headings: list[int] = []
        self.tables: list[tuple[list[str], list[list[str | None]]]] = []
        self._in_games_nav = False
        self._in_menu = False
        self._in_summary = False
        self._nav_link = ""
        self._in_h1 = False
        self._in_cards = False
        self._in_column_name = False
        self.feed((DOCS / name).read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.refs += [attrs[key] for key in ("href", "src") if key in attrs]
        if tag == "nav":
            self._in_games_nav = attrs.get("aria-label") == "Games"
        elif tag == "details" and self._in_games_nav:
            self.menus.append(attrs)
            self._in_menu = True
        elif tag == "summary":
            self._in_summary = self._in_menu
        elif tag == "ul":
            self._in_cards = attrs.get("class") == "cards"
        elif tag == "a":
            if self._in_cards:
                self.cards.append(attrs["href"])
            if self._in_games_nav:
                self.nav.append(attrs["href"])
                self._nav_link = attrs["href"]
                if self._in_menu:
                    self.menu_links.append(attrs["href"])
                if "aria-current" in attrs:
                    self.current.append(attrs["href"])
        elif tag == "img":
            self.images.append(attrs)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.headings.append(int(tag[1]))
            self._in_h1 = tag == "h1"
        elif tag == "table":
            self.tables.append(([], []))
        elif tag == "tr":
            self.tables[-1][1].append([])
        elif tag == "th":
            self.tables[-1][0].append("")
            self._in_column_name = True
        elif tag == "td":
            self.tables[-1][1][-1].append(attrs.get("data-l"))

    def handle_data(self, data):
        if self._in_column_name:
            self.tables[-1][0][-1] += data
        if self._in_summary:
            self.menu_label += data
        if self._nav_link:
            self.link_names[self._nav_link] = data
        if self._in_h1:
            self.h1 += data

    def handle_endtag(self, tag):
        if tag == "nav":
            self._in_games_nav = False
        elif tag == "details":
            self._in_menu = False
        elif tag == "summary":
            self._in_summary = False
        elif tag == "a":
            self._nav_link = ""
        elif tag == "h1":
            self._in_h1 = False
        elif tag == "ul":
            self._in_cards = False
        elif tag == "th":
            self._in_column_name = False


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
def test_pictures_give_their_own_size(name):
    for image in Page(name).images:
        if image["src"].endswith(".png"):
            size = struct.unpack(">II", (DOCS / image["src"]).read_bytes()[16:24])
            assert (int(image["width"]), int(image["height"])) == size, image["src"]


@pytest.mark.parametrize("name", PAGES)
def test_table_cells_carry_the_column_names_phones_show(name):
    for columns, rows in Page(name).tables:
        for row in rows[1:]:
            assert row == [None, *columns[1:]]


@pytest.mark.parametrize("name", PAGES)
def test_every_page_has_the_same_links_between_games(name):
    page = Page(name)
    assert page.nav == Page("index.html").nav
    assert sorted(page.nav) == sorted(["index.html", *PUBLIC_GAMES])
    expected_current = [name] if name == "index.html" or name in PUBLIC_GAMES else []
    assert page.current == expected_current


@pytest.mark.parametrize("name", PAGES)
def test_every_page_has_a_closed_menu_with_the_public_games(name):
    page = Page(name)
    assert len(page.menus) == 1 and "open" not in page.menus[0]
    assert page.menu_links == PUBLIC_GAMES
    assert page.link_names == Page("index.html").link_names
    if name == "index.html" or name in HIDDEN_GAMES:
        assert page.menu_label == "Games"
    else:
        assert page.menu_label == f"Games {page.h1}" and page.link_names[name] == page.h1
    assert "menu.js" in page.refs


def test_home_page_advertises_only_the_public_games_and_keeps_the_old_anchors():
    home = Page("index.html")
    assert sorted(home.cards) == sorted(PUBLIC_GAMES)
    assert {"pac-man", "donkey-kong"} <= set(home.ids)
    assert home.menu_links == PUBLIC_GAMES


def test_hidden_games_stay_reachable_but_are_not_advertised():
    assert HIDDEN_GAMES
    for name in HIDDEN_GAMES:
        assert (DOCS / name).is_file()
        for page in PAGES:
            assert name not in Page(page).menu_links
    assert not any(name in Page("index.html").cards for name in HIDDEN_GAMES)


def _blocks_with_the_level_21_score() -> list[tuple[str, str]]:
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    texts = [("README.md", " ".join(item.split())) for item in re.split(r"\n- |\n\n", readme)]
    for name in PAGES:
        html = (DOCS / name).read_text(encoding="utf-8")
        texts += [(name, text) for text in re.findall(r"<p[^>]*>(.*?)</p>", html, re.S)]
    return [(name, text) for name, text in texts if "98 of 100" in text and "level-21" in text]


def test_the_learned_agents_level_21_score_says_where_it_was_measured():
    blocks = _blocks_with_the_level_21_score()
    assert {name for name, _ in blocks} == {"README.md", "index.html", "pac-man.html"}
    for name, text in blocks:
        assert "in our simulator" in text and "83 of 100" in text and "live MAME" in text, name


def test_the_home_page_gives_the_learned_scores_that_are_on_file():
    home = (DOCS / "index.html").read_text(encoding="utf-8")
    files = ["selection_simulator", "guided_buffer_best_simulator", "guided_buffer_best_live_mame"]
    files += ["mame_fallback_best_simulator", "mame_fallback_best_live_mame"]
    for name in files:
        run = json.loads((DOCS.parent / "reports" / f"pac21_{name}.json").read_text())
        assert f"{run['cleared']} of 100" in home and str(run["mean_lives_lost"]) in home, name
    full = json.loads((DOCS.parent / "reports" / "pacman_full_game_final_test.json").read_text())
    level_2, level_5 = full["games_that_cleared_level"]["2"], full["games_that_cleared_level"]["5"]
    assert f"level 2 in {level_2} of 100 test games and level 5 in {level_5}" in home
