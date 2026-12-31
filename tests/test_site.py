"""The results site in docs/ is hand-written HTML: check that its pages hold together."""

import json
import re
import struct
from collections import Counter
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


def _runs(name: str) -> list[dict]:
    return json.loads((DOCS.parent / "reports" / f"{name}.json").read_text())["runs"]


def _by_screen(run: dict) -> dict[tuple[str, int], tuple[int, int, int]]:
    """Games that reached and cleared each visit of a screen, and the lives lost on the screen."""
    reached, cleared, lost = Counter(), Counter(), Counter()
    for _, _, _, played, lives, *over in run["games"]:
        screens, visits = played.split(), Counter()
        lost.update(lives.split())
        for i, screen in enumerate(screens, 1):
            visits[screen] += 1
            reached[screen, visits[screen]] += 1
            cleared[screen, visits[screen]] += i < len(screens) or over == [False]
    return {at: (n, cleared[at], lost[at[0]]) for at, n in reached.items()}


SCREEN_ROW = re.compile(
    r"<tr><td>(?:<b>)?level (\d) (\w+)(?:, (\w+) times?)?(?:</b>)?</td>"
    r'<td data-l="reached">(\d+)</td><td data-l="cleared">(?:<b>)?(\d+)(?:</b>)?</td>'
    r'<td data-l="lives lost there">(?:in the )?(\d+)',
    re.I,
)


@pytest.mark.parametrize(
    ("page", "report", "screens", "rows"),
    [
        (
            "donkey-kong.html",
            "dkong_level3_conv_full_games",
            {"barrels": 1, "conveyors": 2, "elevators": 3, "rivets": 4},
            16,
        ),
        (
            "donkey-kong-jr.html",
            "dkongjr_level3_full_games",
            {"springboard": 1, "jungle": 2, "chains": 3, "electric": 4},
            8,
        ),
    ],
)
def test_the_screens_of_the_final_tests_are_those_on_file(page, report, screens, rows):
    final = _runs(report)[0]
    assert final["kind"] == "final test"
    on_page = {
        (f"{level}-{screens[screen]}", 2 if visit == "second" else 1): tuple(map(int, counts))
        for level, screen, visit, *counts in SCREEN_ROW.findall((DOCS / page).read_text())
    }
    assert len(on_page) == rows
    assert on_page == _by_screen(final)


def _levels(run: dict) -> list[int]:
    """How many games cleared levels 1, 2, 3 and so on: they got to the next, or ended there."""
    tops = [int(g[3].split()[-1][0]) - 1 + (g[5:] == [False]) for g in run["games"]]
    return [sum(top >= level for top in tops) for level in range(1, max(tops) + 1)]


def test_the_donkey_kong_scores_are_on_file_and_say_live_mame():
    final, practice, _ = _runs("dkong_level3_conv_full_games")
    (_, _, level_3, level_4), games = _levels(final), len(final["games"])
    for name in ("index.html", "donkey-kong.html"):
        html = (DOCS / name).read_text(encoding="utf-8")
        claims = [text for text in re.findall(r"<p>(.*?)</p>", html) if "full test games" in text]
        claim = next(text for text in claims if f"level 3 in {level_3} of {games}" in text)
        assert f"level 4 in {level_4}" in claim and "live MAME" in claim
        assert f"gave {_levels(practice)[2]} of {games} on level 3" in html
    page = (DOCS / "donkey-kong.html").read_text(encoding="utf-8")
    scores = [score for _, score, *_ in final["games"]]
    assert f"scored {int(sum(scores) / games):,} on average and {max(scores):,} at best" in page


def test_the_donkey_kong_jr_scores_are_on_file_and_say_live_mame():
    page = (DOCS / "donkey-kong-jr.html").read_text(encoding="utf-8")
    final, practice = _runs("dkongjr_level3_full_games")
    one, two, three = _levels(final)
    hero = re.search(r"<p>(Junior climbs.*?)</p>", page).group(1)
    assert f"level 1 in {one}, level 2 in {two} and level 3 in {three}" in hero
    assert "100 fresh games in live MAME" in hero
    assert f"cleared level 3 in {_levels(practice)[2]}" in page


def test_the_readme_gives_the_final_tests_on_file():
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    assert "final test once, in live MAME" in readme
    for name in ("dkong_level3_conv_full_games", "dkongjr_level3_full_games"):
        levels = _levels(_runs(name)[0])
        assert ", ".join(f"level {i}: {n}" for i, n in enumerate(levels, 1)) in readme


def _cleared(run: dict) -> str:
    return f"{sum(game[1] for game in run['games'])} of {len(run['games'])}"


def test_the_direct_starts_on_the_pages_are_on_file():
    page = (DOCS / "donkey-kong.html").read_text(encoding="utf-8")
    old, new = [], []
    for run in _runs("dkong_conveyors_direct_starts"):
        (new if "l345" in run["net"] else old).append(sum(game[1] for game in run["games"]))
    assert "{}, {} and {} of 100 direct starts".format(*new) in page
    assert "against {}, {} and {} for the old net".format(*old) in page
    visits = [
        sum(g[1] for g in run["games"]) for run in _runs("dkong_later_barrel_visits_direct_starts")
    ]
    assert "{} of 100 direct starts, and level 5's second and third in {} and {}".format(
        *visits
    ) in page

    page = (DOCS / "donkey-kong-jr.html").read_text(encoding="utf-8")
    for run in _runs("dkongjr_direct_starts"):
        cleared, lost = _cleared(run), sum(game[2] for game in run["games"])
        # Two runs are not on the page by seeds: an earlier version of the springboard's rules,
        # and level 1's rules on a later level.
        if run["seeds"] == "642000-642199":
            continue
        if cleared.startswith("0 "):
            assert f"clears {cleared} tries" in page
            continue
        (text,) = {t for t in re.findall(r"<p>(.*?)</p>", page) if run["seeds"] in t}
        assert re.search(
            rf"cleared {cleared}[^.]* seeds {run['seeds']},? with {lost} lives lost", text
        )
