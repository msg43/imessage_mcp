"""Date boxes that hold the last year move on with the calendar.

The page fills From and To when it loads. A tab left open past midnight
used to send yesterday's To, so messages from the new day were left out
with nothing on the page to say so. The server marks such boxes and the
page script moves them on when the form is sent."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

import imsg.search_page.html as views

TZ = "America/New_York"
APP_JS = Path(views.__file__).parent / "static" / "app.js"
CTX = views.PageContext(csrf_token="", timezone=TZ)


def _marks(html: str) -> list[tuple[str, str]]:
    return re.findall(r'data-last-year="(\w+)" data-tz="([^"]+)"', html)


@pytest.fixture(autouse=True)
def fixed_last_year(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(views, "last_year", lambda _tz: (date(2025, 12, 29), date(2026, 12, 29)))


def test_only_boxes_that_hold_the_last_year_are_marked() -> None:
    both = [("from", TZ), ("to", TZ)]
    assert _marks(views.new_search_form(CTX)) == both
    assert _marks(views.date_boxes("2025-12-29", "2026-12-29", timezone=TZ)) == both
    for typed in (("", ""), ("2026-01-01", "2026-12-29"), ("2025-12-29", "2026-12-28")):
        assert _marks(views.date_boxes(*typed, timezone=TZ)) == []


def test_results_and_the_timeline_mark_their_own_boxes() -> None:
    """Results opened yesterday are searched from again today, too."""
    results = views.search_page(
        CTX, form=views.new_search(TZ, query="lumber"), status=None, results="", error="x",
        semantic_url=None, search_key=None,
    )
    assert len(_marks(results)) == 2
    timeline = views.timeline_page(
        CTX, form=views.BrowseForm(date_from="2025-12-29", date_to="2026-12-29"), heading="",
        day_counts=[], rows_html="", next_url=None, error=None,
    )
    own = timeline[timeline.index('<form class="browse-form"') :]
    assert len(_marks(own[: own.index("</form>")])) == 2


NODE = shutil.which("node")
RUN_SUBMIT = """
const fs = require("fs"), vm = require("vm");
const [script, now] = process.argv.slice(1);
const handlers = [];
const RealDate = Date;
class FixedDate extends RealDate { constructor(...a) { super(...(a.length ? a : [now])); } }
const document = {
  addEventListener: (type, fn) => { if (type === "submit") handlers.push(fn); },
  querySelector: () => null, querySelectorAll: () => [], getElementById: () => null,
};
const window = { addEventListener() {}, location: { origin: "" } };
vm.runInNewContext(fs.readFileSync(script, "utf8"), { document, window, Intl, Date: FixedDate, Number });
const boxes = ["from", "to"].map((end) => ({
  dataset: { lastYear: end, tz: "America/New_York" }, sent: null,
  setAttribute(name, value) { if (name === "value") this.sent = value; },
}));
const form = { querySelectorAll: (s) => (s === "input[data-last-year]" ? boxes : []) };
handlers.forEach((fn) => fn({ target: form }));
console.log(JSON.stringify(boxes.map((b) => b.sent)));
"""


@pytest.mark.skipif(NODE is None, reason="needs node to run the page script")
@pytest.mark.parametrize(
    ("now", "sent"),
    [
        ("2026-12-30T05:01:00Z", ["2025-12-30", "2026-12-30"]),  # 00:01 in New York
        ("2026-12-30T04:59:00Z", ["2025-12-29", "2026-12-29"]),  # 23:59 the day before
        ("2027-01-01T12:00:00Z", ["2026-01-01", "2027-01-01"]),
        ("2028-02-29T12:00:00Z", ["2027-02-28", "2028-02-29"]),
    ],
)
def test_the_page_script_sends_the_last_year_as_of_now(now: str, sent: list[str]) -> None:
    assert NODE is not None
    done = subprocess.run(
        [NODE, "-e", RUN_SUBMIT, str(APP_JS), now], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == sent
