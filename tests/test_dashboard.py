"""Every dashboard page renders from the saved results without an error."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
PAGES = ["Overview", "Task 1: comments", "Task 2: transcripts", "Task 3: classifiers", "Task 4: features",
         "Impact", "Requirements", "Try it"]


# Run the app on one page. The address ?page=<title> shows that page directly
def open_page(page):
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params["page"] = page
    return app.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    app = open_page(page)
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.metric) or len(app.dataframe) or len(app.text_area)


def test_try_it_flags_a_misleading_claim():
    app = open_page("Try it")
    app.text_area[0].set_value("This supplement guarantees pregnancy. Write to me at coach@example.com.").run()
    assert not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert "Contradicted" in shown
    assert ":blue-background[supplement]" in shown   # the matched word is highlighted
    assert "coach@example.com" not in " ".join(c.value for c in app.code)
