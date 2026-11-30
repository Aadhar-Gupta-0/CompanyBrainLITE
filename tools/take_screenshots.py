"""Take the screenshots used in ``overview.pdf`` (development tool).

Start the app first (``streamlit run app.py --server.port 8517``), then::

    python tools/take_screenshots.py

Requires the ``playwright`` package; it drives the Google Chrome that is
already installed, so no extra browser download is needed.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


BASE_URL = "http://localhost:8517"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
VIEWPORT = {"width": 1400, "height": 900}


def wait_for_app(page):
    """Wait until Streamlit has finished running the page script."""
    page.wait_for_selector("h1", timeout=30000)
    page.wait_for_timeout(1500)
    page.wait_for_function(
        "!document.querySelector('[data-testid=\"stStatusWidget\"]')",
        timeout=30000)
    page.wait_for_timeout(1000)


def capture(page, path, name, prepare=None):
    """Open ``path``, optionally interact with it, and save a screenshot."""
    page.goto(BASE_URL + path)
    wait_for_app(page)
    if prepare:
        prepare(page)
        wait_for_app(page)
    target = OUTPUT_DIR / f"{name}.png"
    page.screenshot(path=str(target))
    print("saved", target)


def open_trace(page):
    """Expand the agent's trace on the Ask page."""
    page.get_by_text("How the agent worked").first.click()


def run_evaluation(page):
    """Press Run evaluation; use a tall window so the results fit."""
    page.get_by_role("button", name="Run evaluation").click()
    wait_for_app(page)
    page.set_viewport_size({"width": 1400, "height": 1900})
    page.wait_for_timeout(1500)


def select_in_graph(page):
    """Select one person in the graph canvas so its links are shown."""
    page.set_viewport_size({"width": 1400, "height": 1180})
    page.wait_for_timeout(1500)
    frame = page.frame_locator("iframe").first
    frame.locator("canvas").wait_for()
    page.frames[-1].evaluate("select('ent:Jonas Weber')")
    page.wait_for_timeout(800)


def reset_size(page):
    """Return to the normal window size after a tall screenshot."""
    page.set_viewport_size(VIEWPORT)


def main():
    """Capture every page of the app."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1.5,
                                color_scheme="light")
        capture(page, "/?q=How+quickly+are+expense+claims+paid+back%3F",
                "search")
        capture(page, "/ask?q=Who+owns+the+payments+integration+and+when+"
                      "is+the+launch%3F", "ask", open_trace)
        capture(page, "/insights", "insights")
        capture(page, "/graph", "graph", select_in_graph)
        reset_size(page)
        capture(page, "/evaluation", "evaluation", run_evaluation)
        dark = browser.new_page(viewport=VIEWPORT, device_scale_factor=1.5,
                                color_scheme="dark")
        capture(dark, "/?q=Why+was+the+API+down+in+October%3F",
                "search_dark")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
