"""Take screenshots of the running Streamlit app, so the UI can be checked
without a browser extension. Not part of the chatbot itself.

Start the app first:  streamlit run app.py --server.headless true
Then run:             python tools/screenshot_ui.py "question one" "question two"
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).parent.parent / "screenshots"
OUT.mkdir(exist_ok=True)

questions = sys.argv[1:]


def wait_until_idle(page):
    """Wait until Streamlit stops showing its 'running' indicator."""
    page.wait_for_timeout(2000)
    # The first load can be slow while the embedding model loads.
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120000)
    page.wait_for_timeout(1500)


with sync_playwright() as p:
    browser = p.chromium.launch()
    # Streamlit scrolls inside its own box, so full_page screenshots miss
    # content. A very tall window shows everything instead.
    for name, size in [("desktop", (1400, 900)), ("mobile", (390, 844))]:
        page = browser.new_page(viewport={"width": size[0], "height": size[1]})
        errors = []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(URL)
        page.wait_for_selector('[data-testid="stApp"]', timeout=60000)
        wait_until_idle(page)
        page.screenshot(path=OUT / f"{name}_start.png")

        for question in questions:
            box = page.locator('[data-testid="stChatInput"] textarea')
            box.fill(question)
            box.press("Enter")
            wait_until_idle(page)

        if questions:
            page.set_viewport_size({"width": size[0], "height": 2400})
            page.wait_for_timeout(1000)
            page.screenshot(path=OUT / f"{name}_answers.png")
            # Open the last answer's sources section.
            expanders = page.locator('[data-testid="stExpander"] summary').all()
            if expanders:
                expanders[-1].click()
                page.wait_for_timeout(1000)
            page.screenshot(path=OUT / f"{name}_sources.png")

        exceptions = page.locator('[data-testid="stException"]').all_inner_texts()
        print(f"{name}: console errors={errors[:3]} app errors={exceptions[:2]}")
        page.close()
    browser.close()
print("Saved to", OUT)
