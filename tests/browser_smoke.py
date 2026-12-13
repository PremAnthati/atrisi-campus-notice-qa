"""Verify the actual browser UI using a fresh Chrome profile."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def check_demos(page, url: str) -> None:
    expect.set_options(timeout=30_000)
    page.goto(url, wait_until="domcontentloaded")
    expect(page.get_by_role("heading", name="Campus Notice Q&A")).to_be_visible()
    question = page.get_by_role("textbox", name="Your question")
    long_input = "x" * 301
    question.fill(long_input)
    expect(question).not_to_have_value(long_input)
    question.fill("")

    question.focus()
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Find answer")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_text("Enter a question about a campus notice.")).to_be_visible()

    page.get_by_role("button", name="Single notice").press("Enter")
    expect(page.get_by_text("N03-P01 · Library card applications", exact=True)).to_be_visible()
    expect(page.get_by_text("Not established by the retrieved notices", exact=False)).to_have_count(0)

    page.get_by_role("button", name="Two notices").press("Enter")
    expect(page.get_by_text("N01-P01 · Hostel registration window", exact=True)).to_be_visible()
    expect(page.get_by_text("N02-P01 · Hostel check-in document checklist", exact=True)).to_be_visible()
    expect(page.get_by_text("N03-P01 · Library card applications", exact=True)).to_have_count(0)

    page.get_by_role("button", name="Partial answer").press("Enter")
    expect(page.get_by_text("N01-P01 · Hostel registration window", exact=True)).to_be_visible()
    expect(page.get_by_text("Not established by the retrieved notices — how much is the fee", exact=True)).to_be_visible()
    expect(page.get_by_text("N02-P01 · Hostel check-in document checklist", exact=True)).to_have_count(0)
    expect(page.get_by_text("Search is using keyword matching", exact=False)).to_have_count(0)

    question.fill("What is the last date for student housing applications and what should I submit?")
    question.press("Enter")
    expect(page.get_by_text("N01-P01 · Hostel registration window", exact=True)).to_be_visible()
    expect(page.get_by_text("N02-P01 · Hostel check-in document checklist", exact=True)).to_be_visible()
    expect(page.get_by_text("Not established by the retrieved notices", exact=False)).to_have_count(0)

    question.fill("<b>Sample markup</b>")
    question.press("Enter")
    expect(page.get_by_text("<b>Sample markup</b>", exact=True)).to_be_visible()
    expect(page.locator("b").filter(has_text="Sample markup")).to_have_count(0)
    expect(page.get_by_role("heading", name="Supporting passages")).to_have_count(0)
    expect(page.get_by_test_id("stException")).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def check_checklist(page) -> None:
    page.get_by_text("Registration checklist", exact=True).click()
    expect(page.get_by_role("heading", name="Registration checklist")).to_be_visible()
    topic = page.get_by_role("combobox", name="Registration or application")
    documents = page.get_by_role("checkbox", name="I gathered the required documents")
    steps = page.get_by_role("checkbox", name="I completed the registration steps")

    for passage in ("N01-P01", "N02-P01", "N01-P02"):
        expect(page.get_by_text(f"{passage} ·", exact=False)).to_be_visible()
    expect(documents).not_to_be_checked()
    expect(page.get_by_text("0 of 2 preparation items complete")).to_be_visible()
    documents.press("Space")
    expect(documents).to_be_checked()
    expect(page.get_by_text("1 of 2 preparation items complete")).to_be_visible()

    topic.scroll_into_view_if_needed()
    topic.fill("Bus pass")
    topic.press("ArrowDown")
    topic.press("Enter")
    expect(page.get_by_text("N06-P01 ·", exact=False)).to_be_visible()
    expect(page.get_by_text("The sample notices do not establish this detail.")).to_be_visible()
    expect(documents).to_have_count(0)
    expect(steps).not_to_be_checked()

    topic.scroll_into_view_if_needed()
    topic.fill("Hostel")
    topic.press("ArrowDown")
    topic.press("Enter")
    expect(documents).to_be_checked()
    page.get_by_text("Ask a question", exact=True).click()
    expect(page.get_by_role("textbox", name="Your question")).to_be_visible()
    page.get_by_text("Registration checklist", exact=True).click()
    expect(documents).to_be_checked()
    documents.press("Space")
    expect(documents).not_to_be_checked()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def check_archive(page) -> None:
    archive_url = f"{page.url.split('#', 1)[0]}#notices"
    page.get_by_role("link", name="Browse notices").click()
    expect(page).to_have_url(archive_url)
    cards = page.locator(".notice-card")
    expect(cards).to_have_count(18)
    expect(cards.first).to_contain_text("Transcript request counter")

    page.get_by_role("radio", name="All · 18").press("ArrowRight")
    expect(page.get_by_role("radio", name="Deadlines · 10")).to_be_focused()
    page.keyboard.press("Space")
    expect(cards).to_have_count(10)
    page.get_by_role("radio", name="Fees · 4").click()
    expect(cards).to_have_count(4)
    transcript = cards.first
    excerpt = transcript.get_by_text("An official transcript costs INR 150 per copy.")
    expect(excerpt).to_be_hidden()
    transcript.locator("summary").press("Enter")
    expect(excerpt).to_be_visible()
    transcript.locator("summary").press("Space")
    expect(excerpt).to_be_hidden()

    page.get_by_role("radio", name="All · 18").click()
    expect(cards).to_have_count(18)
    expect(page.get_by_role("heading", name="Answer", exact=True)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def check_evaluation(page) -> None:
    page.get_by_role("link", name="Evaluation").click()
    expect(page.get_by_role("heading", name="Evaluation", exact=True)).to_be_visible()
    table = page.get_by_role("table", name="Retrieval ablation")
    expect(table.get_by_role("row")).to_have_count(5)
    page.get_by_text("Conflict, generation, and public PDF results", exact=True).click()
    expect(page.get_by_text("Public PDFs · 65 documents", exact=False)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--chrome", help="Path to a locally installed Chrome executable.")
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    checks = workspace / ".checks"
    checks.mkdir(exist_ok=True)

    with sync_playwright() as playwright:
        for width, height in ((1280, 900), (390, 844)):
            with TemporaryDirectory(dir=checks) as profile:
                browser = playwright.chromium.launch_persistent_context(
                    profile, headless=True, executable_path=args.chrome,
                    viewport={"width": width, "height": height},
                    is_mobile=width < 500, has_touch=width < 500,
                    args=[f"--disk-cache-dir={profile}/cache", "--disable-component-update"],
                )
                try:
                    page = browser.pages[0]
                    check_demos(page, args.url)
                    check_archive(page)
                    check_checklist(page)
                    check_evaluation(page)
                finally:
                    browser.close()
                print(f"Passed fresh-profile Q&A, checklist, archive, and evaluation checks at {width} × {height}.")


if __name__ == "__main__":
    main()
