"""Optional Playwright smoke for an already running demo preview."""

import os

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.environ.get("CHROME_BIN"),
        args=["--disable-gpu", "--disable-dev-shm-usage"],
    )
    page = browser.new_page(viewport={"width": 1320, "height": 850})
    errors = []
    qs = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: qs.append(r.post_data_json) if r.url.endswith("/chat") else None,
    )
    page.set_default_timeout(10000)
    page.goto("http://127.0.0.1:8790")
    page.wait_for_selector("#status.ok")
    page.click('#ticks button:has-text("0.85")')
    if os.environ.get("PREVIEW"):
        page.screenshot(path=os.environ["PREVIEW"])
    page.click("#tune")
    assert page.input_value("#system") == ""
    page.fill("#max_tokens", "32")
    page.click("#form .primary")
    page.fill("#msg", "Hello")
    page.click("#send")
    page.wait_for_selector(".redo:enabled")
    page.click("#choose")
    assert "0.85" in page.input_value("#handoff")
    page.click("#dismiss")
    page.click('#ticks button:has-text("0.00")')
    page.click(".sameDraw")
    page.wait_for_selector("#compare[open]")
    assert qs[0]["options"]["seed"] == qs[1]["options"]["seed"]
    assert qs[0]["messages"] == qs[1]["messages"]
    assert [q["options"]["scale"] for q in qs] == [0.85, 0]
    page.click("#closecompare")
    page.click(".redo")
    page.wait_for_selector(".redo:enabled")
    assert qs[-1]["options"]["seed"] != qs[0]["options"]["seed"]
    page.reload()
    page.wait_for_selector(".redo:enabled")
    page.fill("#msg", "Next")
    page.click("#send")
    page.wait_for_selector(".redo:enabled")
    assert [s["role"] for s in qs[-1]["messages"]] == ["user", "assistant", "user"]
    with page.expect_download() as dl:
        page.click("#export")
    assert "0.85" in dl.value.path().read_text()
    page.set_viewport_size({"width": 390, "height": 820})
    page.click("#new", timeout=1000) if page.locator(
        "#new"
    ).is_visible() else page.click("#menu")
    if page.locator("#side.open").count():
        page.click("#new")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
    print("Browser PASS")
