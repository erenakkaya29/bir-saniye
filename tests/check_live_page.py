"""Verify deployed assets and one interaction using a visitor's browser."""
import json
import sys
import time
import urllib.request
from urllib.parse import urljoin

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


def verify(url):
    url = url.rstrip("/") + "/"
    with urllib.request.urlopen(urljoin(url, "data.js"), timeout=30) as reply:
        rows = json.loads(reply.read().decode().split("=", 1)[1].strip().rstrip(";"))["examples"]
    for path in ["voice/greeting.wav", "voice/confirm.wav", *[row["audio"] for row in rows]]:
        with urllib.request.urlopen(urljoin(url, path), timeout=30) as reply:
            assert reply.read(4) == b"RIFF", f"Missing audio at {path}"
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--autoplay-policy=no-user-gesture-required")
    with webdriver.Chrome(options=options) as browser:
        browser.get(url)
        wait = WebDriverWait(browser, 20)
        element = lambda key: browser.find_element(By.ID, key)
        wait.until(lambda _: len(element("playlist").find_elements(By.TAG_NAME, "button")) == len(rows))
        element("start").click()
        wait.until(lambda _: element("interrupt").is_enabled())
        element("interrupt").click()
        wait.until(lambda _: element("latency").text.endswith(" ms"))
        print("Browser interruption:", element("latency").text)
        element("stop").click()
        assert element("sm").text.strip()
        element("tryRule").find_element(By.XPATH, "./ancestor::details/summary").click()
        element("tryRule").click()
        wait.until(lambda _: "Sayıyı tekrar" in element("ruleResult").text)
        print("All recordings and assistant prompts available. Confirmation rule passed.")


if __name__ == "__main__":
    for attempt in range(3):
        try:
            verify(sys.argv[1])
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(8)
