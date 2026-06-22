import threading
import time

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.firefox.options import Options as FirefoxOptions
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:5000"
GRID_HUB = "http://localhost:4444/wd/hub"

BROWSERS = [
    {"browserName": "chrome"},
    {"browserName": "firefox"},
]

def run_browser_test(capabilities):
    browser = capabilities["browserName"]
    if browser == "chrome":
        options = ChromeOptions()
    elif browser == "firefox":
        options = FirefoxOptions()
    else:
        raise ValueError(f"Unsupported browser: {browser}")

    options.set_capability("browserName", browser)
    driver = webdriver.Remote(command_executor=GRID_HUB, options=options)
    wait = WebDriverWait(driver, 15)
    try:
        driver.get(f"{BASE_URL}/login")
        wait.until(EC.visibility_of_element_located((By.ID, "loginForm")))
        title = driver.title
        print(f"[{browser}] page title: {title}")
        assert "Login" in title or "House Price" in title
    finally:
        driver.quit()
if __name__ == "__main__":
    threads = []
    for caps in BROWSERS:
        thread = threading.Thread(target=run_browser_test, args=(caps,))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    print("Selenium Grid parallel demo complete.")
