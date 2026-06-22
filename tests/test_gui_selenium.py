import os
import sys
import time
import unittest

# Ensure the project root is on sys.path when tests are executed from the tests/ folder
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

from app import app as flask_app
from auth import db, User, OTP

BASE_URL = "http://localhost:5000"
TEST_EMAIL = "selenium.test.user@example.com"
TEST_PASSWORD = "TestPass123"


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chrome_options = Options()
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--window-size=1280,1024")

        service = Service(ChromeDriverManager().install())
        cls.driver = webdriver.Chrome(service=service, options=chrome_options)
        cls.driver.implicitly_wait(5)
        cls.wait = WebDriverWait(cls.driver, 15)
        cls._ensure_test_user()

    @classmethod
    def tearDownClass(cls):
        cls.driver.quit()

    @classmethod
    def _ensure_test_user(cls):
        with flask_app.app_context():
            existing = User.query.filter_by(email=TEST_EMAIL).first()
            if existing:
                db.session.delete(existing)
                db.session.commit()

            user = User(full_name="Selenium Test User", email=TEST_EMAIL, is_verified=True)
            user.set_password(TEST_PASSWORD)
            db.session.add(user)
            db.session.commit()

    def _get_latest_otp(self, purpose="login", timeout=10):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with flask_app.app_context():
                otp = OTP.query.filter_by(email=TEST_EMAIL, purpose=purpose, used=False).order_by(OTP.created_at.desc()).first()
                if otp:
                    return otp.otp_code
            time.sleep(0.5)
        self.fail(f"OTP for {TEST_EMAIL} not found within {timeout} seconds")

    def test_01_registration_validation(self):
        self.driver.get(f"{BASE_URL}/register")
        self.wait.until(EC.visibility_of_element_located((By.ID, "registerForm")))

        self.driver.find_element(By.ID, "nameInput").send_keys("Test User")
        self.driver.find_element(By.ID, "emailInput").send_keys("invalid-email")
        self.driver.find_element(By.ID, "passInput").send_keys("TestPass123")
        self.driver.find_element(By.ID, "confirmInput").send_keys("TestPass123")
        self.driver.find_element(By.ID, "submitBtn").click()

        email_error = self.driver.find_element(By.ID, "emailError").text
        self.assertIn("valid email", email_error.lower())

    def test_02_navigation_login_register(self):
        self.driver.get(f"{BASE_URL}/login")
        self.wait.until(EC.visibility_of_element_located((By.ID, "loginForm")))

        self.driver.find_element(By.LINK_TEXT, "Create Account").click()
        self.wait.until(EC.url_contains("/register"))
        self.assertIn("Create Your Account", self.driver.page_source)

        self.driver.find_element(By.LINK_TEXT, "Sign In").click()
        self.wait.until(EC.url_contains("/login"))
        self.assertIn("Welcome Back", self.driver.page_source)

    def test_03_login_and_prediction_flow(self):
        self.driver.get(f"{BASE_URL}/login")
        self.wait.until(EC.visibility_of_element_located((By.ID, "loginForm")))

        self.driver.find_element(By.ID, "emailInput").send_keys(TEST_EMAIL)
        self.driver.find_element(By.ID, "passInput").send_keys(TEST_PASSWORD)
        self.driver.find_element(By.ID, "submitBtn").click()

        self.wait.until(EC.url_contains("/verify-otp"))
        otp_code = self._get_latest_otp("login")
        for idx, digit in enumerate(otp_code, start=1):
            self.driver.find_element(By.ID, f"d{idx}").send_keys(digit)

        self.driver.find_element(By.ID, "submitBtn").click()
        self.wait.until(EC.url_to_be(f"{BASE_URL}/"))
        self.assertIn("Predict Price", self.driver.page_source)

        area_input = self.driver.find_element(By.ID, "area")
        area_input.clear()
        area_input.send_keys("4500")
        predict_button = self.wait.until(EC.element_to_be_clickable((By.ID, "predictBtn")))
        self.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", predict_button)
        self.driver.execute_script("arguments[0].click();", predict_button)

        result_price = self.wait.until(EC.visibility_of_element_located((By.ID, "resultPrice")))
        self.assertNotEqual(result_price.text.strip(), "0")

    def test_04_logout_returns_to_login(self):
        self.driver.get(f"{BASE_URL}/")
        self.wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".logout-link")))
        self.driver.find_element(By.CSS_SELECTOR, ".logout-link").click()
        self.wait.until(EC.url_contains("/login"))
        self.assertIn("Login", self.driver.page_source)


if __name__ == "__main__":
    unittest.main()
