# auth.py

import os, random, string, smtplib, re
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()

# ── Gmail Config ─────────────────────────────────
# These are set in email_config.py
from email_config import SENDER_EMAIL, SENDER_PASSWORD

MAX_ATTEMPTS  = 3
BLOCK_MINUTES = 20


def is_valid_email(email):
    if not email or len(email) > 200:
        return False
    pattern = r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,6}$'
    if not re.match(pattern, email):
        return False
    parts = email.split('@')
    if len(parts) != 2 or '.' not in parts[1] or '..' in email:
        return False
    return True


def send_email(to_email, subject, html_body, plain_text):
    """Send real Gmail email. Falls back to terminal if not configured."""
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        print(f"\n{'='*50}")
        print(f"  TO      : {to_email}")
        print(f"  SUBJECT : {subject}")
        print(f"  {plain_text}")
        print(f"{'='*50}\n")
        return True, "terminal"

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"HousePriceAI <{SENDER_EMAIL}>"
        msg["To"]      = to_email
        msg.attach(MIMEText(plain_text, "plain"))
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as s:
            s.ehlo()
            s.starttls()
            s.login(SENDER_EMAIL, SENDER_PASSWORD)
            s.sendmail(SENDER_EMAIL, to_email, msg.as_string())

        print(f"  Email sent to {to_email}")
        return True, "sent"

    except Exception as e:
        print(f"\n  Email failed: {e}")
        print(f"  OTP (terminal fallback) for {to_email}: {plain_text}\n")
        return False, "failed"


def send_otp_email(to_email, otp_code, purpose="verify", name="User"):
    if purpose == "verify":
        subject = "HousePriceAI — Verify Your Account"
        action  = "activate your account"
    elif purpose == "login":
        subject = "HousePriceAI — Your Login OTP"
        action  = "login to your account"
    else:
        subject = "HousePriceAI — Your OTP Code"
        action  = "continue"

    plain = f"""
        Hello {name},
        This is system generated OTP for account login.
        Your OTP Code: {otp_code}
        Valid for 3 minutes.
        Do not share this OTP.
        House Price Prediction System
        """

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:480px;margin:0 auto;
                background:#0d1b2e;color:#e2e8f0;padding:36px;border-radius:16px;border:1px solid #1a3050;">
      <div style="text-align:center;margin-bottom:24px;">
        <div style="width:48px;height:48px;background:linear-gradient(135deg,#1a6fa8,#3b9edd);
            border-radius:12px;display:flex;align-items:center;justify-content:center;
            margin:0 auto;font-family:monospace;font-size:20px;font-weight:700;color:#fff;">H</div>
        <h2 style="margin:0;font-family:monospace;
                   font-size:17px;color:#5bb8f5;">
          House Price Prediction System
        </h2>
      </div>
      <p style="color:#94a3b8;">
        Hello <strong style="color:#e2e8f0;">{name}</strong>,
      </p>
      <p style="color:#94a3b8;margin-bottom:24px;">
        This is a system generated OTP for the House Price Prediction System to login.
      </p>
        <div style="display:inline-block;background:#132338;border:2px solid #3b9edd;
                    border-radius:14px;padding:18px 40px;">
          <span style="font-size:36px;font-weight:700;font-family:monospace;
                       letter-spacing:10px;color:#5bb8f5;">{otp_code}</span>
        </div>
      </div>
      <p style="text-align:center;color:#64748b;font-size:13px;">
        Expires in <strong style="color:#f472b6;">2 minutes</strong>.
        Do not share this OTP with anyone.
      </p>
      <hr style="border:none;border-top:1px solid #1a3050;margin:24px 0;">
      <p style="text-align:center;color:#475569;font-size:12px;margin:0;">
        House Price Prediction System Security
      </p>
    </div>"""

    return send_email(to_email, subject, html, plain)


def send_security_alert_email(to_email, name):
    subject = "HousePriceprediction system — Security Alert: Account Blocked"
    plain = (f"Hello {name},\n\n"
             f"Your account was blocked after 3 failed login attempts.\n"
             f"It will unblock automatically after 20 minutes.\n"
             f"If this was not you, change your password immediately.\n\n"
             f"— HousePricepreduction Security")

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:480px;margin:0 auto;
                background:#0d1b2e;color:#e2e8f0;padding:36px;border-radius:16px;border:1px solid #1a3050;">
      <div style="text-align:center;margin-bottom:20px;">
        <div style="width:48px;height:48px;background:linear-gradient(135deg,#1a6fa8,#3b9edd);
            border-radius:12px;display:flex;align-items:center;justify-content:center;
            margin:0 auto;font-family:monospace;font-size:20px;font-weight:700;color:#fff;">H</div>
        <h2 style="margin:8px 0 4px;font-family:monospace;color:#5bb8f5;">HousePriceprediction</h2>
      </div>
      <div style="background:#2d1515;border:1px solid #ef4444;border-radius:10px;padding:12px;text-align:center;margin-bottom:20px;">
        <strong style="color:#f87171;">Security Alert — Account Blocked</strong>
      </div>
      <p style="color:#94a3b8;">Hello <strong style="color:#e2e8f0;">{name}</strong>,</p>
      <p style="color:#94a3b8;">Your account was blocked after <strong style="color:#f87171;">3 consecutive wrong password attempts</strong>.</p>
      <p style="color:#94a3b8;margin-top:12px;">Account will unblock automatically after <strong style="color:#e2e8f0;">20 minutes</strong>.</p>
      <p style="color:#94a3b8;margin-top:12px;">If this was not you, please change your password immediately.</p>
      <hr style="border:none;border-top:1px solid #1a3050;margin:20px 0;">
      <p style="text-align:center;color:#475569;font-size:12px;">HousePriceprediction Security — {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
    </div>"""

    return send_email(to_email, subject, html, plain)


# ── Models ───────────────────────────────────────
class User(db.Model):
    __tablename__ = "users"
    id              = db.Column(db.Integer, primary_key=True)
    full_name       = db.Column(db.String(100), nullable=False)
    email           = db.Column(db.String(150), unique=True, nullable=False)
    password_hash   = db.Column(db.String(256), nullable=False)
    is_verified     = db.Column(db.Boolean, default=False)
    failed_attempts = db.Column(db.Integer, default=0)
    blocked_until   = db.Column(db.DateTime, nullable=True)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, raw):
        self.password_hash = generate_password_hash(raw)

    def check_password(self, raw):
        return check_password_hash(self.password_hash, raw)

    def is_blocked(self):
        if self.blocked_until and datetime.utcnow() < self.blocked_until:
            return True
        if self.blocked_until and datetime.utcnow() >= self.blocked_until:
            self.failed_attempts = 0
            self.blocked_until   = None
            db.session.commit()
        return False

    def block_minutes_remaining(self):
        if self.blocked_until:
            delta = self.blocked_until - datetime.utcnow()
            return max(1, int(delta.total_seconds() / 60) + 1)
        return 0

    def record_failed_attempt(self):
        self.failed_attempts += 1
        if self.failed_attempts >= MAX_ATTEMPTS:
            self.blocked_until   = datetime.utcnow() + timedelta(minutes=BLOCK_MINUTES)
            self.failed_attempts = 0
            db.session.commit()
            return True
        db.session.commit()
        return False

    def reset_attempts(self):
        self.failed_attempts = 0
        self.blocked_until   = None
        db.session.commit()


class OTP(db.Model):
    __tablename__ = "otps"
    id         = db.Column(db.Integer, primary_key=True)
    email      = db.Column(db.String(150), nullable=False)
    otp_code   = db.Column(db.String(6),   nullable=False)
    purpose    = db.Column(db.String(20),  default="verify")
    created_at = db.Column(db.DateTime,    default=datetime.utcnow)
    expires_at = db.Column(db.DateTime)
    used       = db.Column(db.Boolean,     default=False)

    def is_expired(self):
        return datetime.utcnow() > self.expires_at


def generate_otp():
    return ''.join(random.choices(string.digits, k=6))


def create_otp(email, purpose="verify", expiry_minutes=3):
    OTP.query.filter_by(email=email, purpose=purpose, used=False).delete()
    db.session.commit()
    code = generate_otp()
    db.session.add(OTP(
        email=email, otp_code=code, purpose=purpose,
        expires_at=datetime.utcnow() + timedelta(minutes=expiry_minutes)
    ))
    db.session.commit()
    return code


def verify_otp(email, code, purpose="verify"):
    otp = OTP.query.filter_by(email=email, otp_code=code, purpose=purpose, used=False).first()
    if not otp:
        return False, "Invalid OTP. Please try again."
    if otp.is_expired():
        return False, "OTP has expired. Please request a new one."
    otp.used = True
    db.session.commit()
    return True, "OTP verified!"
