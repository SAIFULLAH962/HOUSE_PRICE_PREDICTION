# app.py — HousePriceAI

import os, sys, socket
from datetime import timedelta
from flask import (Flask, render_template, request,
                   jsonify, redirect, url_for, session, make_response)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import *
from auth import (db, User, OTP, create_otp, verify_otp,
                  is_valid_email, send_otp_email, send_security_alert_email)

app = Flask(__name__)

app.secret_key = "HPP_SecureKey_2024!XyZ#987"

app.config["SESSION_PERMANENT"] = False
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "instance", "users.db")
app.config["SQLALCHEMY_DATABASE_URI"] = "mysql+pymysql://root:@localhost/house_price_ai"
os.makedirs(os.path.join(os.path.dirname(__file__), "instance"), exist_ok=True)
db.init_app(app)

@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response
# Load ML Model
try:
    from src.predict import load_model_and_scaler, predict_with_confidence
    MODEL, SCALER = load_model_and_scaler()
    print("  ML Model loaded.")
except Exception as e:
    print(f"  Model not loaded: {e}")
    MODEL, SCALER = None, None

with app.app_context():
    db.create_all()
    print("  Database ready.")


def logged_in():
    return session.get("user_id") is not None

def current_user():
    uid = session.get("user_id")
    return User.query.get(uid) if uid else None



# ══════════════════════════════════════════════════
#  REGISTER — /register
# ══════════════════════════════════════════════════
@app.route("/register", methods=["GET", "POST"])
def register():
    # If already logged in go to main app
    if logged_in():
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email     = request.form.get("email", "").strip().lower()
        password  = request.form.get("password", "")
        confirm   = request.form.get("confirm_password", "")

        if not full_name or not email or not password or not confirm:
            return jsonify({"status": "error", "message": "All fields are required."})

        if not is_valid_email(email):
            return jsonify({"status": "error",
                            "message": "Please enter a valid email (e.g. user@gmail.com)."})

        if password != confirm:
            return jsonify({"status": "error", "message": "Passwords do not match."})

        if len(password) < 6:
            return jsonify({"status": "error",
                            "message": "Password must be at least 6 characters."})

        if User.query.filter_by(email=email).first():
            return jsonify({"status": "error",
                            "message": "Email already registered. Please login."})

        user = User(full_name=full_name, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        otp_code = create_otp(email, purpose="verify")
        send_otp_email(email, otp_code, purpose="verify", name=full_name)
        print(f"\n  REGISTER OTP for {email} : {otp_code}\n")

        session["pending_email"]   = email
        session["pending_purpose"] = "verify"

        return jsonify({
            "status":   "otp_sent",
            "message":  f"OTP sent to {email}. Check your inbox.",
            "redirect": url_for("verify_otp_page")
        })

    # GET → show register page
    return render_template("register.html")


# ══════════════════════════════════════════════════
#  LOGIN — /login
# ══════════════════════════════════════════════════
@app.route("/login", methods=["GET", "POST"])
def login():
    if logged_in():
        response = redirect(url_for("index"))
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"]        = "no-cache"
        response.headers["Expires"]       = "0"
        return response

    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not is_valid_email(email):
            return jsonify({"status": "error",
                            "message": "Please enter a valid email address."})

        user = User.query.filter_by(email=email).first()

        if not user:
            return jsonify({"status": "error",
                            "message": "No account found. Please register first."})

        # Blocked check
        if user.is_blocked():
            mins = user.block_minutes_remaining()
            return jsonify({"status": "error",
                            "message": f"Account blocked for {mins} more minute(s). Security alert sent to your email."})

        # Wrong password
        if not user.check_password(password):
            just_blocked = user.record_failed_attempt()

            if just_blocked:
                send_security_alert_email(user.email, user.full_name)
                print(f"\n  BLOCKED: {email} — 3 wrong passwords")
                print(f"  by using this password user can login to their account\n")
                return jsonify({"status": "error",
                                "message": f"Account blocked for 20 minutes. Security alert sent to {email}."})

            remaining = 3 - user.failed_attempts
            return jsonify({"status": "error",
                            "message": f"Wrong password. {remaining} attempt(s) left before block."})

        # Not verified
        if not user.is_verified:
            otp_code = create_otp(email, purpose="verify")
            send_otp_email(email, otp_code, purpose="verify", name=user.full_name)
            print(f"\n  VERIFY OTP for {email} : {otp_code}\n")
            session["pending_email"]   = email
            session["pending_purpose"] = "verify"
            return jsonify({"status": "otp_sent",
                            "message": "Account not verified. OTP sent to your email.",
                            "redirect": url_for("verify_otp_page")})

        # All good — send login OTP
        user.reset_attempts()
        otp_code = create_otp(email, purpose="login")
        send_otp_email(email, otp_code, purpose="login", name=user.full_name)
        print(f"\n  LOGIN OTP for {email} : {otp_code}\n")

        session["pending_email"]   = email
        session["pending_purpose"] = "login"

        return jsonify({"status": "otp_sent",
                        "message": f"OTP sent to {email}. Check your inbox.",
                        "redirect": url_for("verify_otp_page")})

    return render_template("login.html")


# ══════════════════════════════════════════════════
#  VERIFY OTP — /verify-otp
# ══════════════════════════════════════════════════
@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp_page():

    email = session.get("pending_email")
    purpose = session.get("pending_purpose", "verify")

    # If no pending session → redirect login
    if not email:
        return redirect(url_for("login"))

    if request.method == "POST":

        digits = [request.form.get(f"d{i}", "") for i in range(1, 7)]
        code = "".join(digits)

        success, message = verify_otp(email, code, purpose)

        if not success:
            return jsonify({
                "status": "error",
                "message": message
            })

        user = User.query.filter_by(email=email).first()

        if not user:
            return jsonify({
                "status": "error",
                "message": "User not found"
            })

        # Verify account
        if purpose == "verify":
            user.is_verified = True
            db.session.commit()
            session.clear()
            return jsonify({
                "status": "success",
                "message": "Account verified! Please login to continue.",
                "redirect": url_for("login")
            })

        elif purpose == "login":
            session.clear()
            session["user_id"] = user.id
            session["user_name"] = user.full_name
            return jsonify({
                "status": "success",
                "message": "Login successful! Redirecting...",
                "redirect": url_for("index")
            })

    response = make_response(render_template(
        "verify_otp.html",
        email=email,
        purpose=purpose
    ))

    # Prevent back button cache
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


# ══════════════════════════════════════════════════
#  RESEND OTP
# ══════════════════════════════════════════════════
@app.route("/resend-otp", methods=["POST"])
def resend_otp():
    email   = session.get("pending_email")
    purpose = session.get("pending_purpose", "verify")
    if not email:
        return jsonify({"status": "error", "message": "Session expired."})

    user     = User.query.filter_by(email=email).first()
    name     = user.full_name if user else "User"
    otp_code = create_otp(email, purpose=purpose)
    send_otp_email(email, otp_code, purpose=purpose, name=name)
    print(f"\n  RESENT OTP for {email} : {otp_code}\n")

    return jsonify({"status": "success", "message": f"New OTP sent to {email}."})


# ══════════════════════════════════════════════════
#  LOGOUT
# ══════════════════════════════════════════════════
@app.route("/logout")
def logout():
    session.clear()

    response = redirect(url_for("login"))

    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


# ══════════════════════════════════════════════════
#  MAIN APP — Protected
# ══════════════════════════════════════════════════
@app.route("/")
def index():

    if "user_id" not in session:
        return redirect(url_for("login"))

    response = make_response(
        render_template("index.html", user=current_user())
    )

    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


@app.route("/predict", methods=["POST"])
def predict():
    if not logged_in():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        input_data = {
            "area":             float(request.form.get("area", 2000)),
            "bedrooms":         int(request.form.get("bedrooms", 3)),
            "bathrooms":        int(request.form.get("bathrooms", 2)),
            "stories":          int(request.form.get("stories", 2)),
            "parking":          int(request.form.get("parking", 1)),
            "mainroad":         request.form.get("mainroad", "no"),
            "guestroom":        request.form.get("guestroom", "no"),
            "basement":         request.form.get("basement", "no"),
            "hotwaterheating":  request.form.get("hotwaterheating", "no"),
            "airconditioning":  request.form.get("airconditioning", "no"),
            "prefarea":         request.form.get("prefarea", "no"),
            "furnishingstatus": request.form.get("furnishingstatus", "unfurnished"),
        }
        if MODEL is None:
            return jsonify({"error": "Model not loaded."}), 500
        result          = predict_with_confidence(input_data, MODEL, SCALER)
        result["status"] = "success"
        result["input"]  = input_data
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 400


# ══════════════════════════════════════════════════
#  START
# ══════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "YOUR_IP"

    print("\n" + "="*50)
    print("  HousePricepredictionSystem - Server Running")
    print("="*50)
    print(f"  PC     : http://localhost:5000")
    print(f"  Mobile : http://{local_ip}:5000")
    print("="*50 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=True)  