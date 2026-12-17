import json
import os

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    send_file,
    send_from_directory
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from database import (
    create_database,
    register_user,
    get_user
)

from train_model import train_ai
from predict import detect_anomalies
from report_generator import generate_report
from csv_export import export_results_csv

app = Flask(__name__)

app.secret_key = "***REMOVED***"

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

create_database()

@app.context_processor
def inject_user():

    return {
        "full_name": session.get("full_name", "")
    }

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        user = get_user(username)

        if user:

            stored_password = user[4]

            if check_password_hash(stored_password, password):

                session["username"] = username
                session["full_name"] = user[1]

                return redirect(url_for("dashboard"))

        return "Invalid Username or Password"

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form["full_name"]
        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            return "Passwords do not match!"

        hashed_password = generate_password_hash(password)

        success = register_user(
            full_name,
            username,
            email,
            hashed_password
        )

        if success:
            return redirect(url_for("login"))
        else:
            return "Username or Email already exists!"

    return render_template("register.html")

@app.route("/dashboard")
def dashboard():

    if "username" not in session:
        return redirect(url_for("login"))

    results = None
    training = None
    training_history = None

    # ==========================================
    # LOAD DETECTION RESULTS
    # ==========================================

    if os.path.exists("results/results.json"):

        with open(
            "results/results.json",
            "r"
        ) as file:

            results = json.load(file)

    # ==========================================
    # LOAD TRAINING INFORMATION
    # ==========================================

    if os.path.exists(
        "results/training_info.json"
    ):

        with open(
            "results/training_info.json",
            "r"
        ) as file:

            training = json.load(file)

    # ==========================================
    # LOAD COMPLETE TRAINING HISTORY
    # ==========================================

    if os.path.exists(
        "results/training_history.json"
    ):

        with open(
            "results/training_history.json",
            "r"
        ) as file:

            training_history = json.load(file)

    # ==========================================
    # RENDER DASHBOARD
    # ==========================================

    return render_template(

        "dashboard.html",

        full_name=session.get(
            "full_name"
        ),

        results=results,

        training=training,

        training_history=training_history

    )

@app.route("/upload", methods=["GET", "POST"])
def upload():

    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        if "dataset" not in request.files:
            return "No file selected!"

        file = request.files["dataset"]

        if file.filename == "":
            return "Please choose a CSV file."

        if file.filename.endswith(".csv"):

            filename = secure_filename(file.filename)

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            file.save(filepath)

            session["dataset_name"] = filename
            
            return render_template(
                "upload.html",
                success=True,
                filename=filename
            )

        return "Only CSV files are allowed."

    return render_template("upload.html")

@app.route("/train")
def train():

    if "username" not in session:
        return redirect(url_for("login"))

    return render_template("train.html")

@app.route("/start_training", methods=["POST"])
def start_training():

    if "username" not in session:
        return redirect(url_for("login"))

    upload_folder = app.config["UPLOAD_FOLDER"]

    dataset_name = session.get("dataset_name")

    if not dataset_name:
        return render_template(
            "train.html",
            error="No dataset uploaded!"
        )

    csv_path = os.path.join(
        upload_folder,
        dataset_name
    )

    if not os.path.exists(csv_path):
        return render_template(
            "train.html",
            error="Uploaded dataset not found!"
        )

    try:

        train_ai(csv_path)

        return render_template(
            "train.html",
            success="Model trained successfully!"
        )

    except Exception as e:

        return render_template(
            "train.html",
            error=str(e)
        )

@app.route("/detect", methods=["GET", "POST"])
def detect():

    if "username" not in session:
        return redirect(url_for("login"))

    # --------------------------------
    # Load training information
    # --------------------------------

    training = None

    if os.path.exists("results/training_info.json"):

        with open("results/training_info.json", "r") as file:
            training = json.load(file)


    # --------------------------------
    # POST → START DETECTION
    # --------------------------------

    if request.method == "POST":

        upload_folder = app.config["UPLOAD_FOLDER"]

        # Use the exact dataset uploaded by the user
        dataset_name = session.get("dataset_name")


        if not dataset_name:

            return render_template(
                "detect.html",

                training=training,

                error="No dataset uploaded!"
            )


        csv_path = os.path.join(
            upload_folder,
            dataset_name
        )


        # Verify the actual file exists

        if not os.path.exists(csv_path):

            return render_template(
                "detect.html",

                training=training,

                error="Uploaded dataset file was not found."
            )


        try:

            # Run the actual AI anomaly detection

            results = detect_anomalies(csv_path)


            return render_template(

                "detect.html",

                training=training,

                results=results,

                success=True

            )


        except Exception as e:

            return render_template(

                "detect.html",

                training=training,

                error=str(e)

            )


    # --------------------------------
    # GET → DISPLAY DETECTION PAGE
    # --------------------------------

    return render_template(

        "detect.html",

        training=training

    )

@app.route("/results")
def results():

    if "username" not in session:
        return redirect(url_for("login"))

    training_info = {}
    detection_results = {}

    # Load training information
    if os.path.exists("results/training_info.json"):
        with open("results/training_info.json", "r") as file:
            training_info = json.load(file)

    # Load detection results
    if os.path.exists("results/results.json"):
        with open("results/results.json", "r") as file:
            detection_results = json.load(file)

    return render_template(
        "results.html",
        training=training_info,
        results=detection_results
    )

@app.route("/reports")
def reports():

    if "username" not in session:
        return redirect(url_for("login"))

    results = None
    training = None

    if os.path.exists("results/results.json"):

        with open("results/results.json", "r") as file:

            results = json.load(file)


    if os.path.exists("results/training_info.json"):

        with open("results/training_info.json", "r") as file:

            training = json.load(file)


    return render_template(

        "reports.html",

        results=results,

        training=training

    )

@app.route("/graphs/<filename>")
def graphs(filename):
    return send_from_directory("graphs", filename)

@app.route("/download_report")
def download_report():

    if "username" not in session:
        return redirect(url_for("login"))

    pdf_path = generate_report()

    return send_file(
        pdf_path,
        as_attachment=True
    )

@app.route("/download_csv")
def download_csv():

    if "username" not in session:
        return redirect(url_for("login"))

    csv_path = export_results_csv()

    if csv_path is None:
        return "No detection results available."

    return send_file(
        csv_path,
        as_attachment=True
    )

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)