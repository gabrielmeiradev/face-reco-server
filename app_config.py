import argparse
import os
import uuid
from pyngrok import ngrok
from PIL import ImageFont

# Defaults (kept from original file)
DB_PATH = "face_db"
COLLECTION_NAME = "faces"
UPLOAD_DIR = "uploads"
CONFIDENCE_THRESHOLD = 0.3
FONT_PATH = "arial.ttf"
FONT_SIZE = 120

def get_machine_id(machine_id_file_path: str = "machine_id.txt"):
    if os.path.exists(machine_id_file_path):
        with open(machine_id_file_path, "r") as file:
            return file.read().strip()

    new_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(uuid.getnode())))
    with open(machine_id_file_path, "w") as file:
        file.write(new_id)
    return new_id


def init_config():
    """Parse CLI arguments and expose configuration as module-level variables.
    Call this once at program start.
    """
    parser = argparse.ArgumentParser(description="Pi Face Recognition")
    parser.add_argument("--backend", dest="backend", default="https://95b107949ab3.ngrok-free.app",
                        help="Backend server base URL")
    parser.add_argument("--email", dest="email", default="validator@validator.com",
                        help="Validator email for backend login")
    parser.add_argument("--password", dest="password", default="validator",
                        help="Validator password for backend login")
    parser.add_argument("--hub", dest="hub", default="org",
                        help="Hub code to send on check-in")
    parser.add_argument("--port", dest="port", type=int, default=5000,
                        help="Local Flask port")
    

    args = parser.parse_args()

    # Expose values on the module
    global BACKEND_URL, VALIDATOR_EMAIL, VALIDATOR_PASSWORD, HUB_CODE, PORT, MACHINE_ID, LOCAL_SERVER_URL, FONT
    BACKEND_URL = args.backend
    VALIDATOR_EMAIL = args.email
    VALIDATOR_PASSWORD = args.password
    HUB_CODE = args.hub
    PORT = args.port

    MACHINE_ID = get_machine_id()

    try:
        LOCAL_SERVER_URL = ngrok.connect(PORT).public_url
        print(f"Ngrok Tunnel Established: {LOCAL_SERVER_URL}")
    except Exception:
        LOCAL_SERVER_URL = f"http://localhost:{PORT}"

    try:
        FONT = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except Exception:
        FONT = ImageFont.load_default()

    # expose some defaults too
    globals().setdefault("DB_PATH", DB_PATH)
    globals().setdefault("COLLECTION_NAME", COLLECTION_NAME)
    globals().setdefault("UPLOAD_DIR", UPLOAD_DIR)
    globals().setdefault("CONFIDENCE_THRESHOLD", CONFIDENCE_THRESHOLD)
