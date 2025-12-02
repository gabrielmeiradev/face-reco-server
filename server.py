from flask import Flask, request, jsonify
import os
import face_recognition
import app_config
import storage
import state
import utils

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False


@app.route("/upsert", methods=["POST"])
def upsert():
    """Create or update a user's face encoding"""
    try:
        user_id = request.form.get("user_id")
        file = request.files.get("image")
        if not file or not user_id:
            return jsonify({"error": "Missing data"}), 400

        os.makedirs(app_config.UPLOAD_DIR, exist_ok=True)
        path = os.path.join(app_config.UPLOAD_DIR, f"{user_id}.png")
        file.save(path)

        # 1. Clean Image
        clean_path, err = utils.clean_and_crop_face(path)
        if err:
            return jsonify({"error": err}), 400

        # 2. Generate Embedding
        loaded = face_recognition.load_image_file(clean_path)
        with state.ai_lock:
            encodings = face_recognition.face_encodings(loaded)

        if not encodings:
            return jsonify({"error": "No face encoding found"}), 400

        # 3. Upsert to DB
        coll = storage.get_collection()
        coll.upsert(
            ids=[user_id],
            embeddings=[encodings[0].tolist()],
            metadatas=[{"source": clean_path}]
        )

        print(f"✅ Upserted user: {user_id}")
        return jsonify({"status": "upserted", "user_id": user_id})
    except Exception as e:
        print(f"❌ Upsert error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/delete/<user_id>", methods=["DELETE"])
def delete(user_id):
    """Delete a user's face encoding"""
    try:
        coll = storage.get_collection()
        coll.delete(ids=[user_id])

        # Optionally delete image files
        for ext in [".png", "_clean.png"]:
            file_path = os.path.join(app_config.UPLOAD_DIR, f"{user_id}{ext}")
            print("Trying to delete file:", file_path)
            if os.path.exists(file_path):
                os.remove(file_path)

        print(f"✅ Deleted user: {user_id}")
        return jsonify({"status": "deleted", "user_id": user_id})
    except Exception as e:
        print(f"❌ Delete error: {e}")
        return jsonify({"error": str(e)}), 500
