import requests
import app_config


def call_login(email, password):
    """Call backend /auth/login endpoint when face is recognized"""
    try:
        response = requests.post(
            f"{app_config.BACKEND_URL}/auth/login",
            json={"email": email, "password": password},
            headers={"ngrok-skip-browser-warning": "true"},
            timeout=5
        )
        if response.status_code == 200:
            print(f"✅ Login successful for {email}")
            return response.json()
        else:
            print(f"❌ Login failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ Login API error: {e}")
        return None


def call_checkin(hub_code, token, server_url, machine_id):
    """Call backend /clients/checkin endpoint"""
    print("--- Calling Check-in API ---")
    try:
        response = requests.post(
            f"{app_config.BACKEND_URL}/clients/checkin",
            json={"hubCode": hub_code,  "server": server_url, "machineId": machine_id},
            headers={"ngrok-skip-browser-warning": "true", "Authorization": f"{token}"},
            timeout=5
        )
        if response.status_code == 200:
            print(f"✅ Check-in successful for {hub_code}")
            return response.json()
        else:
            print(f"❌ Check-in failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ Check-in API error: {e}")
        return None
