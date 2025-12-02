import chromadb
import app_config

client = None
collection = None

def init_storage():
    global client, collection
    print(f"--- DATABASE: Connecting to local storage at '{app_config.DB_PATH}' ---")
    client = chromadb.PersistentClient(path=app_config.DB_PATH)
    collection = client.get_or_create_collection(app_config.COLLECTION_NAME)
    print(f"--- DATABASE: Loaded {collection.count()} faces. ---")
    return collection

def get_collection():
    global collection
    if collection is None:
        return init_storage()
    return collection
