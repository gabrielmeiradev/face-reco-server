import time
import face_recognition
import app_config
import storage
import state
import api_client
from queue import Empty

DEBUG = False  # coloque True se quiser ver logs

def recognition_worker():
    """Thread de reconhecimento facial com MediaPipe para detecção e face_recognition para embeddings."""
    if DEBUG:
        print("--- WORKER: Recognition thread started ---")
    
    last_recognized_user = None
    last_recognition_time = 0
    COOLDOWN_SECONDS = 0
    
    # Login inicial
    token = None
    try:
        login_result = api_client.call_login(
            email=app_config.VALIDATOR_EMAIL,
            password=app_config.VALIDATOR_PASSWORD
        )
        
        if login_result and "data" in login_result:
            data = login_result["data"]
            token = data.get("token")
            
            if token:
                api_client.call_checkin(
                    hub_code=app_config.HUB_CODE,
                    token=token,
                    server_url=app_config.LOCAL_SERVER_URL,
                    machine_id=app_config.MACHINE_ID
                )
                if DEBUG:
                    print("Login successful, check-in completed")
            else:
                if DEBUG:
                    print("Warning: No token received from login")
        else:
            if DEBUG:
                print("Warning: Login failed or returned invalid data")
    except Exception as e:
        if DEBUG:
            print(f"Login error: {e}")
    
    # Obter coleção do banco
    try:
        coll = storage.get_collection()
        if DEBUG:
            print(f"Collection loaded with {coll.count()} entries")
    except Exception as e:
        if DEBUG:
            print(f"Error loading collection: {e}")
        coll = None
    
    # Loop principal
    while state.running:
        try:
            # Timeout para permitir verificação de state.running
            frame, detections = state.frame_queue.get(timeout=0.1)
        except Empty:
            continue
        except Exception as e:
            if DEBUG:
                print(f"Error getting frame from queue: {e}")
            continue
        
        # Validar frame
        if frame is None or frame.size == 0:
            if DEBUG:
                print("Invalid frame received")
            continue
        
        # Sem rostos detectados
        if not detections or len(detections) == 0:
            last_recognized_user = None
            try:
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections))
            except Exception as e:
                if DEBUG:
                    print(f"Error putting result to queue: {e}")
            continue
        
        try:
            # Validar shape do frame
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                if DEBUG:
                    print(f"Invalid frame shape: {frame.shape}")
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections))
                continue
            
            # Converter BGR -> RGB
            try:
                rgb = frame[:, :, ::-1].copy()  # .copy() para garantir contiguidade
            except Exception as e:
                if DEBUG:
                    print(f"Error converting BGR to RGB: {e}")
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections))
                continue
            
            # Converter detecções MediaPipe para formato face_recognition
            face_locations = []
            h, w = frame.shape[:2]
            
            for det in detections:
                try:
                    bbox = det.location_data.relative_bounding_box
                    
                    # Calcular coordenadas absolutas
                    x1 = max(0, int(bbox.xmin * w))
                    y1 = max(0, int(bbox.ymin * h))
                    x2 = min(w - 1, int((bbox.xmin + bbox.width) * w))
                    y2 = min(h - 1, int((bbox.ymin + bbox.height) * h))
                    
                    # Validar dimensões mínimas (pelo menos 20x20 pixels)
                    if (x2 - x1) >= 20 and (y2 - y1) >= 20:
                        # Formato: (top, right, bottom, left)
                        face_locations.append((y1, x2, y2, x1))
                    elif DEBUG:
                        print(f"Face too small: {x2-x1}x{y2-y1} pixels")
                        
                except Exception as e:
                    if DEBUG:
                        print(f"Error processing detection: {e}")
                    continue
            
            if not face_locations:
                if DEBUG:
                    print("No valid face locations after conversion")
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections))
                continue
            
            # Calcular embeddings com lock de IA
            encodings = []
            try:
                # Validar imagem antes de processar
                if rgb.size == 0 or rgb.shape[0] < 10 or rgb.shape[1] < 10:
                    if DEBUG:
                        print(f"Image too small or invalid: {rgb.shape}")
                    if not state.result_queue.full():
                        state.result_queue.put((None, None, detections))
                    continue
                
                # Validar face_locations
                if not face_locations:
                    if DEBUG:
                        print("No face_locations to process")
                    if not state.result_queue.full():
                        state.result_queue.put((None, None, detections))
                    continue
                
                # Tentar com modelo padrão primeiro
                with state.ai_lock:
                    try:
                        encodings = face_recognition.face_encodings(
                            rgb, 
                            face_locations,
                            num_jitters=1,  # Reduzir para melhor performance
                            model="small"   # Usar modelo small (mais rápido)
                        )
                    except:
                        # Fallback: tentar com modelo large
                        if DEBUG:
                            print("Retrying with large model...")
                        encodings = face_recognition.face_encodings(
                            rgb, 
                            face_locations,
                            num_jitters=1
                        )
                
                if DEBUG:
                    print(f"Computed {len(encodings)} face encodings")
                
                # Se não conseguiu gerar encodings, pular
                if not encodings or len(encodings) == 0:
                    if DEBUG:
                        print("No encodings generated from face_locations")
                    if not state.result_queue.full():
                        state.result_queue.put((None, None, detections))
                    continue
                    
            except Exception as e:
                if DEBUG:
                    print(f"Error computing face encodings: {e}")
                    print(f"Frame shape: {frame.shape}, RGB shape: {rgb.shape}")
                    print(f"Face locations: {face_locations}")
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections))
                continue
            
            match_id = None
            distance = None
            
            # Buscar no banco (Chroma) apenas se temos encodings e coleção válida
            if encodings and coll is not None:
                try:
                    db_count = coll.count()
                    if db_count > 0:
                        results = coll.query(
                            query_embeddings=[encodings[0].tolist()],
                            n_results=1
                        )
                        
                        if DEBUG:
                            print(f"DB Query Results: {results}")
                        
                        # Validar resultados
                        if (results and 
                            "ids" in results and 
                            results["ids"] and 
                            len(results["ids"][0]) > 0 and
                            "distances" in results and
                            results["distances"] and
                            len(results["distances"][0]) > 0):
                            
                            match_id = results["ids"][0][0]
                            distance = results["distances"][0][0]
                            
                            if DEBUG:
                                print(f"Match found: ID={match_id}, Distance={distance:.4f}")
                            
                            # Verificar threshold e cooldown
                            if distance < app_config.CONFIDENCE_THRESHOLD:
                                current_time = time.time()
                                time_since_last = current_time - last_recognition_time
                                
                            
                                last_recognized_user = match_id
                                last_recognition_time = current_time
                                
                             
                            else:
                                # Acima do threshold, não reconhecido
                                match_id = None
                                distance = None
                                if DEBUG:
                                    print(f"Distance {distance:.4f} above threshold {app_config.CONFIDENCE_THRESHOLD}")
                    else:
                        if DEBUG:
                            print("Database is empty, no matches possible")
                        
                except Exception as e:
                    if DEBUG:
                        print(f"DB query error: {e}")
                    match_id = None
                    distance = None
            
            # Enviar resultado para queue principal
            try:
                if not state.result_queue.full():
                    state.result_queue.put((match_id, distance, detections))
            except Exception as e:
                if DEBUG:
                    print(f"Error putting result to queue: {e}")
                    
        except Exception as e:
            if DEBUG:
                print(f"Worker processing error: {e}")
            # Tentar enviar resultado vazio em caso de erro
            try:
                if not state.result_queue.full():
                    state.result_queue.put((None, None, detections if 'detections' in locals() else None))
            except:
                pass
    
    if DEBUG:
        print("--- WORKER: Recognition thread stopped ---")