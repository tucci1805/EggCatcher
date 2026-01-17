import cv2
from cv2.cuda import DEVICE_INFO_COMPUTE_MODE_EXCLUSIVE
from cv2.gapi.wip import draw
import numpy as np
import subprocess
import time
import uiautomator2 as u2
from FrameManager import FrameManager
from ScreenRecord import ScreenStream
from ObjectsDetection import ObjectsDetection
from Vision import Vision

# --- CONFIGURAZIONE GLOBALE ---
DEVICE_ID = "emulator-5576"
DEBUG_MODE = True
ORIGINAL_SCREEN_SIZE = (900, 1600)
TARGET_SCREEN_SIZE = (360, 640)

# Percorsi Template
BG_PATH = 'templates/background.PNG'
IS_GIFT_PATH = 'templates/is_gift.PNG'
PLAYER_PATH = 'templates/player.PNG'
DEFEAT_PATH = 'templates/defeat.PNG'
CLAIM_PATH = 'templates/claim.PNG'

# Parametri di Gioco
PLAYER_Y_SCREEN = 470   # Altezza visiva del player nello schermo ridimensionato
SAFE_MARGIN = 70        # Distanza di sicurezza laterale
FALL_SPEED = 8.5       # px/frame (stimato)
PAN_SPEED = 6       # px/frame (stimato)
MOVE_THRESHOLD = 0    # Pixel minimi per inviare un nuovo comando move

# --- INIZIALIZZAZIONE OGGETTI ---
vision_is_gift = Vision(IS_GIFT_PATH)
vision_bg = Vision(BG_PATH)
vision_player = Vision(PLAYER_PATH)
vision_defeat = Vision(DEFEAT_PATH)
vision_claim = Vision(CLAIM_PATH)

u = u2.connect(DEVICE_ID)
frame_manager = FrameManager(ORIGINAL_SCREEN_SIZE, TARGET_SCREEN_SIZE)
stream = ScreenStream(TARGET_SCREEN_SIZE)
object_detection = ObjectsDetection()

# Impostazione ROI (Region of Interest) per ottimizzare la ricerca
vision_is_gift.set_roi(288, 335, 64, 66)
vision_bg.set_roi(59, 11, 40, 42)
vision_player.set_roi(1, 462, 359, 28)
vision_defeat.set_roi(180, 415, 102, 38)
vision_claim.set_roi(203, 441, 104, 43)

def get_center(obj_rect):
    """Calcola il centro (cx, cy) da [x, y, w, h]"""
    x, y, w, h = obj_rect
    return int(x + w // 2), int(y + h // 2)

def draw_rectangles(frame, rects, color=(0, 255, 0), thickness=2):
    """Disegna rettangoli basati su [x, y, w, h] o punti Vision"""
    if rects is not None:
        for r in rects:
            # Gestione compatibilità tra output Vision (punti) e ObjectDetection (rect)
            if len(r) == 2: # È un punto (x, y) da Vision
                x, y = r
                w, h = 50, 50 # Default size o prendi da vision.needle_img.shape
            else: # È un rect [x, y, w, h]
                x, y, w, h = r
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)


def get_travel_time(start_x, target_x, speed):
    """Calcola i frame necessari per spostarsi."""
    distance = abs(target_x - start_x)
    return distance / speed

# --- LOGICA FISICA AVANZATA E DECISIONALE (TIME WINDOWS) ---

def get_danger_time_window(d_rect, player_y, player_h, fall_speed):
    """
    Calcola l'intervallo di tempo [t_start, t_end] in cui un oggetto
    è pericoloso per il player (intersezione verticale).
    """
    _, dy, _, dh = d_rect
    
    # Hitbox verticale del player centrata su player_y
    # (Assumiamo player_y come centro o base della padella)
    player_top = player_y - (player_h // 2)
    player_bottom = player_y + (player_h // 2)
    
    danger_bottom = dy + dh
    danger_top = dy

    # 1. Quando inizia la collisione? (Fondo oggetto tocca Cima player)
    dist_entry = player_top - danger_bottom
    t_start = dist_entry / fall_speed
    
    # 2. Quando finisce la collisione? (Cima oggetto supera Fondo player)
    dist_exit = player_bottom - danger_top
    t_end = dist_exit / fall_speed
    
    return t_start, t_end

def check_overlap(start1, end1, start2, end2):
    """Restituisce True se due intervalli temporali si sovrappongono."""
    return max(start1, start2) < min(end1, end2)

def is_path_safe_future(start_x, target_x, arrival_time, wait_until_time, dangers, player_y, pan_speed, fall_speed):
    """
    Verifica se il tragitto E la sosta sono sicuri considerando l'altezza degli oggetti.
    """
    PLAYER_WIDTH = 60   # Larghezza sicura padella
    PLAYER_HEIGHT = 40  # Altezza sicura padella
    SAFETY_PADDING = 3  # Frame extra per compensare lag/errori stima
    
    path_min = min(start_x, target_x)
    path_max = max(start_x, target_x)

    for d in dangers:
        d_x, d_y, d_w, d_h = d
        d_center_x = d_x + d_w // 2
        
        # Calcola la finestra temporale in cui questo pericolo ci uccide
        t_start_danger, t_end_danger = get_danger_time_window(d, player_y, PLAYER_HEIGHT, fall_speed)
        
        # Se t_end_danger < 0, il pericolo è già completamente passato sotto di noi
        if t_end_danger < 0: 
            continue
            
        # Espandiamo la finestra di pericolo con il safety padding
        danger_win_start = t_start_danger - SAFETY_PADDING
        danger_win_end = t_end_danger + SAFETY_PADDING

        # --- FASE 1: COLLISIONE IN MOVIMENTO (Sweep Test) ---
        # Se il pericolo è orizzontalmente sul nostro cammino
        if path_min - (PLAYER_WIDTH/2) < d_center_x < path_max + (PLAYER_WIDTH/2):
            # Quando passeremo sotto questo pericolo?
            dist_from_start = abs(d_center_x - start_x)
            time_passing_center = dist_from_start / pan_speed
            
            # Stimiamo quanto tempo impieghiamo ad attraversarlo completamente
            # (tempo per coprire larghezza player + larghezza oggetto)
            pass_duration = (PLAYER_WIDTH + d_w) / pan_speed
            
            t_enter_zone = time_passing_center - (pass_duration / 2)
            t_exit_zone = time_passing_center + (pass_duration / 2)
            
            # C'è sovrapposizione tra il nostro passaggio e la caduta dell'oggetto?
            if check_overlap(t_enter_zone, t_exit_zone, danger_win_start, danger_win_end):
                return False

        # --- FASE 2: COLLISIONE SUL TARGET (Camping) ---
        # Se il pericolo cade vicino a dove vogliamo fermarci
        if abs(d_center_x - target_x) < (PLAYER_WIDTH/2 + d_w/2 + 10):
            # Saremo fermi lì da arrival_time fino a wait_until_time
            # Controlliamo se in quel lasso di tempo ci cade qualcosa in testa
            if check_overlap(arrival_time, wait_until_time, danger_win_start, danger_win_end):
                return False

    return True

def decide(player_x, eggs, dangers):
    """
    Logica decisionale robusta basata su finestre temporali.
    """
    # --- PARAMETRI FISICI (Da calibrare se necessario) ---
    PAN_SPEED = 6.0      # Pixel per frame
    FALL_SPEED = 7.0     # Pixel per frame
    PLAYER_H_HITBOX = 20 # Altezza considerata per i calcoli
    
    candidates = []
    
    # 1. IDENTIFICAZIONE CANDIDATI (Uova prendibili)
    for egg in eggs:
        e_x, e_y, e_w, e_h = egg
        e_center_x = e_x + e_w // 2
        
        # Finestra temporale di cattura (quando l'uovo attraversa la padella)
        t_catch_start, t_catch_end = get_danger_time_window(egg, PLAYER_Y_SCREEN, PLAYER_H_HITBOX, FALL_SPEED)
        
        # Tempo necessario per arrivare all'uovo
        travel_time = get_travel_time(player_x, e_center_x, PAN_SPEED)
        
        # POSSIAMO PRENDERLO? 
        # Dobbiamo arrivare PRIMA che l'uovo esca dalla nostra hitbox (t_catch_end)
        # Sottraiamo 2 frame per sicurezza.
        if travel_time < (t_catch_end - 2):
            
            # Se arriviamo prima che inizi a toccarci, dobbiamo aspettare
            wait_time = max(0, t_catch_start - travel_time)
            
            # Il tempo totale in cui staremo impegnati su questo target
            # Dobbiamo restare almeno finché l'uovo non è entrato bene nella padella
            total_commitment_time = travel_time + wait_time + 4 # +4 frame per assicurarci la presa
            
            candidates.append({
                'x': e_center_x,
                'score': t_catch_start,     # Priorità a chi cade prima
                'travel_time': travel_time,
                'wait_until': total_commitment_time
            })

    # 2. ORDINAMENTO: Prima le uova più urgenti (score/t_catch_start minore)
    candidates.sort(key=lambda c: c['score'])

    best_target_x = None

    # 3. SELEZIONE MIGLIOR TARGET SICURO
    for cand in candidates:
        if is_path_safe_future(player_x, cand['x'], cand['travel_time'], cand['wait_until'], 
                               dangers, PLAYER_Y_SCREEN, PAN_SPEED, FALL_SPEED):
            best_target_x = cand['x']
            break # Trovato! Andiamo al primo sicuro disponibile.

    # 4. LOGICA DI EMERGENZA (PANIC MODE)
    # Se non ci sono uova o tutte portano alla morte
    if best_target_x is None:
        # Simuliamo di stare fermi per 40 frame. È sicuro?
        standing_is_safe = is_path_safe_future(player_x, player_x, 0, 40, 
                                               dangers, PLAYER_Y_SCREEN, PAN_SPEED, FALL_SPEED)
        
        if standing_is_safe:
            best_target_x = player_x
        else:
            # STARE FERMI È MORTALE -> CERCA RIFUGIO
            # Scansioniamo lo schermo ogni 40px per trovare un punto libero
            # Dove possiamo scappare e restare vivi per almeno 30 frame
            found_safe_spot = False
            points_to_check = list(range(40, TARGET_SCREEN_SIZE[0], 40))
            
            # Ordina i punti in base alla vicinanza al player (meglio scappare vicino che lontano)
            points_to_check.sort(key=lambda x: abs(x - player_x))
            
            for safe_x in points_to_check:
                travel = get_travel_time(player_x, safe_x, PAN_SPEED)
                # Controlla se possiamo andare lì e stare fermi un po'
                if is_path_safe_future(player_x, safe_x, travel, travel + 30, 
                                       dangers, PLAYER_Y_SCREEN, PAN_SPEED, FALL_SPEED):
                    best_target_x = safe_x
                    found_safe_spot = True
                    print(f"[PANIC] Escaping to safe spot: {safe_x}")
                    break
            
            if not found_safe_spot:
                # Se tutto è perduto, stai fermo e spera (o muoviti a caso)
                best_target_x = player_x 

    # 5. CLAMP AI BORDI (Non uscire dallo schermo)
    best_target_x = max(35, min(best_target_x, TARGET_SCREEN_SIZE[0] - 35))
    
    return best_target_x

def main():
    frame_count = 0
    
    # Stato del bot
    is_touch_active = False
    prev_target_x = None
    

    print("[SYSTEM] Bot started. Waiting for game...")

    while True:
        # --- 1. CATTURA ---
        frame = stream.read()
        if frame is None: continue
        frame_count += 1

        # --- 2. ANALISI STATO (UI) ---
        # Usiamo i template match per capire dove siamo
        bg_points = vision_bg.find_object(frame, threshold=0.85)
        defeat_points = vision_defeat.find_object(frame, threshold=0.95)
        
        is_playing = (bg_points is not None)
        is_game_over = (defeat_points is not None)

        # Disegno debug UI
        if is_game_over: draw_rectangles(frame, defeat_points, (0,0,255))
        
        # --- 3. LOGICA DI GIOCO ---
        if is_playing and not is_game_over:
            
            # A. Trova il Player
            player_matches = vision_player.find_object(frame, threshold=0.55)
            
            if player_matches:
                # Calcola centro player
                px, py = player_matches[0]
                pw, ph = vision_player.needle_img.shape[1], vision_player.needle_img.shape[0]
                player_x = int(px + pw // 2)
                
                # Disegna player
                cv2.rectangle(frame, (px, py), (px+pw, py+ph), (255, 255, 0), 2)
                
                # B. Gestione Touch INIZIALE
                if not is_touch_active:
                    print("[ACTION] Game Start -> Touch Down")
                    real_px = frame_manager.map_x_to_original(player_x)
                    u.touch.down(real_px, 1200) # 1200 è un Y fisso sicuro nell'area touch
                    is_touch_active = True
                    target_x = player_x
                    prev_target_x = player_x

                # C. Rileva Uova e Bombe
                eggs, dangers = object_detection.detect_objects(frame)
                
                # Disegno debug oggetti
                draw_rectangles(frame, eggs, (0, 255, 255))   # Giallo per uova
                draw_rectangles(frame, dangers, (0, 0, 255))  # Rosso per pericoli

                # D. Prendi Decisione, cambio target_x solo se il giocatore è vicino al precedente e quindi ha finito il movimento
                thorical_target_x = decide(player_x, eggs, dangers)
                
                if thorical_target_x is not None and target_x -20 < player_x < target_x + 20:
                    target_x = thorical_target_x
                
                # Visualizza intenzione
                cv2.line(frame, (player_x, PLAYER_Y_SCREEN), (int(target_x), PLAYER_Y_SCREEN), (255, 0, 255), 2)
                cv2.circle(frame, (int(target_x), PLAYER_Y_SCREEN), 5, (255, 0, 255), -1)

                # E. Esegui Movimento (Solo se necessario)
                # Muoviamo solo se la distanza è significativa per evitare spam di comandi
                if abs(target_x - prev_target_x) > MOVE_THRESHOLD:
                    
                    real_target_x = frame_manager.map_x_to_original(target_x)
                    
                    # Usa touch.move perché il dito è già giù
                    u.touch.move(real_target_x, 1200)
                    
                    prev_target_x = target_x # Aggiorna l'ultima posizione inviata
            
            else:
                print("[WARNING] Playing but Player lost!")
                # Se perdiamo il player per troppi frame, forse dovremmo resettare il touch?
                # Per ora lasciamo correre, potrebbe essere un glitch visivo di un frame.

        # --- 4. GESTIONE FINE GIOCO / PAUSA ---
        else:
            if is_touch_active:
                print("[ACTION] Game Over/Menu -> Release Touch")
                if prev_target_x:
                    real_last_x = frame_manager.map_x_to_original(prev_target_x)
                    u.touch.up(real_last_x, 1200)
                else:
                    u.touch.up(450, 1200) # Release generico al centro
                is_touch_active = False
                prev_target_x = None

            if is_game_over:
                cv2.putText(frame, "GAME OVER", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
  
            else:
                # Controllo Gift/Home solo se non sto giocando né ho perso
                is_gift_points = vision_is_gift.find_object(frame, threshold=0.5)
                is_gift_avaible_points = vision_is_gift.find_object(frame, threshold=0.5)
                if is_gift_points:
                    draw_rectangles(frame, is_gift_points, (0,0,255))
                    print("[STATE] In Home / Gift screen")
                    if is_gift_avaible_points:
                        point = (310,360)
                        point = frame_manager.map_point_to_original(point)
                        x,y = point
                        time.sleep(0.5)
                        u.click(x,y)

                        claim_points = vision_claim.find_object(frame, threshold=0.3)
                        while claim_points is None:
                            time.sleep(0.2)
                            frame = stream.read()
                            
                            claim_points = vision_claim.find_object(frame, threshold=0.3)
                        
                        point = (250,460)
                        frame_manager.map_point_to_original(point)
                        x,y = point
                        time.sleep(0.5)
                        u.touch.down(x,y)
                        time.sleep(0.3)
                        u.touch.up(x,y)
            
        cv2.circle(frame, (250,460), 2, (255,0,0), 2)
        # Salva il frame come file PNG o JPG
        #cv2.imwrite(f"debug_shapes\debug{frame_count}.png", frame)
        # --- 5. VISUALIZZAZIONE ---
        cv2.imshow("Egg Catcher Bot AI", frame)
        if cv2.waitKey(1) == ord('q'):
            break

if __name__ == "__main__":
    main()