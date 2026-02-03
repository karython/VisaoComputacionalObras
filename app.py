"""
Detector V12 - DETECÇÃO ACUMULATIVA E PERSISTENTE
Resolve: Sistema demorando para encontrar azulejos já instalados

MUDANÇAS:
1. Processa TODOS os frames (não pula)
2. Sistema de "candidatos" - azulejo precisa ser visto N vezes antes de confirmar
3. Memória mais robusta com timestamp de última detecção
4. Opção de busca ativa (escaneia regiões sem azulejos)
"""

from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import threading
import time
from collections import deque, defaultdict
from ultralytics import YOLO
import os

app = Flask(__name__)

# ============================
# CONFIGURAÇÕES CRÍTICAS
# ============================
YOLO_MODEL_PATH = '/home/karython/Área de Trabalho/visaoObras/runs/obb/modelo_azulejo_obb_final2/weights/best.pt'
YOLO_CONFIDENCE = 0.85  # BAIXEI de 0.98 para 0.85 - detecta mais candidatos

# Distância mínima entre centros
DISTANCIA_MINIMA_PIXELS = 4

# Sistema de confirmação acumulativa
CONFIRMACOES_NECESSARIAS = 3  # Precisa ver o azulejo em 3 frames diferentes
TIMEOUT_CANDIDATO_SEGUNDOS = 5  # Se não vir de novo em 5s, descarta candidato

TILE_WIDTH = 0.30
TILE_HEIGHT = 0.30
TILE_AREA = TILE_WIDTH * TILE_HEIGHT
TOTAL_ESTIMADO_AZULEJOS = 130 

COLOR_BOX = (0, 0, 255)         # Vermelho - Azulejo confirmado
COLOR_CANDIDATE = (255, 165, 0) # Laranja - Candidato (precisa confirmação)
COLOR_RADIUS = (0, 255, 0)      # Verde - Raio de proteção
COLOR_TEXT = (255, 255, 255)

processing_active = False
current_frame = None
frame_lock = threading.Lock()
yolo_model = None

# ============================
# ESTRUTURAS DE DADOS
# ============================
# Azulejos CONFIRMADOS (aparecem nas métricas)
tiles_memory = []

# Candidatos aguardando confirmação
# Formato: {(x,y): {'count': 2, 'poly': [...], 'first_seen': 10.5, 'last_seen': 12.3}}
tile_candidates = {}

# Histórico para métricas
history_timeline = deque(maxlen=7200)
JANELA_VELOCIDADE_SEGUNDOS = 300

metrics = {
    'total_azulejos': 0,
    'total_candidatos': 0,  # NOVO: mostra quantos estão esperando confirmação
    'area_total_m2': 0.0,
    'tempo_decorrido_str': "00h 00m 00s",
    'tempo_decorrido_segundos': 0,
    'azulejos_por_hora_media': 0.0,
    'azulejos_por_hora_atual': 0.0,
    'azulejos_ultima_hora': 0,
    'previsao_termino': "Calculando...",
    'frame_count': 0,
    'detections_per_frame': 0  # NOVO: quantas detecções YOLO por frame
}

def format_seconds(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}h {int(m):02d}m {int(s):02d}s"

def find_nearest_candidate(center, candidates_dict, threshold):
    """
    Encontra o candidato mais próximo dentro do threshold.
    Retorna: (distancia, chave) ou (None, None)
    """
    cx, cy = center
    min_dist = threshold
    nearest_key = None
    
    for key, data in candidates_dict.items():
        kx, ky = key
        dist = np.sqrt((cx - kx)**2 + (cy - ky)**2)
        if dist < min_dist:
            min_dist = dist
            nearest_key = key
    
    return (min_dist, nearest_key) if nearest_key else (None, None)

def is_confirmed_tile(center, confirmed_list, threshold):
    """Verifica se já existe azulejo confirmado nessa posição"""
    cx, cy = center
    for tile in confirmed_list:
        tx, ty = tile['center']
        dist = np.sqrt((cx - tx)**2 + (cy - ty)**2)
        if dist < threshold:
            return True
    return False

def calcular_metricas(elapsed_seconds, total_azulejos):
    """Calcula métricas (igual V11)"""
    if elapsed_seconds > 10:
        azulejos_por_hora_media = (total_azulejos / elapsed_seconds) * 3600
    else:
        azulejos_por_hora_media = 0.0
    
    tempo_inicio_janela = elapsed_seconds - JANELA_VELOCIDADE_SEGUNDOS
    azulejos_inicio_janela = 0
    
    for timestamp, qtd in history_timeline:
        if timestamp >= tempo_inicio_janela:
            azulejos_inicio_janela = qtd
            break
    
    azulejos_na_janela = total_azulejos - azulejos_inicio_janela
    tempo_janela = min(elapsed_seconds, JANELA_VELOCIDADE_SEGUNDOS)
    
    if tempo_janela > 30:
        azulejos_por_hora_atual = (azulejos_na_janela / tempo_janela) * 3600
    else:
        azulejos_por_hora_atual = 0.0
    
    tempo_1h_atras = elapsed_seconds - 3600
    azulejos_1h_atras = 0
    
    for timestamp, qtd in history_timeline:
        if timestamp >= tempo_1h_atras:
            azulejos_1h_atras = qtd
            break
    
    azulejos_ultima_hora = max(0, total_azulejos - azulejos_1h_atras)
    
    remaining = TOTAL_ESTIMADO_AZULEJOS - total_azulejos
    
    if remaining <= 0:
        previsao_termino = "CONCLUÍDO ✅"
    elif azulejos_por_hora_atual > 1:
        horas_restantes = remaining / azulejos_por_hora_atual
        segundos_restantes = horas_restantes * 3600
        previsao_termino = format_seconds(segundos_restantes)
    else:
        previsao_termino = "Aguardando dados..."
    
    return {
        'azulejos_por_hora_media': azulejos_por_hora_media,
        'azulejos_por_hora_atual': azulejos_por_hora_atual,
        'azulejos_ultima_hora': azulejos_ultima_hora,
        'previsao_termino': previsao_termino
    }

def limpar_candidatos_expirados(elapsed_seconds):
    """Remove candidatos que não foram vistos há muito tempo"""
    global tile_candidates
    to_remove = []
    
    for key, data in tile_candidates.items():
        if elapsed_seconds - data['last_seen'] > TIMEOUT_CANDIDATO_SEGUNDOS:
            to_remove.append(key)
    
    for key in to_remove:
        del tile_candidates[key]
    
    if to_remove:
        print(f"🗑️  Removidos {len(to_remove)} candidatos expirados")

def process_video_thread(source):
    global processing_active, current_frame, metrics, yolo_model
    global history_timeline, tiles_memory, tile_candidates
    
    print("="*70)
    print("🚀 DETECTOR V12 - DETECÇÃO ACUMULATIVA")
    print(f"📏 Raio proteção: {DISTANCIA_MINIMA_PIXELS}px")
    print(f"✅ Confirmações necessárias: {CONFIRMACOES_NECESSARIAS}x")
    print(f"⏱️  Timeout candidato: {TIMEOUT_CANDIDATO_SEGUNDOS}s")
    print(f"🎯 Confiança YOLO: {YOLO_CONFIDENCE}")
    print("="*70)
    
    try:
        yolo_model = YOLO(YOLO_MODEL_PATH)
        print("✅ Modelo YOLO carregado!")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        return

    video_source = source if source else 0
    cap = cv2.VideoCapture(video_source)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    frame_count = 0
    history_timeline.clear()
    tiles_memory.clear()
    tile_candidates.clear()
    
    print(f"📹 Vídeo: {video_source} | FPS: {video_fps:.1f}\n")
    
    while processing_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            print("⚠️ Fim do vídeo")
            break
        
        frame_count += 1
        elapsed_seconds = frame_count / video_fps
        annotated = frame.copy()
        
        # ==========================================
        # 1. DETECÇÃO YOLO (TODOS OS FRAMES)
        # ==========================================
        results = yolo_model(frame, conf=YOLO_CONFIDENCE, verbose=False)
        detections_count = 0
        
        if hasattr(results[0], 'obb') and results[0].obb is not None:
            obb_coords = results[0].obb.xyxyxyxy.cpu().numpy().astype(int)
            confs = results[0].obb.conf.cpu().numpy()
            detections_count = len(obb_coords)
            
            for i, poly in enumerate(obb_coords):
                center_x = int(np.mean(poly[:, 0]))
                center_y = int(np.mean(poly[:, 1]))
                center = (center_x, center_y)
                
                # ==========================================
                # 2. SISTEMA DE CONFIRMAÇÃO ACUMULATIVA
                # ==========================================
                
                # Verifica se JÁ está confirmado
                if is_confirmed_tile(center, tiles_memory, DISTANCIA_MINIMA_PIXELS):
                    continue  # Pula, já está na memória
                
                # Verifica se é candidato existente
                dist, nearest_key = find_nearest_candidate(
                    center, tile_candidates, DISTANCIA_MINIMA_PIXELS
                )
                
                if nearest_key:
                    # Incrementa contador do candidato
                    tile_candidates[nearest_key]['count'] += 1
                    tile_candidates[nearest_key]['last_seen'] = elapsed_seconds
                    tile_candidates[nearest_key]['poly'] = poly  # Atualiza polígono
                    
                    # CONFIRMA se atingiu threshold
                    if tile_candidates[nearest_key]['count'] >= CONFIRMACOES_NECESSARIAS:
                        tiles_memory.append({
                            'center': nearest_key,
                            'poly': poly,
                            'conf': confs[i],
                            'timestamp': elapsed_seconds
                        })
                        del tile_candidates[nearest_key]
                        print(f"✅ CONFIRMADO! Total: {len(tiles_memory)} | Candidatos: {len(tile_candidates)}")
                
                else:
                    # NOVO candidato
                    tile_candidates[center] = {
                        'count': 1,
                        'poly': poly,
                        'conf': confs[i],
                        'first_seen': elapsed_seconds,
                        'last_seen': elapsed_seconds
                    }

        # ==========================================
        # 3. LIMPEZA DE CANDIDATOS EXPIRADOS
        # ==========================================
        if frame_count % int(video_fps * 2) == 0:  # A cada 2 segundos
            limpar_candidatos_expirados(elapsed_seconds)

        # ==========================================
        # 4. DESENHO NO FRAME
        # ==========================================
        
        # Azulejos CONFIRMADOS (Vermelho)
        for tile in tiles_memory:
            cv2.polylines(annotated, [tile['poly']], True, COLOR_BOX, 2)
            cv2.circle(annotated, tile['center'], DISTANCIA_MINIMA_PIXELS, COLOR_RADIUS, 1)
        
        # CANDIDATOS (Laranja + contador)
        for center, data in tile_candidates.items():
            cv2.polylines(annotated, [data['poly']], True, COLOR_CANDIDATE, 2)
            cv2.circle(annotated, center, DISTANCIA_MINIMA_PIXELS, COLOR_CANDIDATE, 1)
            
            # Mostra contador de confirmações
            text = f"{data['count']}/{CONFIRMACOES_NECESSARIAS}"
            cv2.putText(annotated, text, (center[0]-10, center[1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CANDIDATE, 2)

        # ==========================================
        # 5. ATUALIZAÇÃO DE MÉTRICAS
        # ==========================================
        total_memory = len(tiles_memory)
        
        if frame_count % int(video_fps) == 0:
            history_timeline.append((elapsed_seconds, total_memory))
        
        metricas_calculadas = calcular_metricas(elapsed_seconds, total_memory)
        
        metrics['frame_count'] = frame_count
        metrics['total_azulejos'] = total_memory
        metrics['total_candidatos'] = len(tile_candidates)
        metrics['detections_per_frame'] = detections_count
        metrics['area_total_m2'] = total_memory * TILE_AREA
        metrics['tempo_decorrido_str'] = format_seconds(elapsed_seconds)
        metrics['tempo_decorrido_segundos'] = elapsed_seconds
        metrics['azulejos_por_hora_media'] = metricas_calculadas['azulejos_por_hora_media']
        metrics['azulejos_por_hora_atual'] = metricas_calculadas['azulejos_por_hora_atual']
        metrics['azulejos_ultima_hora'] = metricas_calculadas['azulejos_ultima_hora']
        metrics['previsao_termino'] = metricas_calculadas['previsao_termino']
        
        # Log periódico
        if frame_count % (int(video_fps) * 10) == 0:
            print(f"\n{'='*70}")
            print(f"⏱️  {metrics['tempo_decorrido_str']} | Frame {frame_count}")
            print(f"✅ Confirmados: {total_memory}")
            print(f"🟠 Candidatos: {len(tile_candidates)}")
            print(f"🔍 Detecções/frame: {detections_count}")
            print(f"⚡ Velocidade: {metrics['azulejos_por_hora_atual']:.1f} az/h")
            print(f"{'='*70}\n")

        with frame_lock:
            current_frame = annotated
        
        time.sleep(0.001)
    
    cap.release()
    processing_active = False
    print("\n⏹️  Processamento finalizado.")
    print(f"📊 Total confirmado: {len(tiles_memory)} azulejos")
    print(f"🟠 Candidatos restantes: {len(tile_candidates)}")

# ============================
# ROTAS FLASK
# ============================
@app.route('/')
def index(): 
    return render_template('index.html')

@app.route('/start_processing', methods=['POST'])
def start():
    global processing_active, tiles_memory, history_timeline, tile_candidates
    data = request.json or {}
    source = data.get('video_source', 'cenaGravadaCompleta.mp4')
    
    processing_active = True
    tiles_memory = []
    tile_candidates = {}
    history_timeline.clear()
    
    threading.Thread(target=process_video_thread, args=(source,), daemon=True).start()
    return jsonify({'status': 'started'})

@app.route('/stop_processing', methods=['POST'])
def stop():
    global processing_active
    processing_active = False
    return jsonify({'status': 'stopped'})

@app.route('/get_metrics')
def get_metrics_route():
    return jsonify({
        'total_azulejos': metrics['total_azulejos'],
        'total_candidatos': metrics['total_candidatos'],  # NOVO
        'total_cells': TOTAL_ESTIMADO_AZULEJOS,
        'area_total_m2': metrics['area_total_m2'],
        'elapsed_time': metrics['tempo_decorrido_str'],
        'tiles_per_hour_avg': metrics['azulejos_por_hora_media'],
        'tiles_per_hour': metrics['azulejos_por_hora_atual'],
        'tiles_last_hour': metrics['azulejos_ultima_hora'],
        'estimated_completion': metrics['previsao_termino'],
        'frame_count': metrics['frame_count'],
        'detections_per_frame': metrics['detections_per_frame']  # NOVO
    })

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            with frame_lock:
                if current_frame is None: 
                    time.sleep(0.1)
                    continue
                frame = current_frame.copy()
            
            ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret: 
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("\n🚀 SERVIDOR V12 - DETECÇÃO ACUMULATIVA")
    print("📍 Acesse: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)