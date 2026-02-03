import cv2
import os
import glob
import random
import numpy as np

# ================= CONFIGURAÇÕES =================
# Caminhos das pastas (Ajuste se necessário)
PASTA_IMAGENS = 'dataset_azulejos_obb/images/train'
PASTA_LABELS = 'dataset_azulejos_obb/labels/train'

# Onde salvar as imagens de teste
PASTA_SAIDA = 'verificacao_visual'
# =================================================

def desenhar_labels():
    # 1. Cria pasta de saída
    if not os.path.exists(PASTA_SAIDA):
        os.makedirs(PASTA_SAIDA)

    # 2. Pega todas as imagens
    imagens = glob.glob(os.path.join(PASTA_IMAGENS, "*.jpg"))
    if not imagens:
        print("❌ Nenhuma imagem encontrada! Verifique o caminho PASTA_IMAGENS.")
        return

    print(f"📂 Total de imagens encontradas: {len(imagens)}")
    
    # 3. Escolhe 5 imagens aleatórias para testar (ou pega as primeiras 5)
    amostras = random.sample(imagens, min(len(imagens), 5))

    print(f"🎨 Gerando {len(amostras)} imagens de teste na pasta '{PASTA_SAIDA}'...")

    for img_path in amostras:
        # Carrega imagem
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        
        # Acha o label correspondente
        nome_txt = os.path.basename(img_path).replace('.jpg', '.txt')
        txt_path = os.path.join(PASTA_LABELS, nome_txt)
        
        if not os.path.exists(txt_path):
            print(f"⚠️ Aviso: Label não encontrado para {nome_txt}")
            continue
            
        # Lê as coordenadas
        with open(txt_path, 'r') as f:
            linhas = f.readlines()
            
        # Desenha cada caixa
        for linha in linhas:
            parts = linha.strip().split()
            class_id = int(parts[0])
            coords_norm = [float(x) for x in parts[1:]] # Lista de floats 0.0 a 1.0
            
            # O YOLO OBB tem 8 coordenadas (x1, y1, x2, y2, x3, y3, x4, y4)
            # Precisamos desnormalizar (multiplicar pelo tamanho da imagem)
            poly_points = []
            for i in range(0, len(coords_norm), 2):
                x = int(coords_norm[i] * w)
                y = int(coords_norm[i+1] * h)
                poly_points.append([x, y])
            
            # Transforma em array numpy para o OpenCV desenhar
            pts = np.array(poly_points, np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            # Desenha o polígono (Verde espesso)
            cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
            
            # Pinta o primeiro ponto de Vermelho (para saber onde começa/cabeçalho)
            cv2.circle(img, tuple(poly_points[0]), 5, (0, 0, 255), -1)

        # Salva a imagem desenhada
        nome_saida = os.path.join(PASTA_SAIDA, "debug_" + os.path.basename(img_path))
        cv2.imwrite(nome_saida, img)
        print(f"✅ Salvo: {nome_saida}")

    print("\n🏁 Verificação concluída!")
    print(f"Vá até a pasta '{PASTA_SAIDA}' e abra as imagens para conferir.")

if __name__ == "__main__":
    desenhar_labels()