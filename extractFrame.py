import cv2
import os
import glob

# ================= CONFIGURAÇÕES =================
VIDEO_PATH = 'cenaGravadaCompleta.mp4'  
PASTA_LABELS = 'dataset_azulejos_obb/labels/train'
PASTA_IMAGENS = 'dataset_azulejos_obb/images/train'

# INTERVALO DE PULO (IMPORTANTE!)
# 1 = Salva todos (111 mil fotos -> Muito pesado)
# 30 = Salva 1 a cada 30 frames (Aprox 3.700 fotos -> Ideal para treino)
INTERVALO_FRAMES = 30 
# =================================================

def extrair_frames_inteligente():
    # 1. Lista todos os arquivos .txt que você gerou
    print(f"📂 Lendo arquivos de anotação em: {PASTA_LABELS}...")
    arquivos_txt = glob.glob(os.path.join(PASTA_LABELS, "frame_*.txt"))
    
    if not arquivos_txt:
        print("❌ Nenhum arquivo .txt encontrado. Verifique o caminho.")
        return

    # Cria um conjunto (set) com os números dos frames que existem
    frames_com_anotacao = set()
    for arq in arquivos_txt:
        try:
            nome = os.path.basename(arq)
            num = int(nome.replace('frame_', '').replace('.txt', ''))
            frames_com_anotacao.add(num)
        except:
            pass
            
    total_anotados = len(frames_com_anotacao)
    print(f"✅ Encontrados {total_anotados} frames anotados.")
    print(f"📉 Aplicando filtro: Salvando apenas 1 a cada {INTERVALO_FRAMES} frames...")

    # 2. Abre o vídeo e extrai
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ Erro ao abrir vídeo.")
        return

    if not os.path.exists(PASTA_IMAGENS):
        os.makedirs(PASTA_IMAGENS)

    frame_atual = 0
    salvos = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # A LÓGICA MÁGICA:
        # 1. O frame precisa ter anotação (estar na lista)
        # 2. O frame precisa ser múltiplo do intervalo (0, 30, 60, 90...)
        if (frame_atual in frames_com_anotacao) and (frame_atual % INTERVALO_FRAMES == 0):
            nome_img = f"frame_{frame_atual:06d}.jpg"
            caminho = os.path.join(PASTA_IMAGENS, nome_img)
            cv2.imwrite(caminho, frame)
            salvos += 1
            print(f"📸 Salvando: {nome_img} (Progresso: {salvos} imgs)", end='\r')

        frame_atual += 1

    cap.release()
    print(f"\n\n🎉 CONCLUÍDO! Você gerou um dataset otimizado com {salvos} imagens.")
    print(f"💾 As imagens estão em: {PASTA_IMAGENS}")

if __name__ == "__main__":
    extrair_frames_inteligente()