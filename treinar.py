import os
from ultralytics import YOLO

def main():
    print("="*60)
    print("🚀 INICIANDO TREINAMENTO YOLO11 OBB (SOTA - State of the Art)")
    print("="*60)
    
    # 1. CAMINHO DO DATASET
    # Ajuste o caminho conforme sua pasta real
    caminho_yaml = os.path.abspath("dataset_azulejos_obb/data.yaml")
    
    if not os.path.exists(caminho_yaml):
        print(f"❌ ERRO: Arquivo não encontrado: {caminho_yaml}")
        return
    
    # 2. CARREGAR O MODELO MAIS ATUAL (YOLO11)
    # Mudamos de 'yolov8n-obb.pt' para 'yolo11s-obb.pt'
    # O 's' (Small) é mais inteligente que o 'n' (Nano) e vai detectar melhor os azulejos difíceis.
    print("📦 Baixando YOLO11 Small OBB (Mais preciso)...")
    try:
        model = YOLO('yolo11s-obb.pt') 
    except Exception as e:
        print(f"❌ Erro ao baixar modelo: {e}")
        print("Dica: Rode 'pip install -U ultralytics' no terminal.")
        return

    # 3. TREINAR
    print("🔥 Iniciando treinamento com YOLO11...")
    print("Nota: O modelo 's' é mais pesado que o 'n'. Se ficar muito lento, volte para 'yolo11n-obb.pt'")
    
    try:
        model.train(
            data=caminho_yaml,
            epochs=30,       
            imgsz=640,       
            batch=6,         # Mantive baixo por segurança (CPU)
            device='cpu',    # Use '0' se tiver GPU NVIDIA
            name='modelo_azulejo_yolo11_small', 
            patience=15,
            verbose=True,
            plots=True       # Gera gráficos de aprendizado no final
        )
    except Exception as e:
        print(f"❌ Erro no treino: {e}")
        return
    
    print("="*60)
    print("✅ FIM! O YOLO11 finalizou o serviço.")
    print("Novo modelo salvo em:")
    print("runs/obb/modelo_azulejo_yolo11_small/weights/best.pt")

if __name__ == '__main__':
    main()