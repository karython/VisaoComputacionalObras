import xml.etree.ElementTree as ET
import os

# ================= CONFIGURAÇÕES =================
ARQUIVO_XML = 'annotations.xml'  # Nome do arquivo XML extraído
PASTA_SAIDA = 'dataset_azulejos_obb/labels/train'
# =================================================

def converter_cvat_xml_para_yolo_obb():
    if not os.path.exists(ARQUIVO_XML):
        print(f"❌ Erro: Arquivo {ARQUIVO_XML} não encontrado.")
        return

    if not os.path.exists(PASTA_SAIDA):
        os.makedirs(PASTA_SAIDA)

    try:
        tree = ET.parse(ARQUIVO_XML)
        root = tree.getroot()
    except Exception as e:
        print(f"❌ Erro ao ler o XML: {e}")
        return

    print("🔄 Convertendo anotações...")
    
    # Mapeamento de classes (adicione mais se tiver outras tags no CVAT)
    class_map = {'azulejo': 0, 'azulejos': 0} 

    # ========================================================
    # CORREÇÃO DO ERRO: Busca Inteligente do Tamanho do Vídeo
    # ========================================================
    width = 0
    height = 0
    
    # Tenta achar a tag original_size em qualquer lugar (.//)
    size_node = root.find('.//original_size')
    
    if size_node is not None:
        try:
            width = int(size_node.find('width').text)
            height = int(size_node.find('height').text)
        except AttributeError:
            pass

    # Se falhou, tenta ver se é formato de imagens soltas
    if width == 0:
        img_node = root.find('.//image')
        if img_node is not None and 'width' in img_node.attrib:
            width = int(img_node.attrib['width'])
            height = int(img_node.attrib['height'])

    # Se falhou tudo, usa um padrão de segurança (Full HD)
    if width == 0 or height == 0:
        print("⚠️ AVISO: Não achei o tamanho do vídeo no XML.")
        print("➡️ Assumindo tamanho padrão: 1920x1080 (Full HD).")
        print("➡️ Se seu vídeo for diferente, edite as linhas 53/54 deste script.")
        width = 1920
        height = 1080
    else:
        print(f"📏 Dimensões detectadas no XML: {width}x{height}")

    # ========================================================

    count_files = 0
    tracks = root.findall('track')
    
    # Dicionário para agrupar por frame: {frame_num: [linhas_txt]}
    frame_annotations = {}

    for track in tracks:
        label = track.attrib.get('label')
        # Normaliza o nome da label para minusculo para evitar erros (Azulejo vs azulejo)
        class_id = class_map.get(label.lower(), 0) 

        for polygon in track.findall('polygon'):
            frame_num = int(polygon.attrib.get('frame'))
            points_str = polygon.attrib.get('points')
            
            # Formata pontos: "x1,y1;x2,y2..." -> "x1 y1 x2 y2..."
            yolo_points = points_str.replace(',', ' ').replace(';', ' ')
            
            # Linha temporária (ainda em pixels absolutos)
            line = f"{class_id} {yolo_points}"
            
            if frame_num not in frame_annotations:
                frame_annotations[frame_num] = []
            frame_annotations[frame_num].append(line)

    # Processa e salva os arquivos normalizados
    for frame_num, lines in frame_annotations.items():
        normalized_lines = []
        for line in lines:
            parts = line.strip().split()
            cls = parts[0]
            coords = [float(x) for x in parts[1:]]
            
            norm_coords = []
            # Normalização (dividir coordenada por largura/altura total)
            for i in range(0, len(coords), 2):
                nx = coords[i] / width
                ny = coords[i+1] / height
                # Garante que fique entre 0 e 1 (segurança)
                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))
                norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])
            
            normalized_lines.append(f"{cls} " + " ".join(norm_coords) + "\n")

        filename = f"frame_{frame_num:06d}.txt"
        path = os.path.join(PASTA_SAIDA, filename)
        
        with open(path, 'w') as f:
            f.writelines(normalized_lines)
            
        count_files += 1

    print(f"✅ Sucesso! Gerados {count_files} arquivos .txt em '{PASTA_SAIDA}'.")

if __name__ == "__main__":
    converter_cvat_xml_para_yolo_obb()