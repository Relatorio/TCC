#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recupera métricas por classe do held-out DeepPCB SEM retreinamento.

Requer:
  - common.py da versão final (13 genes, mesma usada no deploy final);
  - champion_weights_*.pth salvo pelo deploy.py;
  - deploy_*.pkl correspondente, criado pelo mesmo deploy.py;
  - split_manifest_group.csv e dataset_flat/ originais.

Exemplo:
  python recuperar_metricas_heldout.py \
      --weights champion_weights_gpu_20261116_214237.pth \
      --deploy deploy_gpu_20261116_214237.pkl \
      --manifest split_manifest_group.csv --data dataset_flat \
      --out-dir metricas_recuperadas --prefix ag_gpu

"""
import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def divisao(num, den):
    return float(num / den) if den else 0.0


def carregar_manifest(caminho):
    manifest = {}
    with open(caminho, encoding='utf-8-sig', newline='') as arq:
        leitor = csv.DictReader(arq)
        if not {'pair_id', 'split'}.issubset(leitor.fieldnames or []):
            raise ValueError('O manifest deve ter as colunas pair_id e split.')
        for linha in leitor:
            pid = linha['pair_id'].strip()
            if pid in manifest:
                raise ValueError(f'pair_id duplicado no manifest: {pid}')
            manifest[pid] = linha['split'].strip()
    return manifest


class DeepPCBTeste(Dataset):
    def __init__(self, pasta, manifest, res):
        pasta = Path(pasta)
        if not pasta.is_dir():
            raise FileNotFoundError(f'Pasta de imagens não encontrada: {pasta}')
        self.itens = []
        self.transform = transforms.Compose([
            transforms.Resize((res, res)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        for caminho in sorted(pasta.iterdir()):
            if caminho.suffix.lower() != '.jpg':
                continue
            nome = caminho.name
            if nome.startswith('defect_'):
                rotulo, pid = 1, nome[len('defect_'):-4]
            elif nome.startswith('template_'):
                rotulo, pid = 0, nome[len('template_'):-4]
            else:
                # Arquivos extras não correspondem a uma entrada válida do projeto.
                continue
            if manifest.get(pid) == 'test':
                self.itens.append((caminho, rotulo, pid))

        if not self.itens:
            raise RuntimeError('Nenhuma imagem do split test encontrada.')

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, indice):
        caminho, rotulo, pid = self.itens[indice]
        with Image.open(caminho) as img:
            img = img.convert('RGB')
            tensor = self.transform(img)
        return tensor, rotulo, caminho.name, pid


def ler_configuracao(args):
    if args.deploy:
        with open(args.deploy, 'rb') as arq:
            dados = pickle.load(arq)
    else:
        with open(args.metadata_json, encoding='utf-8') as arq:
            dados = json.load(arq)
    if not isinstance(dados, dict):
        raise ValueError('Metadados devem ser um dicionário.')
    gd = dados.get('champion_genes_dict', dados.get('genes_dict', dados))
    if not isinstance(gd, dict) or 'nome_modelo' not in gd or 'res' not in gd:
        raise ValueError('Metadados não contêm champion_genes_dict com nome_modelo e res.')
    return dados, gd


def criar_figura_matriz(tn, fp, fn, tp, caminho):
    try:
        import matplotlib.pyplot as plt
        matriz = [[tn, fp], [fn, tp]]
        fig, ax = plt.subplots(figsize=(5.6, 4.7))
        im = ax.imshow(matriz, cmap='Blues')
        ax.set_xticks([0, 1], labels=['Sem defeito', 'Defeito'])
        ax.set_yticks([0, 1], labels=['Sem defeito', 'Defeito'])
        ax.set_xlabel('Classe prevista')
        ax.set_ylabel('Classe real')
        ax.set_title('Matriz de confusão — teste held-out')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matriz[i][j]), ha='center', va='center',
                        color='white' if matriz[i][j] > max(tn, fp, fn, tp) / 2 else 'black')
        fig.colorbar(im, ax=ax, fraction=0.045)
        fig.tight_layout()
        fig.savefig(caminho, dpi=180)
        plt.close(fig)
        return True
    except ImportError:
        print('[aviso] matplotlib ausente: não foi gerada a imagem da matriz.')
        return False


def main():
    parser = argparse.ArgumentParser(description='Inferência held-out e métricas por classe, sem treinamento')
    parser.add_argument('--weights', required=True, help='Arquivo .pth do deploy correspondente')
    origem = parser.add_mutually_exclusive_group(required=True)
    origem.add_argument('--deploy', help='deploy_*.pkl com champion_genes_dict (apenas arquivo confiável)')
    origem.add_argument('--metadata-json', help='JSON com champion_genes_dict, alternativa ao pickle')
    parser.add_argument('--manifest', default='split_manifest_group.csv')
    parser.add_argument('--data', default='dataset_flat')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--out-dir', default='metricas_recuperadas')
    parser.add_argument('--prefix', default='modelo')
    parser.add_argument('--n-test-esperado', type=int, default=1240)
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error('--batch-size deve ser positivo.')
    if not Path(args.weights).is_file():
        raise FileNotFoundError(f'Pesos não encontrados: {args.weights}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA solicitada, mas indisponível neste computador.')
    device = torch.device('cuda' if (args.device == 'cuda' or
                          (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')

    import common
    if getattr(common, 'NUM_GENES', None) != 13:
        raise RuntimeError('common.py incompatível')

    metadados, gd = ler_configuracao(args)
    print(f"[modelo] {gd['nome_modelo']} | resolução={gd['res']} | device={device}")
    print('[modelo] Reconstruindo a arquitetura com pretrained=False (sem downloads).')
    modelo = common.construir_modelo(gd, num_classes=2, pretrained=False)

    # O deploy.py salva diretamente o state_dict: torch.save(modelo.state_dict(), ...).
    # weights_only=True impede desserialização arbitrária de objetos do pickle.
    pesos = torch.load(args.weights, map_location='cpu', weights_only=True)
    if not isinstance(pesos, dict):
        raise ValueError('O .pth não contém um state_dict conforme deploy.py.')
    modelo.load_state_dict(pesos, strict=True)
    modelo = modelo.to(device).eval()
    print('[modelo] Pesos carregados com strict=True; nenhum treinamento será realizado.')

    manifest = carregar_manifest(args.manifest)
    dataset = DeepPCBTeste(args.data, manifest, int(gd['res']))
    contagem = Counter(rotulo for _, rotulo, _ in dataset.itens)
    contagem_pares = Counter(pid for _, _, pid in dataset.itens)
    if any(n != 2 for n in contagem_pares.values()):
        raise RuntimeError('O split test não contém exatamente um par completo de imagens por pair_id.')
    if any({rotulo for _, rotulo, pid in dataset.itens if pid == par} != {0, 1}
           for par in contagem_pares):
        raise RuntimeError('Algum par do teste não contém uma imagem de cada classe.')
    if len(dataset) != args.n_test_esperado:
        raise RuntimeError(f'Quantidade incorreta de imagens de teste: {len(dataset)}; '
                           f'esperadas {args.n_test_esperado}. Confira pasta e manifest.')
    if metadados.get('n_test') is not None and int(metadados['n_test']) != len(dataset):
        raise RuntimeError('n_test do deploy não coincide com o manifest/dataset fornecido.')
    print(f'[teste] {len(dataset)} imagens, {len(contagem_pares)} pares; '
          f'sem defeito={contagem[0]}, defeito={contagem[1]}.')

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device.type == 'cuda'))
    tn = fp = fn = tp = 0
    linhas = []
    with torch.inference_mode():
        for imagens, rotulos, arquivos, pair_ids in loader:
            saida = modelo(imagens.to(device))
            probabilidades = torch.softmax(saida, dim=1)[:, 1].cpu().tolist()
            preditos = saida.argmax(dim=1).cpu().tolist()
            verdadeiros = rotulos.tolist()
            for arquivo, pid, real, pred, prob in zip(
                    arquivos, pair_ids, verdadeiros, preditos, probabilidades):
                real, pred = int(real), int(pred)
                if real == 0 and pred == 0: tn += 1
                elif real == 0 and pred == 1: fp += 1
                elif real == 1 and pred == 0: fn += 1
                else: tp += 1
                linhas.append({
                    'arquivo': arquivo,
                    'pair_id': pid,
                    'grupo_captura': pid[:5],
                    'classe_real': real,
                    'classe_prevista': pred,
                    'score_softmax_defeito': round(float(prob), 8),
                    'acerto': int(real == pred),
                })

    n = len(linhas)
    acuracia = 100 * divisao(tp + tn, n)
    precisao = 100 * divisao(tp, tp + fp)
    recall = 100 * divisao(tp, tp + fn)
    fnr = 100 * divisao(fn, fn + tp)
    especificidade = 100 * divisao(tn, tn + fp)
    f1 = 100 * divisao(2 * tp, 2 * tp + fp + fn)
    acuracia_balanceada = (recall + especificidade) / 2
    metricas = {
        'modelo': gd['nome_modelo'],
        'resolucao': int(gd['res']),
        'device_inferencia': str(device),
        'arquivo_pesos': Path(args.weights).name,
        'n_test': n,
        'positiva': 'defect_ = 1 (defeito)',
        'negativa': 'template_ = 0 (sem defeito)',
        'verdadeiros_negativos_TN': tn,
        'falsos_positivos_FP': fp,
        'falsos_negativos_FN': fn,
        'verdadeiros_positivos_TP': tp,
        'acuracia_pct': acuracia,
        'precisao_defeito_pct': precisao,
        'recall_defeito_pct': recall,
        'taxa_falsos_negativos_pct': fnr,
        'especificidade_sem_defeito_pct': especificidade,
        'f1_defeito_pct': f1,
        'acuracia_balanceada_pct': acuracia_balanceada,
    }

    destino = Path(args.out_dir)
    destino.mkdir(parents=True, exist_ok=True)
    prefixo = args.prefix
    arq_predicoes = destino / f'predicoes_{prefixo}.csv'
    arq_matriz = destino / f'matriz_confusao_{prefixo}.csv'
    arq_metricas = destino / f'metricas_{prefixo}.json'
    arq_figura = destino / f'matriz_confusao_{prefixo}.png'

    with open(arq_predicoes, 'w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        escritor.writeheader()
        escritor.writerows(linhas)
    with open(arq_matriz, 'w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.writer(f)
        escritor.writerow(['classe_real\\classe_prevista', 'sem_defeito_0', 'defeito_1'])
        escritor.writerow(['sem_defeito_0', tn, fp])
        escritor.writerow(['defeito_1', fn, tp])
    with open(arq_metricas, 'w', encoding='utf-8') as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    criou_figura = criar_figura_matriz(tn, fp, fn, tp, arq_figura)

    print('\n[MATRIZ DE CONFUSÃO] Linhas=reais; colunas=previstas')
    print(f'              sem_defeito  defeito')
    print(f'  sem_defeito {tn:>10} {fp:>8}')
    print(f'  defeito     {fn:>10} {tp:>8}')
    print(f'\nAcurácia:             {acuracia:.2f}%')
    print(f'Precisão (defeito):   {precisao:.2f}%')
    print(f'Recall (defeito):     {recall:.2f}%')
    print(f'Taxa de FN:          {fnr:.2f}%')
    print(f'F1 (defeito):        {f1:.2f}%')
    print(f'Especificidade:       {especificidade:.2f}%')

    acc_registrada = metadados.get('acc_test_heldout')
    if acc_registrada is not None:
        diferenca = abs(acuracia - float(acc_registrada))
        print(f'\n[checagem] Acurácia registrada no deploy: {float(acc_registrada):.2f}%')
        if diferenca > 0.05:
            print(f'[ATENÇÃO] Divergência de {diferenca:.3f} p.p.! '
                  'Confirme pesos, metadados, manifest, código common.py e ambiente.')
        else:
            print('[checagem] Resultado reproduz a acurácia registrada (até arredondamento).')

    print(f'\nArquivos gerados: {arq_predicoes}, {arq_matriz}, {arq_metricas}' +
          (f', {arq_figura}' if criou_figura else ''))


if __name__ == '__main__':
    main()
