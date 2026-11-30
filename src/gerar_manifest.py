# gerar_manifest.py
# Gera split_manifest.csv a partir de trainval.txt e test.txt do DeepPCB.
#
# Uso:
#   python gerar_manifest.py \
#       --trainval ./DeepPCB/PCBData/trainval.txt \
#       --test     ./DeepPCB/PCBData/test.txt \
#       --dataset_flat ./dataset_flat/ \
#       --exclude 90100034 \
#       --output split_manifest.csv

import argparse
import csv
import os


def extrair_pair_id(linha):
    primeira_coluna = linha.strip().split()[0]
    nome_arquivo = primeira_coluna.split('/')[-1]
    return nome_arquivo[:-4] if nome_arquivo.endswith('.jpg') else nome_arquivo


def processar_txt(caminho, split_nome, manifest):
    n = 0
    with open(caminho, 'r') as f:
        for linha in f:
            if not linha.strip():
                continue
            pid = extrair_pair_id(linha)
            if pid in manifest:
                if manifest[pid] != split_nome:
                    print(f"[WARN] {pid} aparece em {manifest[pid]} e {split_nome}; mantendo {manifest[pid]}")
                continue
            manifest[pid] = split_nome
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainval', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--dataset_flat', default='./dataset_flat/')
    parser.add_argument('--output', default='split_manifest.csv')
    parser.add_argument('--exclude', default='',
                        help='pair_ids a excluir (separados por vírgula), ex: 90100034')
    args = parser.parse_args()

    manifest = {}
    n_trainval = processar_txt(args.trainval, 'trainval', manifest)
    n_test = processar_txt(args.test, 'test', manifest)
    print(f"[raw] trainval={n_trainval} | test={n_test}")

    # Exclusões explícitas
    for pid in [x.strip() for x in args.exclude.split(',') if x.strip()]:
        if pid in manifest:
            print(f"[exclude] {pid} removido (era {manifest[pid]})")
            del manifest[pid]
        else:
            print(f"[exclude] {pid} não estava no manifest")

    dataset_ids = set()
    if os.path.exists(args.dataset_flat):
        for nome in os.listdir(args.dataset_flat):
            if nome.endswith('.jpg'):
                dataset_ids.add(nome.replace('defect_', '').replace('template_', '').replace('.jpg', ''))

    faltando = [pid for pid in manifest if pid not in dataset_ids]
    if faltando:
        print(f"\n[WARN] {len(faltando)} pair_ids no manifest NÃO existem em dataset_flat:")
        for pid in sorted(faltando)[:10]:
            print(f"       {pid} ({manifest[pid]})")
        if len(faltando) > 10:
            print(f"       ... e mais {len(faltando) - 10}")
        for pid in faltando:
            del manifest[pid]

    sobrando = [pid for pid in dataset_ids if pid not in manifest]
    if sobrando:
        print(f"\n[INFO] {len(sobrando)} pair_ids em dataset_flat NÃO estão no manifest:")
        for pid in sorted(sobrando)[:10]:
            print(f"       {pid}")
        if len(sobrando) > 10:
            print(f"       ... e mais {len(sobrando) - 10}")

    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pair_id', 'split'])
        for pid in sorted(manifest.keys()):
            writer.writerow([pid, manifest[pid]])

    n_tr = sum(1 for v in manifest.values() if v == 'trainval')
    n_te = sum(1 for v in manifest.values() if v == 'test')
    print(f"\n[manifest] Salvo em {args.output}")
    print(f"  trainval: {n_tr}")
    print(f"  test:     {n_te}")
    print(f"  total:    {len(manifest)}")


if __name__ == '__main__':
    main()