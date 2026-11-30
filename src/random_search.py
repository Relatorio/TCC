# random_search.py
# Baseline de busca aleatória com o mesmo orçamento do GA.

import argparse
import csv
import os
import pickle
import time
import datetime
import traceback
import numpy as np
import torch

from run_ga import (
    DatasetDeepPCB, DatasetResolucao, carregar_manifest, 
    treinar_proxy, SEED_AVALIACAO, split_por_grupo
)
from common import decodificar_genes, verificar_viabilidade, construir_modelo, chave_avaliacao, NUM_GENES
from mlp_predictor import carregar_predictor, predict_latency

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, required=True, choices=['gpu', 'cpu'])
    parser.add_argument('--lambda_val', type=float, default=0.5)
    parser.add_argument('--lut', type=str, default='lut_final.pkl')
    parser.add_argument('--predictor', type=str, default=None)
    parser.add_argument('--data', type=str, default='./dataset_flat/')
    parser.add_argument('--manifest', type=str, default='split_manifest_group.csv')
    parser.add_argument('--n_samples', type=int, default=6000)
    parser.add_argument('--proxy_epochs', type=int, default=8)
    parser.add_argument('--proxy_train_size', type=int, default=1400)
    parser.add_argument('--proxy_val_size', type=int, default=360)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42) 
    parser.add_argument('--output_dir', type=str, default='.')
    args = parser.parse_args()

    if args.predictor is None: args.predictor = f'predictor_{args.target}.pt'
    os.makedirs(args.output_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.output_dir, f'rs_log_{args.target}_{timestamp}.csv')
    err_path = os.path.join(args.output_dir, f'rs_erros_{args.target}_{timestamp}.log')

    #RNG dedicado para a busca
    rng = np.random.default_rng(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} | Seed: {args.seed} | Amostras: {args.n_samples}")

    # LUT e MAX_LAT
    with open(args.lut, 'rb') as f:
        lut_data = pickle.load(f)
    target_key = f'lat_{args.target}'
    latencias = [v.get(target_key, float('nan')) for v in lut_data.values()
                if np.isfinite(v.get(target_key, float('nan'))) and v.get(target_key, float('nan')) > 0]
    max_lat_dinamico = float(np.max(latencias))
    print(f"[LUT] MAX_LAT: {max_lat_dinamico:.2f} ms")

    # Preditor
    predictor_data = carregar_predictor(args.predictor, device='cpu')

    # Dataset
    manifest = carregar_manifest(args.manifest)
    full_dataset = DatasetDeepPCB(args.data, cache=True)
    trainval_idx = [i for i, pid in enumerate(full_dataset.pair_ids) if manifest.get(pid) == 'trainval']
    
    # Split interno idêntico ao GA
    trainval_pair_ids = [full_dataset.pair_ids[i] for i in trainval_idx]
    local_train, local_val, _, _ = split_por_grupo(
        trainval_pair_ids, n_train_target=args.proxy_train_size, 
        n_val_target=args.proxy_val_size, seed=42
    )
    train_idx = [trainval_idx[i] for i in local_train]
    val_idx = [trainval_idx[i] for i in local_val]

    print(f"Buscando {args.n_samples} amostras aleatórias...")

    best_fit_global = -1e300
    best_genes_global = None
    best_metrics_global = None
    fitness_cache = {}

    #Contadores de orçamento
    stats = {'gerados': 0, 'viaveis': 0, 'inviaveis': 0, 'cache_hits': 0, 'treinados': 0, 'erros': 0}

    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(["Amostra", "Fit", "Acc", "Lat", "Status"])

    for i in range(args.n_samples):
        #Usa o rng dedicado
        genes = rng.uniform(0, 1, NUM_GENES) 
        gd = decodificar_genes(genes)
        key = chave_avaliacao(gd)
        stats['gerados'] += 1

        if key in fitness_cache:
            res, status = fitness_cache[key]
            stats['cache_hits'] += 1
            if status == "OK": stats['viaveis'] += 1
            else: stats['inviaveis'] += 1
        else:
            viavel, _ = verificar_viabilidade(gd)
            if not viavel:
                res, status = None, "Inviavel"
                fitness_cache[key] = (res, status)
                stats['inviaveis'] += 1
            else:
                stats['viaveis'] += 1
                torch.manual_seed(SEED_AVALIACAO)
                if device.type == 'cuda': torch.cuda.manual_seed_all(SEED_AVALIACAO)
                try:
                    modelo = construir_modelo(gd, num_classes=2, pretrained=True)
                    train_ds = DatasetResolucao(full_dataset, train_idx, gd['res'])
                    val_ds = DatasetResolucao(full_dataset, val_idx, gd['res'])
                    
                    generator = torch.Generator()
                    generator.manual_seed(SEED_AVALIACAO)
                    
                    train_loader = torch.utils.data.DataLoader(
                        train_ds, batch_size=args.batch_size, shuffle=True, generator=generator)
                    val_loader = torch.utils.data.DataLoader(
                        val_ds, batch_size=args.batch_size, shuffle=False)
                    
                    torch.manual_seed(SEED_AVALIACAO)
                    if device.type == 'cuda': torch.cuda.manual_seed_all(SEED_AVALIACAO)
                    
                    acc = treinar_proxy(modelo, train_loader, val_loader, device, epochs=args.proxy_epochs, lr=gd['lr'], wd=gd['wd'])
                    stats['treinados'] += 1
                    
                    del modelo
                    if device.type == 'cuda': torch.cuda.empty_cache()
                    
                    model_p, scX, scY, _ = predictor_data
                    lat = float(predict_latency(genes, model_p, scX, scY, device='cpu'))
                    
                    res = {'accuracy': acc, 'latency': lat}
                    status = "OK"
                    fitness_cache[key] = (res, status)
                except Exception as e:
                    with open(err_path, 'a') as ef:
                        ef.write(f"\n{'='*50}\nAmostra {i}\nGenes: {genes.tolist()}\n")
                        ef.write(traceback.format_exc())
                    res, status = None, "Erro"
                    fitness_cache[key] = (res, status)
                    stats['erros'] += 1

        if res is not None:
            lat_norm = (res['latency'] / max_lat_dinamico) * 100.0
            fit = res['accuracy'] - (args.lambda_val * lat_norm)
            if fit > best_fit_global:
                best_fit_global = fit
                best_genes_global = genes.copy()
                best_metrics_global = res
        else:
            fit = -1e300

        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([i, f"{fit:.4f}", res['accuracy'] if res else 0, res['latency'] if res else 0, status])

        if (i+1) % 100 == 0:
            print(f"  [{i+1}/{args.n_samples}] Melhor fit: {best_fit_global:.4f}")

    # Salvar melhor
    if best_genes_global is not None:
        out_data = [{
            'genes': best_genes_global.tolist(),
            'genes_dict': decodificar_genes(best_genes_global),
            'accuracy': float(best_metrics_global['accuracy']),
            'latency': float(best_metrics_global['latency']),
            'fitness': float(best_fit_global),
            'stats': stats 
        }]
        pkl_path = os.path.join(args.output_dir, f'resultado_rs_{args.target}_{timestamp}.pkl')
        with open(pkl_path, 'wb') as f: pickle.dump(out_data, f)
        
        print(f"\n{'='*50}")
        print(f"RESUMO DA BUSCA ALEATÓRIA")
        print(f"  Gerados:    {stats['gerados']}")
        print(f"  Viáveis:    {stats['viaveis']}")
        print(f"  Inviáveis:  {stats['inviaveis']}")
        print(f"  Cache Hits: {stats['cache_hits']}")
        print(f"  Treinados:  {stats['treinados']}")
        print(f"  Erros:      {stats['erros']}")
        print(f"{'='*50}")
        print(f"Melhor configuração salva em: {pkl_path}")

if __name__ == "__main__":
    main()