# deploy.py
# Treina o campeão com Early Stopping (Validação) e avalia no test held-out.

import argparse
import csv
import os
import pickle
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from common import decodificar_genes, construir_modelo
from run_ga import DatasetDeepPCB, DatasetResolucao

SEED_AVALIACAO = 42


def carregar_manifest(caminho):
    manifest = {}
    with open(caminho, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest[row['pair_id']] = row['split']
    return manifest


def split_estratificado_80_20(pair_ids, seed=42):
    """Divide os pair_ids em 80% treino / 20% validação, respeitando grupos."""
    from sklearn.model_selection import GroupShuffleSplit
    groups = [pid[:5] for pid in pair_ids]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(gss.split(pair_ids, groups=groups))
    return train_idx, val_idx


def medir_latencia_real(modelo, res, device, target):
    n_warmup = 10 if target == 'gpu' else 5
    n_rep = 30 if target == 'gpu' else 10
    modelo.eval()
    x = torch.randn(1, 3, res, res).to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = modelo(x)
    if device.type == 'cuda': torch.cuda.synchronize()
    tempos = []
    with torch.no_grad():
        for _ in range(n_rep):
            if device.type == 'cuda': torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = modelo(x)
            if device.type == 'cuda': torch.cuda.synchronize()
            tempos.append((time.perf_counter() - t0) * 1000)
    return float(np.median(tempos))


def avaliar(modelo, loader, device, criterio=None):
    modelo.eval()
    acertos, total = 0, 0
    loss_total = 0.0
    with torch.no_grad():
        for imagens, rotulos in loader:
            imagens, rotulos = imagens.to(device), rotulos.to(device)
            previsoes = modelo(imagens)
            if criterio:
                loss_total += criterio(previsoes, rotulos).item()
            _, predito = torch.max(previsoes, 1)
            total += rotulos.size(0)
            acertos += (predito == rotulos).sum().item()
    acc = 100.0 * acertos / max(1, total)
    loss_media = loss_total / len(loader) if criterio else None
    return acc, loss_media


def treinar_com_early_stopping(modelo, train_loader, val_loader, test_loader,
                                device, max_epochs, lr, wd, patience=5):
    """Treina com early stopping na VALIDAÇÃO (val_loss)."""
    modelo = modelo.to(device)
    criterio = nn.CrossEntropyLoss()
    
    head_params = [p for n, p in modelo.named_parameters() if ("head" in n or "classifier" in n) and p.requires_grad]
    backbone_params = [p for n, p in modelo.named_parameters() if not ("head" in n or "classifier" in n) and p.requires_grad]
    otimizador = optim.AdamW([
        {'params': backbone_params, 'lr': lr},
        {'params': head_params, 'lr': lr * 10},
    ], weight_decay=wd)

    print(f"\n{'Época':<6} | {'Train Acc':<10} | {'Val Acc':<10} | {'Gap':<8} | {'Val Loss':<10} | {'Status'}")
    print("-" * 75)

    melhor_val_loss = float('inf')
    best_state = None
    best_epoch = -1
    patience_counter = 0

    for epoch in range(max_epochs):
        modelo.train()
        for imagens, rotulos in train_loader:
            imagens, rotulos = imagens.to(device), rotulos.to(device)
            otimizador.zero_grad(set_to_none=True)
            erro = criterio(modelo(imagens), rotulos)
            erro.backward()
            otimizador.step()

        train_acc, _ = avaliar(modelo, train_loader, device)
        val_acc, val_loss_atual = avaliar(modelo, val_loader, device, criterio=criterio)
        gap = train_acc - val_acc

        status = ""
        if val_loss_atual < melhor_val_loss - 1e-4:
            melhor_val_loss = val_loss_atual
            best_state = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}
            best_epoch = epoch + 1
            patience_counter = 0
            status = "★ melhor val_loss"
        else:
            patience_counter += 1
            status = f"paciência {patience_counter}/{patience}"

        print(f"{epoch+1:<6} | {train_acc:>9.2f}% | {val_acc:>9.2f}% | {gap:>7.2f}% | {val_loss_atual:>9.4f} | {status}")

        if patience_counter >= patience:
            print(f"\n[Early Stopping] Sem melhora na validação por {patience} épocas. Parando.")
            break

    modelo.load_state_dict(best_state)
    
    test_acc, _ = avaliar(modelo, test_loader, device)
    print(f"\n[Teste Held-out] Acurácia avaliada uma única vez após early stopping: {test_acc:.2f}%")
    
    return modelo, best_epoch, melhor_val_loss, test_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resultado', type=str, required=True)
    parser.add_argument('--target', choices=['gpu', 'cpu'], required=True)
    parser.add_argument('--manifest', type=str, default='split_manifest_group.csv')
    parser.add_argument('--data', type=str, default='./dataset_flat/')
    parser.add_argument('--max_epochs', type=int, default=20, help='Máximo de épocas (early stopping pode parar antes)')
    parser.add_argument('--patience', type=int, default=5, help='Paciência para early stopping')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--output_dir', type=str, default='.')
    args = parser.parse_args()

    if not os.path.exists(args.output_dir): os.makedirs(args.output_dir, exist_ok=True)
    if args.target == 'gpu' and not torch.cuda.is_available():
        raise RuntimeError("Target GPU requisitado, mas CUDA não está disponível. Abortando.")
    device = torch.device("cuda" if (torch.cuda.is_available() and args.target == 'gpu') else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A'}")

    with open(args.resultado, 'rb') as f:
        champions = pickle.load(f)
    if not champions:
        raise RuntimeError("Arquivo de resultado vazio.")
    champ = champions[0]
    genes = np.array(champ['genes'])
    gd = champ['genes_dict']
    acc_proxy = champ.get('accuracy')
    lat_pred = champ.get('latency')

    print(f"\n[campeão] {gd['nome_modelo']} | res={gd['res']} | act={gd['act']} | keep={gd['keep_ratio']:.2f}")
    if acc_proxy is not None:
        print(f"[campeão] acc_proxy={acc_proxy:.2f}% | lat_pred={lat_pred:.2f} ms")

    print(f"\nCarregando manifest: {args.manifest}")
    manifest = carregar_manifest(args.manifest)

    print(f"Carregando dataset: {args.data}")
    full_dataset = DatasetDeepPCB(args.data, cache=True)

    trainval_idx = [i for i, pid in enumerate(full_dataset.pair_ids) if manifest.get(pid) == 'trainval']
    test_idx = [i for i, pid in enumerate(full_dataset.pair_ids) if manifest.get(pid) == 'test']

    if not trainval_idx or not test_idx:
        raise RuntimeError("Trainval ou test vazios no manifest.")

    trainval_pairs = set(full_dataset.pair_ids[i] for i in trainval_idx)
    test_pairs = set(full_dataset.pair_ids[i] for i in test_idx)
    if not trainval_pairs.isdisjoint(test_pairs):
        raise RuntimeError("LEAKAGE: par_id presente em trainval e test simultaneamente.")

    print(f"\n[split oficial] Trainval: {len(trainval_idx)} imagens | Test: {len(test_idx)} imagens")

    #Split interno do trainval em treino (80%) e validação (20%)
    trainval_pair_ids = [full_dataset.pair_ids[i] for i in trainval_idx]
    train_local, val_local = split_estratificado_80_20(trainval_pair_ids, seed=SEED_AVALIACAO)
    train_final_idx = [trainval_idx[i] for i in train_local]
    val_final_idx = [trainval_idx[i] for i in val_local]

    print(f"[split interno] Treino real: {len(train_final_idx)} imagens | Validação: {len(val_final_idx)} imagens")

    # Loaders
    train_ds = DatasetResolucao(full_dataset, train_final_idx, gd['res'])
    val_ds = DatasetResolucao(full_dataset, val_final_idx, gd['res'])
    test_ds = DatasetResolucao(full_dataset, test_idx, gd['res'])
    generator = torch.Generator()
    generator.manual_seed(SEED_AVALIACAO)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type=='cuda'), generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=(device.type=='cuda'))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=(device.type=='cuda'))

    torch.manual_seed(SEED_AVALIACAO)
    if device.type == 'cuda': torch.cuda.manual_seed_all(SEED_AVALIACAO)
    modelo = construir_modelo(gd, num_classes=2, pretrained=True)

    print(f"\nTreinando com Early Stopping (max {args.max_epochs} épocas, paciência {args.patience})...")
    t0 = time.time()
    modelo, best_epoch, best_val_loss, acc_test = treinar_com_early_stopping(
        modelo, train_loader, val_loader, test_loader, device,
        max_epochs=args.max_epochs, lr=gd['lr'], wd=gd['wd'], patience=args.patience
    )
    dt_treino = time.time() - t0

    print(f"\n[Early Stopping] Melhor época: {best_epoch} | Melhor Val Loss: {best_val_loss:.4f}")
    print(f"[test] Acurácia held-out FINAL: {acc_test:.2f}%")

    print(f"\nMedindo latência real no hardware ({args.target})...")
    lat_real = medir_latencia_real(modelo, gd['res'], device, args.target)
    if lat_pred is not None:
        err_pct = abs(lat_real - lat_pred) / lat_real * 100
        print(f"[lat] real={lat_real:.2f} ms | predito={lat_pred:.2f} ms | erro={err_pct:.1f}%")
    else:
        print(f"[lat] real={lat_real:.2f} ms")

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    weights_path = os.path.join(args.output_dir, f'champion_weights_{args.target}_{ts}.pth')
    torch.save(modelo.state_dict(), weights_path)
    print(f"[save] Pesos do modelo salvos em: {weights_path}")

    out = {
        'champion_genes': genes.tolist(),
        'champion_genes_dict': gd,
        'acc_proxy_trainval_split': acc_proxy,
        'lat_pred': lat_pred,
        'acc_test_heldout': acc_test,
        'lat_real_ms': lat_real,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'max_epochs': args.max_epochs,
        'patience': args.patience,
        'n_trainval_total': len(trainval_idx),
        'n_train_real': len(train_final_idx),
        'n_val': len(val_final_idx),
        'n_test': len(test_idx),
        'target': args.target,
        'tempo_treino_min': dt_treino / 60,
        'weights_path': weights_path
    }
    out_path = os.path.join(args.output_dir, f'deploy_{args.target}_{ts}.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(out, f)
    print(f"\n[deploy] Resultado salvo em: {out_path}")


if __name__ == '__main__':
    main()