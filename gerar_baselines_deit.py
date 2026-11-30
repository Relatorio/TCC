"""Gera arquivos .pkl de modelos-base DeiT para avaliação com deploy.py.

Modelos-base: variantes DeiT completas, sem adaptações estruturais.
Treinamento: o mesmo protocolo do deploy.py (split, AdamW, early stopping).

Uso:
    python gerar_baselines_deit.py --output_dir .
    python gerar_baselines_deit.py --output_dir . --lr 1e-4 --wd 0.05

"""

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

from common import NUM_GENES, MODELOS_VALIDOS, decodificar_genes

MODELOS = {
    "gpu": "deit_small_patch16_224",
    "cpu": "deit_tiny_patch16_224",
}


def gerar_genes_baseline(nome_modelo: str, lr: float, wd: float):
    if not (1e-5 <= lr <= 1e-4):
        raise ValueError("O LR deve estar em [1e-5, 1e-4] para ser codificado no genoma atual.")
    if not (0.0 <= wd <= 0.1):
        raise ValueError("O weight decay deve estar em [0.0, 0.1].")
    idx = MODELOS_VALIDOS.index(nome_modelo)
    g = np.zeros(NUM_GENES, dtype=np.float64)
    g[0] = (idx + 0.5) / len(MODELOS_VALIDOS)  # arquitetura exata
    g[1] = 1.0     # keep_ratio = 1.0 -> 12 blocos
    g[2] = 0.0     # skip_pattern sem efeito com 12 blocos
    g[3] = 1.0     # mlp_scale = 1.0 -> largura original
    g[4] = 1.0     # res = 224 para ViT/DeiT
    g[5] = 0.0     # GELU original
    g[6] = 0.0     # qk_norm = False
    g[7] = 0.0     # init_values = None (LayerScale opcional desligado)
    g[8] = math.log10(lr) + 5.0  # lr = 10 ** (-5 + g[8])
    g[9] = wd / 0.1
    g[10] = 0.0    # drop_path = 0
    g[11] = 0.0    # freeze = 0
    g[12] = 0.0    # window_size inativo em DeiT

    gd = decodificar_genes(g)
    assert gd["nome_modelo"] == nome_modelo, gd
    assert gd["keep_ratio"] == 1.0 and gd["skip_pattern"] == 0, gd
    assert gd["mlp_scale"] == 1.0 and gd["res"] == 224, gd
    assert gd["act"] == "gelu" and gd["qk_norm"] is False, gd
    assert gd["init_values"] is None, gd
    assert gd["drop_path"] == 0.0 and gd["freeze"] == 0.0, gd
    assert math.isclose(gd["lr"], lr, rel_tol=1e-10), gd
    assert math.isclose(gd["wd"], wd, rel_tol=1e-10, abs_tol=1e-10), gd
    return g, gd


def main():
    parser = argparse.ArgumentParser(description="Gera os baselines originais para deploy.py")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    args = parser.parse_args()

    saida = Path(args.output_dir)
    saida.mkdir(parents=True, exist_ok=True)
    for alvo, modelo in MODELOS.items():
        g, gd = gerar_genes_baseline(modelo, args.lr, args.wd)
        payload = [{
            "genes": g.tolist(),
            "genes_dict": gd,
            "accuracy": None,  # baseline não passou pela busca proxy
            "latency": None,   # será medida no deploy no hardware-alvo
        }]
        caminho = saida / f"baseline_{alvo}_{modelo}.pkl"
        with caminho.open("wb") as f:
            pickle.dump(payload, f)
        print(f"[{alvo.upper()}] {caminho}")
        print(f"  modelo={gd['nome_modelo']} | res={gd['res']} | keep_ratio={gd['keep_ratio']}")
        print(f"  mlp_scale={gd['mlp_scale']} | act={gd['act']} | qk_norm={gd['qk_norm']}")
        print(f"  init_values={gd['init_values']} | drop_path={gd['drop_path']} | freeze={gd['freeze']}")
        print(f"  lr={gd['lr']:.6g} | wd={gd['wd']:.4f}")


if __name__ == "__main__":
    main()
