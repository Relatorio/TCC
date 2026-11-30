# build_lut.py
# Constrói a LUT medindo latência real de arquiteturas completas.
# Usa Latin Hypercube Sampling (LHS) para melhor cobertura do espaço.
#
# Uso:
#   python build_lut.py --n_samples 5000 --output lut.pkl
#
# Retomada automática:
#   Se lut_checkpoint.pkl existir, retoma de onde parou.
#   Use --fresh para começar do zero.
#

import argparse
import os
import pickle
import time
import traceback
import numpy as np
import torch
from tqdm import tqdm
from scipy.stats.qmc import LatinHypercube
torch.backends.cudnn.benchmark = True

from common import (
    NUM_GENES, decodificar_genes, verificar_viabilidade,
    construir_modelo, chave_lut, contar_espaco_bruto,
)

CHECKPOINT_PATH = "lut_checkpoint.pkl"
LHS_SAMPLES_PATH = "lhs_amostras.npy"
ERROS_LOG_PATH = "erros_lut.log"


# =============================================================================
# MEDIÇÃO DE LATÊNCIA
# =============================================================================
def medir_latencia(modelo, dispositivo, resolucao, n_warmup, n_rep):
    """
    Mede latência de inferência (ms) com warm-up e mediana.
    Sincroniza CUDA para capturar tempo de execução real (não enfileiramento).
    """
    modelo.eval()
    x = torch.randn(1, 3, resolucao, resolucao).to(dispositivo)

    # Warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = modelo(x)
    if dispositivo.type == 'cuda':
        torch.cuda.synchronize()

    # Medição
    tempos = []
    with torch.no_grad():
        for _ in range(n_rep):
            if dispositivo.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = modelo(x)
            if dispositivo.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            tempos.append((t1 - t0) * 1000.0)

    return float(np.median(tempos))


# =============================================================================
# LOG DE ERROS
# =============================================================================
def log_erro(genes, genes_dict, erro, etapa):
    """
    Registra erro no arquivo de log com timestamp, genes completos e traceback.
    etapa: 'construcao' | 'medicao_gpu' | 'medicao_cpu' | 'outro'
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(ERROS_LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"[{timestamp}] ETAPA: {etapa}\n")
        f.write(f"Genes (raw): {genes.tolist() if hasattr(genes, 'tolist') else genes}\n")
        if genes_dict:
            f.write(f"Genes (decodificados):\n")
            for k, v in genes_dict.items():
                f.write(f"    {k} = {v}\n")
        f.write(f"Tipo do erro: {type(erro).__name__}\n")
        f.write(f"Mensagem: {str(erro)}\n")
        f.write(f"Traceback:\n{traceback.format_exc()}\n")


# =============================================================================
# CHECKPOINT
# =============================================================================
def salvar_checkpoint(lut, iter_atual, contadores, path):
    state = {
        'lut': lut,
        'iter': iter_atual,
        'contadores': contadores,
    }
    with open(path, 'wb') as f:
        pickle.dump(state, f)


def carregar_checkpoint(path):
    if not os.path.exists(path):
        return {}, 0, {'viaveis': 0, 'inviaveis': 0, 'erros': 0, 'duplicados': 0}

    with open(path, 'rb') as f:
        state = pickle.load(f)
    return state['lut'], state['iter'] + 1, state['contadores']


# =============================================================================
# AMOSTRAGEM LHS
# =============================================================================
def gerar_amostras_lhs(n_samples, seed):
    """
    Gera n_samples amostras com Latin Hypercube Sampling.
    Salva em disco para garantir reprodutibilidade entre retomadas.
    """
    sampler = LatinHypercube(d=NUM_GENES, seed=seed)
    amostras = sampler.random(n=n_samples)
    np.save(LHS_SAMPLES_PATH, amostras)
    return amostras


def carregar_amostras_lhs(n_samples, seed):
    """Carrega amostras LHS do disco ou regenera se não existirem."""
    if os.path.exists(LHS_SAMPLES_PATH):
        amostras = np.load(LHS_SAMPLES_PATH)
        if amostras.shape[0] >= n_samples:
            return amostras
    return gerar_amostras_lhs(n_samples, seed)


# =============================================================================
# CONSTRUÇÃO DA LUT
# =============================================================================
def construir_lut(n_samples, n_rep_gpu, n_rep_cpu, seed, fresh,
                  checkpoint_every=50, checkpoint_path=CHECKPOINT_PATH):
    """
    Amostra arquiteturas via LHS, mede latência em GPU e CPU,
    armazena em LUT. Retoma de checkpoint se existir.
    """
    if fresh:
        for path in [checkpoint_path, LHS_SAMPLES_PATH, ERROS_LOG_PATH]:
            if os.path.exists(path):
                os.remove(path)
                print(f"[fresh] Removido: {path}")

    # Carrega checkpoint
    lut, start_from, contadores = carregar_checkpoint(checkpoint_path)

    # Carrega ou gera amostras LHS
    if start_from == 0:
        print(f"[novo] Gerando {n_samples} amostras LHS (seed={seed})")
        amostras = gerar_amostras_lhs(n_samples, seed)
    else:
        print(f"[resume] Retomando de iter={start_from} ({len(lut)} entradas)")
        amostras = carregar_amostras_lhs(n_samples, seed)

    # Configuração de dispositivos
    disp_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disp_cpu = torch.device("cpu")

    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Espaço bruto: {contar_espaco_bruto():,} combinações")
    print(f"Alvo: {n_samples} amostras (cobertura: {100*n_samples/contar_espaco_bruto():.4f}%)")
    print(f"Amostragem: Latin Hypercube (LHS)")
    print()

    pbar = tqdm(range(start_from, n_samples), desc="LUT",
                initial=start_from, total=n_samples)

    for i in pbar:
        genes = amostras[i]
        gd = decodificar_genes(genes)

        # 1. Viabilidade matemática
        viavel, motivo = verificar_viabilidade(gd)
        if not viavel:
            contadores['inviaveis'] += 1
            pbar.set_postfix(contadores)
            continue

        # 2. Duplicata
        chave = chave_lut(gd)
        if chave in lut:
            contadores['duplicados'] += 1
            pbar.set_postfix(contadores)
            continue

        # 3. Construção do modelo
        try:
            modelo = construir_modelo(gd, pretrained=False)
        except Exception as e:
            contadores['erros'] += 1
            log_erro(genes, gd, e, etapa='construcao')
            pbar.set_postfix(contadores)
            continue

        lat_gpu = float('nan')
        lat_cpu = float('nan')

        # 4. Medição GPU
        if torch.cuda.is_available():
            try:
                modelo_gpu = modelo.to(disp_gpu)
                lat_gpu = medir_latencia(modelo_gpu, disp_gpu,
                                         gd['res'], n_warmup=10, n_rep=n_rep_gpu)
                del modelo_gpu
                torch.cuda.empty_cache()
            except RuntimeError as e:
                # OOM ou erro de execução na GPU: registra mas continua para CPU
                log_erro(genes, gd, e, etapa='medicao_gpu')
                torch.cuda.empty_cache()
                lat_gpu = float('nan')

        # 5. Medição CPU
        try:
            modelo_cpu = modelo.to(disp_cpu)
            lat_cpu = medir_latencia(modelo_cpu, disp_cpu,
                                     gd['res'], n_warmup=5, n_rep=n_rep_cpu)
            del modelo_cpu
        except Exception as e:
            contadores['erros'] += 1
            log_erro(genes, gd, e, etapa='medicao_cpu')
            pbar.set_postfix(contadores)
            continue

        # 6. Armazena na LUT
        lut[chave] = {
            'genes': genes.tolist(),
            'genes_dict': gd,
            'lat_gpu': lat_gpu,
            'lat_cpu': lat_cpu,
        }
        contadores['viaveis'] += 1
        pbar.set_postfix(contadores)

        # 7. Checkpoint
        if (i + 1) % checkpoint_every == 0:
            salvar_checkpoint(lut, i, contadores, checkpoint_path)

    # Checkpoint final
    salvar_checkpoint(lut, n_samples - 1, contadores, checkpoint_path)

    print(f"\n{'='*60}")
    print("RESUMO DA CONSTRUÇÃO DA LUT")
    print(f"{'='*60}")
    print(f"  Viáveis:    {contadores['viaveis']:,}")
    print(f"  Inviáveis:  {contadores['inviaveis']:,}")
    print(f"  Duplicados: {contadores['duplicados']:,}")
    print(f"  Erros:      {contadores['erros']:,}")
    print(f"  Total:      {n_samples:,}")
    print(f"  Cobertura:  {100*len(lut)/contar_espaco_bruto():.5f}%")
    if os.path.exists(ERROS_LOG_PATH):
        n_erros = sum(1 for _ in open(ERROS_LOG_PATH))
        print(f"  Log de erros: {ERROS_LOG_PATH} ({n_erros} linhas)")
    print(f"{'='*60}")

    return lut


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=5000)
    parser.add_argument('--n_rep_gpu', type=int, default=30)
    parser.add_argument('--n_rep_cpu', type=int, default=10)
    parser.add_argument('--output', type=str, default='lut.pkl')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fresh', action='store_true',
                        help="Ignora checkpoint e começa do zero")
    parser.add_argument('--checkpoint_every', type=int, default=50)
    args = parser.parse_args()

    print(f"Iniciando construção da LUT")
    print(f"  Amostras:  {args.n_samples:,}")
    print(f"  Reps GPU:  {args.n_rep_gpu}")
    print(f"  Reps CPU:  {args.n_rep_cpu}")
    print(f"  Output:    {args.output}")
    print(f"  Fresh:     {args.fresh}")
    print()

    t0 = time.time()
    lut = construir_lut(
        n_samples=args.n_samples,
        n_rep_gpu=args.n_rep_gpu,
        n_rep_cpu=args.n_rep_cpu,
        seed=args.seed,
        fresh=args.fresh,
        checkpoint_every=args.checkpoint_every,
    )
    t1 = time.time()

    with open(args.output, 'wb') as f:
        pickle.dump(lut, f)

    print(f"\nLUT salva em: {args.output}")
    print(f"Entradas:    {len(lut):,}")
    print(f"Tempo total: {(t1 - t0)/3600:.2f} horas")
    print(f"Tempo médio: {(t1 - t0)/max(1, len(lut)):.2f} s por entrada viável")