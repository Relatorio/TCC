# run_ga.py
import argparse, csv, os, pickle, time, datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from common import (NUM_GENES, decodificar_genes, verificar_viabilidade, construir_modelo, chave_avaliacao)
from mlp_predictor import carregar_predictor, predict_latency

# =============================================================================
# CONFIGURAÇÕES DE REPRODUTIBILIDADE
# =============================================================================
SEED_BUSCA = 42
SEED_SPLIT = 42
SEED_AVALIACAO = 42

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# =============================================================================
# DATASETS
# =============================================================================
class DatasetDeepPCB(Dataset):
    def __init__(self, pasta_raiz, cache=True):
        self.caminhos = []
        self.rotulos = []
        self.pair_ids = []
        if os.path.exists(pasta_raiz):
            for nome in sorted(os.listdir(pasta_raiz)):
                if nome.endswith(".jpg"):
                    caminho = os.path.join(pasta_raiz, nome)
                    self.caminhos.append(caminho)
                    self.rotulos.append(1 if nome.startswith("defect_") else 0)
                    pair_id = nome.replace("defect_", "").replace("template_", "").replace(".jpg", "")
                    self.pair_ids.append(pair_id)
        self.cache = None
        if cache and len(self.caminhos) > 0:
            print(f"  [cache] Pré-carregando {len(self.caminhos)} imagens na RAM...")
            self.cache = []
            for caminho in tqdm(self.caminhos, desc="  cache"):
                self.cache.append(Image.open(caminho).convert("RGB"))
            print(f"  [cache] OK")

    def __len__(self): return len(self.caminhos)
    def __getitem__(self, idx):
        if self.cache is not None: return self.cache[idx], self.rotulos[idx]
        return Image.open(self.caminhos[idx]).convert("RGB"), self.rotulos[idx]

class DatasetResolucao(Dataset):
    def __init__(self, base_dataset, indices, res):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transforms.Compose([
            transforms.Resize((res, res)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        img, label = self.base_dataset[self.indices[idx]]
        return self.transform(img), label

# =============================================================================
# SPLIT POR GRUPO
# =============================================================================
def split_por_grupo(pair_ids, n_train_target, n_val_target, seed):
    """Divide por grupo de captura (5 primeiros dígitos do pair_id)."""
    # Extrai os 5 primeiros dígitos (ex: "00041000" -> "00041")
    grupos_captura = np.array([pid[:5] for pid in pair_ids])
    grupos_unicos = np.unique(grupos_captura)
    
    rng_split = np.random.default_rng(seed)
    grupos_embaralhados = rng_split.permutation(grupos_unicos)

    val_grupos_set, val_count = set(), 0
    for g in grupos_embaralhados:
        if val_count >= n_val_target: break
        val_grupos_set.add(g)
        val_count += int(np.sum(grupos_captura == g))

    train_grupos_set, train_count = set(), 0
    for g in grupos_embaralhados:
        if g in val_grupos_set: continue
        if train_count >= n_train_target: break
        train_grupos_set.add(g)
        train_count += int(np.sum(grupos_captura == g))

    # Mapeia de volta para os índices originais
    train_idx = [i for i, g in enumerate(grupos_captura) if g in train_grupos_set]
    val_idx = [i for i, g in enumerate(grupos_captura) if g in val_grupos_set]
    
    return train_idx, val_idx, train_count, val_count

# =============================================================================
# NSGA-II (baseline)
# =============================================================================
def dominancia(a, b):
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])

def fast_non_dominated_sort(fitness):
    n = len(fitness)
    S = [[] for _ in range(n)]
    n_dominated = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q: continue
            if dominancia(fitness[p], fitness[q]): S[p].append(q)
            elif dominancia(fitness[q], fitness[p]): n_dominated[p] += 1
        if n_dominated[p] == 0: fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n_dominated[q] -= 1
                if n_dominated[q] == 0: next_front.append(q)
        i += 1
        fronts.append(next_front)
    return fronts[:-1]

def crowding_distance(fitness, front):
    n = len(front)
    if n == 0: return []
    if n == 1: return [float('inf')]
    distances = [0.0] * n
    n_obj = len(fitness[0])
    for m in range(n_obj):
        idx_sorted = sorted(range(n), key=lambda i: fitness[front[i]][m])
        f_min = fitness[front[idx_sorted[0]]][m]
        f_max = fitness[front[idx_sorted[-1]]][m]
        if f_max - f_min == 0: continue
        distances[idx_sorted[0]] = float('inf')
        distances[idx_sorted[-1]] = float('inf')
        for k in range(1, n - 1):
            i_prev = idx_sorted[k - 1]
            i_next = idx_sorted[k + 1]
            distances[idx_sorted[k]] += (fitness[front[i_next]][m] - fitness[front[i_prev]][m]) / (f_max - f_min)
    return distances

def selecao_nsga2(fitness, pop_size):
    fronts = fast_non_dominated_sort(fitness)
    selecionados = []
    for front in fronts:
        if len(selecionados) + len(front) <= pop_size:
            selecionados.extend(front)
        else:
            cd = crowding_distance(fitness, front)
            ordem = sorted(range(len(front)), key=lambda i: cd[i], reverse=True)
            faltam = pop_size - len(selecionados)
            selecionados.extend([front[i] for i in ordem[:faltam]])
            break
    return selecionados[:pop_size]

# =============================================================================
# PROXY DE ACURÁCIA
# =============================================================================
def treinar_proxy(modelo, train_loader, val_loader, device, epochs=8, lr=5e-4, wd=0.0):
    modelo = modelo.to(device)
    criterio = nn.CrossEntropyLoss()
    head_params = [p for n, p in modelo.named_parameters()
               if ("head" in n or "classifier" in n) and p.requires_grad]
    backbone_params = [p for n, p in modelo.named_parameters()
                   if not ("head" in n or "classifier" in n) and p.requires_grad]
    otimizador = optim.AdamW([
        {'params': backbone_params, 'lr': lr},
        {'params': head_params, 'lr': lr * 10},
        ], weight_decay=wd)

    for epoch in range(epochs):
        modelo.train()
        for imagens, rotulos in train_loader:
            imagens, rotulos = imagens.to(device), rotulos.to(device)
            otimizador.zero_grad(set_to_none=True)
            
            # AMP removido completamente aqui
            erro = criterio(modelo(imagens), rotulos)
            erro.backward()
            otimizador.step()

    modelo.eval()
    acertos, total = 0, 0
    with torch.no_grad():
        for imagens, rotulos in val_loader:
            imagens, rotulos = imagens.to(device), rotulos.to(device)
            
            # AMP removido completamente aqui
            previsoes = modelo(imagens)
            _, predito = torch.max(previsoes, 1)
            total += rotulos.size(0)
            acertos += (predito == rotulos).sum().item()
    return 100.0 * acertos / max(1, total)

# =============================================================================
# GA ENGINE
# =============================================================================
class GAEngine:
    def __init__(self, pop_size, num_genes, max_gens, csv_path, ind_csv_path, mode='scalar', lambda_val=0.5, seed=42, max_lat=50.0):
        self.POP_SIZE, self.NUM_GENES, self.MAX_GENS = pop_size, num_genes, max_gens
        self.csv_path, self.ind_csv_path = csv_path, ind_csv_path
        self.mode, self.lambda_val = mode, lambda_val
        self.max_lat = max_lat
        self.rng = np.random.default_rng(seed)
        self.population = self.rng.uniform(0, 1, (pop_size, num_genes))
        self.fitness = np.full((pop_size, 2), -1e300)
        self.fitness_cache = {}

        self.MUTATION_BASE = 7.0
        self.MUTATION_MIN = self.MUTATION_BASE / (1.75**3)
        self.MUTATION_MAX = self.MUTATION_BASE * (1.75**3)
        self.MUTATION_FACTOR = 1.75
        self.MUTATION_SEVERITY = 15.0
        self.MUTATION_PROB = self.MUTATION_BASE

        self.DIVERSITY_THRESHOLD = 0.10
        self.repulsion_counter = 0
        self.crossover_mode = "ATTRACTION"
        self.just_reset_mutation = False
        self.reset_nesta_geracao = False

        self.global_best_scalar = -1e300
        self.global_best_genes = None
        self.evaluated_population = None
        self.evaluated_fitness = None

        self.base_dataset = None
        self.train_idx = None
        self.val_idx = None
        self.batch_size = 64
        self.proxy_epochs = 8

    def calc_diversity(self):
        return float(np.mean(np.linalg.norm(self.population - np.mean(self.population, axis=0), axis=1)))

    def calcular_fitness_escalar(self, acc, lat):
        lat_norm = (lat / self.max_lat) * 100.0
        return acc - (self.lambda_val * lat_norm)

    def avaliar_individuo(self, genes, predictor_data, device):
        gd = decodificar_genes(genes)
        key = chave_avaliacao(gd)
        if key in self.fitness_cache:
            return self.fitness_cache[key][0], gd, self.fitness_cache[key][1] + " (Cache)"

        viavel, _ = verificar_viabilidade(gd)
        if not viavel:
            res, status = None, "Inviavel"
            self.fitness_cache[key] = (res, status)
            return res, gd, status

        torch.manual_seed(SEED_AVALIACAO)
        if device.type == 'cuda': torch.cuda.manual_seed_all(SEED_AVALIACAO)

        try:
            modelo = construir_modelo(gd, num_classes=2, pretrained=True)
        except torch.cuda.OutOfMemoryError:
            return None, gd, "Erro_Constr_OOM"
        except Exception:
            res, status = None, "Erro_Construcao"
            self.fitness_cache[key] = (res, status)
            return res, gd, status

        train_ds = DatasetResolucao(self.base_dataset, self.train_idx, gd['res'])
        val_ds = DatasetResolucao(self.base_dataset, self.val_idx, gd['res'])

        generator = torch.Generator()
        generator.manual_seed(SEED_AVALIACAO)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  num_workers=4, pin_memory=(device.type=='cuda'), generator=generator,
                                  persistent_workers=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False,
                                num_workers=4, pin_memory=(device.type=='cuda'),
                                persistent_workers=True)

        torch.manual_seed(SEED_AVALIACAO)
        if device.type == 'cuda': torch.cuda.manual_seed_all(SEED_AVALIACAO)

        try:
            accuracy = treinar_proxy(modelo, train_loader, val_loader, device, epochs=self.proxy_epochs, lr=gd['lr'], wd=gd['wd'])
        except torch.cuda.OutOfMemoryError:
            return None, gd, "Erro_Treino_OOM"
        except Exception:
            res, status = None, "Erro_Treino"
            self.fitness_cache[key] = (res, status)
            return res, gd, status
        finally:
            del modelo
            if device.type == 'cuda': torch.cuda.empty_cache()

        try:
            model_p, scX, scY, _ = predictor_data
            latency = float(predict_latency(genes, model_p, scX, scY, device='cpu'))
            if not np.isfinite(latency) or latency <= 0:
                res, status = None, "Erro_Predictor"
                self.fitness_cache[key] = (res, status)
                return res, gd, status
        except Exception:
            res, status = None, "Erro_Predictor"
            self.fitness_cache[key] = (res, status)
            return res, gd, status

        res = {'accuracy': accuracy, 'latency': latency}
        status = "OK"
        self.fitness_cache[key] = (res, status)
        return res, gd, status

    def run(self, predictor_data, device, base_dataset, train_idx, val_idx, batch_size=16, proxy_epochs=8):
        self.base_dataset, self.train_idx, self.val_idx = base_dataset, train_idx, val_idx
        self.batch_size, self.proxy_epochs = batch_size, proxy_epochs

        with open(self.csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(["Timestamp", "Geracao", "MelhorFit", "AvgFit", "MelhorAcc", "MelhorLat",
                                    "AvgAcc", "AvgLat", "Diversidade", "TaxaMutacao", "Viaveis", "Inviaveis", "Tempo_s", "Evento", "TamFronteira", "Cache"])
        
        # Cabeçalho do CSV Individual atualizado
        with open(self.ind_csv_path, 'w', newline='') as f:
            csv.writer(f).writerow([
                "Geracao", "Individuo", "Modelo", "KeepRatio", "SkipPattern", "MlpScale",
                "Res", "Act", "QKNorm", "InitValues", "LR", "WD", "DropPath", 
                "Freeze", "WindowSize", "Acc", "Lat", "Fitness", "Status"
            ])

        for gen in range(self.MAX_GENS):
            t0 = time.time()
            eventos = []
            n_viaveis, n_inviaveis, n_cache = 0, 0, 0
            mut_usada = self.MUTATION_PROB
            scalar_fits = np.full(self.POP_SIZE, -1e300)
            valid_idx = np.array([], dtype=int)

            for i in range(self.POP_SIZE):
                res, gd, status = self.avaliar_individuo(self.population[i], predictor_data, device)
                if "Cache" in status: n_cache += 1
                if res is None:
                    self.fitness[i] = [-1e300, -1e300]
                    n_inviaveis += 1
                    fit_val = -1e300
                else:
                    self.fitness[i] = [res['accuracy'], -res['latency']]
                    n_viaveis += 1
                    fit_val = self.calcular_fitness_escalar(res['accuracy'], res['latency'])

                # Escrita do CSV Individual com chaves corretas
                init_val_str = str(gd['init_values']) if gd['init_values'] is not None else "None"
                with open(self.ind_csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([
                        gen+1, i, gd['nome_modelo'], f"{gd['keep_ratio']:.2f}", gd['skip_pattern'], 
                        f"{gd['mlp_scale']:.2f}", gd['res'], gd['act'], int(gd['qk_norm']), 
                        init_val_str, f"{gd['lr']:.6f}", f"{gd['wd']:.4f}", f"{gd['drop_path']:.4f}", 
                        f"{gd['freeze']:.2f}", gd['window_size'], 
                        f"{self.fitness[i,0]:.2f}", f"{-self.fitness[i,1]:.2f}", f"{fit_val:.2f}", status
                    ])

            self.evaluated_population, self.evaluated_fitness = self.population.copy(), self.fitness.copy()
            valid = self.fitness[:, 0] > -1e200
            n_valid = int(np.sum(valid))
            div = self.calc_diversity()

            if n_valid > 0:
                valid_idx = np.where(valid)[0]
                lat_norm = (-self.fitness[:, 1] / self.max_lat) * 100.0
                scalar_fits = self.fitness[:, 0] - (self.lambda_val * lat_norm)
                best_idx = valid_idx[np.argmax(scalar_fits[valid_idx])]
                best_fit, best_acc, best_lat = scalar_fits[best_idx], self.fitness[best_idx, 0], -self.fitness[best_idx, 1]
                avg_fit = float(np.mean(scalar_fits[valid]))
                avg_acc, avg_lat = float(np.mean(self.fitness[valid, 0])), float(np.mean(-self.fitness[valid, 1]))
                if best_fit > self.global_best_scalar + 1e-5:
                    self.global_best_scalar = best_fit
                    self.global_best_genes = self.population[best_idx].copy()
                    self.repulsion_counter = 0
                    self.crossover_mode = "ATTRACTION"
                    self.MUTATION_PROB = self.MUTATION_BASE
                    self.just_reset_mutation = True
                    eventos.append("NOVO_MELHOR")
            else:
                best_fit, best_acc, best_lat, avg_fit, avg_acc, avg_lat = -1e300, 0, 0, 0, 0, 0

            if self.crossover_mode == "ATTRACTION":
                prox_mut = self.MUTATION_PROB if self.just_reset_mutation else max(self.MUTATION_MIN, self.MUTATION_PROB / self.MUTATION_FACTOR)
                self.just_reset_mutation = False
                gatilho_div = (div < self.DIVERSITY_THRESHOLD)
                gatilho_cache = (n_cache == self.POP_SIZE)
                if gatilho_div or gatilho_cache:
                    self.crossover_mode = "REPULSION"
                    self.MUTATION_PROB = self.MUTATION_BASE
                    self.repulsion_counter = 0
                    if gatilho_cache and not gatilho_div: eventos.append("REPULSAO_CACHE")
                    elif gatilho_div and not gatilho_cache: eventos.append("REPULSAO_EMERG")
                    else: eventos.append("REPULSAO_DIV+CACHE")
                else:
                    self.MUTATION_PROB = prox_mut
            else:
                prox_mut = min(self.MUTATION_MAX, self.MUTATION_PROB * self.MUTATION_FACTOR)
                self.repulsion_counter += 1
                self.just_reset_mutation = False
                if self.repulsion_counter >= 4:
                    eventos.append("RESET-HIBRIDO")
                    ordem_valid = valid_idx[np.argsort(-scalar_fits[valid_idx])] if n_valid > 0 else np.array([], dtype=int)
                    n_surv = min(int(self.POP_SIZE * 0.5), len(ordem_valid))
                    survivors = self.population[ordem_valid[:n_surv]].copy()
                    new_pop = list(survivors)
                    for _ in range(int(self.POP_SIZE * 0.4)): new_pop.append(self.rng.uniform(0, 1, self.NUM_GENES))
                    for _ in range(int(self.POP_SIZE * 0.05)):
                        if n_surv > 0: new_pop.append(np.array([survivors[self.rng.integers(0, n_surv), d] for d in range(self.NUM_GENES)]))
                        else: new_pop.append(self.rng.uniform(0, 1, self.NUM_GENES))
                    n_eda = self.POP_SIZE - len(new_pop)
                    mean = np.mean(survivors, axis=0) if n_surv > 0 else np.full(self.NUM_GENES, 0.5)
                    std = (np.std(survivors, axis=0) + 1e-6) if n_surv > 0 else np.full(self.NUM_GENES, 0.2)
                    for _ in range(n_eda): new_pop.append(np.clip(self.rng.normal(mean, std * 1.2), 0, 1))
                    self.population = np.array(new_pop)
                    self.crossover_mode = "ATTRACTION"
                    self.MUTATION_PROB = self.MUTATION_BASE
                    self.repulsion_counter = 0
                    self.just_reset_mutation = True
                    self.reset_nesta_geracao = True
                    if self.global_best_genes is not None:
                        self.population[0] = self.global_best_genes
                else:
                    self.MUTATION_PROB = prox_mut

            dt = time.time() - t0
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            event_str = "+".join(eventos) if eventos else "-"
            tam_fronteira = len(fast_non_dominated_sort([self.fitness[i].tolist() for i in valid_idx])[0]) if self.mode == 'nsga2' and n_valid > 1 else 0

            with open(self.csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([ts, gen+1, f"{best_fit:.4f}", f"{avg_fit:.4f}", f"{best_acc:.2f}", f"{best_lat:.2f}",
                                        f"{avg_acc:.2f}", f"{avg_lat:.2f}", f"{div:.4f}", f"{mut_usada:.2f}",
                                        n_viaveis, n_inviaveis, f"{dt:.1f}", event_str, tam_fronteira, n_cache])

            print(f" [GA {gen+1:3d}/{self.MAX_GENS}] best={best_fit:7.3f} avg={avg_fit:7.3f} "
                  f"div={div:.4f} mut={mut_usada:5.2f}% cache={n_cache:3d}/{self.POP_SIZE} [{dt:.0f}s] {event_str}")

            if self.reset_nesta_geracao:
                self.reset_nesta_geracao = False
                continue

            if n_valid < 2:
                self.population = self.rng.uniform(0, 1, (self.POP_SIZE, self.NUM_GENES))
                if self.global_best_genes is not None: self.population[0] = self.global_best_genes
                continue

            if self.mode == 'nsga2':
                selected_local = selecao_nsga2([self.fitness[i].tolist() for i in valid_idx], min(self.POP_SIZE, len(valid_idx)))
                selected_global = [valid_idx[i] for i in selected_local]
            else:
                selected_global = valid_idx[np.argsort(-scalar_fits[valid_idx])][:self.POP_SIZE].tolist()

            best_idx = selected_global[0]
            best_parent_genes = self.population[best_idx].copy()
            other_indices = [i for i in range(self.POP_SIZE) if i != best_idx]
            new_pop = np.zeros_like(self.population)
            new_pop[0] = self.population[best_idx]

            for i in range(1, self.POP_SIZE):
                idx2 = other_indices[(i - 1) % len(other_indices)]
                pai1 = best_parent_genes
                pai2 = self.population[idx2]
                if self.crossover_mode == "ATTRACTION":
                    filho = (pai1 + pai2) / 2.0
                else:
                    filho = pai1 + 0.5 * (pai1 - pai2)
                mask = (self.rng.random(self.NUM_GENES) * 100.0) < self.MUTATION_PROB
                changes = (self.rng.random(self.NUM_GENES) - 0.5) * (self.MUTATION_SEVERITY / 100.0)
                new_pop[i] = np.clip(filho + np.where(mask, changes, 0.0), 0, 1)

            self.population = new_pop

        if self.mode == 'nsga2':
            if self.evaluated_fitness is None: return [], []
            valid_idx = [i for i in range(self.POP_SIZE) if self.evaluated_fitness[i, 0] > -1e200]
            if not valid_idx: return [], []
            fronts = fast_non_dominated_sort([self.evaluated_fitness[i].tolist() for i in valid_idx])
            front_indices = [valid_idx[i] for i in fronts[0]]
            return self.evaluated_population[front_indices], self.evaluated_fitness[front_indices]
        else:
            if self.evaluated_fitness is None or np.all(self.evaluated_fitness[:, 0] <= -1e200):
                return [], []
            lat_norm = (-self.evaluated_fitness[:, 1] / self.max_lat) * 100.0
            scalar_fits_final = self.evaluated_fitness[:, 0] - (self.lambda_val * lat_norm)
            best_idx = np.argmax(scalar_fits_final)
            return self.evaluated_population[[best_idx]], self.evaluated_fitness[[best_idx]]

# =============================================================================
# MANIFEST
# =============================================================================
def carregar_manifest(caminho):
    manifest = {}
    with open(caminho, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest[row['pair_id']] = row['split']
    return manifest

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, required=True, choices=['gpu', 'cpu'])
    parser.add_argument('--mode', type=str, default='scalar', choices=['scalar', 'nsga2'])
    parser.add_argument('--lambda_val', type=float, default=0.5)
    parser.add_argument('--lut', type=str, default='lut_final.pkl')
    parser.add_argument('--predictor', type=str, default=None)
    parser.add_argument('--data', type=str, default='./dataset_flat/')
    parser.add_argument('--manifest', type=str, default='split_manifest_group.csv')
    parser.add_argument('--pop', type=int, default=120)
    parser.add_argument('--gens', type=int, default=50)
    parser.add_argument('--proxy_epochs', type=int, default=8)
    parser.add_argument('--proxy_train_size', type=int, default=1600)
    parser.add_argument('--proxy_val_size', type=int, default=400)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--output_dir', type=str, default='.')
    args = parser.parse_args()

    if args.pop < 2: raise ValueError(f"--pop deve ser >= 2 (recebido: {args.pop})")
    if args.gens < 1: raise ValueError(f"--gens deve ser >= 1 (recebido: {args.gens})")
    if args.proxy_train_size <= 0: raise ValueError(f"--proxy_train_size deve ser > 0")
    if args.proxy_val_size <= 0: raise ValueError(f"--proxy_val_size deve ser > 0")
    if args.batch_size <= 0: raise ValueError(f"--batch_size deve ser > 0")
    if args.proxy_epochs <= 0: raise ValueError(f"--proxy_epochs deve ser > 0")
    if args.lambda_val < 0: raise ValueError(f"--lambda_val deve ser >= 0")

    if args.predictor is None: args.predictor = f'predictor_{args.target}.pt'
    if not os.path.exists(args.output_dir): os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.output_dir, f'ga_log_{args.target}_{args.mode}_{timestamp}.csv')
    ind_csv_path = os.path.join(args.output_dir, f'ga_individuals_{args.target}_{args.mode}_{timestamp}.csv')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A'}")

    # MAX_LAT fail-fast
    try:
        with open(args.lut, 'rb') as f:
            lut_data = pickle.load(f)
    except FileNotFoundError:
        raise RuntimeError(f"LUT não encontrada: '{args.lut}'. Abortando.")
    except Exception as e:
        raise RuntimeError(f"Erro ao carregar LUT '{args.lut}': {e}. Abortando.")
    target_key = f'lat_{args.target}'
    latencias = [v.get(target_key, float('nan')) for v in lut_data.values()
                if np.isfinite(v.get(target_key, float('nan'))) and v.get(target_key, float('nan')) > 0]
    if not latencias:
        raise RuntimeError(f"LUT '{args.lut}' sem latências válidas para '{args.target}'. Abortando.")
    max_lat_dinamico = float(np.max(latencias))
    print(f"[LUT] Latência máxima no hardware alvo: {max_lat_dinamico:.2f} ms")

    print(f"Seed Busca: {SEED_BUSCA} | Seed Split: {SEED_SPLIT} | Seed Avaliação: {SEED_AVALIACAO}")

    print(f"\nCarregando preditor: {args.predictor}")
    predictor_data = carregar_predictor(args.predictor, device='cpu')

    print(f"\nCarregando manifest: {args.manifest}")
    if not os.path.exists(args.manifest):
        raise RuntimeError(f"Manifest não encontrado: '{args.manifest}'. "
                           f"Rode 'python gerar_manifest.py' primeiro.")
    manifest = carregar_manifest(args.manifest)

    print(f"\nCarregando dataset: {args.data}")
    full_dataset = DatasetDeepPCB(args.data, cache=True)
    if len(full_dataset) == 0:
        raise RuntimeError("Dataset vazio.")

    # Filtrar por split oficial
    trainval_idx = [i for i, pid in enumerate(full_dataset.pair_ids) if manifest.get(pid) == 'trainval']
    test_idx = [i for i, pid in enumerate(full_dataset.pair_ids) if manifest.get(pid) == 'test']

    if not trainval_idx:
        raise RuntimeError("Nenhuma imagem no trainval.")
    if not test_idx:
        raise RuntimeError("Nenhuma imagem no test. O deploy não terá held-out.")

    print(f"[manifest] Trainval: {len(trainval_idx)} imagens | Test: {len(test_idx)} imagens")

    # Split interno DENTRO do trainval
    trainval_pair_ids = [full_dataset.pair_ids[i] for i in trainval_idx]
    local_train, local_val, n_tr_real, n_val_real = split_por_grupo(
        trainval_pair_ids,
        n_train_target=args.proxy_train_size,
        n_val_target=args.proxy_val_size,
        seed=SEED_SPLIT,
    )
    train_idx = [trainval_idx[i] for i in local_train]
    val_idx = [trainval_idx[i] for i in local_val]

    if len(train_idx) == 0:
        raise RuntimeError("Split interno gerou train_idx vazio. Aumente o dataset ou diminua proxy_train_size.")
    if len(val_idx) == 0:
        raise RuntimeError("Split interno gerou val_idx vazio. Aumente o dataset ou diminua proxy_val_size.")

    train_pairs = set(full_dataset.pair_ids[i] for i in train_idx)
    val_pairs = set(full_dataset.pair_ids[i] for i in val_idx)
    test_pairs = set(full_dataset.pair_ids[i] for i in test_idx)
    if not train_pairs.isdisjoint(val_pairs):
        raise RuntimeError("LEAKAGE: par em treino e validação.")
    if not train_pairs.isdisjoint(test_pairs):
        raise RuntimeError("LEAKAGE: par em treino e test.")
    if not val_pairs.isdisjoint(test_pairs):
        raise RuntimeError("LEAKAGE: par em validação e test.")

    print(f"[split] Trainval → {len(train_idx)} treino / {len(val_idx)} val "
          f"({len(train_pairs)}/{len(val_pairs)} pares únicos)")
    print(f"[split] Test held-out (NÃO usado na busca): {len(test_idx)} imagens "
          f"({len(test_pairs)} pares)")

    print(f"\n{'='*60}")
    print(f"INICIANDO GA — TARGET: {args.target.upper()} | MODO: {args.mode.upper()}")
    print(f"{'='*60}")

    engine = GAEngine(pop_size=args.pop, num_genes=NUM_GENES, max_gens=args.gens,
                      csv_path=csv_path, ind_csv_path=ind_csv_path,
                      mode=args.mode, lambda_val=args.lambda_val, seed=SEED_BUSCA, max_lat=max_lat_dinamico)

    t_start = time.time()
    best_pop, best_fit = engine.run(predictor_data, device, full_dataset, train_idx, val_idx,
                                    batch_size=args.batch_size, proxy_epochs=args.proxy_epochs)
    dt = time.time() - t_start

    print(f"\n{'='*60}\nFIM. Tempo total: {dt/3600:.2f}h\n{'='*60}")

    if len(best_pop) == 0:
        print("Nenhum indivíduo válido na última geração. Arquivo de resultado não gerado.")
    else:
        out_data = [{'genes': best_pop[i].tolist(), 'genes_dict': decodificar_genes(best_pop[i]),
                     'accuracy': float(best_fit[i, 0]), 'latency': float(-best_fit[i, 1])} for i in range(len(best_pop))]
        nome_pkl = os.path.join(args.output_dir, f'resultado_{args.target}_{args.mode}_{timestamp}.pkl')
        with open(nome_pkl, 'wb') as f: pickle.dump(out_data, f)
        print(f"Resultados salvos em: {nome_pkl}")
        print(f"Próximo passo: python deploy.py --resultado {nome_pkl} --target {args.target}")