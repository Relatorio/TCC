# common.py
# =============================================================================
# Versão final — 13 genes, cache separado (LUT vs Avaliação)
# =============================================================================
import torch
import timm
import numpy as np
from torch import nn

NUM_GENES = 13

MODELOS_VALIDOS = [
    'vit_tiny_patch16_224',
    'vit_small_patch16_224',
    'vit_base_patch16_224',
    'deit_tiny_patch16_224',
    'deit_small_patch16_224',
    'swin_tiny_patch4_window7_224',
    'swin_small_patch4_window7_224',
    'caformer_s18.sail_in1k',
]

# Dimensão oculta original do MLP (4 * embed_dim) para ViT/DeiT.
# Usado para calcular o fenótipo efetivo (int) após mlp_scale.
_MLP_HIDDEN_ORIGINAL = {
    'vit_tiny_patch16_224':   768,   # 4 * 192
    'vit_small_patch16_224':  1536,  # 4 * 384
    'vit_base_patch16_224':   3072,  # 4 * 768
    'deit_tiny_patch16_224':  768,
    'deit_small_patch16_224': 1536,
}

KEEP_RATIOS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _is_vit_family(nome_modelo):
    return ('vit' in nome_modelo) or ('deit' in nome_modelo)


def _is_swin(nome_modelo):
    return 'swin' in nome_modelo


def _calcular_hidden_efetivo(nome_modelo, mlp_scale):
    hidden_orig = _MLP_HIDDEN_ORIGINAL.get(nome_modelo)
    if hidden_orig is None:
        return -1
    return max(4, int(hidden_orig * mlp_scale))


def mapear_ativacao(nome):
    return {
        'gelu': nn.GELU,
        'relu': nn.ReLU,
        'silu': nn.SiLU,
        'hardswish': nn.Hardswish,
    }[nome]


# =============================================================================
# DECODIFICAÇÃO (13 GENES)
# =============================================================================
def decodificar_genes(genes):
    assert len(genes) == NUM_GENES, f"Esperado {NUM_GENES} genes, recebido {len(genes)}"

    # Gene 0: modelo
    idx_modelo = int(genes[0] * (len(MODELOS_VALIDOS) - 1e-6))
    nome_modelo = MODELOS_VALIDOS[idx_modelo]
    is_vit = _is_vit_family(nome_modelo)
    is_swin = _is_swin(nome_modelo)

    # Gene 1: keep_ratio DISCRETO
    keep_ratio = KEEP_RATIOS[int(genes[1] * 5.99)]

    # Gene 2: skip_pattern — só ViT/DeiT
    skip_pattern = int(genes[2] * 2.99) if is_vit else 0

    # Gene 3: mlp_scale — só ViT/DeiT
    mlp_scale = (0.5 + genes[3] * 0.5) if is_vit else 1.0

    # Gene 4: res — Swin forçado a 112 ou 224
    if is_swin:
        res = 112 if genes[4] < 0.5 else 224
    else:
        res = int(96 + int(genes[4] * 8.99) * 16)

    # Gene 5: act — TRAVADO em 'gelu' para Swin/CAFormer
    act = ['gelu', 'relu', 'silu', 'hardswish'][int(genes[5] * 3.99)] if is_vit else 'gelu'

    # Gene 6: qk_norm — só ViT/DeiT
    qk_norm = bool(int(genes[6] * 1.99)) if is_vit else False

    # Gene 7: init_values — só ViT/DeiT (LayerScale)
    init_values = [None, 1.0][int(genes[7] * 1.99)] if is_vit else None

    # Gene 8: lr (1e-5 a 1e-4, log-escala)
    lr = float(10 ** (-5 + genes[8] * 1))

    # Gene 9: wd (0.0 a 0.1)
    wd = float(genes[9] * 0.1)

    # Gene 10: drop_path (0.0 a 0.2)
    drop_path = float(genes[10] * 0.2)

    # Gene 11: freeze — TRAVADO em 0.0 para Swin/CAFormer
    # (a função de poda/freeze só é aplicada a ViT/DeiT)
    freeze = float(genes[11] * 0.8) if is_vit else 0.0

    # Gene 12: window_size — só Swin
    window_size = [7, 8, 14][int(genes[12] * 2.99)] if is_swin else 7

    return {
        'nome_modelo': nome_modelo,
        'modelo_idx': idx_modelo,
        'keep_ratio': keep_ratio,
        'skip_pattern': skip_pattern,
        'mlp_scale': mlp_scale,
        'res': res,
        'act': act,
        'global_pool': 'token',   # fixo: pré-treinado usa [CLS]
        'qk_norm': qk_norm,
        'init_values': init_values,
        'lr': lr,
        'wd': wd,
        'drop_path': drop_path,
        'freeze': freeze,
        'window_size': window_size,
    }


# =============================================================================
# VIABILIDADE
# =============================================================================
def verificar_viabilidade(genes_dict):
    if genes_dict['res'] < 96 or genes_dict['res'] > 224:
        return False, f"res={genes_dict['res']} fora do intervalo"

    if _is_swin(genes_dict['nome_modelo']):
        ws = genes_dict['window_size']
        if genes_dict['res'] % (4 * ws) != 0:
            return False, f"Swin: res={genes_dict['res']} não divisível por {4*ws}"

    return True, None


# =============================================================================
# PODA + ESCALA + FREEZE (apenas ViT/DeiT)
# =============================================================================
def _aplicar_poda_e_escala(modelo, genes_dict):
    keep_ratio = genes_dict['keep_ratio']
    skip_pattern = genes_dict['skip_pattern']
    mlp_scale = genes_dict['mlp_scale']
    freeze = genes_dict['freeze']

    # --- Poda de blocos ---
    total = len(modelo.blocks)
    n_manter = max(2, int(total * keep_ratio))

    if n_manter < total:
        if skip_pattern == 0:
            indices = list(range(n_manter))
        elif skip_pattern == 1:
            indices = list(range(total - n_manter, total))
        else:
            indices = [int(i * total / n_manter) for i in range(n_manter)]
        modelo.blocks = nn.Sequential(*[modelo.blocks[i] for i in indices])

    # --- MLP Scale (usa o fenótipo efetivo inteiro, igual à chave_lut) ---
    novo_hidden = _calcular_hidden_efetivo(genes_dict['nome_modelo'], mlp_scale)
    if novo_hidden > 0:
        for bloco in modelo.blocks:
            fc1 = bloco.mlp.fc1
            fc2 = bloco.mlp.fc2
            if novo_hidden >= fc1.out_features:
                break  # nada a cortar (mlp_scale=1.0 ou arredondou para o mesmo)
            novo_fc1 = nn.Linear(fc1.in_features, novo_hidden, bias=fc1.bias is not None)
            novo_fc2 = nn.Linear(novo_hidden, fc2.out_features, bias=fc2.bias is not None)
            with torch.no_grad():
                novo_fc1.weight.copy_(fc1.weight[:novo_hidden, :])
                if fc1.bias is not None:
                    novo_fc1.bias.copy_(fc1.bias[:novo_hidden])
                novo_fc2.weight.copy_(fc2.weight[:, :novo_hidden])
                if fc2.bias is not None:
                    novo_fc2.bias.copy_(fc2.bias)
            bloco.mlp.fc1 = novo_fc1
            bloco.mlp.fc2 = novo_fc2

    # --- Freeze ---
    if freeze > 0:
        n_congelar = int(len(modelo.blocks) * freeze)
        for i, bloco in enumerate(modelo.blocks):
            if i < n_congelar:
                for p in bloco.parameters():
                    p.requires_grad = False

    return modelo


# =============================================================================
# CONSTRUÇÃO DO MODELO
# =============================================================================
def construir_modelo(genes_dict, num_classes=2, pretrained=True):
    nome = genes_dict['nome_modelo']
    res = genes_dict['res']
    act_layer = mapear_ativacao(genes_dict['act'])
    is_vit = _is_vit_family(nome)
    is_swin = _is_swin(nome)

    kwargs = {
        'pretrained': pretrained,
        'num_classes': num_classes,
        'img_size': res,
        'act_layer': act_layer,
        'drop_path_rate': genes_dict['drop_path'],
        'dynamic_img_size': True,
    }

    if is_vit:
        kwargs['global_pool'] = 'token'
        kwargs['qk_norm'] = genes_dict['qk_norm']
        if genes_dict['init_values'] is not None:
            kwargs['init_values'] = genes_dict['init_values']
    elif is_swin:
        kwargs['window_size'] = genes_dict['window_size']

    modelo = timm.create_model(nome, **kwargs)

    if is_vit:
        modelo = _aplicar_poda_e_escala(modelo, genes_dict)

    return modelo


# =============================================================================
# CHAVE LUT (só latência — usada em build_lut.py e mlp_predictor.py)
# =============================================================================
def chave_lut(genes_dict):
    """Inclui APENAS o que afeta latência de inferência.
    NÃO inclui lr, wd, drop_path, freeze, skip_pattern.
    Usa fenótipo efetivo (hidden integer) e inclui init_values.
    """
    nome = genes_dict['nome_modelo']
    is_vit = _is_vit_family(nome)
    is_swin = _is_swin(nome)

    if is_vit:
        n_blocos = max(2, int(12 * genes_dict['keep_ratio']))
        mlp_hidden = _calcular_hidden_efetivo(nome, genes_dict['mlp_scale'])
        qk_norm = 1 if genes_dict['qk_norm'] else 0
        window_size = 0
    elif is_swin:
        n_blocos = -1
        mlp_hidden = -1
        qk_norm = 0
        window_size = genes_dict['window_size']
    else:  # CAFormer
        n_blocos = -1
        mlp_hidden = -1
        qk_norm = 0
        window_size = 0

    init_val = genes_dict['init_values'] if genes_dict['init_values'] is not None else 0.0

    return (
        nome,
        n_blocos,
        mlp_hidden,
        qk_norm,
        window_size,
        genes_dict['res'],
        genes_dict['act'],
        init_val,
    )


# =============================================================================
# CHAVE AVALIAÇÃO (fitness cache do GA — estrutura + treinamento)
# =============================================================================
def chave_avaliacao(genes_dict):
    """Inclui TUDO que afeta a acurácia do modelo treinado.
    = chave_lut + (lr, wd, drop_path, freeze, skip_pattern).
    """
    return chave_lut(genes_dict) + (
        round(genes_dict['lr'], 8),
        round(genes_dict['wd'], 4),
        round(genes_dict['drop_path'], 4),
        round(genes_dict['freeze'], 4),
        genes_dict['skip_pattern'],
    )


# =============================================================================
# ESPAÇO BRUTO (upper bound teórico)
# =============================================================================
def contar_espaco_bruto():
    # Upper bound nominal (bins aproximados). O espaço discreto efetivo
    # é menor e depende do fenótipo (calculado no diagnóstico da LUT).
    # 8 modelos × 6 keep × 3 skip × 51 mlp bins × 9 res × 4 act
    # × 2 qk_norm × 3 window × 3 init × 10 lr × 10 wd × 10 drop × 5 freeze
    return 8 * 6 * 3 * 51 * 9 * 4 * 2 * 3 * 3 * 10 * 10 * 10 * 5