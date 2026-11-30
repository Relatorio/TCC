# mlp_predictor.py
# 10 features: 9 úteis + 1 placeholder (init_values incluído)
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from common import decodificar_genes, _calcular_hidden_efetivo, _is_vit_family, _is_swin


def genes_to_features(genes):
    gd = decodificar_genes(genes)
    is_vit = _is_vit_family(gd['nome_modelo'])
    is_swin = _is_swin(gd['nome_modelo'])

    if is_vit:
        n_blocos = max(2, int(12 * gd['keep_ratio']))
        mlp_hidden = _calcular_hidden_efetivo(gd['nome_modelo'], gd['mlp_scale'])
        qk_norm = 1 if gd['qk_norm'] else 0
    else:
        n_blocos = -1
        mlp_hidden = -1
        qk_norm = 0

    window_size = gd['window_size'] if is_swin else 0
    init_val = gd['init_values'] if gd['init_values'] is not None else 0.0

    return np.array([
        gd['modelo_idx'],
        gd['res'],
        {'gelu': 0, 'relu': 1, 'silu': 2, 'hardswish': 3}[gd['act']],
        1 if is_vit else 0,
        n_blocos,
        mlp_hidden,
        qk_norm,
        window_size,
        init_val,
        0.0,  # placeholder
    ], dtype=np.float32)


class LatencyPredictor(nn.Module):
    def __init__(self, input_dim=10, hidden_dims=(128, 64), dropout=0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def preparar_dados(lut, target='lat_gpu'):
    X, y = [], []
    n_ignorados = 0
    for entry in lut.values():
        lat = entry[target]
        if not np.isfinite(lat) or lat <= 0:
            n_ignorados += 1
            continue
        X.append(genes_to_features(entry['genes']))
        y.append(lat)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)
    print(f"[dados] Total: {len(X)} válidas ({n_ignorados} ignoradas)")
    return X, y


def treinar_predictor(lut, target='lat_gpu', epochs=200, lr=1e-3,
                      batch_size=64, val_split=0.15, test_split=0.15,
                      seed=42, device='cpu'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y = preparar_dados(lut, target)
    if len(X) < 30:
        raise RuntimeError(f"Dataset muito pequeno ({len(X)}).")

    X_tr, X_temp, y_tr, y_temp = train_test_split(
        X, y, test_size=(val_split + test_split), random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(test_split / (val_split + test_split)),
        random_state=seed)
    print(f"[split] Treino: {len(X_tr)} | Val: {len(X_val)} | Teste: {len(X_test)}")

    scaler_X, scaler_y = StandardScaler(), StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr); y_tr_s = scaler_y.fit_transform(y_tr)
    X_val_s = scaler_X.transform(X_val); y_val_s = scaler_y.transform(y_val)
    X_test_s = scaler_X.transform(X_test); y_test_s = scaler_y.transform(y_test)

    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr_s, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test_s, dtype=torch.float32).to(device)

    model = LatencyPredictor(input_dim=10).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)

    best_val_loss, best_state, best_epoch = float('inf'), None, -1
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
        if (epoch + 1) % 50 == 0:
            print(f"  [ep {epoch+1:3d}/{epochs}] val_loss={val_loss:.6f}")

    print(f"[treino] Melhor época: {best_epoch} | val_loss={best_val_loss:.6f}")
    model.load_state_dict(best_state); model.eval()

    def _metricas(pred_scaled, y_true):
        pred = scaler_y.inverse_transform(pred_scaled.cpu().numpy()).flatten()
        true = y_true.flatten()
        return (float(np.mean(np.abs(pred - true))),
                float(np.sqrt(np.mean((pred - true) ** 2))),
                float(np.mean(np.abs((pred - true) / (true + 1e-8))) * 100))

    with torch.no_grad():
        mae_t, rmse_t, mape_t = _metricas(model(X_test_t), y_test)
        mae_v, rmse_v, mape_v = _metricas(model(X_val_t), y_val)

    metricas = {'mae_test': mae_t, 'rmse_test': rmse_t, 'mape_test': mape_t,
                'mae_val': mae_v, 'rmse_val': rmse_v, 'mape_val': mape_v,
                'best_epoch': best_epoch}
    print(f"\n[TESTE]     MAE: {mae_t:.3f} ms | RMSE: {rmse_t:.3f} ms | MAPE: {mape_t:.2f}%")
    print(f"[VALIDAÇÃO] MAE: {mae_v:.3f} ms | RMSE: {rmse_v:.3f} ms | MAPE: {mape_v:.2f}%")
    return model, scaler_X, scaler_y, metricas


def predict_latency(genes, model, scaler_X, scaler_y, device='cpu'):
    features = genes_to_features(genes).reshape(1, -1)
    features_scaled = scaler_X.transform(features)
    with torch.no_grad():
        pred_scaled = model(torch.tensor(features_scaled, dtype=torch.float32).to(device))
    return float(scaler_y.inverse_transform(pred_scaled.cpu().numpy())[0, 0])


def salvar_predictor(path, model, scaler_X, scaler_y, metricas):
    torch.save({'model_state': model.state_dict(),
                'scaler_X_mean': scaler_X.mean_, 'scaler_X_scale': scaler_X.scale_,
                'scaler_y_mean': scaler_y.mean_, 'scaler_y_scale': scaler_y.scale_,
                'metricas': metricas}, path)
    print(f"[save] Preditor salvo em: {path}")


def carregar_predictor(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatencyPredictor(input_dim=10).to(device)
    model.load_state_dict(ckpt['model_state']); model.eval()
    sx = StandardScaler(); sx.mean_, sx.scale_ = ckpt['scaler_X_mean'], ckpt['scaler_X_scale']
    sy = StandardScaler(); sy.mean_, sy.scale_ = ckpt['scaler_y_mean'], ckpt['scaler_y_scale']
    return model, sx, sy, ckpt['metricas']


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--lut', type=str, default='lut_final.pkl')
    parser.add_argument('--output', type=str, default='predictor_gpu.pt')
    parser.add_argument('--target', type=str, default='lat_gpu', choices=['lat_gpu', 'lat_cpu'])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--test_split', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with open(args.lut, 'rb') as f:
        lut = pickle.load(f)
    model, sx, sy, metricas = treinar_predictor(
        lut, target=args.target, device=torch.device('cpu'),
        epochs=args.epochs, val_split=args.val_split,
        test_split=args.test_split, seed=args.seed)
    salvar_predictor(args.output, model, sx, sy, metricas)