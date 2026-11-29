# TCC
Repositório com todos os arquivos necessários para reproduzir e definir os resultados do Trabalho Conclusão de Curso de Engenharia Mecatrônica com o tema "Otimização de Vision Transformers através do uso de algoritmos evolutivos na tarefa de classificação de defeitos em placas PCB"



# Otimização de Vision Transformers para classificação de defeitos em PCBs

Repositório do Trabalho de Conclusão de Curso em Engenharia Mecatrônica da Escola de Engenharia de São Carlos (EESC/USP), orientado pelo Prof. Dr. Eduardo do Valle Simões.

**Objetivo:** investigar a seleção e a adaptação de modelos visuais pré-treinados para **classificação binária** de imagens do DeepPCB, equilibrando acurácia e latência de inferência em uma **NVIDIA GeForce GTX 1060 (6 GB)** e em um **Intel Core i7-7700HQ**.

## Resumo da metodologia

- Conjunto de dados: **DeepPCB**, usado aqui para classificar uma imagem como **sem defeito (0)** ou **com defeito (1)**. Não é realizada detecção/localização de defeitos.
- Particionamento externo fixo por grupos de captura: **880 pares de desenvolvimento (1.760 imagens)** e **620 pares reservados ao teste (1.240 imagens)**. O arquivo utilizado é [`split_manifest_group.csv`](split_manifest_group.csv).
- Espaço evolutivo de **13 genes**, cobrindo variantes ViT, DeiT, Swin e CAFormer, além de adaptações estruturais e hiperparâmetros.
- LUT de latências medidas nos dispositivos-alvo; preditores MLP específicos para **GPU** e **CPU**. Cada MLP utiliza um vetor de dez entradas (nove atributos informativos e uma posição constante igual a zero).
- Busca com **120 indivíduos × 50 gerações = 6.000 posições nominais por alvo**, treinamento proxy de oito épocas, semente principal 42 e `lambda = 0,5`. A acurácia é estimada na validação proxy; a latência é estimada pelo MLP.
- Avaliação final independente dos campeões, modelos-base e busca aleatória: **até 20 épocas**, lote 16, parada antecipada com paciência de cinco épocas, seleção pela menor `val_loss`, teste reservado e medição física de latência.

A GPU NVIDIA A100 utilizada nas buscas foi um **recurso para treinamento**; não é o dispositivo-alvo da comparação de latências.

## Preparação do ambiente

O desenvolvimento utilizou Python 3.10 e bibliotecas como PyTorch, torchvision, timm, NumPy, SciPy e scikit-learn. O arquivo [`requirements.txt`](requirements.txt) lista um **conjunto de referência** das dependências identificadas no ambiente local; não é um bloqueio completo das versões usadas em todas as máquinas e na execução remota. Instale a versão de PyTorch compatível com a sua GPU e CUDA quando necessário.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Para reprodução de latências, não basta instalar as dependências: **os dispositivos de medição também precisam ser equivalentes** aos do estudo. Execuções em outro hardware não devem ser apresentadas como reprodução exata das latências publicadas.

## Obtenção e preparo do DeepPCB

Obtenha o conjunto DeepPCB de sua fonte de distribuição, respeitando seus termos de uso. **As imagens originais não são redistribuídas neste repositório.** A organização esperada pelo script é `DeepPCB/PCBData/`, com arquivos de imagem terminados em `_temp.jpg` e `_test.jpg`.

```bash
python preparar_dataset.py --input ./DeepPCB/PCBData/ --output ./dataset_flat/
```

O script cria imagens `template_<pair_id>.jpg` e `defect_<pair_id>.jpg`. Um arquivo local sem par foi desconsiderado na seleção original. O conjunto utilizado nos resultados contém **3.000 imagens pareadas**.

**Utilize obrigatoriamente o manifesto já versionado `split_manifest_group.csv`** para reproduzir a separação por grupos do trabalho. O script `gerar_manifest.py` gera `split_manifest.csv` a partir das listas originais do DeepPCB e **não substitui** o manifesto com particionamento agrupado empregado no TCC.

## Fluxo de execução

### 1. LUT de latência (custo elevado; requer o hardware de referência)

A LUT histórica utilizada na pesquisa chama-se `lut_final.pkl'. O comando abaixo descreve como iniciar **uma nova medição**, que pode produzir valores diferentes e não reproduzir os resultados originais:

```bash
python build_lut.py --n_samples 15000 --n_rep_gpu 30 --n_rep_cpu 10 \
    --seed 42 --fresh --output lut_final.pkl
```

### 2. Preditores de latência

Se os preditores históricos estiverem disponíveis, reutilize os dois `.pt` incluídos neste pacote. Para treinar **novos** preditores com uma LUT disponível:

```bash
python mlp_predictor.py --lut lut_final.pkl --target lat_gpu --epochs 200 --seed 42 --output predictor_gpu.pt
python mlp_predictor.py --lut lut_final.pkl --target lat_cpu --epochs 200 --seed 42 --output predictor_cpu.pt
```

### 3. Busca genética

O exemplo abaixo utiliza os parâmetros nominais do protocolo e o manifesto real. Com o particionamento por grupos e a semente 42, o subconjunto proxy efetivo tem **1.328 imagens de treino** e **432 de validação**. Os limites nominais de grupos (`1400`/`360`) não equivalem às quantidades efetivas.

```bash
python run_ga.py --target gpu --mode scalar --lambda_val 0.5 \
    --lut lut_final.pkl --predictor predictor_gpu.pt \
    --data ./dataset_flat/ --manifest split_manifest_group.csv \
    --pop 120 --gens 50 --proxy_epochs 8 --batch_size 64 \
    --proxy_train_size 1400 --proxy_val_size 360 \
    --output_dir ./resultados/novas_execucoes/

python run_ga.py --target cpu --mode scalar --lambda_val 0.5 \
    --lut lut_final.pkl --predictor predictor_cpu.pt \
    --data ./dataset_flat/ --manifest split_manifest_group.csv \
    --pop 120 --gens 50 --proxy_epochs 8 --batch_size 64 \
    --proxy_train_size 1400 --proxy_val_size 360 \
    --output_dir ./resultados/novas_execucoes/
```

**Importante:** `--target cpu` na busca escolhe o preditor **de latência CPU**, mas o treinamento proxy pode continuar usando uma GPU disponível. A opção `--mode nsga2` existe no código histórico, mas **não foi usada nos experimentos oficiais**.

### 4. Busca aleatória

O script oficial é **`random_search_comparavel.py`**.

### 5. Ajuste fino e avaliação final

O `deploy.py` lê um arquivo `.pkl` contendo o campeão, reconstrói o modelo com pesos pré-treinados, faz o ajuste fino, escolhe o checkpoint de menor perda de validação, avalia o teste reservado e mede a latência no dispositivo de destino.

```bash
python deploy.py --resultado CAMINHO_PARA_RESULTADO_DO_CAMPEAO.pkl \
    --target gpu --manifest split_manifest_group.csv --data ./dataset_flat/ \
    --max_epochs 20 --patience 5 --batch_size 16 \
    --output_dir ./resultados/novas_execucoes/
```

Para `--target gpu`, o código exige CUDA e a medição de latência deve ser realizada no hardware de interesse. Para `--target cpu`, utiliza a CPU local.

As baselines utilizaram arquivos `.pkl` gerados por `gerar_baselines_deit.py'. As matrizes de confusão e métricas adicionais foram obtidas, sem novo treinamento, por `recuperar_metricas_heldout.py`.

## Resultados finais relatados

| Alvo | Modelo | Acurácia de teste | Latência física |
|---|---|---:|---:|
| GPU | AG — DeiT-Small adaptado | 78,71% | 4,53 ms |
| GPU | DeiT-Small original | 82,90% | 9,94 ms |
| GPU | Busca aleatória — DeiT-Small | 80,48% | 4,71 ms |
| CPU | AG — DeiT-Tiny adaptado | 79,44% | 9,74 ms |
| CPU | DeiT-Tiny original | 81,94% | 30,72 ms |
| CPU | Busca aleatória — DeiT-Tiny | 83,95% | 17,62 ms |

O algoritmo genético encontrou configurações mais rápidas que os modelos-base, com perda de acurácia; a busca aleatória obteve a maior aptidão final nos dois alvos. O orçamento foi **nominalmente igual**, mas o número de avaliações válidas, as ocorrências de cache e o esforço efetivo diferiram entre estratégias.

Os resultados não representam comparação direta com protocolos de detecção de defeitos, tampouco medem o ciclo industrial completo de inspeção. Foram observadas limitações de cobertura de arquiteturas e de fidelidade do proxy. O estudo utilizou uma semente principal por condição, sem estimativa de variabilidade entre várias execuções independentes.
