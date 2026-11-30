# Otimização de Vision Transformers para classificação de defeitos em PCBs

Repositório do Trabalho de Conclusão de Curso em Engenharia Mecatrônica da Escola de Engenharia de São Carlos da Universidade de São Paulo (EESC/USP), orientado pelo Prof. Dr. Eduardo do Valle Simões.

Este repositório reúne os códigos-fonte, artefatos experimentais e resultados utilizados no desenvolvimento do trabalho **“Otimização de Vision Transformers através do uso de algoritmos evolutivos na tarefa de classificação de defeitos em placas PCB”**.

## Objetivo

Investigar a seleção e a adaptação de modelos visuais pré-treinados para a **classificação binária** de imagens de placas de circuito impresso (PCB), buscando equilibrar acurácia e latência de inferência.

Os dispositivos de referência para a avaliação de latência foram:

- **GPU:** NVIDIA GeForce GTX 1060, com 6 GB de memória.
- **CPU:** Intel Core i7-7700HQ.

O estudo emprega o conjunto de dados DeepPCB e compara configurações selecionadas por algoritmo genético (AG), busca aleatória e modelos-base pré-treinados.

## Organização do repositório

A estrutura de diretórios utilizada para organizar os arquivos é:

```text
TCC/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── common.py
│   ├── preparar_dataset.py
│   ├── gerar_manifest.py
│   ├── build_lut.py
│   ├── mlp_predictor.py
│   ├── run_ga.py
│   ├── random_search_comparavel.py
│   ├── gerar_baselines_deit.py
│   ├── deploy.py
│   └── recuperar_metricas_heldout.py
│
├── data/
│   └── split_manifest_group.csv
│
├── artifacts/
│   ├── lut/
│   │   └── lut_final.pkl
│   │
│   ├── predictors/
│   │   ├── predictor_gpu.pt
│   │   └── predictor_cpu.pt
│   │
│   └── checkpoints/
│       └── champion_weights_*.pth
│
└── results/
    ├── genetic/
    │   ├── resultado_*_scalar_*.pkl
    │   ├── ga_log_*.csv
    │   └── ga_individuals_*.csv
    │
    ├── random_search/
    │   ├── resultado_rs_*.pkl
    │   ├── rs_log_*.csv
    │   └── rs_resumo_*.json
    │
    └── final_evaluation/
        ├── deploy_*.pkl
        ├── metricas_*.json
        └── matriz_confusao_*.csv
```

Os arquivos de resultados e checkpoints são identificados por nomes e marcas temporais correspondentes às respectivas execuções. Os arquivos indicados com `*` representam os diferentes alvos e registros experimentais.

As imagens originais do DeepPCB não são distribuídas neste repositório. O conjunto deve ser obtido separadamente, conforme os termos de sua fonte de distribuição.

## Resumo da metodologia

### Conjunto de dados

Foi utilizado o conjunto **DeepPCB**, composto originalmente por pares de imagens de referência (*template*) e imagens correspondentes contendo defeitos (*test*).

A tarefa implementada neste trabalho é de classificação binária:

| Classe | Rótulo | Significado |
|---|---:|---|
| `template` | 0 | Imagem sem defeito |
| `defect` | 1 | Imagem com defeito |

Não é realizada detecção ou localização de defeitos. As caixas delimitadoras disponíveis no conjunto original não são utilizadas como supervisão.

A preparação dos dados resultou em **1.500 pares, totalizando 3.000 imagens**. Um arquivo local sem o respectivo par foi excluído da seleção utilizada no estudo.

### Particionamento dos dados

A separação externa foi realizada por grupos de captura, evitando que imagens pertencentes aos mesmos grupos fossem distribuídas entre desenvolvimento e teste.

| Partição | Pares | Imagens |
|---|---:|---:|
| Desenvolvimento | 880 | 1.760 |
| Teste reservado (*held-out*) | 620 | 1.240 |
| **Total** | **1.500** | **3.000** |

O arquivo `data/split_manifest_group.csv` contém o manifesto utilizado para identificar a partição de cada imagem.

Esse manifesto deve ser preservado para reproduzir a separação experimental do trabalho. O script `gerar_manifest.py` gera um manifesto convencional a partir das listas originais do DeepPCB, mas **não substitui** o particionamento agrupado utilizado nos experimentos.

### Espaço de busca

O espaço evolutivo é representado por um vetor de **13 genes reais**, normalizados no intervalo `[0, 1]`. Os genes são decodificados em escolhas de arquitetura, adaptações estruturais e hiperparâmetros de treinamento.

Foram consideradas as seguintes famílias e variantes:

- ViT Tiny, Small e Base;
- DeiT Tiny e Small;
- Swin Tiny e Small;
- CAFormer S18.

### Predição de latência

A pesquisa utiliza uma tabela de consulta (*Look-Up Table* ou LUT) construída a partir de medições físicas de latência nos dispositivos de referência.

A LUT utilizada como artefato final foi construída a partir de 15.000 amostras geradas por amostragem Latin Hypercube, resultando em 9.141 configurações únicas com medições físicas.

Foram treinados dois preditores MLP independentes, um para GPU e outro para CPU. Cada preditor utiliza dez entradas: nove atributos informativos da configuração e uma posição constante igual a zero.

Os modelos são armazenados em:

- `artifacts/predictors/predictor_gpu.pt`;
- `artifacts/predictors/predictor_cpu.pt`.

Os preditores são específicos dos dispositivos utilizados para construir a LUT. Portanto, suas estimativas não devem ser consideradas diretamente válidas para outros hardwares.

### Algoritmo genético e busca aleatória

A busca genética utilizou os seguintes parâmetros principais:

| Parâmetro | Valor |
|---|---:|
| Tamanho da população | 120 indivíduos |
| Número de gerações | 50 |
| Orçamento nominal | 6.000 posições por alvo |
| Épocas do treinamento proxy | 8 |
| Batch size do proxy | 64 |
| Semente principal | 42 |
| Coeficiente de latência (`lambda`) | 0,5 |

A busca aleatória utilizou o mesmo espaço de busca, avaliador, protocolo proxy e orçamento nominal de 6.000 candidatos por alvo.

O orçamento nominal igual não implica necessariamente o mesmo número de avaliações válidas ou o mesmo esforço computacional efetivo. As estratégias podem apresentar diferenças em configurações inválidas, reutilização de avaliações em cache e falhas de construção ou predição.

### Função de aptidão

A função de aptidão utilizada foi:

\[
F = A - \lambda \left(\frac{100L}{L_{\mathrm{ref}}}\right)
\]

em que:

- \(F\) é a aptidão;
- \(A\) é a acurácia, expressa em pontos percentuais;
- \(L\) é a latência de inferência, em milissegundos;
- \(L_{\mathrm{ref}}\) é a latência de referência do dispositivo;
- \(\lambda = 0{,}5\).

As latências de referência utilizadas foram:

| Dispositivo | Latência de referência |
|---|---:|
| GPU | 38,94 ms |
| CPU | 349,09 ms |

A normalização permite ponderar a latência em relação à referência de cada dispositivo. Isso não significa que a penalização por milissegundo absoluto seja idêntica entre CPU e GPU.

### Treinamento e avaliação final

Após a seleção dos candidatos, os campeões foram submetidos a um ajuste fino independente, inicializado a partir dos pesos pré-treinados. O treinamento final **não continua os pesos produzidos pelo treinamento proxy**.

O protocolo final utilizou:

- Até 20 épocas;
- Batch size 16;
- Parada antecipada com paciência de cinco épocas;
- Melhoria mínima de `1e-4`;
- Restauração do checkpoint com menor `val_loss`.

A avaliação foi realizada no conjunto de teste reservado, com 1.240 imagens, e a latência foi medida fisicamente nos dispositivos de referência.

A GPU NVIDIA A100 utilizada em etapas das buscas foi um recurso computacional para treinamento. Ela **não é o dispositivo-alvo da comparação de latências** apresentada neste trabalho.

## Preparação do ambiente

O desenvolvimento utilizou Python 3.10 e bibliotecas como PyTorch, torchvision, timm, NumPy, SciPy e scikit-learn.

O arquivo `requirements.txt` apresenta um conjunto de referência das dependências identificadas no ambiente de desenvolvimento. Ele não representa um bloqueio completo de todas as versões utilizadas em cada máquina ou execução remota.

A instalação do PyTorch deve considerar a compatibilidade entre a versão da biblioteca, a GPU e a versão do CUDA, quando aplicável.

Crie e ative um ambiente virtual na raiz do repositório:

**Linux/macOS**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Para reproduzir as latências publicadas, a instalação das dependências não é suficiente: os dispositivos utilizados na medição também precisam corresponder aos do estudo. Execuções em outro hardware podem ser úteis para avaliação, mas não devem ser apresentadas como reprodução exata das latências relatadas.

## Obtenção e preparação do DeepPCB

Obtenha o conjunto DeepPCB em sua fonte de distribuição, respeitando os respectivos termos de uso.

A organização de entrada esperada pelo script de preparação é:

```text
DeepPCB/
└── PCBData/
    ├── ...
    ├── *_temp.jpg
    └── *_test.jpg
```

Execute o script a partir da raiz do repositório:

```bash
python src/preparar_dataset.py \
    --input ./DeepPCB/PCBData/ \
    --output ./data/dataset_flat/
```

O script organiza as imagens em arquivos com os seguintes padrões:

```text
template_<pair_id>.jpg
defect_<pair_id>.jpg
```

O resultado esperado é um conjunto com 1.500 pares, totalizando 3.000 imagens.

**Importante:** para reproduzir os experimentos do TCC, utilize obrigatoriamente o manifesto já versionado:

```text
data/split_manifest_group.csv
```

O arquivo `split_manifest.csv`, caso seja gerado por `gerar_manifest.py`, não substitui o manifesto agrupado utilizado no estudo.

## Fluxo de execução

Os comandos a seguir devem ser executados a partir da raiz do repositório. As etapas de geração de novos artefatos são apresentadas separadamente da utilização dos arquivos históricos, para evitar sobrescritas acidentais.

### 1. LUT de latência

A LUT histórica utilizada no trabalho é:

```text
artifacts/lut/lut_final.pkl
```

A geração de uma nova LUT exige medições físicas nos dispositivos de referência. O comando abaixo inicia uma nova medição e utiliza um nome de saída diferente do artefato histórico:

```bash
python src/build_lut.py --n_samples 15000 --n_rep_gpu 30 --n_rep_cpu 10 \
    --seed 42 --fresh --output artifacts/lut/lut_nova.pkl
```

Uma nova execução pode produzir medições diferentes das registradas na LUT original, mesmo quando são utilizados os mesmos parâmetros, devido a variações de execução e condições do hardware.

Para reproduzir as buscas com os artefatos históricos, utilize `lut_final.pkl`, sem regenerá-la.

### 2. Preditores de latência

Os preditores históricos estão armazenados em:

```text
artifacts/predictors/predictor_gpu.pt
artifacts/predictors/predictor_cpu.pt
```

Para treinar novos preditores a partir de uma LUT disponível, podem ser utilizados os comandos:

```bash
python src/mlp_predictor.py --lut artifacts/lut/lut_nova.pkl \
    --target lat_gpu --epochs 200 --seed 42 \
    --output artifacts/predictors/predictor_gpu_novo.pt

python src/mlp_predictor.py --lut artifacts/lut/lut_nova.pkl \
    --target lat_cpu --epochs 200 --seed 42 \
    --output artifacts/predictors/predictor_cpu_novo.pt
```

O treinamento de novos preditores não garante a obtenção dos mesmos pesos ou das mesmas estimativas dos modelos históricos.

### 3. Busca genética

O script utilizado para a busca genética é `src/run_ga.py`.

Os comandos abaixo apresentam os parâmetros nominais do protocolo experimental:

**GPU**

```bash
python src/run_ga.py --target gpu --mode scalar --lambda_val 0.5 \
    --lut artifacts/lut/lut_final.pkl \
    --predictor artifacts/predictors/predictor_gpu.pt \
    --data ./data/dataset_flat/ \
    --manifest data/split_manifest_group.csv \
    --pop 120 --gens 50 --proxy_epochs 8 --batch_size 64 \
    --proxy_train_size 1400 --proxy_val_size 360 \
    --output_dir ./results/novas_execucoes/ga_gpu/
```

**CPU**

```bash
python src/run_ga.py --target cpu --mode scalar --lambda_val 0.5 \
    --lut artifacts/lut/lut_final.pkl \
    --predictor artifacts/predictors/predictor_cpu.pt \
    --data ./data/dataset_flat/ \
    --manifest data/split_manifest_group.csv \
    --pop 120 --gens 50 --proxy_epochs 8 --batch_size 64 \
    --proxy_train_size 1400 --proxy_val_size 360 \
    --output_dir ./results/novas_execucoes/ga_cpu/
```

Com o manifesto agrupado e a semente principal utilizada no estudo, o particionamento proxy efetivo foi de **1.328 imagens de treinamento e 432 imagens de validação**. Os valores `1400` e `360` informados nos argumentos são limites nominais de seleção, não as quantidades finais efetivamente obtidas após o particionamento por grupos.

O argumento `--target cpu` seleciona o preditor de latência da CPU. Isso não significa necessariamente que o treinamento proxy será executado na CPU: ele pode utilizar uma GPU disponível, conforme a configuração do código.

A opção `--mode nsga2` está presente no código histórico, mas não foi utilizada nos experimentos oficiais relatados neste trabalho.

### 4. Busca aleatória

O script utilizado na busca aleatória comparável é:

```text
src/random_search_comparavel.py
```

Essa implementação utiliza o mesmo espaço de busca e o mesmo avaliador empregados na comparação com o algoritmo genético.

Para consultar os argumentos disponíveis na versão do script presente no repositório:

```bash
python src/random_search_comparavel.py --help
```

A busca aleatória utiliza orçamento nominal de 6.000 candidatos por alvo. Assim como na busca genética, o número de avaliações válidas pode ser menor que o orçamento nominal devido a configurações inviáveis ou falhas durante a avaliação.

Os resultados históricos estão organizados em:

```text
results/random_search/
```

### 5. Baselines

As avaliações dos modelos-base DeiT foram realizadas utilizando arquivos de configuração gerados pelo script:

```text
src/gerar_baselines_deit.py
```

Essas configurações são utilizadas para executar o ajuste fino e a avaliação final dos modelos-base, seguindo o protocolo final descrito neste README.

Os argumentos de execução podem ser consultados diretamente no script:

```bash
python src/gerar_baselines_deit.py --help
```

### 6. Ajuste fino e avaliação final

O script `src/deploy.py` recebe um arquivo `.pkl` contendo a configuração do candidato selecionado, reconstrói o modelo a partir dos pesos pré-treinados, realiza o ajuste fino independente, seleciona o checkpoint com menor perda de validação, avalia o conjunto de teste reservado e mede a latência física no dispositivo escolhido.

Exemplo de execução para GPU:

```bash
python src/deploy.py \
    --resultado results/genetic/resultado_gpu_scalar_TIMESTAMP.pkl \
    --target gpu \
    --manifest data/split_manifest_group.csv \
    --data ./data/dataset_flat/ \
    --max_epochs 20 \
    --patience 5 \
    --batch_size 16 \
    --output_dir ./results/novas_execucoes/deploy_gpu/
```

Para avaliar o alvo CPU, utilize o arquivo de resultado correspondente e altere:

```bash
--target cpu
```

Para `--target gpu`, o código exige CUDA disponível. Para reproduzir a latência publicada, a medição deve ser realizada na GPU de referência. Para `--target cpu`, a medição é realizada na CPU local.

O ajuste fino final é iniciado a partir dos pesos pré-treinados, e não dos pesos do treinamento proxy.

### 7. Métricas por classe e matrizes de confusão

As métricas complementares de classificação foram recuperadas pelo script:

```text
src/recuperar_metricas_heldout.py
```

Essa etapa utiliza os modelos finais e o conjunto de teste reservado para calcular métricas por classe e matrizes de confusão, sem realizar um novo treinamento ou ajustar o limiar de classificação.

Os arquivos gerados são organizados em:

```text
results/final_evaluation/
```

## Artefatos e resultados armazenados

Os principais arquivos históricos estão organizados de acordo com sua finalidade.

| Diretório | Arquivos | Descrição |
|---|---|---|
| `artifacts/lut/` | `lut_final.pkl` | Tabela de latências físicas utilizada no estudo |
| `artifacts/predictors/` | `predictor_gpu.pt`, `predictor_cpu.pt` | Pesos dos preditores MLP de latência |
| `artifacts/checkpoints/` | `champion_weights_*.pth` | Pesos finais dos classificadores selecionados |
| `results/genetic/` | `resultado_*_scalar_*.pkl` | Configurações campeãs e estimativas da busca genética |
| `results/genetic/` | `ga_log_*.csv`, `ga_individuals_*.csv` | Histórico de gerações e indivíduos avaliados |
| `results/random_search/` | `resultado_rs_*.pkl` | Resultados da busca aleatória |
| `results/random_search/` | `rs_log_*.csv`, `rs_resumo_*.json` | Histórico e resumo da busca aleatória |
| `results/final_evaluation/` | `deploy_*.pkl` | Resumos das avaliações finais, épocas e latências físicas |
| `results/final_evaluation/` | `metricas_*.json`, `matriz_confusao_*.csv` | Métricas por classe e matrizes de confusão |

Os arquivos `resultado_*.pkl` correspondem aos resultados produzidos pelos procedimentos de busca. Já os arquivos `deploy_*.pkl` registram informações da etapa posterior de ajuste fino e avaliação final. Esses arquivos têm finalidades diferentes e não devem ser tratados como equivalentes.

## Resultados finais relatados

A tabela apresenta os resultados obtidos no conjunto de teste reservado e as latências físicas medidas nos dispositivos de referência.

| Alvo | Estratégia | Modelo | Acurácia de teste | Latência física | Aptidão |
|---|---|---|---:|---:|---:|
| GPU | Algoritmo genético | DeiT-Small adaptado | 78,71% | 4,53 ms | 72,89 |
| GPU | Modelo-base | DeiT-Small original | 82,90% | 9,94 ms | 70,14 |
| GPU | Busca aleatória | DeiT-Small | 80,48% | 4,71 ms | 74,43 |
| CPU | Algoritmo genético | DeiT-Tiny adaptado | 79,44% | 9,74 ms | 78,04 |
| CPU | Modelo-base | DeiT-Tiny original | 81,94% | 30,72 ms | 77,54 |
| CPU | Busca aleatória | DeiT-Tiny | 83,95% | 17,62 ms | 81,43 |

O algoritmo genético encontrou configurações com menor latência que os respectivos modelos-base, acompanhadas de redução na acurácia de teste. A busca aleatória obteve a maior aptidão final nos dois dispositivos.

Em relação aos modelos-base, os campeões do algoritmo genético apresentaram reduções de latência de aproximadamente:

- **54,43% na GPU**;
- **68,29% na CPU**.

Esses resultados ilustram o compromisso entre acurácia e custo de inferência considerado pela função de aptidão.

## Limitações e considerações para reprodução

Os resultados devem ser interpretados considerando as seguintes limitações:

1. **Fidelidade do treinamento proxy:** a avaliação proxy utiliza um protocolo e uma divisão interna distintos daqueles empregados no treinamento final. No particionamento proxy utilizado, as imagens de validação ficaram concentradas no grupo de captura `13000`. Portanto, a acurácia proxy não deve ser interpretada como uma estimativa equivalente à acurácia no teste reservado.

2. **Cobertura de arquiteturas:** embora o espaço de busca contemplasse ViT, DeiT, Swin e CAFormer, somente ViT e DeiT produziram buscas válidas nos experimentos relatados. As falhas de Swin e CAFormer estão relacionadas à cobertura da implementação e do avaliador utilizado, não constituindo evidência de inferioridade intrínseca dessas arquiteturas.

3. **Dependência do hardware:** as estimativas dos preditores e as latências físicas estão associadas aos dispositivos utilizados no estudo. A execução em outro hardware pode produzir resultados diferentes.

4. **Orçamento nominal:** AG e busca aleatória utilizaram o mesmo orçamento nominal de candidatos, mas o número de avaliações válidas, as ocorrências de cache e o esforço efetivo não foram necessariamente iguais.

5. **Variabilidade experimental:** foi utilizada uma semente principal por condição experimental, sem uma análise de variabilidade baseada em múltiplas execuções independentes.

6. **Escopo da latência:** a latência medida corresponde à inferência da rede em batch size um, após aquecimento, e não representa o ciclo industrial completo de inspeção de uma PCB.

7. **Escopo da tarefa:** os resultados dizem respeito à classificação binária das imagens do DeepPCB e não devem ser interpretados como uma comparação direta com métodos de detecção ou localização de defeitos.

## Considerações finais

Este repositório documenta os procedimentos computacionais e os artefatos utilizados no estudo de otimização de modelos visuais pré-treinados para classificação binária de defeitos em PCBs.

Os arquivos históricos permitem consultar as configurações selecionadas, os registros das buscas, os preditores de latência e os resultados das avaliações finais. A execução de novos experimentos é possível a partir dos scripts e dos dados obtidos separadamente, mas a reprodução exata dos resultados depende da utilização dos mesmos artefatos, das mesmas configurações experimentais e dos dispositivos de referência.

As imagens do conjunto DeepPCB não estão incluídas neste repositório e devem ser obtidas diretamente de sua fonte de distribuição.
