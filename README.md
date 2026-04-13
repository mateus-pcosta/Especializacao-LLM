# Fine-tuning de LLMs com LoRA e QLoRA

Pipeline de fine-tuning de modelos de linguagem utilizando PEFT/LoRA e quantização QLoRA, viabilizando o treinamento em hardware limitado.

## Sobre o projeto

Dataset sintético no domínio de Ciência de Dados e Machine Learning em português — pares de instrução/resposta cobrindo regressão, classificação, redes neurais, métricas de avaliação, pré-processamento, validação cruzada, clustering, entre outros tópicos.

## Estrutura

```
├── generate_dataset.py   # Geração do dataset sintético com a API do Gemini
├── finetune.py           # Pipeline de fine-tuning QLoRA (requer GPU NVIDIA)
├── colab.ipynb           # Notebook para execução no Google Colab
├── requirements.txt      # Dependências Python
├── .env.example          # Exemplo de variáveis de ambiente
├── data/
│   ├── train.jsonl       # Exemplos de treino (90%)
│   └── test.jsonl        # Exemplos de teste (10%)
└── outputs/
    ├── checkpoints/      # Checkpoints gerados durante o treino
    └── adapter/          # Adaptador LoRA final salvo
```

## Pré-requisitos

- Python 3.10+
- GPU com suporte a CUDA (recomendado: 8 GB+ de VRAM)
- Chave de API do Google Gemini (gratuita via [Google AI Studio](https://aistudio.google.com/app/apikey))

```bash
pip install -r requirements.txt
```

Copie o `.env.example` para `.env` e preencha sua chave:

```bash
cp .env.example .env
```

## Como usar

### 1. Gerar o dataset sintético

```bash
python generate_dataset.py --total 60 --batch-size 10 --output-dir data
```

Parâmetros disponíveis:
- `--total`: quantidade de pares a gerar (padrão: 60)
- `--batch-size`: pares por chamada à API (padrão: 10)
- `--output-dir`: pasta de saída (padrão: `data/`)
- `--train-ratio`: proporção de treino (padrão: 0.9)

### 2. Executar o fine-tuning

```bash
python finetune.py --model-id TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 3
```

Para usar o Llama 2 7B (requer token HuggingFace e aceite dos termos de uso):

```bash
python finetune.py --model-id meta-llama/Llama-2-7b-hf --epochs 3
```

Parâmetros disponíveis:
- `--model-id`: ID do modelo base no HuggingFace
- `--train-file`: caminho do `.jsonl` de treino
- `--output-dir`: diretório de checkpoints
- `--adapter-dir`: diretório onde o adaptador LoRA será salvo
- `--epochs`: número de épocas (padrão: 3)
- `--batch-size`: batch size por dispositivo (padrão: 4)
- `--max-seq-length`: comprimento máximo de sequência (padrão: 512)

### Google Colab

Sem GPU local, abra o `colab.ipynb` no Google Colab, mude o runtime para **GPU (T4)** e execute célula por célula.

## Configurações técnicas

| Componente | Configuração |
|---|---|
| Quantização | 4-bit NormalFloat (nf4), compute float16 |
| LoRA rank (r) | 64 |
| LoRA alpha | 16 |
| LoRA dropout | 0.1 |
| Otimizador | paged_adamw_32bit |
| LR Scheduler | cosine |
| Warmup ratio | 0.03 |

## Autor

Mateus Pessôa Costa
