import json
import os
import random
import time
import argparse
from typing import List, Dict

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()


DOMAIN_TOPICS = [
    "regressão linear e logística",
    "árvores de decisão e random forest",
    "redes neurais e deep learning",
    "overfitting, underfitting e regularização",
    "métricas de avaliação (acurácia, F1, AUC-ROC)",
    "pré-processamento e limpeza de dados",
    "feature engineering e seleção de variáveis",
    "validação cruzada e otimização de hiperparâmetros",
    "algoritmos de clustering (K-Means, DBSCAN)",
    "modelos de ensemble e boosting (XGBoost, LightGBM)",
    "redução de dimensionalidade (PCA, t-SNE)",
    "detecção de anomalias",
    "séries temporais e previsão",
    "processamento de linguagem natural (NLP)",
    "visão computacional e CNNs",
]


def configure_model(api_key: str, model_name: str = "gemini-1.5-flash") -> genai.GenerativeModel:
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def build_prompt(topics: List[str], batch_size: int) -> str:
    topics_str = ", ".join(topics)
    return (
        f"Você é um especialista em Ciência de Dados e Machine Learning.\n"
        f"Gere exatamente {batch_size} pares distintos de instrução e resposta em português (Brasil) "
        f"sobre os tópicos: {topics_str}.\n\n"
        f"Regras:\n"
        f"- As instruções devem ser perguntas práticas de um estudante.\n"
        f"- As respostas devem ser didáticas com 3 a 6 frases completas.\n"
        f"- Não repita tópicos similares.\n"
        f"- Retorne SOMENTE um array JSON válido, sem texto adicional.\n\n"
        f'Formato: [{{"instruction": "...", "response": "..."}}, ...]'
    )


def clean_json_response(raw: str) -> str:
    # Remove blocos de código markdown caso o modelo os inclua
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        end = -1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[1:end]).strip()
    return text


def generate_batch(
    model: genai.GenerativeModel,
    topics: List[str],
    batch_size: int,
    max_retries: int = 3,
) -> List[Dict[str, str]]:
    for attempt in range(max_retries):
        try:
            response = model.generate_content(build_prompt(topics, batch_size))
            pairs = json.loads(clean_json_response(response.text))
            valid = [p for p in pairs if "instruction" in p and "response" in p]
            if len(valid) < batch_size // 2:
                raise ValueError(f"Poucos pares válidos: {len(valid)}")
            return valid
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"  Tentativa {attempt + 1} falhou: {exc}")
            if attempt < max_retries - 1:
                time.sleep(2)
    print("  Aviso: lote ignorado após todas as tentativas.")
    return []


def generate_full_dataset(api_key: str, total: int = 60, batch_size: int = 10) -> List[Dict[str, str]]:
    model = configure_model(api_key)
    all_pairs: List[Dict[str, str]] = []
    num_batches = (total + batch_size - 1) // batch_size

    print(f"Gerando ~{total} pares em {num_batches} lote(s)...\n")

    for i in range(num_batches):
        current_size = min(batch_size, total - len(all_pairs))
        topics_sample = random.sample(DOMAIN_TOPICS, k=min(5, len(DOMAIN_TOPICS)))

        print(f"[Lote {i + 1}/{num_batches}] Gerando {current_size} pares...")
        pairs = generate_batch(model, topics_sample, current_size)
        all_pairs.extend(pairs)
        print(f"  Acumulado: {len(all_pairs)} pares\n")

        # Respeita o rate limit da API gratuita
        if i < num_batches - 1:
            time.sleep(1.5)

    return all_pairs


def split_and_save(pairs: List[Dict[str, str]], output_dir: str = "data", train_ratio: float = 0.9) -> None:
    random.shuffle(pairs)
    split_idx = int(len(pairs) * train_ratio)
    train_data = pairs[:split_idx]
    test_data = pairs[split_idx:]

    os.makedirs(output_dir, exist_ok=True)

    for filename, data in [("train.jsonl", train_data), ("test.jsonl", test_data)]:
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            for item in data:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Treino : {len(train_data)} exemplos -> {output_dir}/train.jsonl")
    print(f"Teste  : {len(test_data)} exemplos -> {output_dir}/test.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Defina a variável GEMINI_API_KEY com sua chave gratuita do Google AI Studio."
        )

    pairs = generate_full_dataset(api_key, total=args.total, batch_size=args.batch_size)

    if len(pairs) < 50:
        print(f"Aviso: apenas {len(pairs)} pares gerados (mínimo esperado: 50).")

    split_and_save(pairs, output_dir=args.output_dir, train_ratio=args.train_ratio)


if __name__ == "__main__":
    main()
