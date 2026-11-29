"""
demo_cpu.py - modelo MoE diminuto y tareas de juguete para demostrar la cadena en CPU.

Los notebooks 02 y 03 lo usan para ejecutar de verdad (en segundos, sin GPU ni red) el mismo
código que corre en los servidores: cuantizar con INC (RTN y GPTQ), guardar y cargar, evaluar
con lm-eval, medir perplejidad y rutas de expertos, y la cola de evaluación. Los pesos son
aleatorios: los números de la demostración no dicen nada de los modelos reales.
"""
import json
import os
import random

import torch

TAREAS_JUGUETE = "toy_mc_en,toy_mc_es"          # opción múltiple, EN y ES (paralelas)
TAREAS_JUGUETE_GEN = "toy_gen_en,toy_gen_es"    # generativa, EN y ES


def crear_moe_diminuto(capas: int = 2, expertos: int = 8, oculto: int = 128, semilla: int = 0):
    """MoE con la arquitectura de OLMoE (transformers 4.x) y pesos aleatorios.

    Args:
        capas: Capas del transformer.
        expertos: Expertos por capa (top-2).
        oculto: Dimensión oculta.
        semilla: Semilla de la inicialización.

    Returns:
        ``OlmoeForCausalLM`` en fp32 y en modo eval.
    """
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(semilla)
    cfg = OlmoeConfig(vocab_size=512, hidden_size=oculto, intermediate_size=oculto // 2, num_hidden_layers=capas,
                      num_attention_heads=4, num_key_value_heads=4, num_experts=expertos, num_experts_per_tok=2,
                      max_position_embeddings=4096)
    return OlmoeForCausalLM(cfg).float().eval()


def preparar_carpeta(d: str, semilla: int = 1) -> dict:
    """Escribe en ``d`` un modelo diminuto con tokenizador, tareas de lm-eval y textos.

    Args:
        d: Carpeta (debe existir).
        semilla: Semilla de los datos de juguete.

    Returns:
        ``{"modelo", "tareas", "texto_en", "texto_es", "calib"}`` con las rutas creadas. El
        modelo se llama ``tiny-OLMoE`` para que cola_eval.py lo trate como MoE.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    rnd = random.Random(semilla)
    nums = ["zero one two three four five six seven eight nine".split(),
            "cero uno dos tres cuatro cinco seis siete ocho nueve".split()]
    preg = {"en": "What is {} plus {}?", "es": "¿Cuánto es {} más {}?"}
    corpus = []
    tareas = os.path.join(d, "tareas")
    os.makedirs(tareas, exist_ok=True)
    for li, lang in enumerate(["en", "es"]):
        for split, n in [("test", 40), ("dev", 4)]:
            with open(os.path.join(tareas, f"mc_{lang}_{split}.jsonl"), "w") as f, \
                 open(os.path.join(tareas, f"gen_{lang}_{split}.jsonl"), "w") as g:
                for _ in range(n):
                    a, b = rnd.randrange(5), rnd.randrange(5)
                    opts = rnd.sample(range(10), 4)
                    if a + b not in opts:
                        opts[rnd.randrange(4)] = a + b
                    doc = {"question": preg[lang].format(nums[li][a], nums[li][b]),
                           "choices": [nums[li][o] for o in opts], "answer": opts.index(a + b)}
                    f.write(json.dumps(doc) + "\n")
                    g.write(json.dumps({"question": f"{a} + {b} =", "answer": str(a + b)}) + "\n")
                    corpus.append(doc["question"] + " " + " ".join(doc["choices"]) + f" {a} + {b} = {a + b}")
        with open(os.path.join(tareas, f"mc_{lang}.yaml"), "w") as f:
            f.write(f"""task: toy_mc_{lang}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {tareas}/mc_{lang}_test.jsonl
    dev: {tareas}/mc_{lang}_dev.jsonl
test_split: test
fewshot_split: dev
fewshot_config:
  sampler: first_n
output_type: multiple_choice
doc_to_text: "{{{{question}}}}\\nA. {{{{choices[0]}}}}\\nB. {{{{choices[1]}}}}\\nC. {{{{choices[2]}}}}\\nD. {{{{choices[3]}}}}\\nAnswer:"
doc_to_choice: ["A", "B", "C", "D"]
doc_to_target: answer
metric_list:
  - metric: acc
""")
        with open(os.path.join(tareas, f"gen_{lang}.yaml"), "w") as f:
            f.write(f"""task: toy_gen_{lang}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {tareas}/gen_{lang}_test.jsonl
test_split: test
output_type: generate_until
doc_to_text: "{{{{question}}}}"
doc_to_target: "{{{{answer}}}}"
generation_kwargs:
  until: ["\\n"]
  do_sample: false
  max_gen_toks: 4
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
""")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    tok.add_special_tokens({"eos_token": "<eos>"})
    mdir = os.path.join(d, "tiny-OLMoE")
    crear_moe_diminuto().to(torch.bfloat16).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    rutas = {"modelo": mdir, "tareas": tareas}
    for lang in ["en", "es"]:
        frases = [c for c in corpus if (lang == "en") == c.startswith("What")]
        rutas[f"texto_{lang}"] = os.path.join(d, f"texto_{lang}.txt")
        with open(rutas[f"texto_{lang}"], "w") as f:
            f.write(" ".join(rnd.choice(frases) for _ in range(1200)))
    rutas["calib"] = os.path.join(d, "calib.jsonl")
    with open(rutas["calib"], "w") as f:
        for c in corpus:
            f.write(json.dumps({"text": c}) + "\n")
    return rutas
