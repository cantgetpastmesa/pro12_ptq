# RTN: perplejidad en C4 (inglés) por configuración

Generado de `resultados/<modelo>.jsonl` (salida de `run_grid.sh` / `quantize_rtn.py`).
Cada celda: perplejidad / bits por byte (bpb). bpb es comparable entre tokenizadores; la perplejidad no.
Protocolo: C4 `en/c4-validation.00000-of-00008.json.gz`, 3000 documentos unidos, 256 ventanas × 2048 tokens,
bf16, NVIDIA A40 (ml-server03), torch 2.14.1+cu126, transformers 4.57.6. Router, lm_head y embeddings en bf16.

## Celdas de la grilla del equipo (mismos códigos enteros que el RTN de INC; aquí las escalas van en fp32, en INC en fp16)

| Config | OLMo-2-0425-1B | OLMo-2-1124-7B | OLMoE-1B-7B-0125 | Qwen3-4B-Base | Qwen3-30B-A3B-Base |
|---|---|---|---|---|---|
| bf16 | 16.07 / 0.858 | 12.27 / 0.775 | 12.14 / 0.800 | 13.31 / 0.812 | 10.93 / 0.750 |
| w8-group128-asym | 16.08 / 0.858 | 12.27 / 0.775 | 12.15 / 0.800 | 13.32 / 0.812 | 10.93 / 0.750 |
| w4-group64-asym | 17.30 / 0.881 | 12.57 / 0.782 | 12.47 / 0.809 | 14.30 / 0.834 | 11.26 / 0.759 |
| w3-group64-asym | 24.35 / 0.986 | 14.86 / 0.834 | 13.85 / 0.843 | 18.49 / 0.915 | 12.63 / 0.795 |
| w2-group32-asym | 1,050 / 2.149 | 60.45 / 1.267 | 32.67 / 1.118 | 6,561 / 2.756 | 36.16 / 1.125 |

## Resto de la grilla RTN (granularidad: tensor / canal / grupo)

| Config | OLMo-2-0425-1B | OLMo-2-1124-7B | OLMoE-1B-7B-0125 | Qwen3-4B-Base | Qwen3-30B-A3B-Base |
|---|---|---|---|---|---|
| w8-channel-asym | 16.09 / 0.858 | 12.27 / 0.775 | 12.15 / 0.801 | 13.32 / 0.812 | 10.93 / 0.750 |
| w8-tensor-asym | 17.06 / 0.876 | 12.84 / 0.789 | 12.24 / 0.803 | 13.68 / 0.820 | 11.01 / 0.752 |
| w4-channel-asym | 20.90 / 0.939 | 13.84 / 0.812 | 13.06 / 0.824 | 16.55 / 0.880 | 11.90 / 0.776 |
| w4-group128-asym | 17.57 / 0.886 | 12.67 / 0.784 | 12.59 / 0.812 | 14.68 / 0.842 | 11.32 / 0.761 |
| w4-tensor-asym | 1,299,426 / 4.349 | 561,653 / 4.090 | 100,857 / 3.694 | 6,324,113 / 4.910 | 163,205 / 3.764 |
| w3-channel-asym | 132.91 / 1.511 | 30.97 / 1.061 | 19.70 / 0.956 | 2,599 / 2.466 | 20.43 / 0.946 |
| w3-group128-asym | 27.94 / 1.029 | 15.41 / 0.845 | 14.32 / 0.853 | 22.30 / 0.973 | 13.06 / 0.806 |
| w3-tensor-asym | 66,045,570 / 5.563 | 12,416,057 / 5.047 | 476,564 / 4.191 | 51,640,804 / 5.569 | 71,236,069 / 5.670 |
| w2-channel-asym | 1,868,855 / 4.461 | 559,908 / 4.089 | 234,421 / 3.964 | 25,768,136 / 5.351 | 3,252,152 / 4.702 |
| w2-group128-asym | 60,204 / 3.400 | 5,921 / 2.684 | 641.81 / 2.072 | 544,108 / 4.141 | 380.28 / 1.863 |
| w2-tensor-asym | 3,905,828 / 4.689 | 328,258 / 3.924 | 49,662 / 3.466 | 19,048,229 / 5.256 | 106,948,756 / 5.797 |
| w4-group32-asym | 17.00 / 0.875 | 12.48 / 0.780 | 12.41 / 0.807 | 13.89 / 0.825 | 11.19 / 0.757 |
| w3-group32-asym | 21.73 / 0.951 | 13.94 / 0.814 | 13.45 / 0.833 | 16.68 / 0.883 | 12.26 / 0.786 |

Tamaño estimado (GB, `est_size_GB`) en las celdas de la grilla:

| Config | OLMo-2-0425-1B | OLMo-2-1124-7B | OLMoE-1B-7B-0125 | Qwen3-4B-Base | Qwen3-30B-A3B-Base |
|---|---|---|---|---|---|
| bf16 | 2.97 | 14.597 | 13.838 | 8.045 | 61.064 |
| w8-group128-asym | 1.921 | 8.273 | 7.285 | 4.497 | 31.868 |
| w4-group64-asym | 1.401 | 5.136 | 4.034 | 2.737 | 17.387 |
| w3-group64-asym | 1.265 | 4.314 | 3.182 | 2.276 | 13.591 |
| w2-group32-asym | 1.166 | 3.72 | 2.566 | 1.942 | 10.847 |
