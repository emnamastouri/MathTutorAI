| model                        | method      |   coverage |   valid_rate_slot |   yield_adj_quality | q_ci95         |   novelty |   latex_corruption |   duplicate_rate |   topic_align_nearest |   train_min |   gen_sec_per_output |
|:-----------------------------|:------------|-----------:|------------------:|--------------------:|:---------------|----------:|-------------------:|-----------------:|----------------------:|------------:|---------------------:|
| Qwen2.5-14B-Instruct         | Memento     |      1     |            0.9149 |              0.9005 | [0.883, 0.916] |     0.761 |              0.059 |            0.032 |                 0.303 |        0    |                 25.5 |
| Qwen2.5-14B-Instruct         | Fine-tuning |      1     |            0.8777 |              0.8684 | [0.850, 0.885] |     0.674 |              0.122 |            0     |                 0.112 |      184.23 |                 28.4 |
| DeepSeek-R1-Distill-Qwen-14B | Memento     |      0.968 |            0.8245 |              0.8638 | [0.824, 0.897] |     0.741 |              0.055 |            0.077 |                 0.379 |        0    |                 29.5 |
| DeepSeek-R1-Distill-Qwen-14B | Fine-tuning |      1     |            0.8989 |              0.8761 | [0.860, 0.891] |     0.657 |              0.096 |            0     |                 0.106 |      203.04 |                 24.8 |
| Phi-4-reasoning-plus         | Memento     |      0.074 |            0.0053 |              0.0319 | [0.011, 0.058] |     0.982 |              0     |            0.364 |                 0     |        0    |                911.3 |
| Phi-4-reasoning-plus         | Fine-tuning |      1     |            0.8989 |              0.8737 | [0.855, 0.891] |     0.677 |              0.101 |            0     |                 0.09  |      290.72 |                 27.4 |

Paired differences (top vs others)

| top                            | vs                                         |   mean_diff |   ci95_lo |   ci95_hi | top_significantly_better   |
|:-------------------------------|:-------------------------------------------|------------:|----------:|----------:|:---------------------------|
| Qwen2.5-14B-Instruct / Memento | DeepSeek-R1-Distill-Qwen-14B / Fine-tuning |      0.0245 |    0.004  |    0.0455 | True                       |
| Qwen2.5-14B-Instruct / Memento | Phi-4-reasoning-plus / Fine-tuning         |      0.0269 |    0.0051 |    0.0481 | True                       |
| Qwen2.5-14B-Instruct / Memento | Qwen2.5-14B-Instruct / Fine-tuning         |      0.0322 |    0.0114 |    0.0532 | True                       |
| Qwen2.5-14B-Instruct / Memento | DeepSeek-R1-Distill-Qwen-14B / Memento     |      0.0367 |    0.0003 |    0.079  | True                       |
