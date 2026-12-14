# DMLoRA: Dynamic Multi-Subspace Low-Rank Adaptation

Cong Jiang, Fangzhi Zhu, Xiaowei Chen, Junxiong Zhu, Bo Zheng, Yifeng Wang, Zheng Zhang

DMLoRA splits each token's features into subspaces. A router uses the input and a learned subspace embedding to weight the rank components of a shared low-rank projection.

![DMLoRA architecture](arch.png)

This release covers the Llama 3 8B commonsense reasoning experiments. The [DMLoRA layer](peft/src/peft/tuners/lora.py) uses the bundled PEFT implementation. The scripts select this layer with `--adapter_name lora` during training and `--adapter LoRA` during evaluation.

## Setup

Run the following commands from the repository root in a fresh Python 3.10 environment. The training example uses one CUDA GPU and FP16. The smoke test runs on CPU with a randomly initialized model.

```bash
conda create -n dmlora python=3.10 -y
conda activate dmlora
python -m pip install -r requirements.txt
python tests/test_dmlora.py
```

The entry points import PEFT directly from `peft/src`. No separate PEFT installation is required. The smoke test checks initialization, gradients and an adapter save/load round trip.

## Data and model

Obtain Commonsense-170k and the eight benchmark sets from [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters). Arrange the JSON files as follows, with one test directory per dataset.

```text
ft-training_set/commonsense_170k.json
ft-testing_set/<dataset>/test.json
```

Use the directory names `ARC-Easy`, `ARC-Challenge`, `boolq`, `hellaswag`, `openbookqa`, `piqa`, `social_i_qa` and `winogrande`. Training examples contain `instruction`, `input` and `output`. Evaluation reads `instruction` and `answer`.

The default model is [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B). Authenticate with Hugging Face after obtaining access, or export `BASE_MODEL` with the path to a local copy before running both scripts.

## Train and evaluate

```bash
sh scripts/train-dmlora.sh
sh scripts/test-dmlora.sh
```

The example trains for three epochs with batch size 16 and learning rate 3e-4. It targets the query, key, value, up and down projections. Both scripts use rank 8, alpha 16 and eight subspaces for the checkpoint name. Keep these settings in sync when changing experiments. The subspace count must divide both dimensions of each targeted projection.

Training saves the adapter in `checkpoints/llama3-lora-r8-a16-subspace8/`. Evaluation prints running accuracy and writes one JSON file per dataset under `results/llama3-lora-r8-a16-subspace8/`. Data, base weights and trained adapters are excluded from this source tree.

## Acknowledgments

The training and evaluation code builds on [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters). The bundled [PEFT](https://github.com/huggingface/peft) fork includes modifications for DMLoRA. See its [Apache 2.0 license](peft/LICENSE) and the attribution notices in the source files.
