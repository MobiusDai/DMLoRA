"""Exercise the adapter on a tiny random Llama model without downloading weights."""

import copy
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "peft" / "src"))
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM


def test_dmlora():
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = LlamaForCausalLM(config).eval()
    original = copy.deepcopy(base)
    tokens = torch.tensor([[1, 7, 8, 9]])
    adapter = LoraConfig(
        r=4,
        lora_head=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, adapter)
    model.eval()
    baseline = original(tokens).logits
    torch.testing.assert_close(model(tokens).logits, baseline)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        loss = model(tokens, labels=tokens).loss
        assert torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.requires_grad == ("lora_" in name)
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all()
        optimizer.step()
    model.eval()
    trained = model(tokens).logits
    assert not torch.allclose(trained, baseline)
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        restored = PeftModel.from_pretrained(original, directory)
        restored.eval()
        torch.testing.assert_close(restored(tokens).logits, trained)
        output = restored.generate(input_ids=tokens, max_new_tokens=1, pad_token_id=0)
        assert output.shape == (1, tokens.shape[1] + 1)


if __name__ == "__main__":
    test_dmlora()
    print("DMLoRA smoke test passed.")
