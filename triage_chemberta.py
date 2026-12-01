from transformers import AutoTokenizer, AutoModel
import torch

CKPT = "DeepChem/ChemBERTa-77M-MLM"
tok = AutoTokenizer.from_pretrained(CKPT)
m   = AutoModel.from_pretrained(CKPT)

print("hidden_size:", m.config.hidden_size)
print("params:", m.num_parameters())

batch = tok(["CCO", "c1ccccc1C(=O)O"], padding=True, return_tensors="pt")
with torch.no_grad():
    out = m(**batch)
print("last_hidden_state:", out.last_hidden_state.shape)
print("CLS vector:", out.last_hidden_state[:, 0, :].shape)
