"""Convert weights between .pt, .npz, .safetensors and .gguf."""
import torch

from pretrain.formats import convert, inspect, load_state_dict, save_state_dict

sd = {"layer.weight": torch.randn(256, 256), "layer.bias": torch.zeros(256)}
save_state_dict(sd, "demo.pt")
convert("demo.pt", "demo.safetensors", dtype="bf16")
convert("demo.safetensors", "demo.npz")
convert("demo.npz", "demo.q8_0.gguf", quant="q8_0")
inspect("demo.q8_0.gguf")
back = load_state_dict("demo.q8_0.gguf")
print("max abs error after Q8_0:", (back["layer.weight"].float() - sd["layer.weight"]).abs().max().item())
