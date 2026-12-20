
from transformers import MimiModel
import inspect

model = MimiModel.from_pretrained("kyutai/mimi")
model.eval()

for name in ["encoder", "decoder"]:
    component = getattr(model, name)

    print(f"\n========== {name.upper()} ==========")

    transformer = component.decoder_transformer if name == "decoder" else component.encoder_transformer

    print("Transformer type:", type(transformer).__name__)
    print("Number of layers:", len(transformer.layers))

    for i, layer in enumerate(transformer.layers):
        attention = layer.self_attn

        print(f"\nLayer {i}")
        print("  Layer type:", type(layer).__name__)
        print("  Attention type:", type(attention).__name__)
        print("  Attention dimensions:")

        for attr in ["embed_dim", "num_heads", "head_dim", "num_key_value_heads"]:
            if hasattr(attention, attr):
                print(f"    {attr}: {getattr(attention, attr)}")

        print("  Forward signature:", inspect.signature(attention.forward))
for name in ["encoder", "decoder"]:
    component = getattr(model, name)
    transformer = (
        component.encoder_transformer
        if name == "encoder"
        else component.decoder_transformer
    )

    print(f"\n===== {name.upper()} =====")

    for i, layer in enumerate(transformer.layers):
        print(f"\nLayer {i}")
        print("Layer norm 1:", layer.input_layernorm)
        print("Layer norm 2:", layer.post_attention_layernorm)
        print("MLP:", layer.mlp)
        print("Attention:", layer.self_attn)