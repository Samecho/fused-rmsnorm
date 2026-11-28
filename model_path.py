from contextlib import contextmanager
from types import MethodType

from fused import fused


def decoder_forward(layer, hidden_states, output_attentions=False, **attention_args):
    attn_input = layer.input_layernorm(hidden_states)
    attention, scores = layer.self_attn(hidden_states=attn_input, output_attentions=output_attentions, **attention_args)
    norm = layer.post_attention_layernorm
    residual, mlp_input = fused(attention, hidden_states, norm.weight, norm.variance_epsilon)
    output = residual + layer.mlp(mlp_input)
    return (output, scores) if output_attentions else (output,)


@contextmanager
def fused_decoder(model):
    layers = model.model.layers
    previous = [layer.forward for layer in layers]
    try:
        for layer in layers:
            layer.forward = MethodType(decoder_forward, layer)
        yield
    finally:
        for layer, forward in zip(layers, previous):
            layer.forward = forward
