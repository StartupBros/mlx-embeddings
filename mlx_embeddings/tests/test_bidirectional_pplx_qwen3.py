import mlx.core as mx
import mlx.utils

from mlx_embeddings.models import bidirectional_pplx_qwen3 as pplx


def _tiny_model():
    model = pplx.Model(
        pplx.ModelArgs(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=64,
            vocab_size=50,
        )
    )
    mx.random.seed(0)
    model.update(
        mlx.utils.tree_map(
            lambda p: mx.random.normal(p.shape) * 0.3, model.parameters()
        )
    )
    return model


def test_text_embeds_apply_the_reference_int8_tanh_quantizer():
    out = _tiny_model()(
        mx.array([[1, 2, 3, 4], [5, 6, 0, 0]]), mx.array([[1, 1, 1, 1], [1, 1, 0, 0]])
    )

    int8 = mx.round(mx.tanh(out.pooler_output) * 127)
    expected = int8 / mx.linalg.norm(int8, axis=-1, keepdims=True)
    unquantized = out.pooler_output / mx.linalg.norm(
        out.pooler_output, axis=-1, keepdims=True
    )

    assert mx.allclose(out.text_embeds, expected, atol=1e-6)
    # Guards the test itself: the inputs must be able to tell the two apart.
    assert not mx.allclose(out.text_embeds, unquantized, atol=1e-3)
