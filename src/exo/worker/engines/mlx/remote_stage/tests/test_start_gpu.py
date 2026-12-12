"""The layers a node keeps beside a stage start the GPU as they're built, and compute exactly
what they did."""

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.remote_stage.client import (
    START_GPU_EVERY_LAYERS,
    start_gpu_as_built,
)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16)
        self.block_type = "*"

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.proj(x)


def _run(layers: list[_Block], x: mx.array) -> mx.array:
    for layer in layers:
        x = layer(x)
    return x


def test_every_few_layers_start_the_gpu_and_compute_the_same() -> None:
    mx.random.seed(0)
    layers = [_Block() for _ in range(3 * START_GPU_EVERY_LAYERS)]
    x = mx.random.normal((1, 2, 16))
    expected = _run(layers, x)
    mx.eval(expected)

    start_gpu_as_built(layers)

    starting = [
        position
        for position, layer in enumerate(layers, start=1)
        if type(layer) is not _Block
    ]
    assert starting == [START_GPU_EVERY_LAYERS * n for n in range(1, 4)]
    for layer in layers:
        assert isinstance(layer, _Block)
        assert type(layer).__name__ == "_Block"
        assert layer.block_type == "*"
    assert mx.array_equal(_run(layers, x), expected)


def test_starting_twice_wraps_a_layer_once() -> None:
    layers = [_Block() for _ in range(START_GPU_EVERY_LAYERS)]
    start_gpu_as_built(layers)
    once = type(layers[-1])
    start_gpu_as_built(layers)
    assert type(layers[-1]) is once
    assert type(layers[-1]).__mro__[1] is _Block
