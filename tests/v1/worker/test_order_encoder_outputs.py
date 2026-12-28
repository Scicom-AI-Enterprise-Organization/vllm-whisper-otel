# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.v1.worker.gpu_model_runner import order_encoder_outputs


def _out(*values: int) -> list[torch.Tensor]:
    return [torch.tensor([v]) for v in values]


def _values(outputs: list[torch.Tensor]) -> list[int]:
    return [int(t) for t in outputs]


def test_reused_slot_puts_outputs_in_slot_order():
    # "b" is scheduled after "a" but takes slot 0, freed by a finished request.
    ordered = order_encoder_outputs(
        _out(10, 20), {"a": [0], "b": [0]}, {"b": 0, "running": 1, "a": 2}
    )
    assert _values(ordered) == [20, 10]


def test_three_requests_rotate():
    ordered = order_encoder_outputs(
        _out(1, 2, 3), {"a": [0], "b": [0], "c": [0]}, {"a": 2, "b": 0, "c": 1}
    )
    assert _values(ordered) == [2, 3, 1]


def test_matching_order_is_unchanged():
    ordered = order_encoder_outputs(
        _out(1, 2), {"a": [0], "b": [0]}, {"a": 0, "b": 1}
    )
    assert _values(ordered) == [1, 2]


def test_several_inputs_per_request_keep_their_order():
    ordered = order_encoder_outputs(
        _out(1, 2, 3), {"a": [0, 1], "b": [0]}, {"a": 1, "b": 0}
    )
    assert _values(ordered) == [3, 1, 2]


def test_count_mismatch_returns_outputs_unchanged():
    ordered = order_encoder_outputs(_out(1), {"a": [0], "b": [0]}, {"a": 1, "b": 0})
    assert _values(ordered) == [1]
