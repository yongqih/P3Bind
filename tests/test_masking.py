import copy
import pytest
import torch
from torch import nn
from p3bind.networks import MaskedBatchNorm, masked_stack, build_model
from p3bind.networks import CNNConcatModel
from p3bind.model import PAD_IDX

torch.set_num_threads(4)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
NAMES = ["cnn_concat", "interaction_map", "interaction_map_mj"]


def inputs(width, device):
    x = torch.full((3, width), PAD_IDX, dtype=torch.long, device=device)
    for i, n in enumerate([56, 77, 93]):
        x[i, :n] = torch.arange(n, device=device) % 20
    b = torch.arange(18, device=device).reshape(3, 6) % 20
    return x, b


def prediction(m, x, b):
    v = m(x, b)
    return (v[0] if isinstance(v, tuple) else v).reshape(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_padding_predictions_gradients_and_update(name, device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(42)
    original = build_model(name).to(device)
    states = []
    grads = []
    ys = []
    for width in [94, 110, 150]:
        m = copy.deepcopy(original).train()
        x, b = inputs(width, device)
        optimizer = torch.optim.AdamW(m.parameters(), lr=0.001)
        torch.manual_seed(123)
        torch.cuda.manual_seed_all(123)
        y = prediction(m, x, b)
        ((y - torch.tensor([3.1, 4.0, 5.0], device=device)) ** 2).mean().backward()
        grads.append(
            {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        )
        optimizer.step()
        states.append(copy.deepcopy(m.state_dict()))
        ys.append(y.detach())
    for i in [1, 2]:
        torch.testing.assert_close(ys[0], ys[i], rtol=0, atol=0)
        for k in grads[0]:
            torch.testing.assert_close(grads[0][k], grads[i][k], rtol=0, atol=0)
        for k in states[0]:
            torch.testing.assert_close(states[0][k], states[i][k], rtol=0, atol=0)
    original.eval()
    with torch.no_grad():
        reference = prediction(original, *inputs(94, device))
        for width in [110, 150]:
            torch.testing.assert_close(
                reference, prediction(original, *inputs(width, device)), rtol=0, atol=0
            )
        # Different batch maximum must not affect a short sequence in eval mode.
        x, b = inputs(110, device)
        torch.testing.assert_close(
            reference[:1], prediction(original, x[:1, :56], b[:1]), rtol=2e-5, atol=2e-5
        )


def test_masked_bn_valid_population_and_padding_gradient():
    torch.manual_seed(5)
    x = torch.randn(2, 3, 7, requires_grad=True)
    mask = torch.tensor(
        [[[1, 1, 1, 1, 0, 0, 0]], [[1, 1, 1, 1, 1, 1, 1]]], dtype=torch.bool
    )
    m = MaskedBatchNorm(3)
    ref = nn.BatchNorm1d(3)
    ref.load_state_dict(m.state_dict())
    a = m(x, mask)
    valid = x.movedim(1, -1)[mask[:, 0]]
    b = ref(valid)
    torch.testing.assert_close(a.movedim(1, -1)[mask[:, 0]], b)
    torch.testing.assert_close(m.running_var, ref.running_var)
    a.square().sum().backward()
    assert torch.count_nonzero(x.grad[~mask.expand_as(x)]) == 0


def test_convolutions_without_batch_crop_ignore_padding():
    torch.manual_seed(7)
    s = nn.Sequential(
        nn.Conv1d(2, 3, 3, padding=1),
        nn.ReLU(),
        MaskedBatchNorm(3),
        nn.Conv1d(3, 3, 3, padding=1),
        nn.AdaptiveMaxPool1d(1),
    )
    x = torch.randn(2, 2, 9)
    mask = torch.ones(2, 1, 9, dtype=torch.bool)
    mask[0, 0, 5:] = False
    a = masked_stack(copy.deepcopy(s), x, mask)
    long = torch.cat([x, torch.randn(2, 2, 11) * 100], -1)
    masklong = torch.cat([mask, torch.zeros(2, 1, 11, dtype=torch.bool)], -1)
    b = masked_stack(copy.deepcopy(s), long, masklong)
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)


def test_odd_length_pooling_and_negative_values():
    pool = nn.Sequential(nn.MaxPool2d((2, 1)), nn.AdaptiveMaxPool2d((1, 1)))
    x = torch.tensor([[[[-5.0], [-4.0], [-2.0], [999.0]]]])
    mask = torch.tensor([[[[1], [1], [1], [0]]]], dtype=torch.bool)
    assert masked_stack(pool, x, mask).item() == -2
    assert masked_stack(pool, x[:, :, :3], mask[:, :, :3]).item() == -2


def test_legacy_checkpoint_cannot_silently_load():
    with pytest.raises(RuntimeError, match="padding_aware_version"):
        build_model("cnn_concat").load_state_dict(
            CNNConcatModel().state_dict(), strict=True
        )
