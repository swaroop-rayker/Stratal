# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""EVAL-1.4: the from-scratch cross-attention and the tiny seq2seq model.

Owner units (ADR-0028 rule 41). Needs PyTorch, so it runs in the GPU worker's image
(check.ps1's torch step); in the dev image it is skipped.
"""

import ast
import inspect
import textwrap

import pytest

torch = pytest.importorskip("torch")

from stratal.build.scratch import CrossAttention  # noqa: E402
from stratal.translate.tiny import TinyConfig, TinySeq2Seq  # noqa: E402

pytestmark = [pytest.mark.torch, pytest.mark.xfail(raises=NotImplementedError, strict=True)]

PAD = 0


def test_EVAL_1_4_cross_attention_matches_pytorch() -> None:
    torch.manual_seed(1)
    mine = CrossAttention(16, 4).eval()
    ref = torch.nn.MultiheadAttention(16, 4, batch_first=True).eval()
    ref.load_state_dict(mine.state_dict())
    x, memory = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    padding = torch.zeros(2, 7, dtype=torch.bool)
    padding[1, 4:] = True
    want = ref(x, memory, memory, key_padding_mask=padding, need_weights=False)[0]
    assert torch.allclose(mine(x, memory, padding), want, atol=1e-5)
    plain = ref(x, memory, memory, need_weights=False)[0]
    assert torch.allclose(mine(x, memory), plain, atol=1e-5)


def _model() -> TinySeq2Seq:
    torch.manual_seed(2)
    return TinySeq2Seq(TinyConfig(vocab=30, pad_id=PAD, layers=2, width=32, heads=4)).eval()


def test_EVAL_1_4_tiny_shapes_tied_and_initialised() -> None:
    model = _model()
    source = torch.tensor([[5, 6, 7, 2], [8, 9, 2, PAD]])
    target = torch.tensor([[PAD, 11, 12], [PAD, 13, PAD]])
    logits = model(source, target)
    assert logits.shape == (2, 3, 30) and torch.isfinite(logits).all()
    assert model.embed.weight.std().item() == pytest.approx(32**-0.5, rel=0.25)
    assert model.embed.weight[PAD].abs().sum().item() == 0
    with torch.no_grad():
        model.embed.weight[11] += 1.0
    assert not torch.allclose(model(source, target), logits)  # tied: the output moved too


def test_EVAL_1_4_first_position_is_never_masked() -> None:
    model = _model()
    only_start = torch.full((2, 1), PAD)
    logits = model(torch.tensor([[5, 2], [6, 2]]), only_start)
    assert torch.isfinite(logits).all()
    assert not torch.allclose(logits[0], logits[1])  # it attends to the source


def test_EVAL_1_4_causal_and_padding_invariant() -> None:
    model = _model()
    source = torch.tensor([[5, 6, 7, 2]])
    target = torch.tensor([[PAD, 11, 12, 13]])
    changed = target.clone()
    changed[0, 3] = 20
    a, b = model(source, target), model(source, changed)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6) and not torch.allclose(a[:, 3], b[:, 3])
    padded = torch.tensor([[5, 6, 7, 2, PAD, PAD]])
    assert torch.allclose(model(padded, target), a, atol=1e-5)


def test_EVAL_1_4_forward_uses_no_library_attention() -> None:
    for unit in (CrossAttention.forward, TinySeq2Seq.forward):
        names = {
            node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
            for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(unit))))
        }
        assert not names & {"Transformer", "MultiheadAttention", "scaled_dot_product_attention"}
    _model()(torch.tensor([[5, 2]]), torch.tensor([[PAD]]))  # and it runs


def test_EVAL_1_4_learns_a_copy_task() -> None:
    torch.manual_seed(3)
    model = TinySeq2Seq(TinyConfig(vocab=12, pad_id=PAD, layers=1, width=32, heads=2, dropout=0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    eos = 1
    for _ in range(300):
        source = torch.randint(2, 12, (16, 4))
        source = torch.cat([source, torch.full((16, 1), eos)], dim=1)
        target_in = torch.cat([torch.full((16, 1), PAD), source[:, :-1]], dim=1)
        loss = torch.nn.functional.cross_entropy(
            model(source, target_in).reshape(-1, 12), source.reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    test = torch.tensor([[3, 7, 5, 9, eos]])
    assert model.greedy(test, eos, 8).tolist()[0][:5] == [3, 7, 5, 9, eos]
