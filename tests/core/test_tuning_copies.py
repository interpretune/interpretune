"""Several fits of one intervention trained together in one pass over a frozen model (#1309, form 2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from interpretune.tuning.interventions import (
    InterventionCfg,
    OpIntervention,
    ZippedFitLoaders,
    attach_configured_interventions,
    attach_intervention,
    bind_rows,
    clip_grad_norm_per_copy,
    intervention_copies,
    per_copy_loss,
    require_copies_exact,
    split_copies,
)

D, T, COPIES, STEPS, MAX_NORM = 4, 3, 3, 7, 0.02
ROWS = (4, 6, 5)  # each fit's row mask selects a different number of rows, so the loaders restart out of step


class _Rows(Dataset):
    def __init__(self, fit: int, n: int) -> None:
        g = torch.Generator().manual_seed(100 + fit)
        self.x = torch.randn(n, T, D, generator=g)
        self.y = torch.randn(n, generator=g)
        self.pos = torch.randint(0, T, (n,), generator=g)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[i], "y": self.y[i], "pos": self.pos[i]}


def _loader(fit: int) -> DataLoader:
    return DataLoader(_Rows(fit, ROWS[fit]), batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(fit))


def _root(copies: int) -> nn.Module:
    torch.manual_seed(0)  # every root holds the same frozen base
    root = nn.Module()
    root.model = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1))
    root.model.requires_grad_(False)
    attach_intervention(root, "steer", OpIntervention("add", D, copies=copies), "model.0")
    return root


def _row_losses(root: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return (root.model(batch["x"]).squeeze(-1).mean(1) - batch["y"]) ** 2


def _cycle(loader: DataLoader):
    while True:
        yield from loader


def _optimizer(params, adamw: bool) -> torch.optim.Optimizer:
    # AdamW with an active clip covers the per-copy clip; plain SGD, whose step scales with the gradient (Adam's barely
    # does), covers the per-copy loss normalization, which a batch-wide mean would get wrong by a factor per copy
    if adamw:
        return torch.optim.AdamW(params, lr=0.05, weight_decay=0.01)
    return torch.optim.SGD(params, lr=0.5, momentum=0.9)


def _separate_fit(fit: int, at_positions: bool, adamw: bool = True) -> torch.Tensor:
    root = _root(1)
    params = list(root.interventions.parameters())
    optimizer = _optimizer(params, adamw)
    batches = _cycle(_loader(fit))
    for _ in range(STEPS):
        batch = next(batches)
        bind_rows(root, row_positions=batch["pos"].tolist() if at_positions else None)
        optimizer.zero_grad()
        _row_losses(root, batch).mean().backward()
        if adamw:
            torch.nn.utils.clip_grad_norm_(params, MAX_NORM)
        optimizer.step()
    return root.interventions.steer.operand().detach()


def _copies_fit(at_positions: bool, adamw: bool = True) -> tuple[nn.Module, list[torch.Tensor]]:
    root = _root(COPIES)
    optimizer = _optimizer(list(root.interventions.parameters()), adamw)
    require_copies_exact(root, [optimizer])
    norms = []
    for batch in ZippedFitLoaders([_loader(fit) for fit in range(COPIES)], steps=STEPS):
        rows = batch["copy_index"].tolist()
        bind_rows(root, row_positions=batch["pos"].tolist() if at_positions else None, row_copies=rows)
        optimizer.zero_grad()
        total, _ = per_copy_loss(_row_losses(root, batch), rows, COPIES)
        total.backward()
        if adamw:
            norms.append(clip_grad_norm_per_copy(root, MAX_NORM))
        optimizer.step()
    return root, norms


@pytest.mark.parametrize("adamw", [True, False], ids=["adamw_clipped", "sgd"])
@pytest.mark.parametrize("at_positions", [False, True], ids=["every_position", "row_positions"])
def test_copies_in_one_pass_equal_separate_fits(at_positions, adamw):
    root, norms = _copies_fit(at_positions, adamw)
    if adamw:
        assert any(bool((n > MAX_NORM).any()) for n in norms), "the per-copy clip must act for this test to cover it"
    trained = root.interventions.steer.operand().detach()
    for fit in range(COPIES):
        torch.testing.assert_close(trained[fit], _separate_fit(fit, at_positions, adamw), atol=1e-6, rtol=1e-5)


def test_split_copies_gives_each_copy_as_a_single_intervention():
    root, _ = _copies_fit(at_positions=False)
    singles = split_copies(root, "steer")
    assert len(singles) == COPIES
    x = torch.randn(2, T, D)
    for copy, single in enumerate(singles):
        assert single.copies == 1
        torch.testing.assert_close(single.operand(), root.interventions.steer.operand()[copy].detach())
        bind_rows(root, row_copies=[copy, copy])
        torch.testing.assert_close(single(x), root.interventions.steer(x))
    with pytest.raises(KeyError, match="No intervention named 'absent'"):
        split_copies(root, "absent")


def test_a_forward_without_row_copies_is_refused():
    root = _root(COPIES)
    with pytest.raises(ValueError, match="needs `row_copies`"):
        root.model(torch.randn(2, T, D))
    bind_rows(root, row_copies=[0])
    with pytest.raises(ValueError, match="row_copies has 1 entries but the batch has 2 rows"):
        root.model(torch.randn(2, T, D))
    bind_rows(root, row_copies=[0, COPIES])
    with pytest.raises(ValueError, match=r"copy indices in \[0, 3\)"):
        root.model(torch.randn(2, T, D))


def test_bind_rows_refuses_copies_without_a_copies_intervention():
    with pytest.raises(ValueError, match="no attached intervention trains more than one copy"):
        bind_rows(_root(1), row_copies=[0, 1])


def test_per_copy_loss_is_each_copys_mean_and_refuses_a_missing_copy():
    losses = torch.tensor([1.0, 3.0, 10.0, 4.0])
    total, per_copy = per_copy_loss(losses, [0, 0, 1, 2], 3)
    torch.testing.assert_close(per_copy, torch.tensor([2.0, 10.0, 4.0]))
    torch.testing.assert_close(total, torch.tensor(16.0))
    _, weighted = per_copy_loss(losses, [0, 0, 1, 2], 3, row_weights=torch.tensor([1.0, 3.0, 1.0, 1.0]))
    torch.testing.assert_close(weighted[0], torch.tensor(2.5))
    with pytest.raises(ValueError, match=r"copies \[2\] have no row in this batch"):
        per_copy_loss(losses, [0, 0, 1, 1], 3)
    with pytest.raises(ValueError, match="one loss per row"):
        per_copy_loss(losses.reshape(2, 2), [0, 1], 3)


def test_a_thawed_shared_tensor_is_refused_by_name():
    root = _root(COPIES)
    root.model[2].weight.requires_grad_(True)
    with pytest.raises(ValueError, match=r"model\.2\.weight would also train, shared by every copy"):
        require_copies_exact(root)
    root.model[2].weight.requires_grad_(False)
    attach_intervention(root, "shared", OpIntervention("add", D), "model.2")
    with pytest.raises(ValueError, match=r"interventions\.shared\.operand\.value would also train"):
        require_copies_exact(root)


def test_a_non_elementwise_optimizer_is_refused_by_name():
    root = _root(COPIES)
    params = list(root.interventions.parameters())
    require_copies_exact(root, [torch.optim.Adam(params)])
    with pytest.raises(ValueError, match="torch.optim.lbfgs.LBFGS is not an optimizer whose update is known"):
        require_copies_exact(root, [torch.optim.LBFGS(params)])

    class Renamed(torch.optim.SGD):  # an elementwise name outside torch.optim is not vouched for
        __module__ = "elsewhere"

    Renamed.__name__ = "SGD"
    with pytest.raises(ValueError, match="elsewhere.SGD is not an optimizer"):
        require_copies_exact(root, [Renamed(params, lr=0.1)])


def test_no_copies_attached_checks_nothing():
    root = _root(1)
    root.model.requires_grad_(True)
    require_copies_exact(root, [torch.optim.LBFGS(root.parameters())])
    assert intervention_copies(root) == 1


def test_disagreeing_copy_counts_are_refused():
    root = _root(COPIES)
    attach_intervention(root, "other", OpIntervention("add", D, copies=2), "model.2")
    with pytest.raises(ValueError, match="different numbers of copies"):
        intervention_copies(root)


def test_configured_copies_allocate_a_copy_axis_at_the_identity():
    root = _root(1)
    (attached,) = attach_configured_interventions(
        root, [InterventionCfg(name="cfg", site="model.2", op="scale", shape=1, copies=2)]
    )
    assert attached.copies == 2 and attached.operand().shape == (2, 1)
    torch.testing.assert_close(attached.operand(), torch.ones(2, 1))


def test_zipped_loaders_stack_rows_and_restart_each_fit_on_its_own():
    zipped = ZippedFitLoaders([_loader(0), _loader(1)])
    assert len(zipped) == 3  # the longer fit's batches per epoch
    first = [next(iter(_loader(0)))["y"] for _ in range(1)]
    batches = list(zipped)
    torch.testing.assert_close(batches[0]["y"][:2], first[0])
    assert batches[0]["copy_index"].tolist() == [0, 0, 1, 1]
    alone = list(_cycle_n(_loader(0), 6))
    stacked = batches + list(zipped)  # a second epoch continues each fit's stream where it stopped
    for step, batch in enumerate(stacked):
        torch.testing.assert_close(batch["y"][batch["copy_index"] == 0], alone[step]["y"])


def _cycle_n(loader: DataLoader, n: int):
    batches = _cycle(loader)
    for _ in range(n):
        yield next(batches)


def test_zipped_loaders_refuse_rows_that_do_not_stack():
    short = [{"x": torch.zeros(2, 3)}]
    long = [{"x": torch.zeros(2, 5)}]
    with pytest.raises(ValueError, match="pad every fit's sequences to one fixed length"):
        list(ZippedFitLoaders([short, long]))
    with pytest.raises(ValueError, match="already carry 'copy_index'"):
        list(ZippedFitLoaders([[{"copy_index": torch.zeros(1)}], [{"copy_index": torch.zeros(1)}]]))
    with pytest.raises(ValueError, match="at least two loaders"):
        ZippedFitLoaders([short])
    with pytest.raises(ValueError, match="the loader of copy 1 yields no batch"):
        list(ZippedFitLoaders([short, []]))


def test_fts_core_callback_refuses_a_shared_tensor_at_install():
    from interpretune.tuning.core_loop import FTSCoreCallback

    root = _root(COPIES)
    root.model[0].bias.requires_grad_(True)
    callback = FTSCoreCallback()
    callback.tuning_scheduler = SimpleNamespace(optimizer=torch.optim.AdamW(root.interventions.parameters()))
    with pytest.raises(ValueError, match=r"model\.0\.bias would also train"):
        callback._install(SimpleNamespace(module=root, dist_run=None))


def test_lightning_refuses_a_trainer_clip_and_checks_the_optimizers():
    pytest.importorskip("lightning")
    from interpretune.adapters.lightning import LightningAdapter
    from interpretune.utils import MisconfigurationException

    root = _root(COPIES)
    root.trainer = SimpleNamespace(gradient_clip_val=1.0, optimizers=[])
    with pytest.raises(MisconfigurationException, match=r"gradient_clip_val=1\.0\) clips every copy"):
        LightningAdapter._require_copies_exact(root)
    root.trainer = SimpleNamespace(gradient_clip_val=None, optimizers=[torch.optim.LBFGS(root.parameters())])
    with pytest.raises(ValueError, match="LBFGS is not an optimizer"):
        LightningAdapter._require_copies_exact(root)
    root.trainer.optimizers = [torch.optim.AdamW(root.interventions.parameters())]
    LightningAdapter._require_copies_exact(root)
