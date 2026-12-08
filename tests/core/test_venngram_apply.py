"""Applying a treatment through native interventions (#887): unit doses scattered per layer, refused when
unmapped."""

import pytest
import torch

pytest.importorskip("venngram", reason="the venngram extra is not installed")

from interpretune.testing.venngram_books import treatment_book
from interpretune.analysis.backends.capabilities import PositionScope
from interpretune.analysis.backends.interventions import apply_intervention
from interpretune.analysis.venngram import load_treatment, treatment_interventions
from interpretune.utils import MisconfigurationException

TREATMENT = {
    "schema_version": 2,
    "name": "dose-the-units",
    "model": {"id": "m", "revision": "r1"},
    "book": {
        "schema_version": 14,
        "name": "units",
        "portability": "checkpoint",
        "applies_to": {"models": [{"id": "m", "revision": "r1"}]},
        "sets": {"chess": {"point": "mlp.out.hook_in", "layers": [2, 15], "units": {2: [7], 15: [4041]}}},
    },
    "stages": [
        {
            "site": "mlp.out.hook_in",
            "tokens": "last",
            "ops": [{"op": "add", "target": {"set": "chess"}, "value": {"doses": {2: {7: 0.5}, 15: {4041: -1.25}}}}],
        }
    ],
}


def _treatment(doc=TREATMENT):
    return load_treatment(treatment_book(doc)).treatment


def test_unit_doses_scatter_per_layer_and_apply_through_the_native_path():
    payload = treatment_interventions(_treatment(), site_widths={"mlp.out.hook_in": 8192})
    assert sorted(payload) == ["blocks.15.mlp.out.hook_in", "blocks.2.mlp.out.hook_in"]
    (spec,) = payload["blocks.15.mlp.out.hook_in"]
    assert spec.op == "add" and spec.position_scope is PositionScope.LAST_TOKEN
    assert spec.intervention_tensor.shape == (8192,) and spec.intervention_tensor[4041] == -1.25
    assert torch.count_nonzero(spec.intervention_tensor) == 1

    value = torch.zeros(1, 3, 8192)
    out = apply_intervention(value, spec, last_pos=2)
    assert out[0, 2, 4041] == -1.25 and out[0, 0, 4041] == 0.0  # last token only


def test_a_unit_outside_the_supplied_width_and_a_missing_width_refuse_by_name():
    with pytest.raises(MisconfigurationException, match="unit 4041 at layer 15 is outside the site width 1024"):
        treatment_interventions(_treatment(), site_widths={"mlp.out.hook_in": 1024})
    with pytest.raises(MisconfigurationException, match="no width was supplied for this site"):
        treatment_interventions(_treatment(), site_widths={})


def test_a_stage_bound_to_one_pass_is_refused_rather_than_applied_at_every_pass():
    bound = {**TREATMENT, "stages": [{**TREATMENT["stages"][0], "visit": {"layers": [2, 15], "passes": 2}}]}
    with pytest.raises(MisconfigurationException, match=r"pass 2 of layers \[2, 15\] alone .*writes at every pass"):
        treatment_interventions(_treatment(bound), site_widths={"mlp.out.hook_in": 8192})


def test_a_unit_replace_changes_only_the_named_units_and_positions():
    doc = {
        **TREATMENT,
        "stages": [
            {
                **TREATMENT["stages"][0],
                "ops": [{"op": "replace", "target": {"set": "chess"}, "value": {"dose": 2.0}}],
            }
        ],
    }
    payload = treatment_interventions(_treatment(doc), site_widths={"mlp.out.hook_in": 8192})
    (spec,) = payload["blocks.2.mlp.out.hook_in"]
    value = torch.arange(2 * 3 * 8192, dtype=torch.float32).reshape(2, 3, 8192)
    expected = value.clone()
    expected[:, 1, 7] = 2.0
    actual = apply_intervention(value.clone(), spec, last_pos=1)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, value)


BASIS = "jlens_folded"


def _activation_treatment(ops, operands, site="blocks.3.hook_resid_post", tokens="all"):
    return _treatment(
        {
            **TREATMENT,
            "operands": {name: {**operand, "basis": BASIS} for name, operand in operands.items()},
            "stages": [{"site": site, "tokens": tokens, "ops": ops}],
        }
    )


def _apply(payload, value, pattern="blocks.3.hook_resid_post"):
    for spec in payload[pattern]:
        value = apply_intervention(value, spec, last_pos=value.shape[1] - 1)
    return value


def test_a_unit_scale_multiplies_the_named_units_and_keeps_the_rest():
    doc = {
        **TREATMENT,
        "stages": [
            {**TREATMENT["stages"][0], "ops": [{"op": "scale", "target": {"set": "chess"}, "value": {"dose": 3.0}}]}
        ],
    }
    payload = treatment_interventions(_treatment(doc), site_widths={"mlp.out.hook_in": 8192})
    (spec,) = payload["blocks.2.mlp.out.hook_in"]
    assert spec.op == "scale" and spec.intervention_tensor[7] == 3.0
    assert torch.count_nonzero(spec.intervention_tensor - 1.0) == 1  # ones everywhere else
    value = torch.ones(1, 3, 8192)
    out = apply_intervention(value, spec, last_pos=2)
    assert out[0, 2, 7] == 3.0 and out[0, 2, 8] == 1.0 and out[0, 0, 7] == 1.0


def test_each_operand_op_maps_onto_its_native_mode_in_treatment_order():
    operands = {
        "v": {"values": [1.0, 0.0, 0.0, 0.0], "shape": [4]},
        "pair": {"values": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], "shape": [2, 4]},
        "span": {"values": [1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0], "shape": [2, 4]},
    }
    ops = [
        {"op": "add", "operand": "v", "value": {"dose": 0.5}},
        {"op": "replace", "operand": "v", "value": {"dose": 2.0}},
        {"op": "scale", "value": {"dose": 3.0}},
        {"op": "project", "operand": "v"},
        {"op": "reject", "operand": "span", "params": {"fraction": 0.25}},
        {"op": "patch", "operand": "pair"},
        {"op": "clamp", "operand": "v", "params": {"min": -1.0, "max": 1.0}},
    ]
    specs = treatment_interventions(_activation_treatment(ops, operands), site_widths={})["blocks.3.hook_resid_post"]
    assert [s.op for s in specs] == [
        "add",
        "replace",
        "scale",
        "project",
        "reject",
        "patch",
        "clamp",
    ]
    add, replace, scale, _, reject, patch, clamp = specs
    assert add.scale_factor == 0.5 and torch.equal(add.intervention_tensor, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(replace.intervention_tensor, torch.tensor([2.0, 0.0, 0.0, 0.0]))  # replace ignores scale_factor
    assert scale.intervention_tensor.item() == 3.0
    assert reject.scale_factor == 0.25 and reject.intervention_tensor.shape == (2, 4)
    assert patch.intervention_tensor.shape == (2, 4)
    assert (clamp.clamp_min, clamp.clamp_max) == (-1.0, 1.0)
    assert all(s.position_scope is PositionScope.ALL_POSITIONS for s in specs)


def test_a_full_reject_through_the_native_path_empties_the_span():
    operands = {"v": {"values": [0.6, 0.8, 0.0, 0.0], "shape": [4]}}
    payload = treatment_interventions(
        _activation_treatment([{"op": "reject", "operand": "v"}], operands, tokens="last"), site_widths={}
    )
    value = torch.tensor([[[5.0, -3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]]])
    out = _apply(payload, value.clone())
    assert torch.allclose(out[0, 1] @ torch.tensor([0.6, 0.8, 0.0, 0.0]), torch.tensor(0.0), atol=1e-6)
    assert torch.equal(out[0, 0], value[0, 0])  # last token only
    assert torch.equal(out[0, 1, 2:], value[0, 1, 2:])  # the orthogonal complement is untouched


def test_a_sidecar_operand_loads_relative_to_the_treatment(tmp_path):
    import yaml
    from venngram.operands import write_operands

    sha = write_operands(tmp_path / "dirs.safetensors", {"concept": ([0.0, 2.0, 0.0, 0.0], [4])})
    doc = {
        **TREATMENT,
        "operands": {
            "concept": {"file": "dirs.safetensors", "key": "concept", "sha256": sha, "shape": [4], "basis": BASIS}
        },
        "stages": [{"site": "blocks.1.hook_resid_post", "tokens": "all", "ops": [{"op": "add", "operand": "concept"}]}],
    }
    (tmp_path / "treatment.yaml").write_text(yaml.safe_dump(treatment_book(doc)), encoding="utf-8")
    payload = treatment_interventions(load_treatment(tmp_path / "treatment.yaml").treatment, site_widths={})
    (spec,) = payload["blocks.1.hook_resid_post"]
    assert torch.equal(spec.intervention_tensor, torch.tensor([0.0, 2.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    "ops, operands, site, widths, match",
    [
        (
            [{"op": "reject", "operand": "v"}],
            {"v": {"values": [1.0, 0.0], "shape": [2]}},
            "hook_resid_post",
            {},
            "names no layer",
        ),
        (
            [{"op": "project", "operand": "s"}],
            {"s": {"values": [1.0, 0.0, 0.0, 1.0], "shape": [2, 2]}},
            "blocks.0.hook_resid_post",
            {},
            "projecting onto a subspace has no native translation",
        ),
        (
            [{"op": "project", "operand": "v", "params": {"fraction": 0.5}}],
            {"v": {"values": [1.0, 0.0], "shape": [2]}},
            "blocks.0.hook_resid_post",
            {},
            "fraction below 1 has no native translation",
        ),
        (
            [{"op": "add", "operand": "v"}],
            {"v": {"values": [1.0, 0.0], "shape": [2]}},
            "blocks.0.hook_resid_post",
            {"hook_resid_post": 768},
            "operand `v` has width 2 but the site width is 768",
        ),
    ],
)
def test_untranslatable_activation_ops_refuse_by_name(ops, operands, site, widths, match):
    with pytest.raises(MisconfigurationException, match=match):
        treatment_interventions(_activation_treatment(ops, operands, site=site), site_widths=widths)


#: The logit a gradient treatment's stages take their gradients of: venngram requires a stage acting on ``of: grad``
#: targets to state that readout.
ANSWER = {"answer": {"point": "unembed.hook_out", "units": [7]}}
ANSWER_READOUT = {"terms": [{"reduce": "sum", "set": "answer", "tokens": "last"}]}

GRADIENT_TREATMENT = {
    **TREATMENT,
    "book": {
        **TREATMENT["book"],
        "schema_version": 14,
        "sets": {"grads": {"point": "mlp.out.hook_in", "layers": [2], "units": [7], "of": "grad"}, **ANSWER},
    },
    "readout": ANSWER_READOUT,
    "stages": [
        {
            "site": "mlp.out.hook_in",
            "tokens": "all",
            "ops": [{"op": "scale", "target": {"set": "grads"}, "value": {"dose": 0.0}}],
        }
    ],
}


def test_an_op_on_a_gradient_is_refused_rather_than_applied_to_the_activation_value():
    """#938: a target set addressing `of: grad` names the gradient through those units; the forward surface writes
    values, so translating the op would scale the activation instead."""
    from interpretune.analysis.backends.capabilities import InterventionSupport
    from interpretune.analysis.venngram import check_treatment, venngram_support

    treatment = _treatment(GRADIENT_TREATMENT)
    with pytest.raises(MisconfigurationException, match="addresses the gradient"):
        treatment_interventions(treatment, site_widths={"mlp.out.hook_in": 8192})
    record = InterventionSupport(position_scopes={PositionScope.ALL_POSITIONS}, ops={"scale"})
    support = venngram_support(record)
    assert support.of == frozenset({"value"})  # the record's flows are carried into the declaration
    refusals = check_treatment(treatment, support)
    assert any("does not act on" in r for r in refusals) and any("addresses the gradient" in r for r in refusals)
    # declaring `grad` (as both model backends do) passes venngram's check; translating for values still refuses
    both = InterventionSupport(position_scopes={PositionScope.ALL_POSITIONS}, ops={"scale"}, of={"value", "grad"})
    assert venngram_support(both).of == frozenset({"value", "grad"})
    assert [r for r in check_treatment(treatment, venngram_support(both)) if "addresses the gradient" in r]
    assert check_treatment(treatment, venngram_support(both), flow="grad") == []


def test_an_op_on_a_gradient_translates_for_the_backward_surface():
    """#970: with `flow="grad"` the same unit op becomes the spec it would be on values, for
    `bwd_w_intervention`."""
    payload = treatment_interventions(_treatment(GRADIENT_TREATMENT), site_widths={"mlp.out.hook_in": 16}, flow="grad")
    (spec,) = payload["blocks.2.mlp.out.hook_in"]
    assert spec.op == "scale" and spec.position_scope is PositionScope.ALL_POSITIONS
    assert spec.intervention_tensor[7] == 0.0 and int((spec.intervention_tensor == 1.0).sum()) == 15


def test_a_value_op_is_refused_by_the_backward_translation_and_an_unknown_flow_by_name():
    with pytest.raises(MisconfigurationException, match="acts on the activation value, and this translation is for"):
        treatment_interventions(_treatment(), site_widths={"mlp.out.hook_in": 8192}, flow="grad")
    with pytest.raises(MisconfigurationException, match="flow 'gradient' is not a flow"):
        treatment_interventions(_treatment(), site_widths={"mlp.out.hook_in": 8192}, flow="gradient")


def _composed_treatment(target, value):
    """A treatment whose op targets ``target``, a composition of the book's unit sets at one site (#905,
    venngram#80)."""
    point = {"point": "mlp.out.hook_in", "layers": [12]}
    sets = {
        "a": {**point, "units": {12: [1, 2, 3]}},
        "b": {**point, "units": {12: [3, 4]}},
        "both": "@a & @b",
        "rest": "@a - @b",
    }
    doc = {
        **TREATMENT,
        "book": {**TREATMENT["book"], "sets": sets},
        "stages": [{**TREATMENT["stages"][0], "ops": [{"op": "add", "target": {"set": target}, "value": value}]}],
    }
    return _treatment(doc)


def test_a_composed_unit_target_applies_through_the_native_path():
    """An intersection dosed once doses exactly its one member; it was refused as a feature target before."""
    payload = treatment_interventions(_composed_treatment("both", {"dose": 0.5}), site_widths={"mlp.out.hook_in": 16})
    (spec,) = payload["blocks.12.mlp.out.hook_in"]
    assert spec.op == "add" and spec.intervention_tensor[3] == 0.5
    assert torch.count_nonzero(spec.intervention_tensor) == 1


def test_a_doses_table_on_a_composed_target_doses_only_its_members():
    """``@a - @b`` is units 1 and 2: a table entry for unit 4 (in ``b``) is not a member, so nothing doses it."""
    treatment = _composed_treatment("rest", {"doses": {12: {1: 0.5, 2: -0.25, 4: 9.0}}})
    (spec,) = treatment_interventions(treatment, site_widths={"mlp.out.hook_in": 16})["blocks.12.mlp.out.hook_in"]
    assert spec.intervention_tensor[1] == 0.5 and spec.intervention_tensor[2] == -0.25
    assert spec.intervention_tensor[4] == 0.0 and torch.count_nonzero(spec.intervention_tensor) == 2


def test_a_table_value_on_a_composed_target_reads_its_column_for_every_member():
    """``@a - @b`` is units 1 and 2: each takes its own value from the column, and a row for unit 4 (in ``b``) is not a
    member, so nothing doses it. It was refused before venngram listed a composition's members (venngram#131)."""
    value = {"from": {"table": "scores", "column": "score"}}
    tables = {"scores": {"score": {(12, 1): 0.5, (12, 2): -0.25, (12, 4): 9.0}}}
    payload = treatment_interventions(
        _composed_treatment("rest", value), site_widths={"mlp.out.hook_in": 16}, tables=tables
    )
    (spec,) = payload["blocks.12.mlp.out.hook_in"]
    assert spec.intervention_tensor[1] == 0.5 and spec.intervention_tensor[2] == -0.25
    assert spec.intervention_tensor[4] == 0.0 and torch.count_nonzero(spec.intervention_tensor) == 2


def test_a_table_value_on_a_composed_target_lists_the_members_its_column_misses():
    """A composed target's member the column has no row for is refused rather than dropped, as for a single set."""
    value = {"from": {"table": "scores", "column": "score"}}
    tables = {"scores": {"score": {(12, 1): 0.5}}}
    with pytest.raises(MisconfigurationException, match=r"no value for \(layer, unit\) \[\(12, 2\)\]"):
        treatment_interventions(_composed_treatment("rest", value), site_widths={"mlp.out.hook_in": 16}, tables=tables)


def _book_with_tables(value, *, tables=True, sets=None, site="mlp.out.hook_in"):
    """A schema 13 book whose treatment reads ``value`` and whose ``tables`` section carries ``finding`` (#905)."""
    model = {"id": "m", "revision": "r1"}
    finding = {
        "model": model,
        "source": {"name": "finder", "commit": "0f3a9c1", "license": "MIT"},
        "columns": {"dose": {"description": "signed steering dose"}, "score": {"description": "a finder score"}},
        "rows": [{"layer": 12, "unit": u, "dose": d, "score": -d} for u, d in ((1, 1.5), (2, -0.5), (4, 9.0))],
    }
    book = {
        "schema_version": 14,
        "name": "book-tables",
        "portability": "checkpoint",
        "applies_to": {"models": [model]},
        "sets": sets or {"a": {"point": "mlp.out.hook_in", "units": {12: [1, 2]}}},
        "treatments": {
            "steer": {
                "model": model,
                "stages": [{"site": site, "ops": [{"op": "add", "target": {"set": "a"}, "value": value}]}],
            }
        },
    }
    if tables:
        book["tables"] = {"finding": finding}
    return load_treatment(book).treatment


def test_a_table_value_reads_the_books_own_table_when_the_caller_supplies_none():
    """The book names the table its treatment reads, so the caller passes no ``tables`` at all (#905)."""
    treatment = _book_with_tables({"from": {"table": "finding", "column": "dose"}})
    (spec,) = treatment_interventions(treatment, site_widths={"mlp.out.hook_in": 16})["blocks.12.mlp.out.hook_in"]
    assert spec.intervention_tensor[1] == 1.5 and spec.intervention_tensor[2] == -0.5
    assert spec.intervention_tensor[4] == 0.0 and torch.count_nonzero(spec.intervention_tensor) == 2


def test_a_book_tables_transform_reads_a_second_column_of_the_same_table():
    """``sign_of`` reads its column from the book's table as the value does."""
    value = {"from": {"table": "finding", "column": "dose"}, "transform": [{"sign_of": {"column": "score"}}]}
    (spec,) = treatment_interventions(_book_with_tables(value), site_widths={"mlp.out.hook_in": 16})[
        "blocks.12.mlp.out.hook_in"
    ]
    assert spec.intervention_tensor[1] == -1.5 and spec.intervention_tensor[2] == 0.5


def test_a_caller_table_replaces_the_books_table_of_that_name():
    treatment = _book_with_tables({"from": {"table": "finding", "column": "dose"}})
    tables = {"finding": {"dose": {(12, 1): 3.0, (12, 2): 4.0}}}
    (spec,) = treatment_interventions(treatment, site_widths={"mlp.out.hook_in": 16}, tables=tables)[
        "blocks.12.mlp.out.hook_in"
    ]
    assert spec.intervention_tensor[1] == 3.0 and spec.intervention_tensor[2] == 4.0


def test_a_table_neither_the_book_nor_the_caller_supplies_is_refused_by_name():
    treatment = _book_with_tables({"from": {"table": "finding", "column": "dose"}}, tables=False)
    with pytest.raises(MisconfigurationException, match="reads table `finding`, which neither the book"):
        treatment_interventions(treatment, site_widths={"mlp.out.hook_in": 16})


def test_a_feature_target_reads_the_books_table_as_a_unit_target_does():
    """A feature set's members are ``(layer, feature)`` pairs, and the book's table is read for them the same
    way."""
    from interpretune.analysis.venngram.values import member_values

    sets = {"a": {"features": "1,2", "layers": [12]}}
    treatment = _book_with_tables({"from": {"table": "finding", "column": "dose"}}, sets=sets, site="hook_resid_post")
    assert member_values(treatment, treatment.stages[0].ops[0]) == {(12, 1): 1.5, (12, 2): -0.5}


def test_a_composed_gradient_target_is_refused_like_a_single_one():
    """A composition of ``of: grad`` unit sets addresses the gradient as each of its terms does (#938, #999)."""
    point = {"point": "mlp.out.hook_in", "layers": [12], "of": "grad"}
    sets = {
        "a": {**point, "units": {12: [1, 2, 3]}},
        "b": {**point, "units": {12: [3, 4]}},
        "both": "@a & @b",
        **ANSWER,
    }
    doc = {
        **TREATMENT,
        "book": {**TREATMENT["book"], "sets": sets},
        "readout": ANSWER_READOUT,
        "stages": [
            {**TREATMENT["stages"][0], "ops": [{"op": "add", "target": {"set": "both"}, "value": {"dose": 0.5}}]}
        ],
    }
    with pytest.raises(MisconfigurationException, match="addresses the gradient"):
        treatment_interventions(_treatment(doc), site_widths={"mlp.out.hook_in": 16})


def test_position_scoped_treatment_repeats_its_operand_without_touching_other_positions():
    doc = {**TREATMENT, "stages": [{**TREATMENT["stages"][0], "tokens": {"positions": [2, 0]}}]}
    payload = treatment_interventions(_treatment(doc), site_widths={"mlp.out.hook_in": 8192})
    (spec,) = payload["blocks.2.mlp.out.hook_in"]
    assert spec.positions == (2, 0)
    result = apply_intervention(torch.zeros(1, 4, 8192), spec, last_pos=3)
    assert result[0, 2, 7] == result[0, 0, 7] == 0.5
    assert torch.count_nonzero(result) == 2


class TestALowRankAffineTreatment:
    """A treatment naming ``low_rank_affine`` reads its ``low_rank_map`` operand into a ``LowRankMap`` (#1356)."""

    SITE = "blocks.3.hook_resid_post"
    D, R = 6, 3

    @staticmethod
    def _parts(lrm) -> dict:
        return {part: {"values": t.flatten().tolist(), "shape": list(t.shape)} for part, t in lrm.parts().items()}

    def _map(self, seed: int = 0, normalized: bool = True):
        from interpretune.analysis.backends.interventions import LowRankMap

        g = torch.Generator().manual_seed(seed)
        parts = {"down": torch.randn(self.D, self.R, generator=g), "up": torch.randn(self.R, self.D, generator=g)}
        parts["bias"] = torch.randn(self.D, generator=g)
        if normalized:
            parts["mean"] = torch.randn(self.D, generator=g)
            parts["scale"] = 0.5 + torch.rand(self.D, generator=g)
        return LowRankMap(**parts)

    def _treatment(self, parts: dict, tokens="all"):
        ops = [{"op": "low_rank_affine", "operand": "edit"}]
        return _activation_treatment(ops, {"edit": {"low_rank_map": parts}}, site=self.SITE, tokens=tokens)

    def _evaluate(self, case, *, drop_bias: bool = False) -> dict:
        """A venngram op case evaluated through a treatment carrying its parts inline, in float64 for the
        vectors."""
        from interpretune.analysis.backends.interventions import apply_op

        inputs = case.inputs
        d, r = (int(size) for size in inputs["shape"])
        shapes = {"down": [d, r], "up": [r, d], "bias": [d], "mean": [d], "scale": [d]}
        parts = {
            name: {"values": list(inputs[name]), "shape": shape}
            for name, shape in shapes.items()
            if name in inputs and not (drop_bias and name == "bias")
        }
        (spec,) = treatment_interventions(self._treatment(parts), site_widths={})[self.SITE]
        x = torch.tensor(inputs["x"], dtype=torch.float64).reshape(1, d).requires_grad_()
        y = apply_op(x, spec)
        out = {"value": y.detach().reshape(-1).tolist()}
        if "g" in inputs:
            (grad_x,) = torch.autograd.grad(y, x, torch.tensor(inputs["g"], dtype=torch.float64).reshape(1, d))
            out["grad_x"] = grad_x.reshape(-1).tolist()
        return out

    def test_venngrams_vectors_pass_through_the_treatment_path(self):
        from venngram.ops import check_ops, op_cases

        assert len(op_cases("low_rank_affine")) == 5
        assert check_ops(self._evaluate, op="low_rank_affine") == []

    def test_the_vectors_fail_a_treatment_that_loses_its_bias(self):
        """Positive control: the check above can fail, so its empty list is agreement, not a check that never ran."""
        from functools import partial

        from venngram.ops import check_ops, op_cases

        failures = check_ops(partial(self._evaluate, drop_bias=True), op="low_rank_affine")
        with_bias = {case.name for case in op_cases("low_rank_affine") if "bias" in case.inputs}
        assert with_bias and {failure.split(":")[0] for failure in failures} == with_bias

    @pytest.mark.parametrize("tokens, scope", [("all", "all_positions"), ("last", "last_token")])
    def test_it_applies_as_the_equivalent_spec(self, tokens, scope):
        from interpretune.analysis.backends.interventions import InterventionSpec

        lrm = self._map()
        payload = treatment_interventions(
            self._treatment(self._parts(lrm), tokens=tokens), site_widths={"hook_resid_post": self.D}
        )
        (spec,) = payload[self.SITE]
        assert spec.op == "low_rank_affine" and spec.position_scope == scope and spec.scale_factor == 1.0
        assert set(spec.intervention_tensor.parts()) == {"down", "up", "bias", "mean", "scale"}
        direct = InterventionSpec(lrm, op="low_rank_affine", position_scope=scope)
        value = torch.randn(2, 4, self.D, generator=torch.Generator().manual_seed(3))
        expected = apply_intervention(value.clone(), direct, last_pos=3)
        assert not torch.equal(expected, value)
        assert torch.equal(apply_intervention(value.clone(), spec, last_pos=3), expected)

    def test_optional_parts_stay_absent(self):
        lrm = self._map(normalized=False)
        (spec,) = treatment_interventions(self._treatment(self._parts(lrm)), site_widths={})[self.SITE]
        assert set(spec.intervention_tensor.parts()) == {"down", "up", "bias"}

    def _sidecar_treatment(self, tmp_path, tensors: dict, declared: dict | None = None):
        import yaml
        from venngram.operands import write_operands

        sha = write_operands(
            tmp_path / "edit.safetensors", {k: (t.flatten().tolist(), list(t.shape)) for k, t in tensors.items()}
        )
        parts = {
            part: {
                "file": "edit.safetensors",
                "key": part,
                "sha256": sha,
                "shape": (declared or {}).get(part, list(t.shape)),
            }
            for part, t in tensors.items()
        }
        doc = {
            **TREATMENT,
            "operands": {"edit": {"basis": BASIS, "low_rank_map": parts}},
            "stages": [{"site": self.SITE, "tokens": "all", "ops": [{"op": "low_rank_affine", "operand": "edit"}]}],
        }
        (tmp_path / "book.yaml").write_text(yaml.safe_dump(treatment_book(doc)), encoding="utf-8")
        return load_treatment(tmp_path / "book.yaml").treatment

    def test_a_sidecar_map_loads_relative_to_the_treatment(self, tmp_path):
        from interpretune.analysis.backends.interventions import InterventionSpec

        lrm = self._map()
        (spec,) = treatment_interventions(self._sidecar_treatment(tmp_path, lrm.parts()), site_widths={})[self.SITE]
        value = torch.randn(2, 4, self.D, generator=torch.Generator().manual_seed(5))
        direct = InterventionSpec(lrm, op="low_rank_affine", position_scope="all_positions")
        assert torch.equal(
            apply_intervention(value.clone(), spec, last_pos=3), apply_intervention(value.clone(), direct, last_pos=3)
        )

    def test_a_map_of_another_width_than_the_site_is_refused_by_name(self):
        treatment = self._treatment(self._parts(self._map()))
        with pytest.raises(MisconfigurationException, match="operand `edit` maps a width of 6 but the site width is 8"):
            treatment_interventions(treatment, site_widths={"hook_resid_post": 8})

    def test_a_part_its_sidecar_holds_in_another_shape_is_refused_by_name(self, tmp_path):
        parts = self._map().parts()
        parts["down"] = parts["down"].reshape(self.R, self.D)  # stored transposed, declared as down's (d, r)
        treatment = self._sidecar_treatment(tmp_path, parts, declared={"down": [self.D, self.R]})
        with pytest.raises(MisconfigurationException, match=r"low-rank map operand `edit`: operand `down` declares"):
            treatment_interventions(treatment, site_widths={})

    def test_a_scale_its_sidecar_holds_a_zero_in_is_refused_by_name(self, tmp_path):
        parts = self._map().parts()
        parts["scale"] = parts["scale"].clone()
        parts["scale"][2] = 0.0
        treatment = self._sidecar_treatment(tmp_path, parts)
        with pytest.raises(MisconfigurationException, match=r"low-rank map operand `edit`: .*finite and not zero"):
            treatment_interventions(treatment, site_widths={})

    def test_parts_of_disagreeing_shapes_are_refused_by_name_when_the_book_is_read(self):
        from venngram.errors import AddressError

        parts = self._parts(self._map())
        parts["bias"] = {"values": [0.0] * self.R, "shape": [self.R]}
        with pytest.raises(AddressError, match=r"operand `edit`: a low-rank map's shapes are `down` \[d, r\]"):
            self._treatment(parts)

    def test_a_positions_scope_is_refused_by_name(self):
        treatment = self._treatment(self._parts(self._map()), tokens={"positions": [1, 3]})
        with pytest.raises(MisconfigurationException, match="a low-rank map has no axis for one"):
            treatment_interventions(treatment, site_widths={})
