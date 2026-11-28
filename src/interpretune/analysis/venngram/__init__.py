r"""
venngram Integration
^^^^^^^^^^^^^^^^^^^^

Interpretune's side of venngram's consumer-owned integration (interpretune#887): what this package honours of a
venngram treatment, declared as a ``venngram.ops.Support`` record derived from a backend's own support records, and
the refuse-by-name check a treatment runs against it before anything is applied. Applying a treatment translates its
treatments into intervention specs (for activation values, or for gradients under ``of: grad``), or a feature treatment
into circuit-tracer's feature tuples, and a gradient treatment's declared readout into the scalar a backward pass
differentiates; a site address resolves to the hook names it selects; and exporting writes intervention specs back
as a book carrying a treatment; nothing here executes a treatment. A latent address resolves to blocks of loaded
latent models and named subspaces (:class:`LatentCatalog`), whose coordinates are read and edited in an explicit,
versioned frame (:class:`LatentFrame`), chart (:class:`LatentChart`) and, for features expressed in a mapped space,
linear space (:class:`LinearSpace`). A frame or chart edit of one feature block compiles into a spec a backend runs
natively at the block's latent sub-hook (:func:`latent_edit_spec`), and a whole block's edit into a core op on its
columns (:func:`block_edit_spec`).

venngram is imported on first use, so importing interpretune does not import it.

.. warning:: This is an experimental API and may change in a future release.
"""

from interpretune.analysis.venngram.apply import (
    GraphSubsetOverlap,
    graph_subset_overlap,
    treatment_feature_interventions,
    treatment_interventions,
    unit_interventions,
)
from interpretune.analysis.venngram.charts import (
    ChartKind,
    LatentChart,
    chart_kind,
    charts_from_book,
    register_chart_kind,
)
from interpretune.analysis.venngram.export import export_book
from interpretune.analysis.venngram.fetch import FetchedTreatment, load_treatment
from interpretune.analysis.venngram.graphs import export_graph_subset
from interpretune.analysis.venngram.latent_edits import LATENT_EDIT_OPS, LatentEdit, block_edit_spec, latent_edit_spec
from interpretune.analysis.venngram.latents import (
    LatentBinding,
    LatentCatalog,
    LatentFrame,
    LatentSelection,
    LatentTarget,
    SubspaceBinding,
)
from interpretune.analysis.venngram.readouts import (
    evaluate_readout_case,
    executed_readouts,
    treatment_readout,
    register_readout_executor,
)
from interpretune.analysis.venngram.sites import SiteSelection, UnitSiteSelection, resolve_sites, resolve_unit_sites
from interpretune.analysis.venngram.spaces import LinearSpace
from interpretune.analysis.venngram.support import (
    check_treatment,
    require_supported,
    support_mapping,
    venngram_feature_subsets,
    venngram_subsets,
    venngram_feature_support,
    venngram_support,
)
from interpretune.analysis.venngram.values import normalized_unit_doses

__all__ = [
    "LATENT_EDIT_OPS",
    "ChartKind",
    "FetchedTreatment",
    "GraphSubsetOverlap",
    "LatentBinding",
    "LatentCatalog",
    "LatentChart",
    "LatentEdit",
    "LatentFrame",
    "LatentSelection",
    "LatentTarget",
    "LinearSpace",
    "SiteSelection",
    "SubspaceBinding",
    "UnitSiteSelection",
    "chart_kind",
    "charts_from_book",
    "block_edit_spec",
    "check_treatment",
    "evaluate_readout_case",
    "executed_readouts",
    "export_book",
    "export_graph_subset",
    "graph_subset_overlap",
    "latent_edit_spec",
    "load_treatment",
    "normalized_unit_doses",
    "treatment_feature_interventions",
    "treatment_interventions",
    "treatment_readout",
    "register_chart_kind",
    "register_readout_executor",
    "require_supported",
    "resolve_sites",
    "resolve_unit_sites",
    "support_mapping",
    "venngram_feature_subsets",
    "venngram_subsets",
    "venngram_feature_support",
    "venngram_support",
    "unit_interventions",
]
