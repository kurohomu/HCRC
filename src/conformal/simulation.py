"""Score-level HCRC simulation data generator.

This implements the Layer 1 data-generating process from ``simulation.md``:
an artificial balanced ontology tree, true leaf labels, and classifier leaf
probabilities with sibling ambiguity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from conformal.tree import Tree


Split = Literal["cal", "test"]


@dataclass(frozen=True)
class SimulationParams:
    n_lineages: int = 4
    n_subtypes_per_lineage: int = 4
    n_leaves_per_subtype: int = 4
    n_cal: int = 2_000
    n_test: int = 50_000
    prior_gamma: float | None = None
    delta_leaf: float = 2.0
    sigma: float = 1.0
    mu_sibling: float = 2.0
    mu_cousin: float = 0.0
    mu_distant: float = -2.0
    difficulty_shape: float = 2.0
    difficulty_rate: float = 2.0
    test_delta_leaf: float | None = None
    test_sigma: float | None = None
    seed: int | None = 0


@dataclass(frozen=True)
class SimulationData:
    tree: Tree
    leaves: list[str]
    cal_scores: np.ndarray
    cal_labels: np.ndarray
    test_scores: np.ndarray
    test_labels: np.ndarray
    class_probs: np.ndarray
    leaf_lineages: np.ndarray
    leaf_subtypes: np.ndarray
    params: SimulationParams

    def label_name(self, label_idx: int) -> str:
        return self.leaves[int(label_idx)]

    def score_dict(self, row: int, split: Split = "cal") -> dict[str, float]:
        scores = self.cal_scores if split == "cal" else self.test_scores
        return dict(zip(self.leaves, map(float, scores[row])))

    def label_names(self, split: Split = "cal") -> list[str]:
        labels = self.cal_labels if split == "cal" else self.test_labels
        return [self.label_name(i) for i in labels]

    def metadata(self) -> dict:
        return {
            "params": asdict(self.params),
            "n_leaves": len(self.leaves),
            "leaves": list(self.leaves),
            "class_probs": self.class_probs.tolist(),
        }


def build_balanced_tree(params: SimulationParams) -> tuple[Tree, list[str], np.ndarray, np.ndarray]:
    parent = {"root": None}
    children = {"root": []}
    leaves: list[str] = []
    leaf_lineages: list[int] = []
    leaf_subtypes: list[int] = []

    for g in range(params.n_lineages):
        lineage = f"lineage_{g}"
        parent[lineage] = "root"
        children["root"].append(lineage)
        children[lineage] = []
        for s in range(params.n_subtypes_per_lineage):
            subtype = f"subtype_{g}_{s}"
            subtype_id = g * params.n_subtypes_per_lineage + s
            parent[subtype] = lineage
            children[lineage].append(subtype)
            children[subtype] = []
            for l in range(params.n_leaves_per_subtype):
                leaf = f"leaf_{g}_{s}_{l}"
                parent[leaf] = subtype
                children[subtype].append(leaf)
                children[leaf] = []
                leaves.append(leaf)
                leaf_lineages.append(g)
                leaf_subtypes.append(subtype_id)

    tree = Tree(parent=parent, children=children, root="root", leaves=leaves)
    return tree, leaves, np.array(leaf_lineages), np.array(leaf_subtypes)


def simulate(params: SimulationParams = SimulationParams()) -> SimulationData:
    rng = np.random.default_rng(params.seed)
    tree, leaves, leaf_lineages, leaf_subtypes = build_balanced_tree(params)
    class_probs = _sample_class_probs(len(leaves), params.prior_gamma, rng)

    cal_labels = rng.choice(len(leaves), size=params.n_cal, p=class_probs)
    test_labels = rng.choice(len(leaves), size=params.n_test, p=class_probs)
    cal_scores = _simulate_scores(cal_labels, leaf_lineages, leaf_subtypes, params, rng)
    test_scores = _simulate_scores(
        test_labels,
        leaf_lineages,
        leaf_subtypes,
        params,
        rng,
        delta_leaf=params.test_delta_leaf,
        sigma=params.test_sigma,
    )

    return SimulationData(
        tree=tree,
        leaves=leaves,
        cal_scores=cal_scores,
        cal_labels=cal_labels,
        test_scores=test_scores,
        test_labels=test_labels,
        class_probs=class_probs,
        leaf_lineages=leaf_lineages,
        leaf_subtypes=leaf_subtypes,
        params=params,
    )


def _sample_class_probs(K: int, gamma: float | None, rng: np.random.Generator) -> np.ndarray:
    if gamma is None:
        return np.full(K, 1.0 / K)
    if gamma <= 0:
        raise ValueError("prior_gamma must be positive")
    return rng.dirichlet(np.full(K, gamma))


def _simulate_scores(
    labels: np.ndarray,
    leaf_lineages: np.ndarray,
    leaf_subtypes: np.ndarray,
    params: SimulationParams,
    rng: np.random.Generator,
    delta_leaf: float | None = None,
    sigma: float | None = None,
) -> np.ndarray:
    delta_leaf = params.delta_leaf if delta_leaf is None else delta_leaf
    sigma = params.sigma if sigma is None else sigma
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")

    true_lineage = leaf_lineages[labels][:, None]
    true_subtype = leaf_subtypes[labels][:, None]
    same_lineage = leaf_lineages[None, :] == true_lineage
    same_subtype = leaf_subtypes[None, :] == true_subtype

    logits = np.where(same_lineage, params.mu_cousin, params.mu_distant)
    logits = np.where(same_subtype, params.mu_sibling, logits).astype(float)

    difficulty = rng.gamma(params.difficulty_shape, 1.0 / params.difficulty_rate, size=len(labels))
    logits[np.arange(len(labels)), labels] += delta_leaf * difficulty
    logits += rng.normal(0.0, sigma, size=logits.shape)
    return _softmax(logits)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    data = simulate(SimulationParams(n_cal=20, n_test=30, seed=1))
    assert data.cal_scores.shape == (20, len(data.leaves))
    assert data.test_scores.shape == (30, len(data.leaves))
    assert np.allclose(data.cal_scores.sum(axis=1), 1.0)
    assert np.allclose(data.test_scores.sum(axis=1), 1.0)
    assert data.cal_labels.min() >= 0 and data.cal_labels.max() < len(data.leaves)
    assert data.test_labels.min() >= 0 and data.test_labels.max() < len(data.leaves)
    print("cal_scores", data.cal_scores.shape)
    print("test_scores", data.test_scores.shape)
    print("n_leaves", len(data.leaves))
    print("first_label", data.label_name(data.cal_labels[0]))
