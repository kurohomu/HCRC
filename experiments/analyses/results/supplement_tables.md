### S12. HCRC-Compress under cell-, donor- and study-level splits

| arm | alpha | splits | risk | sd | donor_mean_risk | nodes | leaves |
|---|---|---|---|---|---|---|---|
| cells shuffled (paper) | 0.005 | 50 | 0.0047 | 0.0007 | 0.0072 | 1.85 | 2.47 |
| cells shuffled (paper) | 0.025 | 50 | 0.0245 | 0.0016 | 0.0366 | 1.20 | 1.33 |
| cells shuffled (paper) | 0.05 | 50 | 0.0493 | 0.0021 | 0.0666 | 1.07 | 1.12 |
| cells shuffled (paper) | 0.1 | 50 | 0.0991 | 0.0031 | 0.1171 | 0.97 | 0.97 |
| donor-blocked | 0.005 | 50 | 0.0047 | 0.0013 | 0.0070 | 1.85 | 2.47 |
| donor-blocked | 0.025 | 50 | 0.0248 | 0.0037 | 0.0386 | 1.20 | 1.33 |
| donor-blocked | 0.05 | 50 | 0.0498 | 0.0054 | 0.0690 | 1.07 | 1.12 |
| donor-blocked | 0.1 | 50 | 0.0998 | 0.0078 | 0.1201 | 0.97 | 0.97 |
| donor-blocked, donor-level CRC | 0.025 | 200 | 0.0087 | 0.0025 | 0.0170 | 1.56 | 1.93 |
| donor-blocked, donor-level CRC | 0.05 | 200 | 0.0241 | 0.0072 | 0.0390 | 1.22 | 1.36 |
| donor-blocked, donor-level CRC | 0.1 | 200 | 0.0675 | 0.0108 | 0.0902 | 1.03 | 1.05 |
| study-blocked | 0.005 | 50 | 0.0052 | 0.0020 | 0.0075 | 1.83 | 2.42 |
| study-blocked | 0.025 | 50 | 0.0254 | 0.0045 | 0.0401 | 1.20 | 1.32 |
| study-blocked | 0.05 | 50 | 0.0507 | 0.0064 | 0.0706 | 1.07 | 1.11 |
| study-blocked | 0.1 | 50 | 0.1015 | 0.0098 | 0.1218 | 0.97 | 0.97 |

### S13a. Dispersion of HCRC-Compress reports on the paper tree and the HLCA expert tree

| tree | alpha | multi-node | nodes meet only at root (all reports) | two+ compartments, report | two+ compartments, calibrated set | types covered, multi-node report | types covered, single LCA term | two+ compartments, multi-node report | two+ compartments, single LCA term |
|---|---|---|---|---|---|---|---|---|---|
| hlca_annotation | 0.005 | 36.2% | 6.5% | 6.6% | 6.6% | 4.3 | 18.2 | 18.1% | 18.1% |
| hlca_annotation | 0.01 | 26.1% | 3.4% | 3.4% | 3.4% | 3.3 | 15.7 | 12.9% | 12.9% |
| hlca_annotation | 0.025 | 14.0% | 1.1% | 1.1% | 1.1% | 2.4 | 13.2 | 7.9% | 7.9% |
| hlca_annotation | 0.05 | 5.8% | 0.2% | 0.2% | 0.2% | 2.0 | 11.0 | 4.3% | 4.3% |
| hlca_annotation | 0.1 | 0.1% | 0.0% | 0.0% | 0.0% | 2.0 | 9.6 | 0.5% | 0.5% |
| paper | 0.005 | 43.1% | 28.8% | 6.6% | 6.6% | 4.0 | 39.8 | 15.2% | 85.5% |
| paper | 0.01 | 31.3% | 19.3% | 3.4% | 3.4% | 3.1 | 38.0 | 10.8% | 82.2% |
| paper | 0.025 | 17.0% | 9.4% | 1.1% | 1.1% | 2.4 | 36.0 | 6.6% | 78.4% |
| paper | 0.05 | 7.0% | 3.5% | 0.2% | 0.2% | 2.0 | 34.2 | 3.5% | 75.1% |
| paper | 0.1 | 0.1% | 0.0% | 0.0% | 0.0% | 2.0 | 36.5 | 0.4% | 82.3% |

### S13b. Compartments spanned by cross-compartment multi-node reports, alpha = 0.005, paper tree

| compartments | count | share |
|---|---|---|
| Epithelial + Immune | 12885 | 24.3% |
| Endothelial + Epithelial + Immune + Stroma | 9094 | 17.2% |
| Endothelial + Stroma | 5788 | 10.9% |
| Epithelial + Stroma | 5745 | 10.9% |
| Epithelial + Immune + Stroma | 5660 | 10.7% |
| Endothelial + Epithelial + Stroma | 4005 | 7.6% |
| Immune + Stroma | 2679 | 5.1% |
| Endothelial + Epithelial | 2282 | 4.3% |
| Endothelial + Immune | 1802 | 3.4% |
| Endothelial + Epithelial + Immune | 1718 | 3.2% |
| Endothelial + Immune + Stroma | 1283 | 2.4% |

### S13c. Covered-leaf within-set dispersion across all four baselines (50 splits)

| alpha | method | reps | leaves | paper_mean | paper_max | hlca_mean | hlca_max | cross_comp |
|---|---|---|---|---|---|---|---|---|
| 0.005 | hcrc_compress | 50 | 2.47 | 4.37 | 5.17 | 3.10 | 3.50 | 6.6% |
| 0.005 | hcrc_cover | 50 | 6.90 | 6.72 | 8.98 | 5.16 | 6.29 | 21.1% |
| 0.005 | leaf_crc | 50 | 2.32 | 4.42 | 5.14 | 3.12 | 3.49 | 6.6% |
| 0.005 | scconform | 50 | 14.38 | 3.63 | 5.55 | 3.40 | 4.41 | 29.6% |
| 0.01 | hcrc_compress | 50 | 1.81 | 3.25 | 3.67 | 2.29 | 2.50 | 3.4% |
| 0.01 | hcrc_cover | 50 | 4.99 | 5.81 | 7.54 | 4.43 | 5.28 | 13.3% |
| 0.01 | leaf_crc | 50 | 1.73 | 3.28 | 3.65 | 2.30 | 2.49 | 3.4% |
| 0.01 | scconform | 50 | 10.30 | 2.65 | 4.00 | 2.49 | 3.21 | 20.7% |
| 0.025 | hcrc_compress | 50 | 1.33 | 1.83 | 1.94 | 1.28 | 1.33 | 1.1% |
| 0.025 | hcrc_cover | 50 | 3.08 | 4.55 | 5.60 | 3.43 | 3.94 | 6.9% |
| 0.025 | leaf_crc | 50 | 1.29 | 1.84 | 1.93 | 1.28 | 1.33 | 1.1% |
| 0.025 | scconform | 50 | 5.85 | 1.47 | 2.19 | 1.40 | 1.79 | 10.9% |
| 0.05 | hcrc_compress | 50 | 1.12 | 0.79 | 0.80 | 0.55 | 0.55 | 0.2% |
| 0.05 | hcrc_cover | 50 | 2.19 | 3.53 | 4.17 | 2.66 | 2.96 | 3.6% |
| 0.05 | leaf_crc | 50 | 1.10 | 0.79 | 0.79 | 0.55 | 0.55 | 0.2% |
| 0.05 | scconform | 50 | 3.06 | 0.68 | 1.00 | 0.65 | 0.83 | 4.7% |
| 0.1 | hcrc_compress | 50 | 0.97 | 0.01 | 0.01 | 0.01 | 0.01 | 0.0% |
| 0.1 | hcrc_cover | 50 | 1.62 | 2.48 | 2.78 | 1.86 | 2.00 | 1.5% |
| 0.1 | leaf_crc | 50 | 0.97 | 0.01 | 0.01 | 0.01 | 0.01 | 0.0% |
| 0.1 | scconform | 50 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% |

### S14a. Trees compared

| tree | n_nodes | root_children | mean_leaf_depth |
|---|---|---|---|
| paper (shallowest) | 156 | 5 | 5.54 |
| hlca_first | 156 | 5 | 5.54 |
| deepest | 154 | 5 | 6.66 |
| hlca_annotation | 133 | 4 | 4.94 |
| random (mean of 10) | 157 | 6 | 6.03 |

### S14b. Reports on each tree (same calibrated sets)

| family | alpha | risk | nodes | leaves | multi_node | lca_is_root | cross_compartment |
|---|---|---|---|---|---|---|---|
| deepest | 0.005 | 0.0044 | 1.78 | 2.53 | 39.2% | 15.8% | 6.6% |
| deepest | 0.025 | 0.0242 | 1.18 | 1.35 | 14.8% | 4.9% | 1.1% |
| hlca_annotation | 0.005 | 0.0045 | 1.69 | 2.59 | 36.2% | 6.5% | 6.6% |
| hlca_annotation | 0.025 | 0.0243 | 1.16 | 1.36 | 14.0% | 1.1% | 1.1% |
| hlca_first | 0.005 | 0.0047 | 1.85 | 2.47 | 43.1% | 28.8% | 6.6% |
| hlca_first | 0.025 | 0.0245 | 1.20 | 1.33 | 17.0% | 9.4% | 1.1% |
| paper (shallowest) | 0.005 | 0.0047 | 1.85 | 2.47 | 43.1% | 28.8% | 6.6% |
| paper (shallowest) | 0.025 | 0.0245 | 1.20 | 1.33 | 17.0% | 9.4% | 1.1% |
| random (10 trees) | 0.005 | 0.0044 | 1.82 | 2.52 | 40.6% | 26.1% | 6.7% |
| random (10 trees) | 0.025 | 0.0241 | 1.19 | 1.34 | 15.9% | 8.9% | 1.1% |

### S14c. Exact compression on the ontology DAG versus the tree (first five re-partitions)

| alpha | tree_nodes | dag_nodes | tree_leaves | dag_leaves | tree_J | dag_J | tree_miss | dag_miss | same_cover |
|---|---|---|---|---|---|---|---|---|---|
| 0.005 | 1.86 | 1.68 | 2.50 | 2.59 | 2.18 | 2.14 | 0.0044 | 0.0041 | 89.0% |
| 0.01 | 1.51 | 1.40 | 1.84 | 1.90 | 1.67 | 1.65 | 0.0090 | 0.0086 | 93.4% |
| 0.025 | 1.20 | 1.16 | 1.33 | 1.36 | 1.27 | 1.26 | 0.0241 | 0.0238 | 97.3% |
| 0.05 | 1.07 | 1.06 | 1.12 | 1.13 | 1.09 | 1.09 | 0.0490 | 0.0486 | 99.0% |
| 0.1 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.1003 | 0.1003 | 100.0% |

### S15a. Cells with and without a report (all test appearances)

| alpha | empty | appearances | top1_error | top_score | log10_counts | nucleus | disease |
|---|---|---|---|---|---|---|---|
| 0.05 | non-empty | 807426 | 8.5% | 0.98 | 3.55 | 6.2% | 50.9% |
| 0.05 | empty | 1224 | 64.4% | 0.18 | 2.83 | 7.4% | 72.0% |
| 0.1 | non-empty | 784089 | 7.2% | 0.99 | 3.56 | 6.2% | 50.8% |
| 0.1 | empty | 24561 | 53.5% | 0.41 | 3.29 | 8.1% | 52.0% |
| 0.2 | non-empty | 667373 | 2.9% | 0.99 | 3.57 | 6.2% | 51.3% |
| 0.2 | empty | 141277 | 35.2% | 0.63 | 3.46 | 6.4% | 48.9% |

### S15b. Never-empty variant (top-1 leaf instead of a no-call)

| alpha | method | risk | nodes | leaves | empty |
|---|---|---|---|---|---|
| 0.05 | hcrc_compress | 0.0493 | 1.069 | 1.117 | 0.0015 |
| 0.05 | never_empty | 0.0488 | 1.071 | 1.118 | 0.0000 |
| 0.1 | hcrc_compress | 0.0991 | 0.970 | 0.971 | 0.0304 |
| 0.1 | never_empty | 0.0850 | 1.001 | 1.001 | 0.0000 |
| 0.2 | hcrc_compress | 0.1988 | 0.825 | 0.825 | 0.1747 |
| 0.2 | never_empty | 0.0856 | 1.000 | 1.000 | 0.0000 |

### S15c. Reports for withheld cell types across six scenarios (20 splits)

| category | scenario | alpha | seen_no_call | no_call | one_type | several_types | same_compartment | genuine_anc | hlca_genuine_anc | min_dist_paper | min_dist_hlca | covered_types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close sibling | CD8-positive, alpha-beta T cell | 0.005 | 0.0% | 0.0% | 5.5% | 94.5% | 77.4% | 77.6% | 77.6% | 4.06 | 4.03 | 5.99 |
| Close sibling | CD8-positive, alpha-beta T cell | 0.01 | 0.0% | 0.0% | 15.3% | 84.7% | 86.7% | 54.5% | 54.5% | 4.15 | 4.06 | 3.59 |
| Close sibling | CD8-positive, alpha-beta T cell | 0.05 | 0.2% | 1.6% | 77.3% | 21.1% | 97.3% | 3.9% | 3.9% | 5.00 | 4.40 | 1.20 |
| Close sibling | CD8-positive, alpha-beta T cell | 0.1 | 3.9% | 19.3% | 80.7% | 0.0% | 80.6% | 0.0% | 0.0% | 5.18 | 4.45 | 0.81 |
| Close sibling | elicited macrophage | 0.005 | 0.0% | 0.0% | 9.0% | 91.0% | 89.3% | 61.8% | 61.5% | 4.62 | 4.44 | 4.12 |
| Close sibling | elicited macrophage | 0.01 | 0.0% | 0.0% | 15.9% | 84.1% | 95.1% | 45.6% | 45.4% | 4.98 | 4.64 | 3.03 |
| Close sibling | elicited macrophage | 0.05 | 0.2% | 0.3% | 72.7% | 27.0% | 99.2% | 5.7% | 5.7% | 6.61 | 5.39 | 1.27 |
| Close sibling | elicited macrophage | 0.1 | 4.5% | 23.7% | 76.3% | 0.0% | 76.1% | 0.0% | 0.0% | 6.96 | 5.55 | 0.76 |
| Close sibling | nasal mucosa goblet cell | 0.005 | 0.0% | 0.0% | 18.5% | 81.5% | 87.0% | 25.7% | 39.0% | 5.78 | 4.71 | 4.63 |
| Close sibling | nasal mucosa goblet cell | 0.01 | 0.0% | 0.0% | 33.2% | 66.8% | 94.8% | 10.5% | 17.5% | 6.64 | 5.14 | 2.78 |
| Close sibling | nasal mucosa goblet cell | 0.05 | 0.2% | 1.7% | 86.3% | 12.0% | 97.5% | 0.1% | 0.1% | 8.14 | 6.00 | 1.10 |
| Close sibling | nasal mucosa goblet cell | 0.1 | 4.0% | 17.4% | 82.6% | 0.0% | 82.1% | 0.0% | 0.0% | 8.26 | 6.08 | 0.83 |
| Isolated type | mast cell | 0.005 | 0.0% | 0.0% | 0.6% | 99.4% | 6.5% | 0.0% | 39.6% | 5.96 | 5.08 | 19.23 |
| Isolated type | mast cell | 0.01 | 0.0% | 0.0% | 3.0% | 97.0% | 23.0% | 0.0% | 3.9% | 6.81 | 5.17 | 9.09 |
| Isolated type | mast cell | 0.05 | 0.1% | 21.3% | 66.2% | 12.6% | 71.4% | 0.0% | 0.0% | 10.31 | 6.19 | 0.92 |
| Isolated type | mast cell | 0.1 | 2.9% | 68.5% | 31.5% | 0.0% | 28.1% | 0.0% | 0.0% | 10.37 | 6.27 | 0.31 |
| Isolated type | mesothelial cell | 0.005 | 0.0% | 0.0% | 19.3% | 80.7% | 46.8% | 0.7% | 0.6% | 7.10 | 5.74 | 3.96 |
| Isolated type | mesothelial cell | 0.01 | 0.0% | 0.0% | 33.4% | 66.6% | 65.6% | 0.2% | 0.3% | 7.58 | 5.85 | 2.51 |
| Isolated type | mesothelial cell | 0.05 | 0.2% | 0.0% | 87.2% | 12.8% | 97.2% | 0.0% | 0.0% | 8.01 | 6.02 | 1.13 |
| Isolated type | mesothelial cell | 0.1 | 3.0% | 6.2% | 93.8% | 0.0% | 92.6% | 0.0% | 0.0% | 8.01 | 6.03 | 0.94 |
| Whole sub-lineage | B-cell lineage | 0.005 | 0.0% | 0.0% | 3.9% | 96.1% | 29.8% | 13.0% | 13.0% | 6.54 | 6.06 | 11.96 |
| Whole sub-lineage | B-cell lineage | 0.01 | 0.0% | 0.0% | 7.5% | 92.5% | 47.6% | 3.9% | 3.9% | 7.31 | 6.11 | 6.65 |
| Whole sub-lineage | B-cell lineage | 0.05 | 0.1% | 7.8% | 65.1% | 27.0% | 83.0% | 0.0% | 0.0% | 9.14 | 6.87 | 1.22 |
| Whole sub-lineage | B-cell lineage | 0.1 | 2.6% | 47.2% | 52.7% | 0.1% | 49.6% | 0.0% | 0.0% | 8.83 | 6.76 | 0.53 |

### S15d. Question A: abstention and OOD separation at alpha = 0.10

| category | scenario | seen_no_call | unseen_no_call | enrichment | matched_maxprob_recall | matched_entropy_recall | auroc_hcrc_j | auroc_maxprob | auroc_entropy |
|---|---|---|---|---|---|---|---|---|---|
| Close sibling | CD8-positive, alpha-beta T cell | 3.9% | 19.3% | 5.0x | 19.3% | 21.6% | 0.577 | 0.815 | 0.829 |
| Close sibling | elicited macrophage | 4.5% | 23.7% | 5.3x | 23.7% | 25.0% | 0.596 | 0.811 | 0.819 |
| Close sibling | nasal mucosa goblet cell | 4.0% | 17.4% | 4.4x | 17.4% | 22.2% | 0.567 | 0.746 | 0.766 |
| Isolated type | mast cell | 2.9% | 68.5% | 23.7x | 68.6% | 84.9% | 0.828 | 0.953 | 0.973 |
| Isolated type | mesothelial cell | 3.0% | 6.2% | 2.0x | 6.2% | 8.9% | 0.515 | 0.678 | 0.699 |
| Whole sub-lineage | B-cell lineage | 2.6% | 47.2% | 18.2x | 47.3% | 58.5% | 0.722 | 0.892 | 0.915 |

### S15e. Question B: baseline comparison on withheld cell types at alpha = 0.01

| scenario | method | covered_types | genuine_anc | genuine_anc_leaves | min_dist_paper | min_dist_hlca | same_compartment |
|---|---|---|---|---|---|---|---|
| CD8-positive, alpha-beta T cell | hcrc_compress | 3.59 | 54.5% | 3.0 | 4.15 | 4.06 | 86.7% |
| CD8-positive, alpha-beta T cell | hcrc_cover | 14.29 | 92.7% | 6.8 | 4.00 | 4.00 | 55.5% |
| CD8-positive, alpha-beta T cell | leaf_crc | 3.35 | 0.0% |  | 4.15 | 4.06 | 86.7% |
| CD8-positive, alpha-beta T cell | scconform | 18.16 | 56.4% | 10.1 | 4.12 | 4.05 | 64.0% |
| elicited macrophage | hcrc_compress | 3.03 | 45.6% | 2.0 | 4.98 | 4.64 | 95.1% |
| elicited macrophage | hcrc_cover | 8.64 | 63.9% | 3.7 | 4.40 | 4.22 | 70.0% |
| elicited macrophage | leaf_crc | 3.01 | 0.0% |  | 4.98 | 4.65 | 95.1% |
| elicited macrophage | scconform | 34.00 | 9.8% | 7.6 | 4.68 | 4.36 | 30.9% |
| nasal mucosa goblet cell | hcrc_compress | 2.78 | 10.5% | 2.9 | 6.64 | 5.14 | 94.8% |
| nasal mucosa goblet cell | hcrc_cover | 10.14 | 58.5% | 2.8 | 4.76 | 4.33 | 64.0% |
| nasal mucosa goblet cell | leaf_crc | 2.71 | 0.0% |  | 6.66 | 5.14 | 94.8% |
| nasal mucosa goblet cell | scconform | 24.42 | 18.6% | 7.0 | 5.56 | 4.75 | 52.3% |
| mast cell | hcrc_compress | 9.09 | 0.0% |  | 6.81 | 5.17 | 23.0% |
| mast cell | hcrc_cover | 32.02 | 0.0% |  | 5.51 | 5.06 | 2.0% |
| mast cell | leaf_crc | 8.33 | 0.0% |  | 6.81 | 5.17 | 23.0% |
| mast cell | scconform | 46.29 | 0.0% |  | 5.41 | 5.05 | 2.5% |
| mesothelial cell | hcrc_compress | 2.51 | 0.2% | 8.0 | 7.58 | 5.85 | 65.6% |
| mesothelial cell | hcrc_cover | 12.11 | 15.3% | 20.9 | 6.04 | 5.12 | 27.7% |
| mesothelial cell | leaf_crc | 2.48 | 0.0% |  | 7.58 | 5.85 | 65.6% |
| mesothelial cell | scconform | 22.39 | 43.8% | 33.0 | 5.63 | 5.25 | 40.9% |
| B-cell lineage | hcrc_compress | 6.65 | 3.9% | 4.0 | 7.31 | 6.11 | 47.6% |
| B-cell lineage | hcrc_cover | 24.90 | 66.2% | 10.8 | 5.58 | 6.03 | 13.2% |
| B-cell lineage | leaf_crc | 6.06 | 0.0% |  | 7.36 | 6.11 | 47.6% |
| B-cell lineage | scconform | 39.87 | 18.4% | 31.9 | 5.67 | 6.04 | 10.6% |

### S16. Official scConform at strict targets (50 splits)

| alpha | reps | mean_risk | std_risk | mean_reported_nodes | mean_covered_leaves | std_covered_leaves | internal_node_fraction | root_fraction |
|---|---|---|---|---|---|---|---|---|
| 0.005 | 50 | 0.0045 | 0.0007 | 1.00 | 14.38 | 0.93 | 0.452 | 0.217 |
| 0.01 | 50 | 0.0094 | 0.0012 | 1.00 | 10.30 | 0.37 | 0.339 | 0.145 |

### S17. Leaf-CRC and HCRC-Compress calibrated for three losses

| loss | alpha | risk_leaf_crc | risk_compress | miss_compress | leafset_size | nodes | leaves |
|---|---|---|---|---|---|---|---|
| compartment | 0.005 | 0.0049 | 0.0049 | 0.0567 | 1.08 | 1.05 | 1.08 |
| compartment | 0.01 | 0.0099 | 0.0099 | 0.0717 | 1.03 | 1.02 | 1.04 |
| compartment | 0.025 | 0.0245 | 0.0245 | 0.0921 | 0.98 | 0.98 | 0.99 |
| compartment | 0.05 | 0.0495 | 0.0495 | 0.1090 | 0.95 | 0.95 | 0.95 |
| compartment | 0.1 | 0.0991 | 0.0991 | 0.1402 | 0.90 | 0.90 | 0.90 |
| compartment | 0.2 | 0.1991 | 0.1991 | 0.2187 | 0.80 | 0.80 | 0.80 |
| distance | 0.005 | 0.0049 | 0.0048 | 0.0104 | 1.68 | 1.46 | 1.75 |
| distance | 0.01 | 0.0099 | 0.0098 | 0.0207 | 1.36 | 1.24 | 1.40 |
| distance | 0.025 | 0.0246 | 0.0245 | 0.0487 | 1.11 | 1.07 | 1.12 |
| distance | 0.05 | 0.0493 | 0.0493 | 0.0850 | 1.00 | 0.99 | 1.00 |
| distance | 0.1 | 0.0987 | 0.0987 | 0.1251 | 0.93 | 0.93 | 0.93 |
| distance | 0.2 | 0.1989 | 0.1989 | 0.2102 | 0.81 | 0.81 | 0.81 |
| miss | 0.005 | 0.0050 | 0.0047 | 0.0047 | 2.32 | 1.85 | 2.47 |
| miss | 0.01 | 0.0100 | 0.0096 | 0.0096 | 1.73 | 1.49 | 1.81 |
| miss | 0.025 | 0.0249 | 0.0245 | 0.0245 | 1.29 | 1.20 | 1.33 |
| miss | 0.05 | 0.0494 | 0.0493 | 0.0493 | 1.10 | 1.07 | 1.12 |
| miss | 0.1 | 0.0991 | 0.0991 | 0.0991 | 0.97 | 0.97 | 0.97 |
| miss | 0.2 | 0.1988 | 0.1988 | 0.1988 | 0.83 | 0.83 | 0.83 |

### S18. HCRC-Compress across w at alpha = 0.005

| alpha | w | nodes | leaves | risk |
|---|---|---|---|---|
| 0.005 | 0.0 | 2.02 | 2.32 | 0.0050 |
| 0.005 | 0.1 | 2.02 | 2.32 | 0.0050 |
| 0.005 | 0.2 | 2.02 | 2.32 | 0.0050 |
| 0.005 | 0.3 | 2.02 | 2.32 | 0.0050 |
| 0.005 | 0.4 | 1.99 | 2.33 | 0.0050 |
| 0.005 | 0.5 | 1.85 | 2.47 | 0.0047 |
| 0.005 | 0.6 | 1.82 | 2.52 | 0.0046 |
| 0.005 | 0.7 | 1.74 | 2.67 | 0.0044 |
| 0.005 | 0.8 | 1.63 | 3.03 | 0.0040 |
| 0.005 | 0.9 | 1.47 | 4.01 | 0.0036 |
| 0.005 | 1.0 | 1.00 | 50.00 | 0.0000 |
