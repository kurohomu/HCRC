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
| donor-blocked, donor-level CRC | 0.025 | 50 | 0.0084 | 0.0023 | 0.0158 | 1.57 | 1.95 |
| donor-blocked, donor-level CRC | 0.05 | 50 | 0.0234 | 0.0070 | 0.0372 | 1.23 | 1.37 |
| donor-blocked, donor-level CRC | 0.1 | 50 | 0.0667 | 0.0098 | 0.0891 | 1.03 | 1.05 |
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

### S15c. Reports for cells of a type removed from training

| heldout | alpha | seen_risk | no_call | one_type | several_types | same_compartment | covered_types |
|---|---|---|---|---|---|---|---|
| CD8-positive, alpha-beta T cell | 0.01 | 0.0091 | 0.0% | 15.2% | 84.8% | 86.7% | 3.62 |
| CD8-positive, alpha-beta T cell | 0.05 | 0.0492 | 1.6% | 77.0% | 21.3% | 97.3% | 1.21 |
| CD8-positive, alpha-beta T cell | 0.1 | 0.0982 | 18.9% | 81.1% | 0.0% | 81.0% | 0.81 |
| elicited macrophage | 0.01 | 0.0099 | 0.0% | 15.8% | 84.2% | 95.1% | 3.03 |
| elicited macrophage | 0.05 | 0.0499 | 0.3% | 72.5% | 27.2% | 99.2% | 1.28 |
| elicited macrophage | 0.1 | 0.0995 | 23.3% | 76.7% | 0.0% | 76.5% | 0.77 |
| mesothelial cell | 0.01 | 0.0095 | 0.0% | 33.8% | 66.2% | 66.0% | 2.48 |
| mesothelial cell | 0.05 | 0.0503 | 0.0% | 87.4% | 12.6% | 97.2% | 1.13 |
| mesothelial cell | 0.1 | 0.0996 | 6.1% | 93.9% | 0.0% | 92.6% | 0.94 |

### S16. scConform at strict targets (first split)

| task | alpha | lambdas | certified | risk | nodes | leaves |
|---|---|---|---|---|---|---|
| window_0.01 | 0.01 | 0.92843..0.99900 (8) | True | 0.0103 | 1.00 | 10.01 |
| check_low | 0.01 | 0.92843..0.92843 (1) | False |  |  |  |
| check_0.005 | 0.005 | 0.99900..0.99900 (1) | True | 0.0004 | 1.00 | 31.80 |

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
