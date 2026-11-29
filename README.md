# spatial-pregnancy

Analysis code for **"Spatial mapping of cellular and molecular plasticity in the maternal and postpartum mouse brain"** (Arbabi, Ghazisaeidi, Kim, Kukreja, Feng, Pogue, Hudson, Fafouti, Crouch, Galea, Tripathy and Kalish).

The study profiles the female mouse brain in nulliparous, late-pregnant (gestational day 18) and late-postpartum (day 20) states with three single-cell spatial transcriptomics platforms. One coronal plane (about Bregma +0.2 mm) is sampled per animal, covering the isocortex, striatum, lateral septum and medial preoptic area.

| Platform | Genes | Cells after QC | Mice | States sampled |
|---|---|---|---|---|
| Slide-tags | whole transcriptome | 70,325 | 8 | nulliparous, pregnant, postpartum |
| MERFISH | custom 500-gene panel | 776,646 | 9 | nulliparous, pregnant, postpartum |
| Xenium | Prime 5K Mouse Pan Tissue & Pathways | 715,429 | 4 | nulliparous, pregnant |

Every cell is annotated against the Allen Institute mouse whole-brain atlas (Yao et al. 2023), and results are combined across platforms by sum-of-ranks meta-analysis, keeping changes that reproduce on at least two platforms.

## Data

Processed `.h5ad` files are on GEO:

| Dataset | Accession | Contents |
|---|---|---|
| Slide-tags | [GSE313279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313279) | raw FASTQ and processed `.h5ad` |
| MERFISH | [GSE314151](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314151) | processed `.h5ad` |
| Xenium | [GSE342797](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342797) | processed `.h5ad` |

The reference atlas is downloaded from the Allen Brain Cell Atlas by the `00_*` scripts. The preoptic comparison uses Moffitt et al. 2018 ([GSE113576](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE113576)).

## Pipeline

Scripts are numbered in run order. Condition codes in the code are `CTRL` (nulliparous), `PREG` (pregnant) and `POSTPART` (postpartum); platforms are `slidetags`, `merfish` and `xenium`.

### Reference atlas

| Script | Purpose |
|---|---|
| `00_download_zeng_merfish_atlas.py` | Download the Allen MERFISH spatial reference with CCFv3 coordinates |
| `00_download_zeng_scrna_atlas.py` | Download the Allen 10x v3 scRNA-seq reference and combine it into one `.h5ad` |
| `00_prep_zeng_merfish_atlas.py` | Subset the spatial reference to the coronal sections matching the sampled plane |

### Processing and annotation

| Script | Purpose |
|---|---|
| `01_preprocessing.py` | Per-platform QC: scDblFinder doublets, gene, count, size and mitochondrial filters |
| `02_cast_mark.py` | Scanorama correction and CAST-MARK graph embeddings for query and reference |
| `03_cast_stack.py` | CAST-STACK registration of each sample to the reference (affine, then free-form deformation) |
| `04_project_cell_types.py` | Spatially constrained label transfer of Allen class and subclass, with confidence metrics |
| `05_resolvi.py` | Annotation-quality filtering and ResolVI correction of segmentation and spillover noise |

Scripts `01` to `04` take the platform as an argument, for example `python 01_preprocessing.py merfish`.

### Analysis

| Script | Purpose |
|---|---|
| `06_de_gsea.py` | Pseudobulk differential expression (voomByGroup), fgsea, and the SumRank cross-platform meta-analysis with 1,000 label permutations |
| `07_prop_prox.py` | Differential abundance (crumblr and dream) and local neighborhood enrichment |
| `08_signalling.py` | Spatial cell-cell communication with LIANA, using the mouse consensus and NeuronChat resources |
| `09_gsmap.py` | gsMap mapping of human GWAS traits onto Slide-tags and Xenium cells, with a cross-platform meta-analysis |
| `22_vascular_imaging.py` | CD31 vascular morphometrics from confocal images |
| `23_vascular_stats.py` | Animal-level statistics and sensitivity analyses for the vascular measures |
| `XX_ap_imputation.py` | Anteroposterior position of each section from cell-class density fingerprints |
| `XX_moffitt_mapping.py` | Correspondence between Moffitt et al. 2018 preoptic clusters and Allen subclasses |

`06_de_gsea.py` and `09_gsmap.py` submit their heavy steps as SLURM jobs. Re-run the script once the jobs finish to collect the results.

### Figures and tables

| Script | Output |
|---|---|
| `10_figure_1.py` | Figure 1: spatial maps, UMAPs and marker expression |
| `11_figure_2.py` | Figure 2: differential expression and pathway overview |
| `12_figure_helper.py` | Shared loaders and plotting functions for Figures 3 to 5 |
| `13_figure_3.py` | Figure 3: neuronal program |
| `14_figure_4.py` | Figure 4: immune and vascular program |
| `15_figure_5.py` | Figure 5: lipid program |
| `16_figure_6.py` | Figure 6: GWAS trait enrichment |
| `17_supp_figure_1.py` to `21_supp_figure_5.py` | Supplementary figures |
| `24_supp_tables.py` | Supplementary Data workbooks |

The supplementary script numbers differ from the figure numbers in the paper:

| Paper | Script |
|---|---|
| Supplementary Fig. 2, quality control | `17_supp_figure_1.py` |
| Supplementary Fig. 3, label transfer | `18_supp_figure_2.py` |
| Supplementary Fig. 4, anteroposterior position | `XX_ap_imputation.py` |
| Supplementary Fig. 5, composition and proximity | `19_supp_figure_3.py` |
| Supplementary Fig. 6A-C, maternal circuits | `20_supp_figure_4.py` |
| Supplementary Fig. 6D, Moffitt correspondence | `XX_moffitt_mapping.py` |
| Supplementary Fig. 7, vascular imaging | `21_supp_figure_5.py` |

## Directory layout

`input/`, `output/` and `figures/` are not tracked in git. The scripts expect:

```
spatial-pregnancy/
├── input/
│   ├── slidetags/, merfish/, xenium/   one .h5ad per sample
│   ├── adata_ref_zeng_*.h5ad           written by the 00_* scripts
│   ├── gsmap/                          GWAS summary statistics and gsMap resources
│   └── vascular_imaging_20260720/      CD31 images and vessel masks
├── output/
│   ├── {platform}/01_adata_query_*.h5ad   after QC
│   ├── {platform}/02_adata_query_*.h5ad   after registration and annotation
│   ├── {platform}/03_adata_query_*.h5ad   after filtering and ResolVI
│   └── de/, gsea/, proximity/, liana/, gsmap/, supplementary/
└── figures/
```

Paths are hardcoded. Before running, change `working_dir` at the top of each script, along with `R_HOME` and the atlas location (`~/single-cell/ABC`).

## Requirements

The analysis was run with Python 3.12 on a Linux cluster with SLURM. Scripts `02`, `03` and `05` (CAST and ResolVI) run on a GPU.

**Python:** scanpy, anndata, polars, pandas, numpy, scipy, scikit-learn, statsmodels, torch, scvi-tools (ResolVI), [CAST](https://github.com/wanglab-broad/CAST), scanorama, faiss, liana, squidpy, [gsMap](https://github.com/JianYang-Lab/gsMap), abc_atlas_access, scikit-image, skan, [ryp](https://github.com/Wainberg/ryp), brisc, matplotlib, seaborn, plotnine, pycirclize, xlsxwriter.

**R** (called through ryp): limma, fgsea, msigdbr, crumblr, variancePartition, scDblFinder, NeuronChat, dplyr, purrr, tibble, RhpcBLASctl.

Several scripts also import a `single_cell` module from the home directory.

## Interactive viewer

**[keon-arbabi.github.io/spatial-pregnancy/viewer.html](https://keon-arbabi.github.io/spatial-pregnancy/viewer.html)**

A browser viewer for the registered sections and their annotations, alongside the Allen reference sections. `viewer_data/` holds the per-sample binaries it reads, and `XX_export_viewer.py` rebuilds them from the processed objects.

## Citation

If you use this code or data, please cite:

> Arbabi K, Ghazisaeidi S, Kim M, Kukreja B, Feng MY, Pogue SD, Hudson H, Fafouti ME, Crouch EE, Galea LAM, Tripathy SJ, Kalish BT. Spatial mapping of cellular and molecular plasticity in the maternal and postpartum mouse brain.

## Contact

Open an issue on this repository, or contact the corresponding authors: Brian T. Kalish (brian.kalish@childrens.harvard.edu) and Shreejoy J. Tripathy (shreejoy.tripathy@utoronto.ca).
