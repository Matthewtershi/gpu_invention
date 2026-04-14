# GPU Telemetry Anomaly Detector (RAPIDS / cuML)

Unsupervised anomaly detection on **cluster node telemetry** using **NVIDIA RAPIDS** (`cuML`): rolling features, **UMAP** projection, **DBSCAN** for density-based outliers (labeled **Hardware Stragglers**), optional **Isolation Forest**, and a small **GPU vs CPU** timing comparison on a matched subset.

## Hardware-context nuance (why this maps to GPU / XPerf)

Public **Azure VM** or **Google cluster** traces expose **CPU/memory/scheduling** signals, not raw NVML/DCGM GPU fields. This project treats them as **hardware-node SRE telemetry**: the same pipeline applies when you swap the feature builder for \(\{\text{Temp}, \text{Power}, \text{SM\_Util}, \text{PCIe\_Throughput}\}\).

**Hardware-Contextual RAG:** In legal RAG, *context* is text. For AI infrastructure, *context* is the **state of the machine**—telemetry that downstream agents retrieve to explain *why* a node is slow. This repo implements the **unsupervised straggler-discovery** layer: which nodes look structurally different before you attach an LLM or rules engine.

### Feature mapping (proxies)

| Narrative target | Typical public-trace proxy |
|------------------|----------------------------|
| Utilization | CPU utilization, memory utilization |
| Power draw | `power_proxy` = static draw + \(\alpha\) × utilization (or SKU TDP × util if you join VM size) |
| Temperature | Rolling std of utilization (“thermal chaos” proxy) or memory pressure spikes |

Replace proxies with real **DCGM** exports when available; the notebook’s appendix shows the same pipeline on a tiny DCGM-style CSV.

## Reproduce

### 1. Runtime

Use a **GPU** environment (recommended):

- **Google Colab** (GPU runtime) or **Kaggle Notebooks** (GPU) or **Paperspace Gradient**.

Open [`notebooks/telemetry_anomaly_rapids.ipynb`](notebooks/telemetry_anomaly_rapids.ipynb) and run top to bottom. The first code cells document **RAPIDS install** for Colab-style environments (pin versions per [RAPIDS release selector](https://docs.rapids.ai/install/) when you need reproducibility).

### 2. Data

- **Default:** The notebook generates **synthetic** node time series so it runs without downloads.
- **Kaggle / Azure VM CPU–memory style CSV:** Place your file at `data/telemetry.csv` (or set the path in the notebook) with at least:
  - a **timestamp** column,
  - a **node id** column,
  - **utilization** columns (e.g. `cpu_util`, `memory_util`),
  - optional **`power_proxy`** (or the notebook derives one).

Do **not** commit large CSVs; keep them in `data/` locally (ignored by git).

### 3. Outputs

The notebook writes:

- `outputs/stragglers.csv` — flagged node IDs (safe to commit if small). The repo may include a **small example** `outputs/stragglers.csv` from a synthetic run; regenerate on your machine after you run the notebook.

### 4. DCGM-style sample (optional)

[`data/dcgm_sample.csv`](data/dcgm_sample.csv) is a **tiny** illustration of NVML/DCGM-like columns (`power_w`, `temp_c`, `sm_util`, `pcie_mb_s`). Extend `featurize_nodes` to use these when you replace proxies with real GPU telemetry.

## Benchmark honesty

Speedup numbers are **on the specific subset, feature dimension, and GPU/CPU** used in the notebook. Wording in demos should stay bounded (“on this hardware and sample…”).

## GitHub push checklist

1. Confirm `data/*.csv` is **not** tracked (`git status`).
2. Run the notebook once end-to-end on a GPU runtime; save outputs you want viewers to see (plots are inline).
3. Add a one-line dataset citation in your repo description if you use Azure or Google traces.
4. Optional: add a Colab “Open in Colab” badge linking to the notebook (after you push).

## 60-second Loom script (outline)

1. **Problem:** Stragglers waste distributed training and inference; finding them without labels is an unsupervised problem.
2. **Data:** Public cloud node telemetry (or synthetic for the demo); we map columns to a hardware **context vector** (with honest proxies vs DCGM).
3. **Method:** NVIDIA **RAPIDS** `cuML` — **UMAP** to 2D, **DBSCAN** to mark density outliers as **Hardware Stragglers**; optional **Isolation Forest**.
4. **Result:** Show the cluster plot and a short **GPU vs CPU** timing cell on the same subset.
5. **Next step:** Drop in real **DCGM/NVML** features—same pipeline, true GPU context.

## License

Notebook and docs: use as you like for portfolio and learning; attribute dataset publishers when you use their data.
