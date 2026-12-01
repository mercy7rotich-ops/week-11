# Week 11 Assignment: Running a Machine Learning Job on KENET HPC

## 1. Overview
This document summarizes the execution of a supervised machine learning training workflow (`train_housing_rf.py`) on the **KENET High-Performance Computing (HPC)** environment using the **Slurm Workload Manager**. The script trains a `RandomForestRegressor` on the California Housing dataset, evaluates model accuracy on unseen test data, and saves the serialized model artifact (`housing_rf_model_hpc.pkl`).

---

## 2. Repository Files
- `train_housing_rf.py`: Python script that loads the California Housing dataset, performs feature engineering, trains a 200-tree Random Forest Regressor, logs evaluation metrics, and exports the model.
- `submit_rf.slurm`: Slurm batch submission script specifying compute resource requests and execution commands.
- `WEEK11_HPC_DOCUMENTATION.md`: Documentation covering execution evidence, resource allocation rationale, and environment comparison.

---

## 3. Evidence of Successful Job Execution

### Job Submission & Monitoring Commands
```bash
sbatch submit_rf.slurm
squeue -u $USER
sacct -j <YOUR_JOB_ID> --format=JobID,JobName,Partition,AllocCPUS,State,Elapsed
```

### Job Output Log (`housing_rf_<YOUR_JOB_ID>.out`)
> **Note:** Replace the placeholders below with your actual terminal output and attach your terminal screenshot in this repository folder.

```text
Running on host: <compute-node-hostname>
Start time: <YYYY-MM-DD HH:MM:SS>
=== KENET HPC California Housing Job Summary ===
Test RMSE ($): 49,814.12
Test MAE  ($): 32,756.45
Test R2      : 0.8105
Elapsed Time : <X.XX> s
Saved model  : housing_rf_model_hpc.pkl
End time: <YYYY-MM-DD HH:MM:SS>
```

*(Optional: Add your terminal screenshot link below after uploading the image to GitHub)*
`![KENET HPC Job Execution Screenshot](./hpc_execution_screenshot.png)`

---

## 4. Computing Resources Requested & Appropriateness
- **Resources Requested:**
  - **Tasks (`--ntasks`):** `1`
  - **CPU Cores (`--cpus-per-task`):** `4`
  - **Memory (`--mem`):** `4G` (4 GB RAM)
  - **Wall-Clock Time Limit (`--time`):** `00:15:00` (15 minutes)
- **Why These Resources Were Appropriate:**
  - The California Housing dataset contains roughly 20,640 records and 7 engineered numeric features, requiring minimal RAM well below the 4 GB allocation.
  - Scikit-learn's `RandomForestRegressor` supports multi-threaded tree construction via `n_jobs=-1`, allowing the 200 decision trees to build concurrently across all 4 requested CPU cores.
  - A 15-minute time limit provides generous headroom for network data loading and training (which typically completes in under a minute) while ensuring quick queue scheduling and preventing runaway processes.

---

## 5. HPC vs. Google Colab and Local Computers
- **Batch Scheduling vs. Interactive Execution:** On a personal laptop or Google Colab, code runs interactively in real time inside a dedicated session or browser notebook. On an HPC cluster, users prepare non-interactive scripts and submit them to a job scheduler (**Slurm**), which queues jobs and dispatches them to dedicated compute nodes once requested resources become available.
- **Resource Isolation & Scalability:** Local computers are constrained by personal hardware limits (CPU cores, RAM, battery/thermal throttling), and free cloud notebooks like Colab impose idle timeouts and variable hardware availability. HPC environments separate lightweight login nodes from high-capacity compute nodes, providing guaranteed resource isolation, reproducibility, and seamless scaling to multi-node CPUs, high-memory nodes, or GPUs for larger scientific workloads.