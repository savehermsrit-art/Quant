# Quantum Network Intrusion Detection System

## Repository contents

This repository includes the application, tests, setup scripts, eight trained model artifacts, evaluation summaries, a small prediction example, and the project documents.

- [Technical project report](docs/QML-NIDS%20Technical%20Project%20Report.docx)
- [Presentation guide](docs/QML-NIDS%20Presentation%20Guide.docx)

Batch prediction can use the included six-feature example with the saved multiclass VQC. To enable single-record prediction, recorded replay and evaluation from a fresh checkout, regenerate the matching processed dataset with the corrected release commands below and the default seed and per-category cap. The original archive and generated dataset cache are obtained locally.


QML-NIDS is a local academic demonstration of network traffic classification with PennyLane. It trains genuine quantum circuits on labelled flow summaries, saves models and held-out predictions, and lets users inspect the results in Streamlit. All training, evaluation, simulation, and inference run on the laptop.

## Windows setup and launch

The development machine is a Dell G15 5530 running Windows 11 Home Single Language, build 26300. Windows reported an Intel Core i7-13650HX with 8 enabled cores and 14 logical processors, 16 GB installed RAM, approximately 148 GiB free storage at inspection, and an NVIDIA RTX 3050 6 GB Laptop GPU alongside Intel UHD Graphics. The application uses the CPU. Python 3.12.10 was selected from installed Python 3.12 and 3.13 interpreters.

Open PowerShell in this project and run:

```powershell
.\setup.bat
.\run.bat
```

Open [the local dashboard](http://localhost:8501). The server binds to 127.0.0.1 and Streamlit telemetry is disabled. PowerShell equivalents are `setup.ps1` and `run.ps1`. The manual launch command is:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Setup creates the project-local Python 3.12 x64 environment, installs pinned dependencies, runs `pip check`, and verifies a simulated Bell state. Dependency and initial dataset acquisition require Internet access. The dashboard and all model workflows can run offline afterward.

## Obtain and import a dataset

### Original CICIDS2017

Open the UNB dataset page, choose **Download this dataset**, complete the publisher's form, and download **CSVs → MachineLearningCSV.zip**. Put the ZIP in `data/raw`. If the publisher provides the archive as a folder of CSV files, put that folder under `data/raw`. Raw PCAP collections are unnecessary. If the form shows its server error, retry when it is available or use the independently published corrected release below. [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

### Corrected research release

The Liu et al. corrected archive regenerates the captured CICIDS2017 flows and revises labels. It is stored and evaluated under its own dataset identity. The application excludes Attempted flows and reports those exclusions. The download is about 328 MiB and does not require expanding the ZIP onto disk. [Research release and citations](https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html)

```powershell
.\.venv\Scripts\python.exe -m scripts.download_cic
.\.venv\Scripts\python.exe -m src.cli prepare .\data\raw\CICIDS2017_improved.zip --dataset "CICIDS2017 corrected (Liu et al. 2022)"
```

Alternatively, choose a ZIP, CSV or CSV directory in **Dataset Management**, confirm the matching format, and click **Prepare dataset**. If the file lives outside `data/raw`, enter its full local path. The importer streams archive members and reads only allowed feature and label columns.

Dataset Management shows the original labels, excluded labels, missing and nonfinite cell counts, retained records, split counts, and a 30-row preview. It stores a compressed Parquet cache. Source files are preserved.

### Independent datasets

The CICIoT2023 adapter accepts selected labelled CSV partitions with BenignTraffic and MITM-ArpSpoofing records. The UNSW-NB15 adapter can run a separate benign/DoS experiment on the prepared CSV schema. These adapters require their own training artifacts. DNS records require a separately verified schema and label policy. The publisher distinguishes benign, light exfiltration and heavy exfiltration, which provides no verified independent tunnelling label here. [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html), [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [CIC-Bell-DNS-EXF-2021](https://www.unb.ca/cic/datasets/dns-exf-2021.html)

## Workflow and algorithms

Labelled flow summaries → chunked validation and sampling → disjoint train, validation and test partitions → training-only preprocessing → circuit encoding and readout → classification → evaluation → dashboard.

- **VQC** encodes one numerical feature per qubit with Y rotations. Trainable X, Y and Z rotations and CNOTs create a variational circuit. Pauli Z expectation values feed a small classification head.
- **QSVM** uses Y-angle encoding, feature-dependent ZZ interactions and another X-encoding layer. A supervised SVC receives a precomputed kernel of squared statevector overlaps. Statevectors are cached for the training sample. It measures kernel stages without artificial loss curves.
- **Hybrid QNN** adds a learnable dense layer and tanh activation before the quantum circuit. Backpropagation updates the classical and quantum weights together.
- **Random Forest** is an optional classical reference. Compare runs using matching dataset and test IDs, with attention to sample counts and selected features.

The initial traffic categories are benign, DoS, DDoS, port scan, SSH brute force, FTP brute force, botnet and HTTP/web brute force. Binary mode groups attack records as malicious and retains the original attack labels for analysis. Multiclass mode produces one of the enabled categories. SQL injection and XSS can be selected if enough compatible flows survive preprocessing. ARP spoofing has a separate adapter. The registry lists DNS tunnelling and network data exfiltration as planned categories and displays actual evidence by attack and by model.

## Training and evaluation

| Preset | Qubits | Layers | Neural train cap | QSVM train cap | Neural epochs | Test cap |
|---|---:|---:|---:|---:|---:|---:|
| Quick Test | 4 | 1 | 320 | 320 | 4 | 256 |
| Standard Training | 6 | 2 | 1,600 | 480 | 20 | 512 |
| Extended Training | 8 | 3 | 5,000 | 1,000 | 25 | 1,000 |

In **Quantum Model Training**, choose the prepared dataset, VQC, binary mode, and Quick Test. Review the enabled source categories, then start training. Switch to multiclass for attack-specific predictions. The dashboard shows real validation histories for neural models, kernel progress for QSVM, and a cancellation control. Interrupted neural jobs with a completed checkpoint can resume from their last saved epoch. Extended Training requires explicit selection.

Useful command-line equivalents:

```powershell
.\.venv\Scripts\python.exe -m src.cli verify
.\.venv\Scripts\python.exe -m src.cli list
.\.venv\Scripts\python.exe -m src.cli train DATASET_ID --algorithm VQC --mode binary --preset "Quick Test"
.\.venv\Scripts\python.exe -m src.cli train DATASET_ID --algorithm QSVM --mode multiclass --preset "Quick Test"
.\.venv\Scripts\python.exe -m src.cli evaluate MODEL_ID
.\.venv\Scripts\python.exe -m src.cli resume MODEL_ID
.\.venv\Scripts\python.exe -m src.cli coverage
.\.venv\Scripts\python.exe -m pytest -q
```

**Model Performance** reports accuracy, macro precision/recall/F1, weighted and per-class metrics, a confusion matrix, wrong predictions, and inference time. Error rates aggregate benign-versus-malicious errors and also show one-vs-rest rates for multiclass models. **Model Comparison** reports the dataset and fixed test identity for every model. The scores describe the held-out evaluation sample displayed alongside them.

The importer uses deterministic capped per-category sampling and removes identical retained feature vectors before splitting. Conflicting retained labels on identical vectors are discarded. For CICIDS2017 the 70/15/15 split is stratified by source category because several attacks are restricted to a single capture session. Related traffic can share capture conditions across splits. Median imputation, supervised feature selection or PCA, empirical quantile scaling and angle bounds are fitted on training data. Evaluation IDs are fixed before model fitting. Training balancing is without replacement. Small classes can lead to volatile per-class scores.

## Dashboard demonstration

1. Open **Dataset Management** and inspect labels, class counts and excluded rows.
2. Use **Quantum Model Training** to train a Quick Test VQC or select an existing model.
3. Open **Model Performance** and inspect accuracy, sample count and the confusion matrix.
4. Open **Intrusion Detection → Single record**, choose a held-out flow and predict it.
5. In **Batch CSV**, upload a UTF-8 CSV with the displayed numeric input columns and export the predictions. Saved feature selection determines the required columns.
6. In **Recorded replay**, choose a traffic category and rate. Start, pause, resume or stop the simulation. Each event comes from model inference on a saved held-out flow. Use the export button to retrieve the events.
7. Compare the tested models and open **Quantum Circuit Explorer** to see the simulated encoding. Check **Attack Coverage** for per-category evidence and limitations.

## Local storage and resources

```text
app.py                 Streamlit entry point
dashboard/             Eight views and shared dashboard components
src/                   Runtime, data adapters, quantum models, training and CLI
scripts/               Corrected CICIDS2017 download command
tests/                 Synthetic correctness and Streamlit workflow tests
data/raw/              Original local CSVs and ZIPs
data/processed/        Compressed bounded datasets and provenance
models/<id>/           Preprocessing, weights, metadata, split IDs and predictions
results/               Local detection events
logs/                  Training progress, lock files, worker and diagnostic logs
config.yaml            Limits and training presets
```

The default CPU pools use two, four or six workers depending on the preset. A workspace-level OS lock protects training across dashboard sessions and CLI commands. Available RAM, CPU, disk space and process working set appear in the dashboard. The job checks configurable RAM thresholds and the default 50 GiB disk reserve. The preferred process memory target is approximately 8 GiB. Upload size is capped at 20 MiB and batch inference is limited to 20,000 rows. Use the maintenance expanders to delete a model, obsolete checkpoint or unreferenced generated dataset cache.

Only load trusted artifacts written by this installation. The UI accepts CSV and does not accept serialized models. If feature validation fails, export the predictor columns shown in the Batch CSV view. If memory is low, lower the preset, sample cap, batch size or qubit count. If setup reports a missing package, rerun `setup.bat`. Review `logs/qml-nids.log` and `logs/worker.log` for detailed errors.

Model scores can be uncalibrated. The project uses captured laboratory records, local simulation, and a small evaluation sample. Recorded replay operates on data already on disk. Class performance depends on the dataset, capture conditions and available support for each class.

## Included evaluation

The public corrected CICIDS2017 archive contained 2,099,976 source rows across five captures. The prepared cache retained 33,220 unique flows, including the observed SQL injection and XSS flows held out of training because their class counts were below 20. The eight enabled categories are benign and the seven primary attacks listed above. The UNB original download form returned an error during setup, so the metrics below use the corrected research release.

Every run used a fixed 512-flow held-out sample. Binary runs used 320 training flows and 128 validation flows with four inputs. Eight-class runs used 480 training flows and 256 validation flows with six inputs. The quantum models used one qubit per input. The saved model metadata includes the exact sample IDs and class distributions.

| Model | Binary accuracy | Binary macro F1 | Eight-class accuracy | Eight-class macro F1 |
|---|---:|---:|---:|---:|
| VQC | 92.19% | 0.890 | 80.27% | 0.838 |
| QSVM | 94.92% | 0.930 | 85.55% | 0.883 |
| Hybrid QNN | 93.16% | 0.898 | 83.40% | 0.838 |
| Random Forest | 97.85% | 0.970 | 87.30% | 0.849 |

The comparison CSV includes macro precision and recall, training time, inference latency, and resource measurements. The largest sampled training working set was 469 MiB. The lowest observed system RAM available during training was 908 MiB. Both values are sampled observations on this laptop. All eight saved models reproduced their held-out accuracy and confusion matrices when reloaded in a verification process that disallowed non-loopback connections.

In the dashboard, select **VQC · Multiclass · a20b0733** to use the included batch sample. The sample contains 16 held-out flows and the six required input columns. [Batch sample](data/samples/cicids2017-vqc-multiclass.csv), [Comparison CSV](results/comparison.csv), [Attack coverage registry](results/coverage.json)

```powershell
.\.venv\Scripts\python.exe -m src.cli evaluate a20b07337aa74846ba9106c8d777c9a8
```

No genuine ARP spoofing or DNS exfiltration dataset was imported. The attack registry records the missing evidence for those categories. The original CICIDS2017 schema, alternate adapters, and synthetic software fixtures are documented separately from the measured corrected-release results.

## Dataset citations

- Sharafaldin, Lashkari and Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP, 2018. [Dataset](https://www.unb.ca/cic/datasets/ids-2017.html)
- Liu, Engelen, Lynar, Essam and Joosen. *Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018*. IEEE CNS, 2022. [Corrected research release](https://intrusion-detection.distrinet-research.be/CNS2022/)

