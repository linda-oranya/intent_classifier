## Aurora Systems Ltd – Customer Service Intent Classification

**Goal: Build a lightweight, cost-efficient classifier that maps a customer’s message to one of ≥ six business intents, with ~1s per-message latency (or better), using only the provided dataset.**

Solution is deployed here: https://intent-classifier-keio.onrender.com (more details below)

### Business Problem & Constraints

- Input: raw customer text (email/chat message).

- Output: a single intent label.

- Constraints:

    Latency: ~1 second per message (the final model achieved ~2 ms p95).

    Cost: CPU-only inference, small model artifacts, transparent runtime.

### Data: 
The data can be found here: ../data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv only.

The data contains 5 columns and over 26000 rows. the columns are:

    instruction – customer’s message/query (feature X)

    intent – business intent (target y)

    category – higher-level group (EDA only)

    response – agent reply, could be from human or computer (EDA only; excluded from training)

    flags – metadata (EDA only)

The summarized key EDA insights are (more details can be found in the EDA notebook):

    Intents are well covered (≫6 classes).

    Messages are short (few words) , hence, n-gram TF-IDF is effective.

    response is longer than the instruction and could pass for templated response for queries. It could also be a potential label leakage risk, hence it was excluded from features.

    Duplicates exist in queries and intent, deduplication was handled globally before train/test split to avoid leakage.

### Project structure

.

├── data/

    └──Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv

├── notebooks/

    ├── EDA.ipynb
    ├── Model_Baseline.ipynb
    └── Model_Improved.ipynb
├── src/

       └── aurora_utils.py   

├── models/

      ├── baseline_logreg.pkl
      ├── baseline_svm.pkl
      └── improved_svm_wc.pkl     
├── app/

       └── streamlit_app.py        
       ├── requirements.txt
└── README.md


### Environment Setup

#### Python 3.10+ recommended
python -m venv .venv
source .venv/bin/activate      ( on Windows: .venv\Scripts\activate)

pip install -U pip

pip install -r requirements.txt


### Utilities
The reusable functions are saved in the aurora_utils.py which can be found in the src folder.
This module contains:

- normalize_for_dedup – normalize text for dedup checks

- deduplicate_dataset – deduplicating of dataset and conflict handling

- TextCleaner – per sample cleaner, used in pipelines

- evaluate_model – fit and metrics including p50/p95 latency and model size

Note: Check that your notebooks imports from src/aurora_utils.py as most functions used in the notebooks are called from it. You can also add src to sys.path (sample usage can be found in the model notebooks import cell).

### How to Run the Notebooks

**EDA.ipynb**

- Class distributions, duplicates, lengths, top n-grams, heatmaps.

- End with a Data Cleaning Plan (dedup outside the pipeline; instruction as X, etc.).

**Model_Baseline.ipynb**

- Global deduplication (drop conflicts), stratified split.

- Two baselines: LogReg and LinearSVM with TF-IDF (word).

- Use evaluate_model to report Accuracy, Macro/Weighted F1, p50/p95 latency, size.

- Save artifacts to models/.

**Model_Improved.ipynb**

- Feature engineering: Word + Char TF-IDF (robust to typo).

- Models: tuned LinearSVM, SVD+LogReg (size-optimized).

- Compare metrics + trade-offs; pick a final recommendation (usually Word+Char SVM).

### Evaluation

Split: stratified train/test (e.g., 80/20) after global dedup (to prevent leakage).

Metrics: Accuracy, Macro-F1 (balanced view), Weighted-F1.

Latency: single-sample predictions; report p50/p95 (ms and s). SLA: ≤1s @ p95 (PASS).

Model size: pickled pipeline (MB).

### Results and Learnings
| Model                                               |         Accuracy |   Macro-F1 | p50 Latency | p95 Latency |  Model Size | SLA (≤1s @ p95) |
| --------------------------------------------------- | ---------------: | ---------: | ----------: | ----------: | ----------: | :-------------: |
| **Logistic Regression (TF-IDF word)**               |       **0.9743** | **0.9716** | **2.17 ms** | **2.39 ms** | **2.07 MB** |        Pass      |
| **Linear SVM (TF-IDF word)**                        |       **0.9769** | **0.9736** | **1.79 ms** | **1.92 ms** |  **2.86** MB |        Pass       |
| **SVD + Logistic Regression** | **0.972** |     **0.968** |      **3.398 ms** |      **4.386 ms** |       **17.78 MBs** |        Pass       |
| **Improved Word+Char TF-IDF + Linear SVM**               |       **0.998728** | **0.998579** | **0.716 ms** | **0.766 ms** | **2.59 MB** |        Pass      |


Executing this project, I learned more how much difference adding character TD-IDF could provide in the data. Prior to this project, I had not noticed that characters could also improve the model significantly. Also, I saw in practice how stable and light weight the SVM model is. It provides best accuracy, size and latency. 
The exploratory analysis also exposed me to various ways that text data can be explored to provide good insights and which can contribute to good modelling.

The best model from the result deployed and suggested for implementation is the Improved Word+Char TF-IDF + Linear SVM.

### Deployment

Inference: CPU-only, milliseconds per prediction.

Model Size: small-size MBs.

Serving: simple Streamlit UI, deployed on render app and can be accessed here: https://intent-classifier-keio.onrender.com

### License / Notes

Dataset is provided by Aurora/Bitext for this assignment; not redistributed here.

Code is MIT unless otherwise stated.

### Status
Currently done but open to suggestions/improvement, open an issue.
