# IntentGuard

Hybrid banking request routing with TF-IDF, Logistic Regression and PyTorch. IntentGuard flags security concerns, asks for clarification and identifies requests that need human review.

A department classifier always picks a class, even for a joke or a mortgage enquiry. IntentGuard evaluates support separately and exposes the reason for each routing decision. This educational prototype simulates decisions locally. It does not contact a bank.

## Run on Windows

From the repository root in PowerShell, using 64-bit Python 3.14:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Live Classification accepts fictional examples, shows four class scores and explains the decision. Model Performance computes test metrics on demand. How It Works diagrams the policy. Inference works offline with the four included artifacts. The optional embedding experiment downloads MiniLM on first use.

## How a request moves through the system

```mermaid
flowchart TD
    M[Customer message] --> R[Rules and request groups]
    M --> O[TF-IDF + Logistic Regression: scope]
    M --> N[TF-IDF + PyTorch: department]
    R --> P[Routing policy]
    O --> P
    N --> P
    P --> A[Automatic candidate or unsupported]
    P --> H[General, multiple request or fraud review]
    P --> C[Clarification]
```

The branches show data dependencies. Python runs these checks sequentially. The router prioritises vague input, multiple requests and security alerts. Scope probability at or below 30% normally triggers rejection. A fraud prediction with at least 95% confidence and 15% support can override rejection. Other predicted fraud goes to specialist review. Remaining scope scores below 70% or intent confidence below 90% require review. A flagged mixed request keeps its security alert.

| Example | Observed decision |
| --- | --- |
| Why was I charged twice? | Automatic candidate · billing |
| I want a home loan | Unsupported |
| My card was stolen and I want a home loan | Multiple requests · security alert |

## Data and training

Original train and test CSVs come from [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit to Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1/) (2020). The project adds a reviewed category mapping and derived splits.

Mean MiniLM sentence embeddings and cosine similarity suggested matches for 77 categories. The reviewed CSV maps 23 to account access, billing, card issues or fraud and marks 54 unsupported. Pandas and NumPy handle joins, arrays and split preparation. Preparation holds out 20% of unsupported categories, then splits known examples with a fixed seed and scope stratification. Only supported rows train the department classifier.

Both inference pipelines use separate unigram and bigram TF-IDF vocabularies. Logistic Regression gives a lightweight binary scope score. The neural network learns nonlinear department boundaries with hidden layers of 128 and 64 units. Joblib stores the scope pipeline, vectorizer and encoder. PyTorch loads the saved network weights on CPU.

## Evaluation

Run from the root with the virtual environment active. The regression suite exits with code 1 on any failure.

```powershell
.\.venv\Scripts\Activate.ps1
python -m tests.test_pipeline
python -m evaluation.evaluate_pipeline
python -m evaluation.analyze_errors
```

The evaluation writes data/pipeline_results.csv. Refresh it after policy changes. For validation, first run `python -m training.prepare_dataset`, then `python -m evaluation.evaluate_intent_threshold`. The original fraud conflict sweep predates the override. Running it now measures remaining conflicts.

| Test measure | Result |
| --- | ---: |
| Scope decisions including abstentions as errors | 2,480 / 3,080 (80.52%) |
| Department network on supported examples | 898 / 920 (97.61%) |
| Auto-route precision | 412 / 424 (97.17%) |
| Automation including unsupported decisions | 75.19% |
| Fraud escalation recall | 232 / 240 (96.67%) |
| Human review | 764 / 3,080 (24.81%) |

Scope and department scores measure different tasks. Auto-route precision applies only to selected candidates. Eight unsupported examples reached automatic routing. Prior intent validation at 90% accepted 589 of 628 with four errors (99.32% selective accuracy). The v2 department Logistic Regression baseline prints validation results during training and has no saved comparison report. The earlier ML and DL artifacts target a narrower mapping.

## Project layout

- **app.py**, **intent_router.py**, **intent_classifier.py**, **oos_classifier.py** — dashboard and inference
- **data/** and **models/** — source CSVs, reviewed mapping and four active artifacts
- **training/** — preparation and model builders. Training scripts can overwrite saved artifacts.
- **evaluation/**, **tests/** and **experiments/** — reports, regression checks and exploratory work. Run moved scripts as `python -m folder.module`.
- **main.py**, **Classifier.py**, **train.py**, **train_dl.py**, **compare_models.py** and related root helpers — earlier experiments requiring local legacy artifacts. The legacy dataset loader uses a smaller label map.

## Limitations and next steps

11 of 12 regression cases pass. “My debit card is not working” triggers fraud review instead of card support. The fraud override had only one positive validation conflict. These test examples have already informed error analysis. Future work should validate on fresh data, investigate debit-card features, expand mixed-request coverage and save comparable baseline reports.
