# IntentGuard

**Banking support triage that knows when to ask for help.**

[Open the live demo](https://intentguard-ai.streamlit.app/) · [Architecture](#architecture) · [Results](#results) · [Run locally](#run-locally)

> **“I want a home loan”** scored **91.69%** for billing. IntentGuard still marked it **unsupported**.

The department model has four choices. A loan enquiry fits none of them, but one still gets the highest score. A separate model estimated just **20.58%** support for this request. The router used that evidence to avoid sending it to billing.

IntentGuard helps a support team decide which requests can go straight to a department, which need clarification and which deserve specialist attention. The demo recommends actions locally. It never contacts a bank, moves money or opens a real ticket. Use fictional messages only.

## Try it in one minute

Open **Live Classification**, enter a message and select **Analyse Request**. Compare the scope score, department prediction and final decision.

| Try this message | What to look for |
| --- | --- |
| Why was I charged twice? | The router recommends billing. |
| I want a home loan | The scope check prevents a confident wrong route. |
| Card | The app asks for clarification even though the card score is high. |
| My card was stolen and I want a home loan | The router flags two requests and keeps the security alert visible. |
| My debit card is not working | Known failure. The model predicts fraud and triggers unnecessary specialist review. |

Open **Model Performance** for the confusion matrices and routing breakdown. **How It Works** explains the decision process.

## Architecture

[Streamlit](app.py) calls [one router](intent_router.py). It collects three signals for each message before choosing an action. The branches below show data flow. The Python calls run sequentially.

```mermaid
flowchart TD
    A["Customer message"] --> R["Rules and request groups"]
    A --> S["Scope model"]
    A --> I["Department model"]
    S --> P["Supported probability"]
    I --> D["Top intent and score"]
    R --> B{"Ordered routing policy"}
    P --> B
    D --> B
    B --> C["Ask for details"]
    B --> U["Unsupported"]
    B --> H["Human review"]
    B --> T["Department candidate"]
    H --> G["General"]
    H --> M["Multiple requests"]
    H --> F["Fraud specialist"]
```

### Why these components?

| Component | Design decision |
| --- | --- |
| [Rules](intent_router.py) | Short inputs such as “Card” need a follow-up. Explicit phrases and multiple keyword groups can flag risks that a single-label model cannot express. |
| [Scope classifier](oos_classifier.py) | TF-IDF and Logistic Regression answer a binary question cheaply on CPU. On validation, the unweighted model reduced false accepts from 63 to 33, but false rejections rose from 33 to 61. An uncertainty band lets the router defer difficult cases. |
| [Department classifier](intent_classifier.py) | A PyTorch network scores account access, billing, card issues and fraud. On the same 628 validation messages it made five fewer mistakes than the Logistic Regression baseline. |
| [Decision policy](intent_router.py) | Explicit priorities keep security escalation and review decisions inspectable. A high department score alone cannot establish that a request is supported. |

Each model has its own TF-IDF vocabulary of words and two-word phrases. The department network maps 9,723 features through hidden layers of 128 and 64 units to four scores. Training uses ReLU, 20% dropout after the first hidden layer and class-weighted loss. Inference runs on CPU using saved artifacts, with no paid API or LLM.

<details>
<summary><strong>Exact decision order and thresholds</strong></summary>

The first matching rule wins. Let **S** be the scope model's supported probability and **C** the top department score.

1. Empty or explicitly vague input → `needs_clarification`.
2. Two or more detected request groups → `multi_intent_review`. An existing security alert stays attached.
3. Explicit security signal → `fraud_review`.
4. If scope says unsupported but the top intent is fraud, **C ≥ 0.95** and **S ≥ 0.15** → `fraud_review`. This override is experimental.
5. Otherwise **S ≤ 0.30** → `unsupported`.
6. Any remaining fraud prediction → `fraud_review`.
7. **S < 0.70** or **C < 0.90** → `needs_review`.
8. Otherwise → `auto_route_candidate` for the predicted department.

Scores are model estimates. A 90% score does not guarantee a 90% success rate.

</details>

## Data and training

Original train and test CSVs come from [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit to Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/) (2020). The project adds a reviewed category mapping and derived splits.

**Defining support is a product decision.** For example, the prototype handles an ATM withdrawal fee, but an ATM location enquiry is outside scope. Both messages can contain “ATM”.

1. **Explore.** MiniLM encoded the training messages. We averaged the vectors within each category and compared each average with four department descriptions using cosine similarity.
2. **Review.** The [mapping](data/category_mapping.csv) records the suggested match, score, margin and review note. Of 77 categories, 23 map to four departments and 54 are outside scope. These are project-specific labels. MiniLM is only used during exploration.
3. **Split.** From 10,003 training messages, [dataset preparation](training/prepare_dataset.py) reserved 1,343 messages across 11 unsupported topics. The remaining split supplied 6,928 scope training examples and 1,732 validation examples. The intent model used the supported subset of those same splits, 2,512 and 628 respectively.

## Results

**On 3,080 BANKING77 test messages, the router recommended a department automatically 424 times. Of these, 412 matched the project labels.** The other automatic action was declining requests outside scope.

| Measure | Observed result | What it measures |
| --- | ---: | --- |
| Auto-route precision | **412 / 424 · 97.17%** | Correct department among automatic candidates |
| Automation coverage | 2,316 / 3,080 · 75.19% | Candidates plus unsupported decisions |
| Human review | 764 / 3,080 · 24.81% | General, mixed and fraud review combined |
| Fraud escalation recall | 232 / 240 · 96.67% | Fraud examples sent to specialist review or flagged mixed review |
| Department accuracy | 898 / 920 · 97.61% | Neural network alone on supported messages |

Eight unsupported messages reached automatic routing. Eight fraud examples missed specialist escalation. The 97.17% figure applies only to the 424 candidates. Coverage measures workload, not correctness.

### What the experiments changed

| Department model | Validation accuracy | Macro F1 | Fraud recall |
| --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 96.50% | 0.9650 | 95.65% |
| TF-IDF + PyTorch | 97.29% | 0.9714 | 96.27% |

These are recorded training-run results. The baseline prints its report during training. The repository does not include a saved v2 baseline report.

The scope classifier rejected **1,225 of 1,343** examples from reserved topics at its original binary decision boundary. That 91.21% rejection rate measures unfamiliar unsupported topics only. The deployed policy adds review thresholds and security checks.

## Where it fails

- **11 of 12 regression cases passed.** “My debit card is not working” still triggers fraud review. The regression test keeps the expected card-service route visible.
- **Security overrides need more evidence.** Only one validation conflict was a true fraud case. The test set informed error analysis and policy development, so the next evaluation should use fresh examples.
- **Category labels are approximate.** Some refund requests also describe billing errors. Keyword rules can miss unfamiliar wording, mixed requests and multilingual messages. A fraud flag requests review and does not establish fraud.

## Run locally

Use PowerShell and 64-bit Python 3.14.

```powershell
git clone https://github.com/Aman-2311/IntentGuard.git
cd IntentGuard
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Live Classification accepts fictional examples, shows four class scores and explains the decision. Model Performance computes test metrics on demand. How It Works diagrams the policy. Inference works offline with the four included artifacts. The optional embedding experiment downloads MiniLM on first use.

## Reproduce the evaluation

Run from the root with the virtual environment active. The regression suite exits with code 1 on any failure.

```powershell
.\.venv\Scripts\Activate.ps1
python -m tests.test_pipeline
python -m evaluation.evaluate_pipeline
python -m evaluation.analyze_errors
```

The evaluation writes data/pipeline_results.csv. Refresh it after policy changes. For validation, first run `python -m training.prepare_dataset`, then `python -m evaluation.evaluate_intent_threshold`. The original fraud conflict sweep predates the override. Running it now measures remaining conflicts.

## Project layout

- **app.py**, **intent_router.py**, **intent_classifier.py**, **oos_classifier.py** — dashboard and inference
- **data/** and **models/** — source CSVs, reviewed mapping and four active artifacts
- **training/** — preparation and model builders. Training scripts can overwrite saved artifacts.
- **evaluation/**, **tests/** and **experiments/** — reports, regression checks and exploratory work. Run moved scripts as `python -m folder.module`.
- **main.py**, **Classifier.py**, **train.py**, **train_dl.py**, **compare_models.py** and related root helpers — earlier experiments requiring local legacy artifacts. The legacy dataset loader uses a smaller label map.
