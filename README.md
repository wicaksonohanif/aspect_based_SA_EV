# 🚗 SentyBoard. | Chinese EV Aspect-Based Sentiment Analysis

![SentyBoard Banner](assets/banner.jpg)

## 🔎 About

This project focuses on Aspect-Based Sentiment Analysis (ABSA) of Indonesian public opinion toward Chinese Electric Vehicles (EVs) such as Wuling, BYD, Chery, Seres, Neta, and MG on YouTube. Using a fine-tuned **XLM-RoBERTa-large** multi-head transformer architecture (with **IndoRoBERTa-base** as a monolingual baseline), the system classifies comments across four key automotive aspects—**Infrastructure**, **Economy & Price**, **Quality & Durability**, and **After-Sales & Service**—into **Positive**, **Neutral**, **Negative**, or **None** sentiments, presented through an interactive **Streamlit** dashboard.

Project languages:

- en

## 📦 Dependencies

| Name | Version |
| ---- | ------- |
| [torch](https://pypi.org/project/torch/) | 2.0.0+ |
| [transformers](https://pypi.org/project/transformers/) | 4.35.0+ |
| [streamlit](https://pypi.org/project/streamlit/) | 1.30.0+ |
| [pandas](https://pypi.org/project/pandas/) | 2.0.0+ |
| [scikit-learn](https://pypi.org/project/scikit-learn/) | 1.3.0+ |
| [plotly](https://pypi.org/project/plotly/) | 5.18.0+ |
| [matplotlib](https://pypi.org/project/matplotlib/) | 3.7.0+ |
| [seaborn](https://pypi.org/project/seaborn/) | 0.12.0+ |
| [wordcloud](https://pypi.org/project/wordcloud/) | 1.9.0+ |
| [openpyxl](https://pypi.org/project/openpyxl/) | 3.1.0+ |
| [google-api-python-client](https://pypi.org/project/google-api-python-client/) | 2.100.0+ |
| [google-generativeai](https://pypi.org/project/google-generativeai/) | 0.8.0+ |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | 1.0.0+ |

## 🖥️ Requirements

- Operating System (OS): Windows 10/11, macOS, Linux
- `python>=3.10` and `pytorch>=2.0.0`
- CUDA 11.8+ (optional, for local GPU inference/training; Serverless Cloud API fallback is used on CPU/Cloud)
- Integrated Development Environment (IDE): VSCode
- Web Browser: Google Chrome, Microsoft Edge, Firefox, Safari

## ⬇️ Installation

### Clone the repository

```bash
git clone https://github.com/wicaksonohanif/aspect_based_SA_EV.git
cd aspect_based_SA_EV
```

### Create and activate environment

```bash
python -m venv venv
```

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run App

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## ✨ Features

- **Sentiment Analytics Dashboard**: Interactive Dark Mode executive dashboard displaying KPI cards, sentiment distribution bar/pie charts, aspect co-occurrence heatmap, and word count distributions.
- **Aspect Deep-Dive & WordClouds**: Per-aspect sentiment breakdown and keyword WordClouds separated by Positive, Neutral, and Negative sentiments.
- **Top Liked Comments Gallery**: Interactive filter to inspect the most-liked comments per aspect and sentiment.
- **Automated Inference & Labeling**: Multi-head ABSA prediction on raw YouTube comments using the fine-tuned XLM-RoBERTa model (with Serverless Cloud API & rule-based fallback for low-RAM cloud environments) and standard CSV export.
- **Built-in Synthetic Sample Data**: One-click **Load Sample Data** button for instant exploration without requiring private datasets.

## 📁 Project Structure

```text
usb_2026/
├── app.py                          # Main Streamlit application (SentyBoard)
├── upload_model_to_hf.py           # Script to upload trained weights to Hugging Face Hub
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── .streamlit/
│   └── config.toml                 # Streamlit dark theme configuration
├── assets/
│   └── banner.jpg                  # Dashboard header banner
├── brief/
│   ├── PRD.md                      # Product Requirements Document
│   └── project_state.md            # Project state & progress log
├── specs/
│   ├── 01_data_extraction.spec.md
│   ├── 02_preprocessing_labeling.spec.md
│   ├── 03_model_training.spec.md
│   ├── 04_deployment_streamlit_web_app.spec.md
│   └── 05_deployment_cloud_huggingface.spec.md
├── data/
│   ├── samples/                    # Synthetic demo CSVs for public dashboard testing
│   ├── raw/                        # Raw YouTube API extraction data
│   ├── slang_dict.json             # Indonesian automotive slang normalization dictionary
│   └── video_list.txt              # Target YouTube video IDs
├── notebooks/
│   ├── 01_eda_raw_comments.ipynb
│   ├── 02_eda_cleaned_comments.ipynb
│   ├── 03_eda_labeled_dataset.ipynb
│   ├── 04_kaggle_training_indoroberta_vs_xlmroberta.ipynb
│   ├── 04_kaggle_update.ipynb
│   ├── 04_local_training_xlmroberta.ipynb
│   └── 05_eval.ipynb               # 5-Fold CV benchmark evaluation & plots
├── outputs/                        # 5-Fold CV evaluation metrics & figures
└── src/
    ├── extraction/                 # YouTube Data API v3 extractor
    ├── preprocessing/              # Indonesian text cleaner & slang normalizer
    ├── labeling/                   # Weak supervision, Gemini labeler, & dataset splitter
    ├── models/                     # IndoRoBERTa & XLM-RoBERTa multi-head classifiers
    └── deployment/                 # Inference engine loader & dashboard data processor
```

## 🤖 How to Use

1. **Launch Application**: Run `streamlit run app.py` or open the deployed Streamlit Cloud link.
2. **Explore Analytics Mode (`ANALYTICS` in sidebar)**:
   - Upload a labeled CSV/XLSX dataset (or download the provided XLSX template), **or** click **Load Sample Data** to load the built-in synthetic sample (`data/samples/sample_labeled_comments.csv`).
   - Inspect **Executive Summary**, **Aspect Deep-Dive** (with WordClouds), **Top Liked Comments**, and **Data Viewer** tabs.
3. **Run Auto-Labeling (`LABELING` in sidebar)**:
   - Upload a raw YouTube comments CSV, **or** click **Load Sample Data** (`data/samples/sample_raw_comments.csv`).
   - Click **Run Auto-Labeling (XLM-RoBERTa Engine)** and download the standardized 4-aspect labeled CSV.

## 🧠 Model Architecture

- **Primary Model**: `xlm-roberta-large` (550M parameters) — published at [`wicaksonohanif/xlm-roberta-ev-absa`](https://huggingface.co/wicaksonohanif/xlm-roberta-ev-absa)
- **Baseline Model**: IndoRoBERTa-base (`indolem/indobert-base-uncased`, 110M parameters)
- **Architecture**: Full Fine-Tuning with Concatenated `[CLS]` + Mean Pooling and 4 Multi-Task 2-Layer GELU MLP Heads (`2048 -> 512 -> 4` with LayerNorm for XLM-RoBERTa-large)
- **Loss Function**: Multi-Aspect Focal Loss ($\gamma = 1.5$) with smoothed class weights
- **Aspects**:
  - `infra`: Infrastructure, charging stations (SPKLU), range
  - `ekonomi`: Economy, vehicle price, tax, incentives, resale value
  - `kualitas`: Quality, build quality, battery, suspension, ADAS
  - `purnajual`: After-sales, dealer network, spare parts, warranty
- **Classes per Aspect**: `positif`, `netral`, `negatif`, `None`
- See details in [`notebooks/04_kaggle_training_indoroberta_vs_xlmroberta.ipynb`](notebooks/04_kaggle_training_indoroberta_vs_xlmroberta.ipynb) and [`notebooks/05_eval.ipynb`](notebooks/05_eval.ipynb).

## 📊 Performance Metrics

Evaluated using **5-Fold Stratified Cross-Validation** on the 954-comment Pure Human Gold Standard dataset:

| Model | Mean Macro F1 (Active Sentiments) | Mean Macro F1 (All Classes) | Mean Accuracy |
| :--- | :---: | :---: | :---: |
| **IndoRoBERTa-base (110M)** | `0.4820 ± 0.0245` | `0.5988 ± 0.0211` | `0.7937 ± 0.0100` |
| **XLM-RoBERTa-large (550M)** | **`0.5826 ± 0.0338`** | **`0.6666 ± 0.0264`** | **`0.8382 ± 0.0080`** |

## 🥼 Author(s) / Contributor(s)

- Wicaksono Hanif Supriyanto
- Firman Pambudiansyah

## 📚 References & Attribution

- Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa). *ACL 2020*.
- Koto, F., Rahimi, A., Lau, J. H., & Baldwin, T. (2020). IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP. *COLING 2020*.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *ICCV 2017*.
