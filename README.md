# AI-Powered Data Quality Monitor

A lightweight Streamlit application that analyzes CSV datasets for common data quality issues and provides AI-generated explanations using Ollama and Llama 3.2.

---

## Features

* CSV Upload
* Dataset Preview
* Missing Value Detection
* Duplicate Row Detection
* Outlier Detection (IQR Method)
* Invalid Value Detection
* Data Quality Score
* AI-Powered Explanations using Ollama

---

## Project Structure

```text
data-quality-monitor/
├── .venv/
├── app.py
├── requirements.txt
├── sample_dataset.csv
└── README.md
```

---

## Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Ollama
* Llama 3.2 1B

---

## How It Works

1. Upload a CSV dataset.
2. The application analyzes the dataset.
3. Missing values, duplicates, outliers, and invalid entries are detected.
4. A Data Quality Score is generated.
5. The AI model explains the findings and suggests improvements.

---

## Screenshots

### Application Dashboard

![Dashboard](screenshots/dashboard.png)

---

### Data Quality Analysis

![Analysis](screenshots/analysis.png)

---

### AI Explanation Output

![AI Explanation](screenshots/ai_explanation.png)

---

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd data-quality-monitor
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
streamlit run app.py
```

---

## Future Improvements

* PDF Report Generation
* Automatic Data Cleaning
* Custom Validation Rules
* Multi-file Analysis
* Advanced AI Recommendations

---

## Author

Kaustubh Pandey