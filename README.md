\# NewsGuard

\### A Multi-Level Explainable Semantic Framework for Credibility Assessment of Bangla News Articles Using BanglaBERT



NewsGuard is a Bangla news credibility assessment system that combines BanglaBERT-based text classification, semantic similarity retrieval, source identity information, and explainable AI techniques to provide credibility-related insights about Bangla news articles.



The project is developed as an academic thesis project at Daffodil International University.



\---



\## 1. Project Overview



The rapid spread of misleading and fabricated news creates challenges for readers who consume information through online news portals and social media.



NewsGuard aims to support the assessment of Bangla news credibility through multiple analytical components rather than relying only on keyword matching or a simple binary prediction.



The system provides:



\- Bangla news classification using BanglaBERT.

\- Semantic similarity-based news retrieval using multilingual E5.

\- Token-level explanations using SHAP.

\- Publisher/domain identity information.

\- A rule-based multi-level decision engine.

\- An optional AI Overview feature for supplementary news context.



\*\*Important:\*\* NewsGuard is an academic research prototype. Its output is an analytical credibility signal, not a definitive fact-checking verdict.



\## 2. Key Features



\### BanglaBERT Classification

A fine-tuned binary classification model based on the pretrained BanglaBERT encoder.



The classifier predicts two categories:



\- Authentic

\- Negative



The Negative category may include fake news, satire, or clickbait. Therefore, a Negative prediction does not independently prove that an article is fabricated.



\### Semantic News Retrieval

Uses `intfloat/multilingual-e5-small` to generate 384-dimensional semantic embeddings and retrieve potentially related news titles.



The retrieval component uses collected RSS news titles from Prothom Alo and Jago News.



\### Explainable AI

SHAP is integrated to provide token-level explanations that help users understand which parts of an input text influenced the classifier's prediction.



\### Source Identity Information

The system identifies publisher domains and checks whether a supplied source URL matches the expected domain information.



This feature identifies source information; it does not establish that a publisher or individual article is trustworthy.



\### Multi-Level Decision Engine

A rule-based decision engine combines available classification, semantic retrieval, and source identity information to generate credibility-related assessments, evidence information, explanations, and limitations.



\### AI Overview

An optional supplementary feature uses Tavily Search and Google Gemini to generate a short contextual overview and provide relevant source links.



This feature is not a fact-checking component and does not determine whether a news article is true or false.



\## 3. System Architecture



The major components of NewsGuard are:



1\. User Input

2\. Text Preprocessing

3\. BanglaBERT Classification

4\. Semantic Embedding and Retrieval using multilingual E5

5\. SHAP-based Explanation

6\. Source Identity Analysis

7\. Rule-Based Multi-Level Decision Engine

8\. Result Presentation through Flask Web Application

9\. Optional AI Overview



\## 4. Technologies Used



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Deep Learning | PyTorch |

| Transformer Model | BanglaBERT |

| Semantic Retrieval | multilingual-E5-small |

| Explainable AI | SHAP |

| Web Framework | Flask |

| Data Processing | Pandas, NumPy |

| Machine Learning | Scikit-learn |

| Frontend | HTML, CSS, JavaScript, Bootstrap |

| News Collection | RSS Feeds |

| Search API | Tavily |

| Generative AI | Google Gemini |

| Version Control | Git and GitHub |



\## 5. Model and Dataset



\### Dataset



The project uses the `totaldata.csv` file from the following publicly available dataset repository:



Original dataset repository:  

https://github.com/hasansust32/Bangla\_Feke\_News\_Detection



The dataset was cleaned, normalized, and deduplicated before model training.



The original input contained 11,434 rows.The original input contained 11,434 rows. After preprocessing and duplicate removal, 11,322 samples were retained., 11,322 samples were retained.



The data was divided using stratified splitting:



| Dataset Split | Samples |

|---|---:|

| Training | 7,925 |

| Validation | 1,698 |

| Testing | 1,699 |

| \*\*Total\*\* | \*\*11,322\*\* |



The original and prepared dataset files are not included in this repository. Users must obtain the dataset separately and comply with its applicable licensing and usage conditions.



\### BanglaBERT Model



\- Pretrained model: `csebuetnlp/banglabert`

\- Architecture: Frozen pretrained encoder with a trainable classification head

\- Classification type: Binary

\- Maximum sequence length: 128

\- Selected classification threshold: 0.20



\### Semantic Retrieval Model



\- Model: `intfloat/multilingual-e5-small`

\- Embedding dimension: 384

\- Retrieval approach: Semantic similarity between news titles

\- Exploratory similarity threshold: 0.88



The retrieval evaluation used 99 manually labelled candidate pairs, including 6 positive and 93 negative pairs. The similarity threshold is exploratory and has not been established as a universally validated decision boundary.



\## 6. Model Evaluation



The BanglaBERT classifier was evaluated on a held-out test set containing 1,699 samples.



| Metric | Result |

|---|---:|

| Accuracy | 93.05% |

| Negative Precision | 69.95% |

| Negative Recall | 73.40% |

| Negative F1-score | 71.63% |

| Macro F1-score | 83.84% |



A classification threshold of 0.20 was selected using validation data to improve the detection of the Negative class.



These results describe the evaluated dataset and should not be interpreted as guaranteed performance on all Bangla news articles or real-world misinformation.



\## 7. Project Structure



```text

NewsGuard/

│

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

├── .gitattributes

├── .env.example

│

├── credibility/

│   ├── ai\_overview.py

│   ├── decision\_engine.py

│   ├── news\_matcher.py

│   ├── pipeline.py

│   ├── rss\_collector.py

│   └── source\_reliability.py

│

├── explainability/

│   ├── live\_shap.py

│   ├── shap\_explanation.py

│   └── shap\_test.py

│

├── models/

│   └── frozen\_encoder\_baseline/

│

├── preprocessing/

│

├── training/

│

├── reports/

│   └── figures/

│

├── static/

│   ├── css/

│   ├── js/

│   └── images/

│

└── templates/

&#x20;   └── index.html

```



The repository may contain additional development and evaluation scripts.



\## 8. Installation and Setup



\### Prerequisites



\- Python installed on your system.

\- Git.

\- Git LFS.

\- Internet connection for required model downloads and optional API features.



\### Step 1: Clone the Repository



```bash

git lfs install

git clone https://github.com/YOUR\_GITHUB\_USERNAME/NewsGuard-Bangla.git

cd NewsGuard-Bangla

```



Replace `YOUR\_GITHUB\_USERNAME` with the actual GitHub username.



\### Step 2: Create a Virtual Environment



```bash

python -m venv venv

```



Activate it on Windows:



```bash

venv\\Scripts\\activate

```



\### Step 3: Install Dependencies



```bash

python -m pip install --upgrade pip

pip install -r requirements.txt

```



\### Step 4: Configure Environment Variables



Create a `.env` file in the project root using `.env.example` as a template.



Add your own API credentials:



```env

TAVILY\_API\_KEY=your\_tavily\_api\_key

GEMINI\_API\_KEY=your\_gemini\_api\_key

```



Do not publish real API keys or commit the `.env` file.



The AI Overview feature requires these API credentials. The core news analysis pipeline is designed to operate independently of the optional overview feature.



\### Step 5: Run the Application



```bash

python app.py

```



Open the application in your browser:



```text

http://127.0.0.1:5000/

```



\## 9. Model Checkpoint



The trained BanglaBERT checkpoint is maintained under:



```text

models/frozen\_encoder\_baseline/

```



The checkpoint includes the model configuration, tokenizer files, and trained model weights.



Git LFS is used to manage large model files.



\## 10. Limitations



\- The BanglaBERT classifier performs binary classification rather than supervised multi-class credibility classification.

\- The Negative category does not distinguish conclusively between fabricated news, satire, and clickbait.

\- Semantic similarity does not establish that two articles report the same verified event.

\- The current RSS collection covers a limited set of news publishers.

\- Source identity information is not equivalent to independent source reliability verification.

\- The multi-level decision engine uses predefined rules and available evidence; it is not a separately trained multi-class model.

\- AI Overview depends on external APIs and is supplementary contextual information, not evidence of factual correctness.

\- Model performance may vary on unseen topics, domains, writing styles, and news sources.



\## 11. Research Scope



The project focuses on explainable semantic analysis and credibility assessment of Bangla news articles.



It does not implement full claim-level fact verification. Instead, it combines classification, semantic retrieval, source identity information, and explainability to provide supporting analytical signals.



\## 12. Academic Information



\*\*Project Title:\*\*  

A Multi-Level Explainable Semantic Framework for Credibility Assessment of Bangla News Articles Using BanglaBERT



\*\*Institution:\*\* Daffodil International University  

\*\*Department:\*\* Computer Science and Engineering (CSE)



\*\*Research Project:\*\* Undergraduate Thesis



\## 13. Acknowledgements



The project uses the pretrained BanglaBERT model developed by the CSEBUET NLP research community and the multilingual E5 model for semantic representation.



The original Bangla fake news dataset repository is acknowledged in the Dataset section.



\---



\*\*NewsGuard — Supporting Explainable Credibility Assessment of Bangla News.\*\*



