# 🕵️‍♂️ Fake Review Detector

An intelligent system that automatically detects **fake or suspicious product reviews** using machine learning and text analysis.  
This project combines **FastAPI** (for backend API), **Streamlit** (for UI), and **Machine Learning models** (for detection and explanation).

---

## 🚀 Features
- Upload and analyze reviews from CSV files  
- Detect potential fake or spam reviews  
- Explain why a review appears suspicious (text patterns, heuristics, anomalies)  
- Generate detailed reports and visual summaries  
- End-to-end implementation using **FastAPI + Streamlit + ML models**

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A[User Interface<br>(Streamlit Frontend)] -->|Uploads Review CSV / Text| B[FastAPI Backend]
    B -->|Preprocessing + Feature Extraction| C[ML Pipeline]
    C --> D1[Text Analyzer<br>(TF-IDF / SBERT)]
    C --> D2[Behavioral Heuristics<br>(Repetition, Sentiment, Similarity)]
    D1 & D2 --> E[Ensemble Model<br>(LogReg + XGBoost)]
    E -->|Prediction & Explanation| F[Streamlit UI]
    F -->|Shows Flagged Reviews<br>and Summary Table| A
🧩 Explanation
Streamlit Frontend: Lets users upload review data and view flagged results.

FastAPI Backend: Handles requests, runs ML inference, and returns predictions.

ML Pipeline: Uses text embeddings (SBERT / TF-IDF) and heuristic rules.

Ensemble Model: Combines multiple classifiers to detect fake reviews accurately.

Results: Displayed interactively with explanation and downloadable reports.

🧩 Folder Structure
bash
Copy code
Fake_Review_Detector/
├── backend/                # FastAPI backend logic
│   ├── main.py
│   └── tools/              # ML/heuristic helper modules
├── ml_training/            # Model training & evaluation scripts
├── reports/                # Generated CSV reports
├── models/                 # (Ignored) Trained ML models (.pkl, .txt)
├── data/                   # (Ignored) Local datasets for training/testing
├── .venv/                  # (Ignored) Local virtual environment
├── app.py                  # Streamlit frontend UI
├── requirements.txt        # Python dependencies
└── .gitignore              # Ignored files configuration
⚙️ Local Setup
1️⃣ Clone the Repository
bash
Copy code
git clone https://github.com/NallajallaSupreeth/Fake_Review_Detector.git
cd Fake_Review_Detector/Fake_Review_Detector
2️⃣ Create a Virtual Environment
bash
Copy code
python3 -m venv .venv
source .venv/bin/activate  # Mac/Linux
# or
.venv\Scripts\activate     # Windows
3️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt
🧠 How to Run
Start the Backend (FastAPI)
bash
Copy code
uvicorn backend.main:app --reload --port 8000
Start the Frontend (Streamlit)
bash
Copy code
streamlit run app.py
Then open the provided local URL (e.g., http://localhost:8501) in your browser.

🗂️ About Ignored Folders
Folder	Ignored in Git?	Purpose
.venv/	✅ Yes	Local Python environment (recreated via requirements.txt)
data/	✅ Yes	Datasets for training/testing (can be large/private)
models/	✅ Yes	Trained ML models (.pkl, .pt, etc.)

These folders are ignored intentionally to keep the repository lightweight, portable, and platform-independent.

📦 Optional: Recreate Models
If you need the trained models:

Run training scripts in ml_training/

Or download pre-trained models from the link below (if provided):

java
Copy code
📁 Model Download Link (example):
https://drive.google.com/your_model_link_here
🧑‍💻 Author
Nallajalla Supreeth
B.Tech, CSE (AI for Visual Intelligence), KL University
GitHub: @NallajallaSupreeth

🏆 License
This project is released under the MIT License.

🌟 Acknowledgements
Special thanks to the open-source community and libraries such as FastAPI, Streamlit, Scikit-learn, XGBoost, and SBERT for enabling intelligent review analysis.

yaml
Copy code

---

### ✅ Next Step
To add it to your repo:

```bash
echo "<paste the markdown above>" > README.md
git add README.md
git commit -m "Add complete professional README with architecture diagram"
git push origin main
