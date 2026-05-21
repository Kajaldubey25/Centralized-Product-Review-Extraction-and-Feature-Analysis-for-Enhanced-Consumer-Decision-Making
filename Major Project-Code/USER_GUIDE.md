# User Guide — BA-CNN Product Recommendation System

This guide explains how to unpack, install, run, and use the **Centralized Product Review Extraction and Feature Analysis** web application on **macOS** and **Windows**. The app is a Flask interface that serves personalized product recommendations using sentiment analysis and collaborative filtering.

---

## Quick start (choose your operating system)

### macOS — full workflow

1. **Install Python 3.10 or 3.11** from [python.org/downloads](https://www.python.org/downloads/) if you do not already have it. In Terminal, check:
   ```bash
   python3 --version
   ```
2. **Unzip** the shared archive (e.g. `NTCC_Project.zip`) and open Terminal:
   ```bash
   cd ~/Downloads/NTCC_Project
   ```
   Use the real path where you extracted the folder.
3. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   Your prompt should show `(.venv)`.
4. **Install dependencies** (first run may take several minutes):
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. **Verify installation:**
   ```bash
   python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
   ```
6. **Start the server** from the project root (same folder as `app.py`):
   ```bash
   python app.py
   ```
7. **Open the app** in Safari, Chrome, or Firefox: **http://127.0.0.1:5000**

   If you see “Address already in use” on port 5000 (common on macOS because of AirPlay Receiver), use port 5001 instead:
   ```bash
   python -c "from app import app; app.run(host='127.0.0.1', port=5001)"
   ```
   Then open **http://127.0.0.1:5001**.

8. **Stop the server:** press **Ctrl+C** in Terminal.

---

### Windows — full workflow

1. **Install Python 3.10 or 3.11** from [python.org/downloads](https://www.python.org/downloads/). On the installer screen, enable **“Add python.exe to PATH”**, then finish setup. Open **Command Prompt** or **PowerShell** and check:
   ```cmd
   python --version
   ```
   If `python` is not found, try:
   ```cmd
   py --version
   ```
   Use `py` instead of `python` in the steps below when needed.

2. **Unzip** `NTCC_Project.zip` (right-click → **Extract All…**). Example folder:
   ```
   C:\Users\YourName\Downloads\NTCC_Project
   ```

3. **Open a terminal in that folder:**
   - **File Explorer:** open the `NTCC_Project` folder, click the address bar, type `cmd`, press Enter; or
   - **PowerShell:** `cd C:\Users\YourName\Downloads\NTCC_Project`

4. **Create and activate a virtual environment:**

   **Command Prompt:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   **PowerShell:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation with an execution policy error, run once (current user only):
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
   Then run `Activate.ps1` again. The prompt should show `(.venv)`.

5. **Install dependencies:**
   ```cmd
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. **Verify installation:**
   ```cmd
   python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
   ```

7. **Start the server** from the project root (folder containing `app.py`):
   ```cmd
   python app.py
   ```

8. **Open the app** in Edge or Chrome: **http://127.0.0.1:5000**

   If port 5000 is busy:
   ```cmd
   python -c "from app import app; app.run(host='127.0.0.1', port=5001)"
   ```
   Then open **http://127.0.0.1:5001**.

9. **Stop the server:** press **Ctrl+C** in the terminal window.

---

## What the application does

- Accepts a **user ID** from the review dataset and returns **top 5 product recommendations**.
- Ranks products using **positive sentiment** from review text (BA-CNN–style hybrid analysis).
- Lets you **filter by product category** (optional).
- Shows an **analytics panel** (total recommendations, popular categories, recent searches).
- Exposes **REST API** endpoints for programmatic access.

---

## Share package contents

The zip you received is meant to run without the original developer machine’s virtual environment. It includes:

| Included | Purpose |
|----------|---------|
| `app.py`, `model.py` | Web server and recommendation logic |
| `requirements.txt` | Python packages to install locally |
| `data/sample30.csv` | Product review dataset |
| `pickle_files/*.pkl` | Trained models and vectorizers |
| `templates/index.html` | Web UI |
| `analysis.ipynb` | Optional: retrain or export `user_final_rating.pkl` |
| `USER_GUIDE.md` | This file |

**Not included (you create these on your PC):** `.venv` / `venv`, `__pycache__`, `.git`. After unzip, always run `pip install -r requirements.txt` in a new virtual environment.

---

## System requirements

| Requirement | Details |
|-------------|---------|
| **OS** | Windows 10/11 or macOS 11+ (Linux also works with the macOS-style commands) |
| **Python** | 3.10 or 3.11 (64-bit recommended) |
| **RAM** | At least 4 GB |
| **Disk** | ~200 MB for project data; ~500 MB–1 GB after `pip install` |
| **Browser** | Chrome, Firefox, Edge, or Safari |
| **Internet** | Required on first run (NLTK downloads, spaCy model in `requirements.txt`, CDN for Bootstrap/Chart.js) |

---

## Project layout

```
NTCC_Project/
├── app.py                 # Flask web server and routes
├── model.py               # Recommendation and sentiment logic
├── requirements.txt       # Python dependencies
├── USER_GUIDE.md          # This guide
├── data/
│   ├── sample30.csv       # Product review dataset (required)
│   └── Data+Attribute+Description.csv
├── pickle_files/          # Trained models and vectorizers
│   ├── count_vector.pkl
│   ├── tfidf_transformer.pkl
│   ├── model.pkl
│   └── ...
├── templates/
│   └── index.html         # Web UI
├── checkpoints/           # Optional training checkpoint
└── analysis.ipynb         # Notebook to train/export models (optional)
```

**Required at runtime:** run all commands from the folder that contains `app.py`, with `data/sample30.csv`, `pickle_files/*.pkl` (at minimum `count_vector.pkl`, `tfidf_transformer.pkl`, `model.pkl`), and `templates/index.html` present.

---

## Detailed installation

### Step 1 — Unzip and go to the project root

**macOS (Terminal):**
```bash
cd /path/to/NTCC_Project
ls app.py model.py requirements.txt
```
You should see `app.py` listed.

**Windows (Command Prompt):**
```cmd
cd C:\path\to\NTCC_Project
dir app.py
```

### Step 2 — Virtual environment

| Step | macOS / Linux | Windows (CMD) | Windows (PowerShell) |
|------|---------------|---------------|----------------------|
| Create venv | `python3 -m venv .venv` | `python -m venv .venv` | `python -m venv .venv` |
| Activate | `source .venv/bin/activate` | `.venv\Scripts\activate.bat` | `.venv\Scripts\Activate.ps1` |
| Deactivate | `deactivate` | `deactivate` | `deactivate` |

Do **not** copy a `.venv` folder from another computer; create a fresh one on each machine.

### Step 3 — Install Python packages

With the virtual environment **activated**:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs Flask, pandas, scikit-learn, NLTK, spaCy, and the English spaCy model (`en_core_web_sm`) referenced in `requirements.txt`.

**If spaCy reports a missing model:**

```bash
python -m spacy download en_core_web_sm
```

### Step 4 — First-run downloads

The first time `model.py` loads, NLTK downloads tokenizers and corpora to your user profile. This is automatic and can take 1–2 minutes. Ensure you have internet access.

### Step 5 — Verify

```bash
python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
```

Expected output: `OK`

---

## Running the application

### Start the server

From the project root, with venv activated:

```bash
python app.py
```

Expected output (similar):

```
 * Serving Flask app 'app'
 * Debug mode: off
 * Running on http://127.0.0.1:5000
```

### Open the web interface

| Platform | URL |
|----------|-----|
| All | http://127.0.0.1:5000 or http://localhost:5000 |

### Stop the server

Press **Ctrl+C** in the terminal (macOS and Windows).

### Alternative port (5000 busy)

**macOS — disable AirPlay on port 5000 (optional):**  
System Settings → General → AirDrop & Handoff → turn off **AirPlay Receiver**.

**Any OS — run on port 5001:**

```bash
python -c "from app import app; app.run(host='127.0.0.1', port=5001)"
```

Then use **http://127.0.0.1:5001**.

**macOS / Linux — Flask CLI:**

```bash
export FLASK_APP=app.py
flask run --port 5001
```

**Windows CMD:**

```cmd
set FLASK_APP=app.py
flask run --port 5001
```

**Windows PowerShell:**

```powershell
$env:FLASK_APP="app.py"
flask run --port 5001
```

---

## Using the web application

### Generate recommendations

1. Open the home page in your browser.
2. In **Enter Your Username**, type a valid user ID (see below).
3. Optionally choose **Filter by Category** (or **All Categories**).
4. Click **Generate**.

### View results

After a successful request:

- **Analysis Result** — summary message.
- **Analysis Dashboard** — Sentiment, Product Ratings, Features tabs.
- **Recommended products table** — product name, brand, category, sentiment, and related fields.

### Quick try

Click a sample username (e.g. `walker557`, `kimmie`, `rebecca`, `dorothy w`), then **Generate**.

### Analytics panel

The left **Analytics Dashboard** updates per session (resets when you restart the server).

### Invalid username

Message: *No user data available in our federated learning network…*

Use an ID from the table below **exactly** (including spaces, e.g. `dorothy w`).

---

## Valid user IDs

| User ID |
|---------|
| `00sab00` |
| `1234` |
| `zippy` |
| `zburt5` |
| `joshua` |
| `dorothy w` |
| `rebecca` |
| `walker557` |
| `samantha` |
| `raeanne` |
| `kimmie` |
| `cassie` |
| `moore222` |

---

## REST API (optional)

### Get recommendations (JSON)

```http
GET /api/recommend/<user_name>?category=<optional_category>
```

**macOS / Linux (curl):**

```bash
curl "http://127.0.0.1:5000/api/recommend/joshua"
curl "http://127.0.0.1:5000/api/recommend/joshua?category=Beauty"
```

**Windows (curl in Command Prompt or PowerShell):** same commands if [curl](https://curl.se/windows/) is available.

**Windows PowerShell (without curl):**

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/recommend/joshua"
```

**Success:** JSON with `success: true` and a `products` array.  
**Invalid user:** `success: false`, `error: Invalid user ID`.

### Session analytics

```bash
curl "http://127.0.0.1:5000/api/analytics"
```

---

## Full recommendation matrix (optional)

The file `pickle_files/user_final_rating.pkl` stores collaborative-filtering scores. If it is **missing**, the app still runs but may use **fallback recommendations** until you generate the file:

1. Install Jupyter: `pip install notebook`
2. From the project root: `jupyter notebook analysis.ipynb`
3. Run cells that build `user_final_rating` and save to `pickle_files/user_final_rating.pkl`
4. Restart `python app.py`

---

## Troubleshooting

| Problem | macOS | Windows |
|---------|-------|---------|
| **`python` / `python3` not found** | Install from python.org; use `python3` | Reinstall Python with **Add to PATH**; try `py` |
| **`ModuleNotFoundError`** | Activate `.venv`, run `pip install -r requirements.txt` | Same |
| **PowerShell: script disabled** | N/A | `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| **`Can't find model 'en_core_web_sm'`** | `python -m spacy download en_core_web_sm` | Same |
| **Port 5000 in use** | Use port 5001 or disable AirPlay Receiver | Use port 5001; close other app on 5000 |
| **Slow first request** | Normal (NLTK/spaCy/models loading) | Same |
| **`No user data available`** | Use exact user ID from table | Same |
| **Empty recommendations** | Generate `user_final_rating.pkl` via notebook | Same |
| **Pickle / file errors** | Run commands from folder containing `app.py` | Same; avoid running from `Downloads` subfolders by mistake |
| **Charts broken** | Check internet (CDN assets) | Same |
| **Antivirus blocks pip** | Allow Python in security settings | Temporarily allow or use trusted network |

---

## Quick reference cheat sheet

**macOS**

```bash
cd /path/to/NTCC_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
# Browser: http://127.0.0.1:5000
```

**Windows (Command Prompt)**

```cmd
cd C:\path\to\NTCC_Project
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python app.py
REM Browser: http://127.0.0.1:5000
```

**Typical workflow:** unzip → create venv → `pip install` → `python app.py` → browser → valid user ID → **Generate** → review top 5 products and dashboard.

---

## Optional files

- **`analysis.ipynb`** — training, exploration, exporting pickle files.
- **`checkpoints/`** — saved model checkpoint (not required for the web app alone).

For research background, see the project paper and author information on the application home page.
