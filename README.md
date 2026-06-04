# DP World ML Scientist Candidate Submission: Container Yard Placement

This repository contains my submission for the DP World Container Yard Placement Technical Assessment. 
Instead of a static manual heuristic, I have delivered a **Supervised Machine Learning Strategy (RandomForestRegressor)** trained on the simulation data to dynamically predict and avoid reshuffles.

## 🚀 How to Clone and Setup

**1. Clone the repository / Unzip the folder:**
```bash
git clone <your-repo-link>
cd hiring_assignment_candidate_v2/hiring_assignment_candidate_v2
```

**2. Create a Virtual Environment (Optional but recommended):**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

**3. Install Requirements:**
Because this is a Machine Learning approach, it natively utilizes `scikit-learn`.
```bash
pip install scikit-learn
```

---

## ⚙️ How to Run the Strategy

To evaluate the ML Model on the `test` data natively using the provided evaluation scaffold:

```bash
python -m src.run --strategy solution.my_strategy.MyStrategy --data-dir data/test -o results/results.json -v
```

*Note: The model (`model.pkl`) evaluates tens of thousands of ML predictions under the hood for maximum slot optimization! The simulation on the 20,000 test events takes roughly 10-12 minutes to output its final score.*

---

## 📂 Basic Idea About Files & Codebase Flow

The core of our ML placement strategy lives entirely inside the `solution/` directory. Here is the flow of how the solution was designed and how it works:

### 1. Data Generation (`solution/data_generator_strategy.py` & `generate_training_data.py`)
Because we wanted to use Machine Learning, we first needed a dataset mapping yard state features to their actual reshuffle penalty. 
- The **Data Generator Strategy** hooks into the existing simulator and processes the 20-day `train` data.
- When placing containers, it mathematically extracts features (time gaps between standard arrival and lower containers, stack height, block utilization).
- When a container is retrieved, it traces back its previous features and merges them with the *Actual Reshuffles Caused*, saving this into `training_data.csv`.

### 2. Model Training (`solution/train_model.py`)
- Reads the generated `training_data.csv` mapping.
- Utilizing `scikit-learn`, we trained a `RandomForestRegressor` to correlate these specific yard features to exactly how many reshuffles they will intuitively cause.
- The learned weights were exported to a pickled binary file: `model.pkl`.

### 3. The Live ML Solution (`solution/my_strategy.py`)
This is the core interface DP World executes.
- **Initialization:** Loads our trained `model.pkl` into memory.
- **Placement (Inference):** For every incoming container, it scopes out all available top-level slots across the 10 blocks. 
- It extracts the placement features for all candidates, runs `model.predict(features)` in a rapid loop, and selects the slot with the **lowest Expected Reshuffles**.

### Further Reading
For deeper insights spanning time complexity, references to modern predictive Terminal Operating Systems (TOS), and algorithm architectures, please see `docs/design.md`.
