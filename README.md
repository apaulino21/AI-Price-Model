# AI-Price-Model
An AI-powered assistant for computer price visibility and estimation. This project develops a **Random Forest Regressor** model to accurately predict the market price of computers (laptops, desktops, etc.) based on key hardware specifications, market data, and performance benchmarks.

## Project Goal

The primary objective is to build a robust machine learning pipeline capable of:

1.  **Cleaning and harmonizing** highly messy, real-world marketplace data.
2.  **Enriching** the dataset by integrating external CPU and GPU performance benchmarks.
3.  **Predicting** the mean price of a computer product in euros (€) given its specifications.
4.  **Providing a user interface (Gradio)** for interactive price prediction.

## Technology and Dependencies

The project is built using Python and the following key libraries:

| Category | Library | Purpose |
| :--- | :--- | :--- |
| **Data Science** | `pandas`, `numpy` | Data manipulation and cleaning. |
| **Fuzzy Matching** | `rapidfuzz` | Accurate string matching for CPU/GPU normalization. |
| **Machine Learning** | `scikit-learn` | Preprocessing, pipeline, and the Random Forest Regressor model. |
| **Visualization** | `matplotlib`, `seaborn` | Exploratory Data Analysis (EDA) and feature importance plots. |
| **Web Interface** | `gradio` | Creating the interactive price prediction chatbot. |

## 🗃️ Data & Methodology

The model uses three primary datasets:

1.  `db_computers_2025_raw.csv` (Raw marketplace data).
2.  `db_cpu_raw.csv` (External PassMark CPU Benchmarks).
3.  `db_gpu_raw.csv` (External PassMark G3D Benchmarks).

### Data Cleaning Highlights

The raw data was extremely noisy and heterogeneous. Key preprocessing steps include:

* **Target Cleaning:** Converting price ranges (e.g., '1.026,53 € – 2.287,17 €') into a single numerical mean price in euros (`price_eur`).
* **Fuzzy Matching:** Using the `rapidfuzz` library to match messy, non-standardized CPU and GPU names from the marketplace (e.g., 'Intel Core i7-13700H') to the official benchmark names in the external datasets, allowing the model to use the numerical **CPU Mark** and **GPU Mark** scores as powerful features.
* **Imputation:** Filling missing values using the median for numerical features and the most frequent category for categorical features, grouped by product type.
  
## Predictive Model Performance

A complete machine learning pipeline was constructed, including `StandardScaler` for numerical features and `OneHotEncoder` for categorical features, feeding into a `RandomForestRegressor` (300 estimators).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | **$\approx 383 \text{ €}$** | The model's average prediction error is $\approx 383 \text{ €}$. Given the average price of $\approx 1200\text{–}1500 \text{ €}$ and the noise in the data, this is an acceptable error rate of around 20–25%. |
| **R-squared ($R^2$)** | **$\approx 0.662$** | The model explains approximately **$66.2\%$** of the variance in computer prices, indicating strong predictive power despite the dataset's complexity and high level of missing information. |

### Feature Importance

Through **Permutation Importance**, the model identified the features that contribute most significantly to price prediction. The most critical features are:

1.  **`cpu_mark`**: The numerical performance score of the processor.
2.  **`gpu_mark`**: The numerical performance score of the graphics card.
3.  **`ssd_gb`**: The capacity of the SSD storage.

This aligns with domain knowledge, as CPU and GPU are typically the most expensive components, especially in high-end or gaming machines.

## Usage (Gradio Chatbot)

The core output of this project is an interactive price prediction interface built with **Gradio**.

To run the application:

1.  Ensure you have the data files (`db_computers_2025_raw.csv`, `db_cpu_raw.csv`, `db_gpu_raw.csv`) in the same directory as your Python script (`ai_final_group_project_mica.py`).
2.  Execute the script:
    ```bash
    python ai_final_group_project_mica.py
    ```
3.  The console will output a local URL and potentially a public share link (if running in Colab/Jupyter) where you can access the interface.
4.  Use the sliders and dropdowns in the interface to configure a computer and get an **Estimated Price** and a breakdown of the **Feature Importance**.
