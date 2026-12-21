# ⚽ FootValue-AI

**A machine learning application that estimates football player market values using season-level performance statistics.**

FootValue-AI predicts a player's estimated market value in euros based on their on-field performance and player context.

## Features

- Separate prediction models for attackers, midfielders and defenders.
- Uses position-specific football statistics, including goals, assists, expected goals, passing, tackling and defensive contributions.
- Considers age, playing time, league and league ranking.
- Interactive web application built with Streamlit.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Joblib
- Pyreadr

## Model

The project uses three position-specific **Gradient Boosting Regressors** trained on historical football statistics and Transfermarkt market valuations.

The target market value is log-transformed during training, and predictions are converted back into euros.

Previous market value is not used as a prediction feature. The model focuses on season-level performance statistics and player context.

## Model Evaluation

A chronological train-test split is used to evaluate performance:

- **Training seasons:** 2017–18 to 2021–22
- **Testing seasons:** 2022–23 and 2023–24

Evaluation metrics include R², Median Absolute Percentage Error (Median APE), and the percentage of predictions within 30% of actual market value.

## Data Sources

- [FBref](https://fbref.com/) – Football performance statistics.
- [Transfermarkt](https://www.transfermarkt.com/) – Historical player market valuations.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/FootValue-AI.git
   ```

2. Navigate to the project folder:

   ```bash
   cd FootValue-AI
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   streamlit run app.py
   ```

## Limitations

Market values are influenced by factors beyond on-field performance, including contract length, reputation, injuries and transfer demand. Since these factors are not directly modelled, predictions should be treated as estimates rather than official valuations.

The current training dataset covers seasons ending 2018–2024. The 2024–25 season was excluded due to data consistency issues.

---

**FootValue-AI** — Exploring the relationship between football performance and player market value using machine learning.
