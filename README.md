# ⚽ xValue - Footballer Market Value Predictor

A statistics-based machine learning project that predicts a football player's market value (€) using their on-field performance statistics from a single season, along with age, playing time, and league context.

The model relies on football performance data and contextual features rather than previous market values, transfer fees, or manually assigned player ratings. Separate models are used for attackers, midfielders, and defenders. Goalkeepers are not included.

🔗 **[Try the live app](https://footvalue-ai.streamlit.app)**

![FootValue AI app screenshot](footvalue-ai.png)

## Features

- Predicts estimated player market value in euros.
- Separate prediction models for attackers, midfielders and defenders.
- Uses position-specific football statistics, including goals, assists, expected goals, passing, tackling and defensive contributions.
- Considers age, playing time, league and league ranking.
- SHAP explanations that show which statistics raised or lowered each estimate.
- Interactive web application built with Streamlit.

## Supported Leagues
- Premier League(England)
- La Liga(Spain)
- Bundesliga(Germany)
- Serie A(Italy)
- Ligue 1(France)

## Tech Stack

- **Python** – Core programming language
- **Pandas & NumPy** – Data processing
- **Scikit-learn** – Machine learning
- **Joblib** – Saving and loading trained models
- **Streamlit** – Web application
- **Pyreadr** – Reading R data files (.rds)
- **SHAP** – Explaining individual predictions

## Model

The project uses **Gradient Boosting Regressors** to predict player market values.

Gradient Boosting builds an ensemble of decision trees sequentially, with each new tree attempting to correct errors made by the previous ones. It was chosen because it can capture non-linear relationships between player statistics and market value.

Three separate models are trained:
- Attacker Model
- Midfielder Model
- Defender Model

This allows each model to focus on statistics relevant to its position rather than applying the same features to every player.

## Feature Engineering

Several steps are used to prepare the input data:

- **Per-90 statistics:** Counting statistics are converted into per-90-minute values to make comparisons between players with different playing times fairer.
- **Playing time:** Minutes played are represented as a share of the available league minutes. This helps the model account for a player's involvement and potential importance within the team, as players who feature more regularly are generally more established and trusted by their clubs. 
- **League encoding:** One-hot encoding represents league information through binary indicator columns, with Ligue 1 as the reference category. This helps the model account for differences in market-value patterns between leagues, as players in leagues such as the Premier League can have different market valuations due to differences in financial strength and market conditions.
- **Club ranking:** A normalized league-position percentile represents the club's standing within its domestic league, allowing the model to account for differences in club performance.
- **Target transformation:** Market values are log-transformed during training to help the model handle the wide range of player valuations.

## Statistics used by position

The models use position-specific football statistics.

**Attackers**

- Non-penalty goals and expected goals (npxG)
- Assists and expected assisted goals (xAG)
- Shots and shots on target
- Key passes
- Successful take-ons
- Touches in the opposition penalty area
- Crosses into penalty area
- Fouls drawn

**Midfielders**

- Non-penalty goals and assists
- Expected assisted goals (xAG)
- Key passes
- Completed passes
- Accurate long balls
- Touches in the opposition penalty area
- Pass completion percentage
- Tackles and interceptions
- Recoveries
- Passes into the penalty area

**Defenders**

- Tackles won and interceptions
- Clearances and blocks
- Aerial duel win percentage
- Completed passes
- Accurate long balls
- Pass completion percentage
- Crosses into penalty area
- Times dribbled past
- Recoveries
- xG conceded per 90 while the player is on the pitch (onxGA/90)

## Data Leakage Prevention and Validation

To evaluate how the models perform on unseen seasons, a chronological train-test split is used.

- **Training data:** Seasons ending from 2018 to 2022.
- **Testing data:** Seasons ending in 2023 and 2024.

This approach ensures that the test seasons come after the training seasons, providing a more realistic evaluation of predictions on future data.

**GroupKFold Cross-Validation:** Five-fold GroupKFold cross-validation is used, grouping records by player so that all seasons belonging to the same player remain in the same fold. In each iteration, the model is trained on four folds and validated on the remaining fold. This prevents player records from appearing in both training and validation sets, providing a more reliable assessment of how well the model generalizes to unseen players.

Previous market value is not used as a model input. The models rely on player performance and other contextual features.

## Model Evaluation

The following metrics are used:

- **R² Score:** Measures how well the model explains the variation in market values. A higher score indicates a better fit.
- **Median Absolute Percentage Error (Median APE):** Measures the median percentage difference between predicted and actual market values. Lower is better.
- **Within 30%:** Measures the percentage of predictions that fall within 30% of the actual market value. Higher is better.

R² is calculated on the log-transformed target, while percentage-based error metrics are calculated using the original market values.

## Model Performance Results

The following results are obtained using a chronological test set containing player records from seasons ending in 2023 and 2024, across all five supported leagues.

| Model | Test Samples | R² Score | Median APE | Within 30% |
|---|---:|---:|---:|---:|
| Attacker | 808 | 0.744 | 37.9% | 40.1% |
| Midfielder | 1,122 | 0.723 | 37.9% | 40.5% |
| Defender | 1,414 | 0.682 | 39.9% | 36.4% |

These metrics evaluate the models on seasons that were not included in their chronological training data. R² is calculated on the log-transformed market values, while Median APE and Within 30% are calculated using the original market values.

## Explainability

Each prediction in the app comes with a SHAP (SHapley Additive exPlanations) chart. It shows how much each statistic pushed the estimate above or below that of a typical player in the training data. League and season are combined into a single factor, and the chart shows the largest effects first.
Because the model works on log values, effects are shown as percentage changes, and they multiply rather than add up to the final estimate.

![SHAP Explainations](SHAP.png)

## Data Sources

- [FBref](https://fbref.com/) – Football performance statistics.
- [Transfermarkt](https://www.transfermarkt.com/) – Historical player market valuations.
- League standings: Club positions used to calculate league ranking.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/soh4n66/footballer-market-value-predictor.git
   ```

2. Navigate to the project folder:

   ```bash
   cd footballer-market-value-predictor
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

The current training dataset covers seasons ending 2018–2024. The 2024–25 season was excluded due to data consistency issues. As a result, the estimates reflect 23-24 market conditions and do not account for the recent market inflation.

---

**Built as a machine learning project exploring the relationship between football performance and player market value.**
