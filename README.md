# Pricelytics AI

🔗 Live demo: https://pricelytics-ai-14.streamlit.app


**Causal machine learning for pricing decisions.** Pricelytics AI estimates how a change in price really affects demand (price elasticity) using Double Machine Learning, then simulates pricing scenarios and recommends a profit-maximizing price. A Gemini-powered chatbot explains the results in plain language.

<!-- Add a screenshot of the Home page here -->
<!-- ![Home page](screenshots/home.png) -->

## Why this project?

Prices and sales are tangled together. Retailers often raise prices when demand is already high, so a simple regression of sales on price can make customers look *less* price-sensitive than they really are. Pricelytics AI uses Double Machine Learning (DML) to remove that bias and estimate the causal effect of price on demand.

## Key results (soft drinks category)

| Method | Elasticity | 95% CI |
|---|---|---|
| Naive regression | -0.211 | -0.244 to -0.178 |
| Within-product regression | -2.670 | -2.820 to -2.519 |
| Within-product + controls | -1.914 | -2.067 to -1.762 |
| **Double Machine Learning** | **-1.512** | **-1.675 to -1.349** |

Interpretation: a 1% price increase is associated with roughly a 1.5% decrease in demand, under the model's assumptions and measured controls.

**Validation**
- **Placebo test:** with shuffled prices the estimate is 0.005 (95% CI -0.068 to 0.078), close to zero as expected.
- **Synthetic data test:** the model recovered -1.950 against a known true value of -2.000.

## Features

- **Causal elasticity estimation** with Double Machine Learning (EconML).
- **Price optimization:** simulates price changes within ±20% of the current price and recommends the profit-maximizing price for a user-entered cost.
- **Confidence-interval analysis:** shows how the recommended price range shifts across the elasticity confidence limits.
- **Interactive charts** for demand, revenue and profit.
- **PriceBot:** a Gemini-powered chatbot that answers questions about the model and the latest optimizer result, with a rule-based fallback if the API is unavailable.

## Tech stack

Python, Pandas, NumPy, scikit-learn, EconML, Matplotlib, Streamlit, Google Gemini API (`google-genai`).

## Data

The analysis uses the **Dunnhumby "The Complete Journey"** retail dataset (historical US grocery transactions), filtered to the soft drinks category and aggregated to a product-week level.

- The raw files are **not** included in this repository. Download the dataset from its original source and place the CSV files in `data/raw/`.
- `data/processed/soft_drinks_weekly.csv` is the processed product-week table used for modelling.
- Prices in the app's INR scenarios are hypothetical, because the dataset contains historical US prices.

## Project structure

```
├── website.py              # Streamlit web app (Home, Price Optimization, DML Analysis, chatbot)
├── dml_model.py            # Double ML elasticity estimation
├── price_optimizer.py      # Price simulation and optimization
├── build_dataset.py        # Builds the modelling dataset from the raw files
├── data_validation.py      # Data validation checks
├── dataset_quality.py      # Dataset quality checks
├── transaction_analysis.py # Exploratory transaction analysis
├── inspect_data.py         # Data inspection helpers
├── inspect_anomalies.py    # Anomaly inspection
├── check_packages.py       # Checks that required packages are installed
├── requirements.txt        # App dependencies
└── data/processed/         # Processed modelling data
```

## Screenshots

### Home
![Home page](screenshots/home.png)

### Price Optimization
![Price optimization results](screenshots/optimization.png)

### DML Analysis
![DML analysis](screenshots/dml-analysis.png)

### PriceBot (Gemini chatbot)
![Chatbot](screenshots/chatbot.png)

## Run it locally

1. Clone the repository and open the folder:
   ```bash
   git clone https://github.com/MrithulaSenthilkumar/pricelytics-ai.git
   cd pricelytics-ai
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   To re-run the modelling scripts, also install `econml` and `scikit-learn`.
3. *(Optional)* Enable the Gemini chatbot. Create `.streamlit/secrets.toml`:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
   Without a key, the chatbot uses its built-in rule-based answers.
4. Start the app:
   ```bash
   streamlit run website.py
   ```

## Limitations

- The model adjusts only for **measured** control variables; unobserved confounders may still bias the estimate.
- The data are historical US retail transactions for one product category.
- Recommendations are model-based estimates, not guaranteed business outcomes. The optimizer is limited to ±20% of the current price and uses a user-assumed product cost.

## Author

**Mrithula Senthilkumar**