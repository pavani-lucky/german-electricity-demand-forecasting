# German Electricity Demand Forecasting

This repository contains a complete time-series forecasting case study for German electricity demand. The project compares statistical benchmarks, seasonal autoregressive models, machine-learning regression, and a neural-network model using electricity-load data from January 2015 to September 2020.

The analysis is implemented in the Jupyter notebook:

```text
german_electricity_forecasting_updated-.ipynb
```

## Project objectives

The project aims to:

- retrieve and prepare German hourly electricity-demand data;
- aggregate the hourly series into daily and weekly frequencies;
- explore trend, seasonality, distribution, and calendar patterns;
- test the weekly series for stationarity;
- forecast the final two years using benchmark models;
- identify a SARIMA model through an AIC grid search;
- add Berlin temperature and German public holidays as SARIMAX covariates;
- build leakage-safe feature-based regression models;
- build and tune an hourly LSTM model;
- compare forecast accuracy using MAE, RMSE, and MAPE;
- save figures and result tables for use in the accompanying report.

## Data sources

### Electricity demand

The electricity data are obtained from the Open Power System Data time-series archive:

```text
https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv
```

The notebook uses the following German load variable:

```text
DE_load_actual_entsoe_transparency
```

Only observations from 1 January 2015 onward are retained. The processed dataset contains:

| Frequency | Observations | Period |
|---|---:|---|
| Hourly | 50,400 | January 2015–September 2020 |
| Daily | 2,100 | January 2015–September 2020 |
| Weekly | 301 | January 2015–October 2020 |

### Temperature

Daily Berlin temperature is downloaded through the Open-Meteo historical archive API and aggregated to weekly frequency:

```text
https://archive-api.open-meteo.com/v1/archive
```

Berlin is used as a representative location for German temperature conditions.

### Public holidays

German public-holiday dates are generated using the Python `holidays` package. A weekly holiday-share variable is then created.

## Modelling workflow

### 1. Data preparation and exploratory analysis

The notebook:

- downloads or loads the hourly electricity dataset;
- selects the German electricity-load series;
- converts timestamps to UTC;
- restricts the analysis period;
- converts load values to numeric format;
- fills missing observations using time interpolation;
- creates hourly, daily, and weekly series;
- plots the data at all three frequencies;
- examines the weekly distribution and hourly calendar patterns;
- performs STL decomposition to inspect trend and seasonality.

### 2. Stationarity analysis

The weekly series is assessed using:

- Augmented Dickey–Fuller test;
- KPSS test;
- first differencing;
- seasonal differencing with a 52-week period;
- combined first and seasonal differencing;
- ACF and PACF plots.

The results are saved to:

```text
outputs/tables/stationarity_tests.csv
```

### 3. Benchmark forecasts

The final 104 weeks are reserved as the test set. Four benchmark forecasts are evaluated:

- mean forecast;
- naive forecast;
- drift forecast;
- seasonal-naive forecast with a 52-week seasonal period.

The seasonal-naive model is the strongest weekly benchmark, with an RMSE of approximately **3,006.76 MW** and MAPE of **4.41%**.

### 4. SARIMA

The notebook evaluates every required non-seasonal parameter combination:

```text
p = 0, 1, ..., 6
d = 0, 1, 2
q = 0, 1, ..., 6
```

This produces 147 candidate combinations. The seasonal order is held at:

```text
(P, D, Q, s) = (1, 1, 1, 52)
```

Candidate models are ranked by AIC. The selected specification is:

```text
SARIMA(2, 2, 6)(1, 1, 1, 52)
```

Residuals are assessed using:

- a residual time-series plot;
- residual ACF;
- a histogram with fitted normal density;
- a normal Q–Q plot.

The two-year forecast includes 95% confidence intervals.

### 5. SARIMAX with external variables

The selected autoregressive structure is extended using:

- weekly Berlin mean temperature;
- weekly German holiday share.

Observed test-period temperature is supplied to the model. The resulting prediction is therefore a **conditional or explanatory forecast**, rather than a fully operational forecast based only on information available at the forecast origin.

A covariate-ablation comparison evaluates:

- SARIMA without external variables;
- SARIMAX with temperature;
- SARIMAX with temperature and holidays.

In this run, adding the external variables improved SARIMA accuracy slightly, but both SARIMA and SARIMAX remained substantially less accurate than the seasonal-naive benchmark.

### 6. Feature-based weekly models

The notebook creates leakage-safe predictors including:

- load lags at 1, 2, 3, 4, 12, 26, 52, 53, and 104 weeks;
- lagged rolling load means and standard deviations;
- current and lagged temperature variables;
- lagged rolling temperature means;
- week number and year;
- cyclical weekly variables;
- trend;
- holiday share.

Rolling load features are shifted by one period before calculation so that the current or future target does not enter the predictors.

The candidate algorithms are:

- two Random Forest configurations;
- two Histogram Gradient Boosting configurations.

A chronological 52-week validation period is used for model selection. The selected model is **Random Forest 1**. It then produces a recursive two-year weekly forecast.

Permutation importance is used to assess predictor influence. The most important features in the recorded run include:

- 52-week load lag;
- 104-week load lag;
- 53-week load lag;
- temperature;
- one-week load lag.

### 7. Hourly LSTM

The neural-network model uses hourly electricity demand and calendar covariates.

Each input sample contains the previous:

```text
168 hours
```

The model predicts the following:

```text
24 hours
```

Input variables include:

- scaled electricity load;
- sine and cosine encoding of hour of day;
- sine and cosine encoding of day of week;
- sine and cosine encoding of day of year;
- public-holiday indicator.

The scaler is fitted on the training data only. The notebook compares three LSTM configurations with different hidden sizes, numbers of layers, dropout rates, and learning rates. Early stopping is used to limit overfitting.

The selected network in the recorded run is a one-layer LSTM with 32 hidden units and a learning rate of 0.001.

## Recorded results

| Model | Forecast frequency | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---:|---:|---:|
| Mean | Weekly | 3,788.83 | 4,397.30 | 6.97% |
| Naive | Weekly | 3,783.20 | 4,459.11 | 6.79% |
| Drift | Weekly | 4,339.89 | 5,117.96 | 8.05% |
| Seasonal Naive | Weekly | 2,318.52 | 3,006.76 | 4.41% |
| SARIMA | Weekly | 7,956.99 | 9,269.08 | 14.96% |
| SARIMAX: temperature and holidays | Weekly | 7,467.23 | 8,656.19 | 14.04% |
| Random Forest 1 | Weekly | 2,363.72 | 3,115.96 | 4.56% |
| LSTM | Hourly, 24-hour-ahead | 1,699.95 | 2,583.46 | 3.23% |

> **Important:** The LSTM is evaluated at hourly frequency, whereas the remaining models are mainly evaluated at weekly frequency. Its error values should not be treated as a direct like-for-like ranking against the weekly models without aggregation to a common frequency and forecast design.

Among the directly comparable weekly forecasts, the seasonal-naive model performs best in the recorded run. The Random Forest is close but does not improve on the seasonal-naive RMSE. This demonstrates the strength of yearly seasonality in German weekly electricity demand.

## Installation

Python 3.10 or later is recommended.

Install the required packages with:

```bash
pip install pandas numpy matplotlib scipy statsmodels scikit-learn requests holidays torch jupyter
```

A CUDA-enabled GPU is optional. The notebook automatically uses CUDA when available and otherwise runs on CPU.

## Running the project locally

Clone the repository:

```bash
git clone https://github.com/pavani-lucky/german-electricity-demand-forecasting.git
cd german-electricity-demand-forecasting
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy matplotlib scipy statsmodels scikit-learn requests holidays torch jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open and run:

```text
german_electricity_forecasting_updated-.ipynb
```

Run the cells from top to bottom. The notebook downloads the required datasets when local copies are not available.

## Running in Google Colab

1. Upload the notebook to Google Colab.
2. Select **Runtime > Change runtime type**.
3. Choose a GPU runtime for faster LSTM training, when available.
4. Run all cells in order.
5. Download the generated `outputs` folder after completion.

The SARIMA grid search is computationally expensive because it fits all 147 required parameter combinations. Results are cached in:

```text
outputs/tables/sarima_grid_results.csv
```

If this file already exists, the notebook loads it instead of repeating the full search.

## Reproducibility and data-leakage controls

The notebook includes several controls to improve reproducibility and validity:

- random seeds are fixed at 42 for Python, NumPy, and PyTorch;
- chronological train, validation, and test splits are used;
- the final two years are held out for forecasting;
- the scaler for the LSTM is fitted only on training observations;
- load rolling features are shifted before calculation;
- recursive weekly forecasts use prior predictions rather than actual future load;
- observed future temperature is explicitly identified as conditional information;
- SARIMA grid-search results are cached to avoid unnecessary repeated computation.

## Limitations

- Berlin temperature is only a proxy for national German weather conditions.
- Observed test-period temperature is not a true operational future covariate.
- The weekly dataset is relatively small for machine-learning models after long lags are introduced.
- The fixed seasonal SARIMA structure may restrict the search space.
- Structural changes, unusual weather, energy-market changes, and the COVID-19 period may affect forecast stability.
- The hourly LSTM and weekly models use different forecast frequencies and should be compared only after harmonising their evaluation setup.
- Public holidays and temperature alone may not capture industrial activity, electricity prices, renewable generation, or regional variation.

## Possible improvements

Future development could include:

- population-weighted temperatures from several German cities;
- operational weather forecasts instead of observed future temperature;
- rolling-origin time-series cross-validation;
- direct multi-step weekly machine-learning models;
- broader tuning of SARIMA seasonal parameters;
- Fourier terms or dynamic harmonic regression;
- XGBoost, LightGBM, or CatBoost models;
- probabilistic machine-learning and neural-network forecasts;
- aggregation of hourly LSTM predictions to weekly frequency for fair comparison;
- additional covariates such as electricity price, industrial production, renewable generation, and lockdown indicators;
- automated tests and a dedicated `requirements.txt` file.

## Academic use

This repository supports the Time Series Modelling Case Study. The notebook contains the modelling pipeline, figures, numerical outputs, and evaluation results used in the associated report. Users should run the complete notebook before submission and confirm that all reported values match the generated output files.
