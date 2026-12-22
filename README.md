# Solar energy forecasting in the Netherlands

Code for my master's thesis (Tilburg University, 2024): A comparative approach to solar energy forecasting in The Netherlands: an evaluation of machine learning, deep learning, and hybrid models.

Thesis: [Tilburg University repository](https://arno.uvt.nl/show.cgi?fid=187689)

## Question

Is there an increase in performance when predicting solar power in the Netherlands when one increases the complexity of the used model? 

Does increasing complexity also assure higher accuracy over longer prediction horizons?

Short answer: not clearly. At 1 hour the simple GBT is best (about 44 MW MAE). At 12 and 24 hours the hybrid XGBoost-GRU is slightly best (univariate), but all models are within about 98 to 107 MW.

## Data

ENTSO-E (solar generation data) + KNMI (weather data) --> 3 scripts --> one csv

Period: January 1, 2021, to October 15, 2024

## Method
- Models: GBT, LSTM, CNN-LSTM, XGBoost-GRU (simple averaging)
- Split: Train (2021-01-01 - 2023-04-11), Val (2023-04-12 - 2024-01-12), Test (2024-01-13 - 2024-10-15)
- Metrics: MAE, RMSE, MAPE
- Reference model: GBT (called the baseline in the thesis)
- Naive baseline: the previous hour (persistence)

## Repo structure
- `notebooks/complete_code.ipynb` (main analysis)
- `notebooks/daytime_only.ipynb` (Table 7)
- `scripts` --> contains 3 files creating the dataset
- `src/functions.py` --> contains the main functions used in the project (will be added to)
- `configs/best_params.json` --> contains the best hyperparameters for the models 

## Results
Test MAE in MW (lower is better). Numbers are from the thesis (Tables 5 and 6). The naive baseline was added after submission.

| Model | Input | 1h MAE | 12h MAE | 24h MAE |
|-------|-------|--------|---------|---------|
| Naive (persistence) | none | 84.39 | not done | not done |
| GBT | multivariate | 44.35 | 101.16 | 102.29 |
| LSTM | multivariate | 47.96 | 99.67 | 106.87 |
| CNN-LSTM | multivariate | 56.92 | 101.94 | 103.43 |
| XGBoost-GRU | multivariate | 52.11 | 101.78 | 103.30 |
| GBT | univariate | 43.80 | 100.27 | 102.32 |
| LSTM | univariate | 47.06 | 99.28 | 101.64 |
| CNN-LSTM | univariate | 82.27 | 100.85 | 105.47 |
| XGBoost-GRU | univariate | 44.95 | 97.55 | 100.61 |

At 1 hour, most models have an error a third to a half lower than the naive baseline. Only the univariate CNN-LSTM (82 MW) barely beats it. At 12 and 24 hours all models are between 98 and 107 MW, so no model clearly wins. I have no naive baseline for these horizons yet, so I cannot say how much better than naive they are.

## Known limitations
**From the thesis**

- **Aggregated data.** The data is national and hourly. This smooths short fluctuations, so the errors are higher than in studies with high-resolution data.
- **Skewed data.** Most values are low and a few are extreme. The models predict the extremes poorly.
- **No feature importance analysis.** It is not clear which inputs matter most.
- **Weak ensemble.** XGBoost-GRU uses simple averaging. The thesis suggests weighted averaging or ridge regression could do better.

**Found while cleaning the code (after submission)**
- **Data leakage.** Feature selection and Box-Cox were fitted on the full dataset, before the train/validation/test split. This may make the test results look a bit better than they are. The scaler was fitted on train only.
- **Wrong parameters for the univariate LSTM.** It was trained with the parameters of the multivariate search in the univariate LSTM section, where best_params_lstm_uni is set. Both sets are in `configs/best_params.json`.
- **Unusual MAPE.** When the real value is zero (night), the error is divided by the mean instead. The notebooks also print MAPE 100 times too high. The thesis tables use the correct value.
- **Small back-transform error.** Data was scaled with `log1p`, but predictions are converted back with `exp`. This adds about 1 MW.
- **Daytime window unclear.** The thesis says 6 to 18. The code uses other hours. I have not checked which one produced Table 7.
- **Windowing gaps.** 26 hours are lost in validation and 52 in test, so the baseline and the models do not use exactly the same hours.
- **Errors in saved outputs.** The 12h, 24h and univariate sections have saved errors (feature counts, shapes, `NameError`).
- **Naive baseline added later.** The thesis has none. The first version had a bug (MAE 281). The fixed version gives 84.39.
- **Copy-paste code.** About 2000 lines repeat in 10 clusters. Cleaning is on the roadmap.
- **One weather station.** Weather comes from De Bilt only, for a national total.

**Reproducibility**
- 8 of 32 thesis results are not in any saved notebook output, so I could not check them. The other 24 are checked. Missing: 1h univariate XGBoost-GRU; 12h multivariate CNN-LSTM and XGBoost-GRU; 24h multivariate LSTM, CNN-LSTM and XGBoost-GRU; daytime multivariate GBT and XGBoost-GRU.
- The LSTM, CNN-LSTM, GRU and multivariate XGBoost models were not saved. They must be retrained (planned on my homelab).
- No TensorFlow seed was set, so a retrain will not give exactly the same numbers.
- The Optuna databases for CNN-LSTM and XGBoost are empty. Their best parameters come from printed output and are in `configs/best_params.json`.
- scikit-learn is 1.5.2 here, the thesis lists 1.3.0.
- The data is not in the repo. It needs an ENTSO-E key and KNMI files. The preprocessing script `03_weather_preprocessing.py` does not run as it is.
- The notebook must be run cell by cell in a fixed order (no Run All).

## Roadmap
Known limitations I plan to fix, in this order:

- [ ] Naive baseline fixed and added (done in the notebook, see Results)
- [ ] API key moved out of the code into `.env`
- [ ] "Same hour yesterday" baseline for the 12h and 24h horizons
- [ ] Move the repeated functions into `src/` and add tests
- [ ] Retrain script for LSTM, CNN-LSTM, GRU and XGBoost, with a fixed seed and saved models (on my homelab)
- [ ] Repair the preprocessing script and add a working data download step
- [ ] Replace the copy-paste blocks in the notebook with functions

Not planned here: the limitations from the thesis itself (aggregated data, skewed data, feature importance, ensemble method).

## Reproduce

Python 3.11.

```bash
git clone https://github.com/gio3072/solar-energy-forecasting-in-the-netherlands
cd solar-energy-forecasting-in-the-netherlands
pip install -r requirements.txt
cp .env.example .env   # then put your own ENTSO-E key in .env
```

The data is not in the repo, so the notebooks will not run yet. See "Known limitations".

Not done yet: a retrain script (planned on my homelab) and a working data download step.
