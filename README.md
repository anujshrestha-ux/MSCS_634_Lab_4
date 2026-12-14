# MSCS 634 – Lab 4: Regression Analysis with Regularization Techniques

**Name:** Anuj Shrestha  
**Course:** MSCS 634 – Advanced Big Data and Data Mining

## Purpose
This lab applies several regression techniques to the Diabetes dataset from scikit-learn (442 patients, 10 baseline health measurements, and a disease-progression score as the target). The work moves from Simple Linear Regression on one feature, to Multiple Regression, to Polynomial Regression, and finally to Ridge and Lasso Regression. Every model is scored on the same 80/20 train/test split with MAE, MSE, RMSE and R², and the results are visualized and compared.

## Repository Contents
- `notebooks_Lab4_Assignment_Anuj_Shrestha.ipynb` – the full notebook, with all outputs
- `model_comparison.png` – test R² and RMSE for every model
- `README.md` – this summary

## How to Run
Open the notebook in Jupyter and choose Restart & Run All. Required libraries: pandas, numpy, matplotlib, scikit-learn. In JupyterLite, run `%pip install scikit-learn` first if an import fails.

## Results (test set, 89 patients)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Simple Linear (BMI) | 52.26 | 63.73 | 0.233 |
| Multiple Linear (10 features) | 42.79 | 53.85 | 0.453 |
| Polynomial degree 2 | 43.58 | 55.64 | 0.416 |
| Polynomial degree 3 | 121.98 | 181.42 | -5.212 |
| Ridge (CV alpha) | 42.98 | 53.46 | 0.461 |
| Lasso (CV alpha) | 42.79 | 52.92 | 0.471 |
| Polynomial degree 3 + Ridge | 46.08 | 55.83 | 0.412 |
| Polynomial degree 3 + Lasso | 43.61 | 52.60 | 0.478 |

![Model comparison](model_comparison.png)

## Key Insights
- BMI alone explains only about 23% of the variance. Using all ten features lifts R² to 0.45.
- Polynomial terms did not improve the model. Degree 3 on all features creates 285 columns for 353 training rows and fails badly on new data (test R² of -5.2 against a train R² of 0.86), which is a clear case of overfitting.
- Regularization repairs that overfitting. With a cross-validated alpha, Lasso on the same degree 3 features reaches a test R² of 0.478 while keeping only 13 of 285 coefficients.
- On the original ten features, Ridge (0.461) and Lasso (0.471) are slightly better than ordinary regression (0.453). Over 20 random splits the averages were 0.465, 0.470 and 0.472, so the gain is small compared with the split-to-split spread of about 0.06.
- Alpha controls the trade-off. Small values match ordinary regression, moderate values (around 0.1) work best, and large values underfit (at alpha = 10 Lasso removes every feature).
- Ridge shrinks all coefficients smoothly. Lasso sets weak features (age, s2 and s4) to exactly zero. The correlated pair s1 and s2 (0.90) received large opposing coefficients in ordinary regression, and regularization reduced them sharply.
- BMI, s5 and blood pressure are the most influential features. The best R² is still only about 0.47, so much of the variation in disease progression is not explained by these measurements.

## Challenges and Decisions
- **Fair comparison:** one fixed split (`random_state=42`) is used for every model, and the alpha values come from cross-validation on the training data only, so the test set never influences the model choice.
- **Single-split noise:** with only 89 test rows, the differences between the three linear models are small, so a 20-split check was added to avoid overstating the benefit of regularization.
- **Polynomial scaling:** the BMI values in this dataset are tiny, so high powers shrink toward zero and make the fit numerically unreliable. The BMI polynomial is standardized before and after the expansion.
- **Choice of BMI:** BMI was selected for the simple regression because it has the highest correlation with the target (0.59).
