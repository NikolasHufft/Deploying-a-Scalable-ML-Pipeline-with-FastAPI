# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
I built this model in December 2026 for the Udacity project "Deploying a Machine Learning
Model with FastAPI". It is a scikit-learn `HistGradientBoostingClassifier` with the default
settings and `random_state=42`. It predicts whether a person earns more than $50K a year or
$50K or less. I one-hot encode the categorical features and use the numeric features as they are.

## Intended Use
I made this model to practice training, testing and serving a model. It is not meant for
real decisions about people, such as hiring, loans or insurance.

## Training Data
I used the Census Income dataset from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/ml/datasets/census+income), which comes from the 1994 US
Census. It has 32,561 rows, 14 features and the `salary` label. About 24% of the people
earn more than $50K. I trained on 80% of the rows (26,048), split so that both parts have
the same share of high earners. Some values are missing and are marked `?` in `workclass`,
`occupation` and `native-country`. I kept `?` as its own category.

## Evaluation Data
I tested the model on the other 20% of the rows (6,513), which it never saw during
training. I prepared them with the encoder I fitted on the training data.

## Metrics
I used precision, recall and F1 for the `>50K` class. On the test set the model has a
precision of 0.7861, a recall of 0.6703 and an F1 score of 0.7236.

I also checked every value of every categorical feature. The results are in
`slice_output.txt`. They vary a lot between groups. For example, F1 is 0.7259 for men and
0.7107 for women. It is 0.5198 for people with `HS-grad` education and 0.8942 for people
with `Masters`.

## Ethical Considerations
The data contains race, sex and native country, and the model uses them. The data reflects
the income gaps of 1994, so the model can repeat them. Recall is also different between
groups. In the test set it is 0.6780 for White people, 0.5806 for Black people and 0.4444
for Amer-Indian-Eskimo people. I did nothing to reduce this bias.

## Caveats and Recommendations
The data is from 1994, so it does not match today's salaries or population. Many slices
have only a few people, so their numbers are not reliable. A precision or recall of 1.0
can mean the slice had no positive predictions or no positive labels, because I count
undefined values as 1. Next I could tune the settings, use cross-validation and check
fairness more carefully.
