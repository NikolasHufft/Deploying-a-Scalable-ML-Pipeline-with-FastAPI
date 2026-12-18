# Deploying a Machine Learning Model with FastAPI

GitHub repository: https://github.com/NikolasHufft/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

This project trains a classifier on the 1994 US Census Income data to predict whether a
person earns more than $50K a year. It then serves the model with a FastAPI app.

## Files
* `train_model.py` trains the model, saves it to `model/` and writes `slice_output.txt`.
* `ml/` has the data processing and model functions.
* `main.py` is the FastAPI app. `GET /` returns a greeting and `POST /data/` returns a prediction.
* `local_api.py` sends one GET and one POST request to the running API.
* `test_ml.py` has the unit tests.
* `model_card.md` describes the model, its data, its metrics and its limits.
* `screenshots/` has the CI, unit test and local API screenshots.

## Setup
Use Python 3.10, the version the CI uses.

```
python -m venv fastapi
fastapi\Scripts\activate        # on Mac/Linux: source fastapi/bin/activate
pip install -r requirements.txt
```

You can also create a conda environment with `conda env create -f environment.yml`.

## Run
```
python train_model.py           # train the model and write slice_output.txt
pytest test_ml.py -v            # run the unit tests
flake8                          # check the code style
uvicorn main:app --reload       # start the API
python local_api.py             # in a second terminal, call the API
```

## Results
On the test set the model has a precision of 0.7861, a recall of 0.6703 and an F1 score of
0.7236. Metrics for every category value are in `slice_output.txt`.

## CI
A GitHub Action runs flake8 and pytest on every push to `main` or `master`
(`.github/workflows/manual.yml`).
