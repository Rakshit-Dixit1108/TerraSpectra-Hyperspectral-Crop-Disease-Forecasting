# TerraSpectra: Hyperspectral Crop Classification

A pipeline that reads a hyperspectral cube, reduces its spectral bands, trains a 3D-CNN and a hybrid 3D-CNN + Transformer model, serves predictions through a FastAPI service with tiling, and shows the result on an interactive map.

## Project status
- The pipeline runs end to end on a real hyperspectral scene (Indian Pines, 145 x 145 pixels, 200 bands, 16 classes).
- The labels in that scene are **crop types, not disease states**. The project therefore shows that the pipeline works on real hyperspectral data. It does not yet detect or forecast disease.
- Disease detection and forecasting need a dataset with disease labels and observation dates. This is future work.
- A React + Deck.gl dashboard is not implemented. `frontend/index.html` is a simple interactive map instead.

## Results (Indian Pines, spatial block split, one run)
PCA reduced 200 bands to 10 and kept 95.53% of the variance. The scene was split into 29 x 29 pixel blocks, 70% for training and 30% for testing (2,794 test pixels, 11 of 16 classes present).

| Model | Test accuracy | Macro F1 |
|---|---|---|
| 3D-CNN | 0.430 | 0.267 |
| Hybrid CNN + Transformer | 0.502 | 0.328 |

The hybrid model did better in this run, but this is one split and one seed, and both models overfit (the training loss is far lower than the test performance). Three classes score 0% because all of their pixels fall in the test blocks.

On the synthetic (mock) data both models reached about 99%. That number only shows the code works, because the mock data is easy and was split randomly.

## Structure
- `data/raw/`: original dataset files (not committed)
- `data/processed/`: PCA output, labels, mock data (not committed)
- `src/data/`: `load_data.py`, `mock_cube.py`, `load_indian_pines.py`
- `src/features/`: `pca_reduce.py`
- `src/models/`: `cnn3d.py`, `hybrid.py`, `train_mock.py`, `compare_models.py`, `train_real.py`, `predict_map.py`, `export_map.py`
- `backend/`: FastAPI service, including `app/routes/hybrid_api.py` (tiled prediction)
- `frontend/`: interactive map page
- `reports/`: figures
- `models/`: saved model weights (not committed)

## Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Ubuntu/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch fastapi uvicorn python-multipart requests
```

## Data
Download `Indian_pines_corrected.mat` and `Indian_pines_gt.mat` (for example from the Hugging Face dataset `danaroth/indian_pines`) and put them in `data/raw/`.

## Run
```bash
# 1. Load the real scene, reduce 200 bands to 10 with PCA
python src/data/load_indian_pines.py

# 2. Train and compare both models (spatial split, takes several minutes)
python src/models/train_real.py

# 3. Draw the prediction figure -> reports/indian_pines_prediction.png
python src/models/predict_map.py

# 4. Export the map data, then open frontend/index.html in a browser
python src/models/export_map.py
```

Mock-data version of the same pipeline:
```bash
python src/data/mock_cube.py
python src/features/pca_reduce.py
python src/models/train_mock.py
python src/models/compare_models.py
```

## API
```bash
cd backend
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/docs`.
- `GET /hybrid/status`
- `POST /hybrid/predict?include_mask=true` takes a `.npy` cube of shape (height, width, 10), classifies it in 25 x 25 tiles and returns the stressed-pixel count and optionally the full mask. The model it loads was trained on mock data.

Test the endpoints with `python backend/test_api.py` while the server is running.

## Limitations and next steps
1. Use a dataset with disease labels and several observation dates, so disease can be detected and forecast.
2. Run several seeds and splits, and tune the models. The hybrid advantage is not yet shown to be reliable.
3. Point the API at the model trained on real data.
4. Build the React + Deck.gl dashboard with georeferenced heatmaps.