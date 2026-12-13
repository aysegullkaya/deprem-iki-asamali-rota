# A Two-Stage Framework for Post-Earthquake Safe Routing

Source code and results for the study *“A Two-Stage Framework for Post-Earthquake Safe Routing: Benchmarking UAV Segmentation Models and Classifiers for Street-Level Blockage Risk”* (A. Kaya, A. A. Yılmaz, Ankara University).

- **UAV damage segmentation stage** (folder `segmentation_stage/`) – semantic segmentation of UAV frames (RescueNet): 7 networks compared under one protocol: SegFormer-B4, SegFormer-B2, UPerNet + ConvNeXt-S, DeepLabV3+ (ResNet-101), PSPNet (ResNet-101), U-Net + scSE (ResNet-50) and FPN (ResNet-50); SegFormer-B4 trained for 100 epochs is the proposed network.
- **Street risk and routing stage** (folder `street_risk_routing_stage/`) – street-level blockage risk from building damage (Copernicus EMS + OpenStreetMap): 10 classifiers (Logistic Regression, k-Nearest Neighbours, SVM (RBF), MLP, Random Forest, Extra Trees, HistGradientBoosting, LightGBM, CatBoost, XGBoost), 10-fold spatial cross-validation, risk-weighted Dijkstra routing, İzmir transfer, SHAP, Samos bridge analysis, error propagation from the UAV damage segmentation stage.

## Repository layout

```
segmentation_stage/               UAV damage segmentation stage (runs on Google Colab, GPU)
  make_notebook.py                  generates the Colab notebook below
  Segmentation_Multi_Model.ipynb    training + test of all 7 networks (one L4 GPU)
  import_colab_results.py           converts the Colab export (export_small.json) into per-model result files
  make_figures.py                   tables and figures of this stage -> results/en/
  speed_figure.py                   speed–accuracy figure
  results/                          test metrics, confusion matrices, ROC points, training histories
street_risk_routing_stage/        street risk and routing stage (runs locally on CPU)
  features.py                       street-segment features from EMS damage maps + OSM graph
  compare_models.py                 10 classifiers, spatial CV, İzmir transfer, routing on 300 trips
  extra_analyses.py                 EMS overview, SHAP, example route, İzmir map, error propagation
  extra_analyses2.py                fold-wise Friedman/Wilcoxon tests, Samos bridge analysis
  route_figure.py                   route safety vs. detour figure
  results/                          all result tables (CSV/JSON) and figures of this stage
data/                             Copernicus EMS vector products (EMSR648 AOI04, EMSR476 AOI01) and OSM drive graphs
```

## Reproducing the results

```bash
pip install -r requirements.txt

# Street risk and routing stage (laptop CPU)
cd street_risk_routing_stage
python compare_models.py
python extra_analyses.py
python extra_analyses2.py
python route_figure.py

# UAV damage segmentation stage: open segmentation_stage/Segmentation_Multi_Model.ipynb in Google Colab (L4 GPU),
# mount Google Drive and run all cells (section 3 downloads and resizes RescueNet on the first run);
# then copy export_small.json from Drive to segmentation_stage/results/ and run
cd ../segmentation_stage
python import_colab_results.py results/export_small.json
python make_figures.py
python speed_figure.py
```

The data folder can be moved elsewhere by setting `EARTHQUAKE_DATA=/path/to/data`.

## Data sources

- **RescueNet** – M. Rahnemoonfar, T. Chowdhury, R. Murphy, *Scientific Data* 10, 913 (2023). Not included; download from the authors' release.
- **Copernicus EMS** – EMSR648 (Kahramanmaraş, 2023) and EMSR476 (İzmir/Samos, 2020), © European Union, Copernicus Emergency Management Service.
- **OpenStreetMap** – © OpenStreetMap contributors (ODbL); drive networks downloaded with OSMnx.

## Main settings

| | UAV damage segmentation stage | Street risk and routing stage |
|---|---|---|
| Split | official RescueNet train/val/test (3595/449/450) | 10-fold GroupKFold on 1 km blocks, inner 3-fold threshold selection |
| Budget | 25 epochs for all networks, 100 epochs for SegFormer-B4 | default-like configuration per model, no tuning |
| Seed | 42 | 0 |
