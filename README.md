# HAD: Hierarchical Information Aggregation for Incomplete Multimodal Alzheimer’s Disease Diagnosis

This repository contains experimental code for hierarchical information aggregation for incomplete multimodal Alzheimer’s disease diagnosis (HAD), including comparative approaches and ablation studies. The overall flow chart is as follows:
![flowchart](img/Flowchart.png)
Due to ADNI data usage agreements, the dataset cannot be publicly shared. We provide only table headers in `tables/filtered_ADNI.xlsx`. For full dataset access, please apply through the [ADNI website](http://adni.loni.usc.edu/).

By default, this project uses randomly generated data. To use real ADNI data:  

1. Modify `IMG_PATH` and `TABLE_PATH` in `__Settings__/config.py`  

2. Enable `RAMDON_DATASETS_TEST=False`

## Environment Setup

Install dependencies:  

```bash
pip install -r requirements.txt
```

## Usage Notes
1. **​Experiments**: Run `main.py` 

    - **Note**: Certain methods like GMD and Adapted require customized training workflows

2. **Ablation Studies**: Execute scripts in `Ablation_main/`  

This framework uses synthetic data by default. Replace with real ADNI data to reproduce paper results. Detailed configurations are in `__Settings__/config.py`.