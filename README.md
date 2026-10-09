# ML Project 26/27
Machine Learning Project Repository for NOVA IMS 2026/2027 Group 16

## Repository structure
```
ml-project/
├── README.md
├── .gitignore
├── environment.yml
├── docs/
│   └── project_guidelines.pdf
├── data/
│   ├── raw/               # original datasets from professors, never edited
│   └── processed/         # cleaned/derived data you generate
├── notebooks/             # exploration, one per person or topic
├── src/                   # reusable code (preprocessing, models, utils)
└── results/               # figures, metrics, saved models
```

## Getting started
1. Clone the repo
2. Create the environment using conda (commands above)
3. Start building

## Create Python Env
```
conda env create -f environment.yml
conda activate ml-project-g16
```

## Data
Where it comes from, and a note that raw data in `data/raw/` should never be modified.

## Group 16
- Rodrigo Dias (20260558)
- Guilherme Almeida (20260556)
- Pedro Guedes (20260510)
- João Fahid (20250437)

## Workflow
Branch per task, PR before merging into main. At least another person needs to review the PR.