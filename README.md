# Student Loan Debt and the Black-White Homeownership Gap

Replication code for:

> **Student Loan Debt and the Black-White Homeownership Gap**
> H. Xu, C.J. Dawkins, M. Travis P., M. Chowdhury
> *Journal of Race, Ethnicity and the City* (Under Review, 2026)

## Overview

This study uses predictive modeling to examine how student loan debt shapes racial disparities in homeownership in the United States. Using longitudinal household panel data, we estimate the effect of student loan burden on homeownership and decompose the Black-White homeownership gap into characteristic and coefficient components.

## Methods

- **Data:** Panel Study of Income Dynamics (PSID), analytic sample of 11,631 person-wave observations
- **Models:** Generalized Estimating Equations (GEE) logistic regression with clustering at the household level
- **Specification:** Student loan debt modeled in quantiles, with loan-quantile × college-enrollment interaction terms
- **Race-stratified models:** Separate models for Black and White householders, compared via odds ratios with 95% confidence intervals
- **Decomposition:** Oaxaca-Blinder decomposition separating the homeownership gap into endowment (characteristics) and coefficient (returns) effects

## Repository Contents

| File | Description |
|---|---|
| `analysis.ipynb` | Full analysis notebook: data preparation, GEE models, race-stratified models, interaction effects, and Oaxaca-Blinder decomposition |
| `analysis.py` | Python script export of the notebook |

## Data Availability

The data used in this study come from the [Panel Study of Income Dynamics (PSID)](https://psidonline.isr.umich.edu/), produced and distributed by the Survey Research Center, Institute for Social Research, University of Michigan. PSID's conditions of use prohibit redistribution of the data, so no data files are included in this repository. Researchers can obtain the same extracts free of charge through the [PSID Data Center](https://simba.isr.umich.edu/data/data.aspx) after registering.

## Requirements

Python 3 with `pandas`, `numpy`, `scipy`, `statsmodels`, and `matplotlib`.

## Citation

If you use this code, please cite the paper above. A published link will be added once available.

## Contact

Huacen Xu — [huacenxu.github.io](https://huacenxu.github.io/) · [Google Scholar](https://scholar.google.com/citations?hl=en&user=Q0wjoTYAAAAJ)
