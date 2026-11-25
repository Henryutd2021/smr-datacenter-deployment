# SMR component cost and learning-rate workbooks

| File | Content | Read by |
| --- | --- | --- |
| `INL-RPT-24-77048-R1.xlsx` | Companion cost workbook of Idaho National Laboratory report INL/RPT-24-77048 Rev. 1 (advanced-reactor capital-cost meta-analysis; personal and local metadata removed from the file package, cell data unchanged): account costs by GN-COA account in 2022 USD. Account totals come from `MASTER_DATA_PROCESSED`, factory / site-labor / site-material splits from `MASTER_DATA_MAPPED`. | `src/smr_dc_learning/learning/inl_workbook.py` |
| `SMR-component-learning-rates-integrated-v1.0.xlsx` | Learning-rate targets for 55 GN-COA cost items in four evidence tiers (A formal priors, B gated conditional references, C planning-value parent aggregates with child cost shares, D non-learning accounts). Its README sheet explains the tiers and columns. | `src/smr_dc_learning/learning/lr_workbook.py` |

`src/smr_dc_learning/learning/designs.py` and `aggregate.py` combine the two workbooks into the component set of the
six-module 77 MWe pressurized-water design (`ipwr77`); `src/smr_dc_learning/commercialization/costs.py` turns it into
the first-plant cost and the learning curves of the model. Supplementary Data 1 of the article
(`data/article/Supplementary_Data_1_learning_items.csv`) lists the resulting learning treatment of each cost item.

The learning-rate workbook is the public edition of the authors' working file. It keeps the sheets and columns the
model reads, stored as values, and leaves out planning sheets the model does not read; every number the model reads is
unchanged, and some provenance labels in its text columns are reworded. The INL workbook is the companion file of Rev.
1 of the report, downloaded from https://gain.inl.gov/content/uploads/4/2024/06/INL-RPT-24-77048-R1.xlsx (report
doi:10.2172/2371533); the SHA-256 of the original download is in `data/provenance/manifest.yaml`. INL has since
revised the report, so check its report page for later versions. The SHA-256 of both workbooks is checked against
`config/commercialization/frozen_inputs_2026-09-25d.yaml` before every run, and the file names are fixed in the code,
so do not rename or edit them in place.
