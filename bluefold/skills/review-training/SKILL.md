---
name: review-training
description: Check post-training evaluation for leakage, unstable improvements and data quality.
---

Audit template overlap and near duplicates across splits. Verify that both adapters saw the same evaluation prompts, decode policy and judge. Disaggregate gains by class and inspect fixed versus lost cases. Reserve untouched evaluation data for the final choice.
