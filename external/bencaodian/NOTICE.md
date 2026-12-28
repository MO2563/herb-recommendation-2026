# Bencaodian external knowledge — attribution and license

Files in this directory (`herbs.json`, `knowledge_scores.npz`, `provenance.json`) are based on or derived from **Bencaodian Open Data**:

- Homepage: https://bencaodian.org/zh/about/data/
- Download used: https://bencaodian.org/data/v1/herbs.json
- Attribution: **本草典编辑部 / Bencaodian Editorial**
- License declared by the source: **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**

`herbs.json` is the downloaded public herb monograph seed data. `knowledge_scores.npz` is a derived quantitative representation computed from its Chinese efficacy/indication text using a generic sentence-embedding model. The derivative data are distributed under the same CC BY-SA 4.0 terms and with the same attribution. See https://creativecommons.org/licenses/by-sa/4.0/ for the license.

Only herb-level traditional efficacy/indication text is used. No external prescription records or test answers are used. The software code in this repository is separately licensed under MIT; that license does not override the CC BY-SA terms of these external data.
