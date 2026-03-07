# Third-Party Notices

This project is licensed under the GNU Affero General Public License v3.0
(AGPL-3.0-or-later) and depends on third-party packages distributed under
separate licenses. This file documents those licenses and satisfies the
attribution requirements of the Apache License 2.0 and BSD licenses used
by dependencies.

---

## Audit Summary

| Finding | Result |
|---|---|
| GPL / AGPL (viral copyleft) | None found — no conflict |
| MPL-2.0 (weak copyleft) | 3 packages — see elected licenses below |
| Apache 2.0 (attribution required) | 10+ packages — attributed below |
| MIT / BSD / PSF / ISC (permissive) | Majority of packages — no restrictions |
| License conflict with AGPL-3.0 | **None** |

**Dual / multi-license elections:**

| Package | Available licenses | Elected |
|---|---|---|
| `tqdm` | MPL-2.0 AND MIT | **MIT** |
| `orjson` | Apache-2.0, MIT, MPL-2.0 | **MIT** |
| `python-dateutil` | BSD, Apache-2.0 | **BSD 3-Clause** |
| `sniffio` | MIT, Apache-2.0 | **MIT** |
| `simplejson` | MIT, AFL | **MIT** |

---

## Direct Dependencies

### MIT License

The following packages are distributed under the MIT License.

```
anthropic          0.84.0    https://github.com/anthropics/anthropic-sdk-python
bertopic           0.17.4    https://github.com/MaartenGr/BERTopic
kaleido            1.2.0     https://github.com/plotly/kaleido
openpyxl           3.1.5     https://openpyxl.readthedocs.io
plotly             6.5.2     https://plotly.com/python/
pydantic-settings  2.13.1    https://github.com/pydantic/pydantic-settings
PyYAML             6.0.3     https://pyyaml.org/
rich               14.3.3    https://github.com/Textualize/rich
tqdm               4.67.3    https://tqdm.github.io  [elected MIT from MPL-2.0/MIT]
wordcloud          1.9.6     https://github.com/amueller/word_cloud
orjson             3.11.7    https://github.com/ijl/orjson  [elected MIT from Apache-2.0/MIT/MPL-2.0]
```

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright
notice and this permission notice shall be included in all copies or
substantial portions of the Software.

---

### BSD 3-Clause License

The following packages are distributed under the BSD 3-Clause License.

```
hdbscan            0.8.41    https://github.com/scikit-learn-contrib/hdbscan
jupyter            1.1.1     https://jupyter.org
matplotlib         3.10.8    https://matplotlib.org   [PSF/BSD-compatible]
nbformat           5.10.4    https://github.com/jupyter/nbformat
networkx           3.6.1     https://networkx.org/
numpy              2.4.2     https://numpy.org
pandas             3.0.1     https://pandas.pydata.org
scikit-learn       1.8.0     https://scikit-learn.org
scipy              1.17.1    https://scipy.org/
seaborn            0.13.2    https://seaborn.pydata.org
torch              2.10.0    https://pytorch.org
umap-learn         0.5.11    https://github.com/lmcinnes/umap
python-dotenv      1.2.1     https://github.com/theskumar/python-dotenv
```

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
(1) Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer. (2) Redistributions in
binary form must reproduce the above copyright notice, this list of conditions
and the following disclaimer in the documentation and/or other materials
provided with the distribution. (3) Neither the name of the copyright holder
nor the names of its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.

---

### Apache License 2.0

The following packages are distributed under the Apache License, Version 2.0.
You may obtain a copy of the license at https://www.apache.org/licenses/LICENSE-2.0

```
huggingface_hub    1.5.0     Copyright 2022 The HuggingFace Team
                             https://github.com/huggingface/huggingface_hub
nltk               3.9.3     Copyright 2001-2024 NLTK Project
                             https://www.nltk.org/
pyarrow            23.0.1    Copyright 2016-2024 Apache Software Foundation
                             https://arrow.apache.org/
requests           2.32.5    Copyright 2019 Kenneth Reitz
                             https://requests.readthedocs.io
safetensors        0.7.0     Copyright 2022 The HuggingFace Team
                             https://github.com/huggingface/safetensors
sentence-transformers 5.2.3  Copyright 2019 Nils Reimers
                             https://www.sbert.net
tokenizers         0.22.2    Copyright 2022 The HuggingFace Team
                             https://github.com/huggingface/tokenizers
tornado            6.5.4     Copyright 2009 Facebook
                             https://www.tornadoweb.org
transformers       5.2.0     Copyright 2018 The HuggingFace Team
                             https://github.com/huggingface/transformers
websocket-client   1.9.0     Copyright 2023 engn33r
                             https://github.com/websocket-client/websocket-client
```

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use these files except in compliance with the License. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

---

### Mozilla Public License 2.0 (MPL-2.0)

The following package is distributed under MPL-2.0. It is used **unmodified**
in this project; no source disclosure obligation is triggered. The MPL-2.0
applies only to modifications of the MPL-licensed files themselves.

```
certifi            2026.2.25  Copyright 2022 Contributors
                              https://github.com/certifi/python-certifi
```

The full MPL-2.0 license text is available at:
https://www.mozilla.org/en-US/MPL/2.0/

---

### Pre-trained Model

The semantic embedding model downloaded at runtime is separately licensed:

```
all-mpnet-base-v2   Apache License 2.0
                    Copyright 2019 The Sentence Transformers Authors
                    https://huggingface.co/sentence-transformers/all-mpnet-base-v2
```

---

## Compatibility Note

The project's AGPL-3.0-or-later license applies exclusively to the **source
code in this repository**. Each dependency remains under its own license.
Users of this project must comply with both this project's license and the
individual licenses of all installed dependencies.

All dependencies are distributed under permissive licenses (MIT, BSD 3-Clause,
Apache 2.0, MPL-2.0). None are GPL or AGPL licensed. There is no license
conflict with AGPL-3.0. Permissive licenses are compatible upward into GPL
and AGPL — their terms impose no restrictions that conflict with the AGPL.

The MPL-2.0 (certifi) applies only to modifications of MPL-licensed files
themselves; using the package unmodified triggers no disclosure obligation.
For any doubt about redistribution, consult the full legal texts linked above.
