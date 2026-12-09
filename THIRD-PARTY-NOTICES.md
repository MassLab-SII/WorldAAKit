# Third-Party Notices

WorldAAKit-authored code is licensed under [Apache-2.0](LICENSE). The following notices apply to materials distributed with WorldAAKit. Separately obtained software, datasets and checkpoints retain their upstream terms.

## Bundled materials

| Component and material | License | Copyright or notice |
|---|---|---|
| [Wan2.2](https://github.com/Wan-Video/Wan2.2/tree/42bf4cfaa384bc21833865abc2f9e6c0e67233dc) inference code in `models/_backends/wan2_2/_vendor/`, with adapted entry points | Apache-2.0 | Copyright 2024-2025 The Alibaba Wan Team Authors. Solver utilities (`fm_solvers.py`, `fm_solvers_unipc.py`) are adapted from Hugging Face `diffusers` (Apache-2.0). |
| NVIDIA Cosmos3 Policy preprocessing (`compat/image_augmentation.py`, `libero/preprocessing.py`) and MCQ rule extractor (`benchmarks/_shared/nvidia_mcq_extract.py`) | OpenMDW-1.1 | Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. |
| [VBench 2.0](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490) adapted evaluators | Apache-2.0 | Copyright VBench2 Authors. The Human Identity backend references [ronghuaiyang’s ArcFace implementation](https://github.com/ronghuaiyang/arcface-pytorch). Multi-View Consistency references [Xuanyi Li’s SoraGeoEvaluate](https://github.com/meteorshowers/Sora-Generates-Videos-with-Stunning-Geometrical-Consistency). |
| RAFT optical flow in VBench 2.0 | BSD-3-Clause | [Princeton Vision & Learning Lab notice](#bsd-3-clause-license-raft) |
| SimMIM model and detector helpers in VBench 2.0 | MIT | Copyright (c) 2021 Microsoft. |
| [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark/tree/d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48) adapted evaluator and original description CSVs | Apache-2.0 (code), CC-BY-4.0 (CSVs) | Copyright 2025–2026 Google LLC / DeepMind Technologies Limited. [Upstream notice](#physics-iq) |
| [PhyGround](https://github.com/NU-World-Model-Embodied-AI/PhyGround/tree/222c77403e30f7fa1b663834379cac1d5122fc42) evaluator and prompts | [Apache-2.0 clarification](https://github.com/NU-World-Model-Embodied-AI/PhyGround/commit/339927784dac) | Copyright NU-World-Model-Embodied-AI / PhyGround Authors. The adapted LoRA helper (`phyground/merge.py`) retains its CC-BY-4.0 notice. |
| [STEVO-Bench](https://github.com/jhanliufu-personal/STEVO-Bench/tree/fea2da8405c9983326ad4b029bd3079312f5a73a) evaluator | MIT | Copyright (c) 2026 Mengzhan 'Jhan' Liufu. |
| [CALVIN](https://github.com/mees/calvin/tree/fa03f01f19c65920e18cf37398a9ce859274af76) manifest of 1,000 task sequences | MIT | Copyright (c) 2021 Oier Mees. |
| [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) parsers for CV-Bench and EmbSpatial-Bench | Apache-2.0 (tasks), MIT (inherited harness) | [Upstream notice](#lmms-eval) |
| [PhysBench](https://github.com/physical-superintelligence-lab/PhysBench) reproduction scorer | Apache-2.0 | Copyright PhysBench Authors. |
| [VSI-Bench](https://github.com/vision-x-nyu/thinking-in-space) scorer and pruned IDs | Apache-2.0 | Copyright (c) 2024 Vision-X-NYU. |
| [VLABench Static](https://github.com/OpenMOSS/VLABench/tree/cf588fe60c0c7282174fe979f5913170cfe69017) prompt and scorer | MIT | Copyright (c) 2024 simpler-env. Adapted from VLABench. |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3/LICENSE) patch | MIT | Copyright (c) 2023 Lifelong Robot Learning. |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/c3af1ac6/LICENSE) patches | MIT | Copyright (c) 2026 RoboDojo Contributors. |
| [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/blob/0aeea2d6/LICENSE) patch | MIT | Copyright (c) 2025 Tianxing Chen (陈天行). |
| [World-in-World](https://github.com/ningxinhu52-maker/world-in-world/blob/9d01cb70/LICENSE) patch | MIT | Copyright (c) 2025 World-in-World Team. |
| [FluxVLA](https://github.com/FluxVLA/FluxVLA/blob/cd9206a0/LICENSE) patch | Apache-2.0 | Copyright 2026 FluxVLA Engine Team, LimX Dynamics. |
| [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/blob/1204dde1/LICENSE) patch | Apache-2.0 | Copyright 2026 OpenWAM Official Team. |

## Upstream notices

### Physics-IQ

```text
Physics-IQ

Copyright 2025 Google LLC
All software is licensed under the Apache License, Version 2.0 (Apache 2.0); you may not use this file except in compliance with the Apache 2.0 license. You may obtain a copy of the Apache 2.0 license at: https://www.apache.org/licenses/LICENSE-2.0
All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY). You may obtain a copy of the CC-BY license at: https://creativecommons.org/licenses/by/4.0/legalcode
Unless required by applicable law or agreed to in writing, all software and materials distributed here under the Apache 2.0 or CC-BY licenses are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the licenses for the specific language governing permissions and limitations under those licenses.
This is not an official Google product.
```

### lmms-eval

```text
# For the main pipeline structure-related code, we maintain the original license provided with lm-evaluation-harness, which is the MIT License.
MIT License - Copyright (c) 2025 LMMs-Lab

# For the multimodal models and datasets that we have added (defined as code in the lmms_eval/tasks and lmms_eval/models folders), we apply the Apache License.
Apache 2.0 License - Copyright (c) 2025 LMMs-Lab

# Adopted from lmms-eval from https://github.com/EvolvingLMMs-Lab/lmms-eval. Below is the original copyright:
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
```

## License texts

[Apache-2.0](LICENSE) · [CC-BY-4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode)

### MIT License

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### BSD 3-Clause License (RAFT)

```text
BSD 3-Clause License

Copyright (c) 2020, princeton-vl
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### OpenMDW License Agreement, version 1.1

```text
OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)

By exercising rights granted to you under this agreement, you accept and agree
to its terms.

As used in this agreement, "Model Materials" means the materials provided to
you under this agreement, consisting of: (1) one or more machine learning
models (including architecture and parameters); and (2) all related artifacts
(including associated data, documentation and software) that are provided to
you hereunder.

Subject to your compliance with this agreement, permission is hereby granted,
free of charge, to deal in the Model Materials without restriction, including
under all copyright, patent, database, and trade secret rights included or
embodied therein.

If you distribute any portion of the Model Materials, you shall retain in your
distribution (1) a copy of this agreement, and (2) all copyright notices and
other notices of origin included in the Model Materials that are applicable to
your distribution.

If you file, maintain, or voluntarily participate in a lawsuit against any
person or entity asserting that the Model Materials directly or indirectly
infringe any patent or copyright, then all rights and grants made to you
hereunder are terminated, unless that lawsuit was in response to a
corresponding lawsuit first brought against you.

This agreement does not impose any restrictions or obligations with respect to
any use, modification, or sharing of any outputs generated by using the Model
Materials.

THE MODEL MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE, NONINFRINGEMENT, ACCURACY, OR THE
ABSENCE OF LATENT OR OTHER DEFECTS OR ERRORS, WHETHER OR NOT DISCOVERABLE, ALL
TO THE GREATEST EXTENT PERMISSIBLE UNDER APPLICABLE LAW.

YOU ARE SOLELY RESPONSIBLE FOR (1) CLEARING RIGHTS OF OTHER PERSONS THAT MAY
APPLY TO THE MODEL MATERIALS OR ANY USE THEREOF, INCLUDING WITHOUT LIMITATION
ANY PERSON'S COPYRIGHTS OR OTHER RIGHTS INCLUDED OR EMBODIED IN THE MODEL
MATERIALS; (2) OBTAINING ANY NECESSARY CONSENTS, PERMISSIONS OR OTHER RIGHTS
REQUIRED FOR ANY USE OF THE MODEL MATERIALS; OR (3) PERFORMING ANY DUE
DILIGENCE OR UNDERTAKING ANY OTHER INVESTIGATIONS INTO THE MODEL MATERIALS OR
ANYTHING INCORPORATED OR EMBODIED THEREIN.

IN NO EVENT SHALL THE PROVIDERS OF THE MODEL MATERIALS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE MODEL MATERIALS, THE
USE THEREOF OR OTHER DEALINGS THEREIN.
```
