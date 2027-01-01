# Licenze di terzi

Il codice di Cambiavoce è di pubblico dominio (vedi LICENSE). Queste parti sono di altri e tengono la loro licenza.

## Nei sorgenti

| Cosa | Dove | Licenza |
|---|---|---|
| [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), a sua volta basato su [VITS](https://github.com/jaywalnut310/vits) | `addestramento/` (reti, configurazioni e mel) | MIT, Copyright (c) 2023 liujing04, 源文雨, Ftps; Copyright (c) 2021 Jaehyeon Kim |
| [beatrice-trainer](https://huggingface.co/fierce-cats/beatrice-trainer) | `addestramento/beatrice/` e `src/beatrice.rs` ne ricalcano le reti e la sintesi | MIT, Copyright (c) 2024 Project Beatrice |
| [iced](https://github.com/iced-rs/iced) (iced_wgpu, iced_tiny_skia) | `vendor/` | MIT, Copyright 2019 Héctor Ramón, Iced contributors |
| [cosmic-text](https://github.com/pop-os/cosmic-text) | `vendor/cosmic-text/` | MIT o Apache 2.0, testi nella cartella |
| Caratteri | `crates/backcord-iced-kit/fonts/` | SIL OFL 1.1 e altre, testi nella cartella |

## Solo nello zip

| Cosa | Dove | Licenza |
|---|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | `runtime/` | MIT, Copyright (c) Microsoft Corporation |
| DirectML | `runtime/DirectML.dll` | Microsoft Software License Terms, in `licenze/` |
| HuBERT/ContentVec, nella versione usata da RVC | `modelli-base/hubert_*.onnx` | MIT, Copyright (c) Facebook, Inc. and its affiliates |
| [RMVPE](https://github.com/Dream-High/RMVPE) | `modelli-base/rmvpe.onnx` | Apache 2.0, in `licenze/`; convertito in ONNX |
| Pezzi della libreria del linguaggio [Blood](https://blood-lang.org) | dentro `Cambiavoce.exe`, da `crates/blood-vicini/vicini.lib` | MIT, Copyright (c) 2026 Anomaly, e altre in `crates/blood-vicini/LICENZE.txt` (nello zip `licenze/Blood-LICENZE.txt`) |

Le librerie Rust usate sono elencate in `Cargo.lock`, ognuna con la sua licenza.

Quando si addestra una voce, l'app scarica Python, PyTorch, l'addestratore di Beatrice e i modelli di partenza dai loro siti, con le loro licenze.

## Testo della licenza MIT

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