# Seek

<img width="693" height="817" alt="Screenshot 2026-06-29 at 14 33 54" src="https://github.com/user-attachments/assets/127d554d-9faf-45c0-8215-02e151c1f5c4" />


Seek is an Obsidian native hybrid search for Obsidian vaults, built to find buried information in large and complex vaults. It combines dense semantic embeddings with lexical (keyword) search to find exactly what you're looking for, all running within Obsidian. No APIs, or local servers needed. 

Relevance has been tested and evaluated on hundreds of thousands of queries and notes, and offers easy customization to best suit your vault.

<img width="735" height="595" alt="Screenshot 2026-06-30 at 09 25 33" src="https://github.com/user-attachments/assets/ab5bf543-8d57-4f79-b912-bede11bac059" />



## Features
- Support for 52 languages (plus code)
- Inline filtering with autosuggestions
- Support for mobile with a cross device, synced index
- Highly tuned and evaluated for relevance on any size of Obsidian vault, even up to tens of thousands of notes. 


The user guide for seek can be found [here](https://publish.obsidian.md/rmm/Seek+Documentation/About+Seek), and more information about Seek's relevance tuning and evaluation is [here](https://publish.obsidian.md/rmm/Seek+Documentation/Seek+Evaluation+%26+Development).

## Installation

1. Install the plugin in your vault.
2. In Seek settings, click index to let Seek scan your vault. (typically 1–3 minutes; longer for very large vaults).
3. Open search with the **Search** command and start typing.

## How It Works

Seek embeds your notes with a local embedding model and fuses those semantic scores with a lexical BM25 ranker. Indexing, embedding, and ranking all happens within Obsidian. Your notes and queries never leave your machine. 

## Network Use

Seek runs the embedding model locally, but it has to download the model and its runtime **once per device**, the first time you index a vault:

- **Model weights** are fetched from **Hugging Face** (`huggingface.co`) — [Seek's int4 build](https://huggingface.co/tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX) of Jina AI's jina-embeddings-v5-text-nano-retrieval (~150 MB).
- **The transformers.js runtime** (the library that runs the model) is loaded from the **jsDelivr CDN** (`cdn.jsdelivr.net`).

These downloads happen only when the assets are not already cached. They are cached on-device afterward, so there are no repeat downloads, and Seek works fully offline once the model is in place. Only these model assets are ever fetched. No note content, query text, or usage data is transmitted.

## Privacy and Local Logging

Seek writes diagnostic logs (indexing progress, search activity, and errors) to local files inside your vault to help debug performance and relevance. These logs stay on your device and are never transmitted anywhere. Additionaly, diagnostics for search and relevance can be generated which creates a report of your recent searches, with note titles, and metadata included. Results content is not included in these reports, and the reports are written to your local Seek folder. 

Seek transmits no logging or data to me about your index, or your queries. 

## License and Attribution

Seek is released under the MIT License (see [`LICENSE`](./LICENSE)).

It builds on:

- [transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0) — on-device model inference.
- [jina-embeddings-v5-text-nano-retrieval](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval) by Jina AI ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) — the embedding model. [Seek's version](https://huggingface.co/tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX) is modified: further trained and quantized to int4. These weights are for non-commercial use only and are not covered by Seek's MIT license. Paper: [arXiv:2602.15547](https://arxiv.org/abs/2602.15547).
- [MiniSearch](https://github.com/lucaong/minisearch) (MIT) — lexical (BM25) search.
