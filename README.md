# Beyond the Bigram

![Beyond the Bigram — Give the next character a little context.](docs/banner.svg)

Character-level MLP experiments with learned embeddings, a three-character context, custom layers and batch normalization. The notebook exposes both activations and gradients.

**[Explore the visual demo](docs/index.html)** · **[Read the notebook](MoreMakeMore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

The browser explorer runs locally: download this repository, then open `docs/index.html`. GitHub displays HTML source rather than executing it. The explorer is an educational companion; its toy examples are labelled separately from notebook results.

## What is implemented

The main runnable path uses 10-dimensional embeddings and a deep stack of 100-unit hidden layers. An independent 2D embedding experiment produces the plot below. Earlier scratch experiments are preserved as non-executing notes.

## Run it

Use Python 3.12 in a virtual environment. From this repository's root:

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab MoreMakeMore.ipynb
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

No verified held-out score is advertised. The previous loss comparison was removed because its evaluation cell used the full-data tensors instead of the selected split. The repaired cell uses the requested split and freezes BatchNorm statistics.

The 2D plot is from a separate visualization model, not a projection of the primary model. Training is configured for 200,001 updates; lower `max_steps` for a smoke run, without treating that result as a benchmark.

![Character embeddings from the separate 2D experiment](embeddings_plot.png)

## A useful question to explore

**What changes when the model sees three characters instead of one?** The source and visual explorer show the mechanics behind the answer.

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
