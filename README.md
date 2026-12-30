# Beyond the Bigram

> **Moved.** This project now lives in [zero-to-hero/2-mlp](https://github.com/Sharanpreetham/zero-to-hero/tree/main/2-mlp). This copy is archived and kept for its history.

![Three-character context dot e m predicts the next character m](docs/cover.png)

Character-level MLP experiments with learned embeddings, a three-character context, custom layers and batch normalization. The notebook exposes both activations and gradients.

**[Get the browser explorer](docs/index.html)** · **[Read the notebook](MoreMakeMore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

To run the browser explorer, download this repository and open `docs/index.html`. It uses small examples you can change and replay.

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

<details>
<summary>Put two characters in front of the same letter</summary>

Step through the three-character training windows. The same last character can give different inputs when the earlier context changes.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
