# Whisper Prompting Experiments

Can a prompt make OpenAI's Whisper better at *code dictation*, without any fine-tuning? These experiments use Whisper's `initial_prompt` argument and measure the Word Error Rate (WER) on 500 spoken Python snippets.

This repository was created as part of *The Voice Coder* bachelor thesis at the Faculty of Mathematics and Physics (MFF), Charles University in Prague, supervised by Mgr. Peter Polák, Ph.D.

## Results

![Bar chart of Word Error Rate, lower is better. With large-v1: baseline 0.269, Experiment 1 0.318, Experiment 2 0.227, Experiment 3 (oracle) 0.182. Without a prompt, large-v1 scores best of the six models compared.](images/wer.svg)

WER with Whisper `large-v1` on 500 clips of synthetic, single-voice code dictation (lower is better):

| Run | Prompt | WER | Relative change |
|---|---|---|---|
| Baseline | none | 0.269 | n/a |
| Experiment 1 | list of Python keywords, libraries and built-in functions | 0.318 | 18% worse |
| Experiment 2 | most similar snippet from the CoNaLa `train` split | 0.227 | 16% better |
| Experiment 3 (oracle, reference only) | the expected transcription | 0.182 | 32% better |

In Experiment 2, 265 clips improved over its own first pass without a prompt, 203 stayed the same and 32 got worse. Part of the gain comes from output style, such as writing "dot" instead of `.`.

**Example** ([clip 93](dataset/tts_conala_dataset/tts_conala_dataset_93.wav), Experiment 2):

```text
expected:        df dot astype opening parenthesis bool closing parenthesis dot sum opening parenthesis axis equals one closing parenthesis
without prompt:  def.astipe opening parenthesis bool closing parenthesis dot sum opening parenthesis axis equals one closing parenthesis.
with template:   df dot astype opening parenthesis bool closing parenthesis dot sum opening parenthesis axis equals one closing parenthesis
```

### Model comparison without a prompt

| `base.en` | `small.en` | `medium.en` | `large-v1` | `large-v2` | `large-v3` |
|---|---|---|---|---|---|
| 0.325 | 0.276 | 0.357 | **0.269** | 0.307 | 0.303 |

`large-v1` scored best and was used for all experiments. The tables show single runs, and results vary between runs: an earlier comparison measured 0.288 for `large-v1`.

## How it works

1. **Dataset.** 500 code snippets from the `test` split of [CoNaLa](https://huggingface.co/datasets/neulab/conala) are rewritten into their spoken form (`(` becomes "opening parenthesis") and synthesized with the [SpeechT5](https://huggingface.co/microsoft/speecht5_tts) text-to-speech model into 16 kHz audio. This gives pairs of *audio* and *expected transcription*.
2. **Transcription.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes each clip, with or without a prompt.
3. **Evaluation.** Both texts are lowercased, standalone punctuation is removed, and the WER over all clips is computed with [JiWER](https://github.com/jitsi/jiwer).

### Experiments

| Script (in `experiments/`) | What it does |
|---|---|
| `Experiment-base_run_comparison.py` | Transcribes the dataset without a prompt using six Whisper models. Its `large-v1` result is the baseline. |
| `Experiment-base_run.py` | An earlier run without a prompt using `large-v3`, with automatic language detection (WER 0.318). Not used as the baseline. |
| `Experiment-1.py` | **Vocabulary prompt.** Passes a list of Python keywords, standard and popular libraries and built-in functions, aiming to fix words mistaken for similar-sounding ones. |
| `Experiment-2.py` | **Template prompt.** Transcribes a clip without a prompt, finds the knowledge base snippet sharing the most words with that output, and transcribes again with the snippet as the prompt. The expected text is not used. |
| `Experiment-3.py` | **Oracle prompt.** Passes the expected transcription itself, to see how far an ideal template could get. |

The Experiment 2 knowledge base (`Experiment-2-knowledgebase.json`) holds 2,379 snippets from the CoNaLa `train` split in spoken form.

The `.ipynb` notebooks were used in the early stages of development to try out changes quickly. The GPU could not be used inside them, so the final runs use the `.py` scripts. The notebooks may differ from the scripts.

## Getting started

### Requirements

- An NVIDIA GPU with its driver. Both containers request the GPU and the experiments run Whisper on CUDA.
- [Docker](https://docs.docker.com/get-docker/), on Linux with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [Visual Studio Code](https://code.visualstudio.com/) with the [Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) extension
- An internet connection on the first run, to download images, packages and models

The containers use Python 3.10 and install the packages listed in `experiments_requirements.txt` or `dataset_requirements.txt`.

### Running the experiments

1. Clone the repository and open it in Visual Studio Code.
2. Run **Dev Containers: Reopen in Container** and choose **Experiments - Whisper Prompting**.
3. In the container's terminal, run a script from the `experiments` directory:

```bash
cd experiments
python3 Experiment-base_run_comparison.py   # baseline, six models
python3 Experiment-1.py
python3 Experiment-2.py
python3 Experiment-3.py
```

Whisper models are downloaded to `.cache/`. Each run writes a new log to `experiments/logs/` and **overwrites** the matching file in `experiments/results/`.

### Regenerating the dataset (optional)

The audio is already included, so this is not needed to run the experiments. Open the repository in the **Dataset - Whisper Prompting** container and run:

```bash
cd dataset
python3 tts_dataset_generation.py --tasks json dataset --transform
```

This **overwrites** the generation file and the audio. The new audio may not be identical to the included one.

## File structure

```text
.devcontainer/                    settings of the two dev containers
dataset/
├── tts_dataset_generation.py     builds the dataset from CoNaLa
├── tts_conala_generation.json    spoken-form texts used as TTS input
└── tts_conala_dataset/           500 WAV files and info.json
experiments/
├── Experiment-*.py, *.ipynb      experiments (see above)
├── Experiment-2-knowledgebase.json
├── dataset_loader.py, utils.py   shared code
├── logs/                         logs of the runs, including DEBUG messages
└── results/                      saved results
dataset_requirements.txt
experiments_requirements.txt
images/                           chart used in this README
```

## Limitations

- The speech is synthetic, in a single voice and without background noise. The results may not carry over to people dictating code.
- Snippets are cut to 30 tokens, so some texts stop mid-expression (28 of 500 have unbalanced parentheses).
- 5 of the 500 test texts also appear word for word in the Experiment 2 knowledge base.
- Experiment 2 picks templates by simple word overlap, where frequent words such as "dot" count as much as identifiers.
- In Experiment 1, the way the prompt is assembled leaves out 9 of the 34 listed keywords.
- Experiment 3 relies on knowing the answer in advance, so it is only a reference point.

## Future work

- **More context in the prompt:** include the K previous sentences.
- **Thresholds:** find the best probability threshold for transcription.
- **Combined approaches:** for example, a vocabulary list together with a template.
- **Experiment runner:** a prototype that automates experiments defined in JSON, with interchangeable prompt updaters and result handlers. It is unfinished and has known bugs. The code is preserved in the git history at tag `experiment-runner-wip`.

## To-do before publishing

- [ ] Build both dev containers and run one experiment and the dataset generation on a GPU machine
- [ ] Fix the `.gitignore` rule that ignores committed files in `dataset/`, when deciding where to keep the dataset
- [x] Clean up the code: `just_test` and `in_dev` switches, unused imports, empty plotting cells, typos in comments
- [x] Clear the kernel crash output in `Experiment-2.ipynb`
- [x] Delete the notes folder and move its open ideas to Future work
- [ ] Remove this list, merge `cleanup` into `master`, publish with the `experiment-runner-wip` tag, link the tag under Future work and add the thesis link to the Website field on GitHub

## Acknowledgements

### Data
- **[CoNaLa](https://huggingface.co/datasets/neulab/conala)** (`curated` configuration, listed as MIT): the `test` split is the source of the speech dataset and the `train` split of the Experiment 2 knowledge base. The code snippets were transformed into their spoken form.
  > Pengcheng Yin, Bowen Deng, Edgar Chen, Bogdan Vasilescu and Graham Neubig. [Learning to Mine Aligned Code and Natural Language Pairs from Stack Overflow](https://arxiv.org/abs/1805.08949). MSR 2018.
- **[Stack Overflow](https://stackoverflow.com/) contributors**: CoNaLa was mined from their posts, which are licensed under [CC BY-SA](https://stackoverflowteams.com/help/licensing), with the version depending on the date of the post.
- **[CMU ARCTIC](http://www.festvox.org/cmu_arctic/)** speech databases, the source of the speaker embedding.
  > John Kominek and Alan W. Black. [The CMU Arctic Speech Databases](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html). 5th ISCA Speech Synthesis Workshop, 2004.
- **[CMU ARCTIC x-vectors](https://huggingface.co/datasets/Matthijs/cmu-arctic-xvectors)** by Matthijs Hollemans (listed as MIT): the synthetic voice uses row 7306 of the `validation` split (speaker `slt`).

Data derived from these sources, including the synthetic audio, the knowledge base and the texts repeated in results and logs, remains subject to the terms of the original sources.

### Models
- **[SpeechT5 TTS](https://huggingface.co/microsoft/speecht5_tts)** and its **[HiFi-GAN vocoder](https://huggingface.co/microsoft/speecht5_hifigan)** by Microsoft (listed as MIT), used to synthesize the speech.
  > Junyi Ao et al. SpeechT5: Unified-Modal Encoder-Decoder Pre-Training for Spoken Language Processing. ACL 2022.
- **[Whisper](https://github.com/openai/whisper)** by OpenAI, the speech recognition model studied here.
  > Alec Radford et al. [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356). 2022.

### Tools and references
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for running Whisper, and the [linuxserver/faster-whisper](https://github.com/linuxserver/docker-faster-whisper) image as the base of the experiment environment.
- [JiWER](https://github.com/jitsi/jiwer) for computing the Word Error Rate.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) and [Datasets](https://github.com/huggingface/datasets), [Sacremoses](https://github.com/hplt-project/sacremoses) and [num2words](https://github.com/savoirfairelinux/num2words) for preparing the data.
- [Whisper prompting guide](https://github.com/openai/openai-cookbook/blob/main/examples/Whisper_prompting_guide.ipynb) from the OpenAI Cookbook.

## Project status

This project served as a base for experiments on improving Whisper at *code dictation* for the Voice Coder bachelor thesis. Development has stopped for the time being. Members of Charles University in Prague are welcome to continue, reuse or extend any part of it.
