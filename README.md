# Whisper Prompting Experiments

This repository serves as base for experimenting with OpenAI's Whisper using its prompt argument. This repository was created as part of The Voice Coder bachelor thesis at MFF at Charles University in Prague. Here we introduce several experiments exploring possibile improvements of Whisper's WER metric on *code dictation* task measured on dataset derived from CoNaLa dataset used to benchmark correctness of *code generation* tasks from natural language.

## Requirements

In these experiments we use:
- `Python 3.10` programming language
- `faster-whisper` implementation of OpenAI's Whisper
- `Docker` to create reproducible environment for the experiments
- `Visual Studio Code` for starting and accessing these reproducile interactive Docker environment

The used python packages during the dataset creation and experiment evaluation are specified in `dataset_requirements.txt` and `experiments_requirements.txt`.
The `experiments_requirements` also have a `wo_version` (without version) instance to create functioning environment, since some packages are already supplied in that used image.

## Dev Containers

A we already stated in [previous section](#requirements), we use Docker to keep reproducible environments for running the test accross different devices. To access these environments interactively, we utilize the Visual Studio Code's[DevConainer](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) extension for this, so you will need to have that installed, if you want to access them.

## Dataset

For the experiments we use dataset derived form the [CoNaLa](https://huggingface.co/datasets/neulab/conala) Dataset using [SpeechT5](https://huggingface.co/microsoft/speecht5_tts) TTS model. This creates pairs of *audio* and their *expected transcriptions*. We then attempt to transcribe this audio using the Whisper and calulate Word Error Rate (WER). This metric is compared to a WER of transcription where no prompt was used to determine whether the experiment improves the performance of the ASR model or not.

## Experiments

These experiments are kept in the `experiments` directory.
There are always 2 files describing the same experiment, since we were not able to utilize the Nvidia GPU inside the Jupyter notebook. Therefore we had to convert those notebooks to classic python scripts to utilize the said GPU.
- `.py` is used as final run of the experiment to take the advantage of GPU accelerated model inference.
- `.ipynb` was use during the earky stages of experiement development to quickly test changes done to the experiment.

At this moment there are 4 experiments.
- `Experiment-base_run` specifies calculation of WER using empty prompt argument of the Whisper model.
- `Experiment-1` - attempts to format incorrectly transcribed words due to phonecic similarity.
- `Experiment-2` - attempts to improve the form of the transcribed code since programming languages follow strict syntax rules.
- `Experiment-3` - attempts to determine how far the Whisper model can improve if an ideal template is supplied through the prompt argument.

## File Structure

There are 2 main directories:
- `dataset` containing the derived dataset and the scripts used to achieve it.
- `experiments` containing the scripts, logs and results of the experiments. 
    - `logs` contains all logs for the experments uncluding DEBUG messages.
    - `results` contains saved results of the experiments.

There is also a supporting folder:
- `.devcontainer` containing the settings for creating the environments mentioned in previous two chapers.

> Note: `.cache` directory will appear containing the cached NN models and datasets.

## Future work
- **Experiment runner:** a prototype that automates experiments defined in JSON, with interchangeable prompt updaters and result handlers. It is unfinished and has known bugs. The code is preserved in the git history at tag `experiment-runner-wip`.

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
This repository sevred as base for experiments for improving the OpenAI's Whisper on the task of *code dication*, because the said ASR model was used in the Voice Coder as work for bachelor thesis. So any further development of this project has stopped for the time being. If somebody from the Charles University in Prague wanted to continue in, reuse or extend any part of this project they are welcome to.