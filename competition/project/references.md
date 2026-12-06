# References

These are the sources behind the motivation on [The problem and the idea](01-problem-and-idea.md). Each entry
says what the source shows and how far we checked it. All were read on 5 December 2026. A quoted phrase was read
on the page itself. A figure marked as taken from a summary was not read in the paper's own table and should be
checked before it goes into the public writeup.

## Gemma 4 and its audio input

| Source | What it shows |
|---|---|
| Gemma Team, Google DeepMind. [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770). arXiv 2607.02770, version 2 of 24 July 2026. | E2B and E4B "use a 305M audio encoder that processes audio in 40ms chunks", built on USM and kept frozen during pre-training. Audio is evaluated on FLEURS transcription and CoVoST translation. E2B averages a word error rate of 0.090 on FLEURS and E4B 0.075. The body we read reports no tool calling from audio. We read the first 40,000 characters; the appendix came from a summary. |
| Google DeepMind. [Audio understanding with Gemma 4](https://gemma.ai/get-started/capabilities/audio/). Gemma documentation, undated. | The small models "are trained for multilingual speech recognition" and for speech translation. One second of audio is 25 tokens, a clip is 30 seconds at most, and input is one channel at 16 kHz. The page says nothing about accuracy on numbers or names, or about tool calling from audio. |
| Google. [Gemma 4 E2B model card](https://huggingface.co/google/gemma-4-E2B-it). Hugging Face. | E2B has 2.3B effective parameters and 5.1B with embeddings, E4B 4.5B and 8B. Both target "mobile and edge devices". The card lists native function calling for the family and audio tasks of transcription and translation. |

## The benchmark and the scores we compare with

| Source | What it shows |
|---|---|
| Broughton et al., Liquid AI. [AudioFC: Evaluating Function Calling from Speech](https://www.liquid.ai/blog/audio-fc-v1.0). Blog post, 2 December 2026. Data on [Hugging Face](https://huggingface.co/datasets/LiquidAI/audio-fc), code on [GitHub](https://github.com/Liquid4All/audio-fc). | The benchmark we use: 1,000 English scenarios, eight task types, 181 functions, speech synthesized with VoxCPM2 from Common Voice reference voices. The post gives scores per task type for nine models, including Gemma 4 E2B and E4B. It notes: "Spoken language often differs from its written form, particularly in how dates, numbers, and names are said." It has no text-input baseline, which is the comparison we add. |
| Liquid AI. [LFM3-Audio-2B model card](https://huggingface.co/LiquidAI/LFM3-Audio-2B). Hugging Face. | LFM3-Audio-2B scores 58.1 on AudioFC with limited scoring and 51.8 with continued scoring, as reported by its makers. The card's separate internal tool-calling test lists Gemma 4 E2B at 55.6 and E4B at 72.4. |
| Community evaluation results for [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it/discussions/58) on Hugging Face. | AudioFC accuracy of 55.2% for E2B, submitted by a community member and marked unverified. Our run gives 54.2%. |

## The gap between reading and listening in speech models

| Source | What it shows |
|---|---|
| Xiang et al. [Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models](https://arxiv.org/abs/2510.12116). EMNLP 2025 according to the arXiv record. | Speech models "exhibit a 25% performance decline on speech inputs relative to their base models on text". The split of that decline into fine-tuning loss and alignment loss came from a summary. |
| Wang et al. [Closing the Modality Reasoning Gap for Speech Large Language Models](https://arxiv.org/abs/2601.05543). ACL 2026 according to the arXiv record. | Phi-4-MM averages 63.23 from audio and 78.39 from text on two reasoning benchmarks before their method, read in the paper's first table. Their method uses reinforcement learning with the model's own text behaviour as the reference. It is the closest recent work to ours in aim, on 7B models and question answering. |
| Hsu et al. [Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech-Text Modality Gap](https://arxiv.org/abs/2603.01502). arXiv, March 2026. | Qwen2.5-Omni scores 72.7 from text and 59.9 from speech on VoiceBench BBH. The gap depends on the task, and on one benchmark speech is ahead. |

## Tool calling from speech and exact values

| Source | What it shows |
|---|---|
| Laskar et al., Dialpad. [From Text to Voice: A Reproducible and Verifiable Framework for Evaluating Tool Calling LLM Agents](https://arxiv.org/abs/2605.15104). TMLR according to the arXiv record. | Text tool-calling benchmarks converted to speech. The abstract states that "degradations most often reflect misunderstandings of argument values in the speech" and gives a text-to-voice gap of 1.8 to 4.8 points for three large models. Those models are far larger than E2B, whose gap we measure at 13.7 points. |
| Peng et al. [Spoken Function Calling: A New Perspective on Spoken Language Understanding for Large Audio Language Models](https://arxiv.org/abs/2608.05126). ACM MM 2026 according to the arXiv record. | Qwen3-32B scores 64.02 as a text model and 48.96 behind a speech recognizer on their benchmark, read in the paper's fifth table. |
| Jain et al. [VoiceAgentBench: Are Voice Assistants ready for agentic tasks?](https://arxiv.org/abs/2510.07978). arXiv, October 2025. | Pipelines of a recognizer and a text model "outperform end-to-end SpeechLMs", reaching "up to 60.6% average parameter-filling accuracy on English". |
| Pahwa et al. [Audio2Tool: Speak, Call, Act](https://arxiv.org/abs/2604.22821). arXiv, April 2026. | A 30,000-query speech tool-use dataset with corrections and distractors as separate difficulty tiers. The paper concludes that systems "struggle with compositional reasoning and accurate argument grounding". |
| Ayllon and Leung, Hume AI. [When low word error rate is not enough: Measuring entity accuracy in ASR](https://www.hume.ai/blog/asr-entity-accuracy-benchmark). Blog post, 20 November 2026. | Across 45 transcription systems, the 37 with a word error rate under 10% got between 58% and 82% of entities right. Alphanumeric strings average 53% and email addresses 16% across all systems. It measures transcription, not tool calling, and it is a vendor's own benchmark. |
| Soniox. [Alphanumerics in speech recognition](https://soniox.com/wiki/alphanumeric-transcription). Explainer, updated 1 July 2026. | A plain account of why digit strings fail: "any digit misheard stays misheard", because no context can repair it. It gives no measurements. |

## Training a speech pathway on a text model's own answers

Our method follows these four works. Each attaches a speech front end to a text-only model. We apply the idea to
a released model that already listens.

| Source | What it shows |
|---|---|
| Held et al. [Distilling an End-to-End Voice Assistant Without Instruction Training Data](https://arxiv.org/abs/2410.02678). ACL 2025. | DiVA trains the speech side so that the model's output on audio matches a frozen text model's output on the transcript, using only transcribed speech. The abstract reports "a 72% win rate" against Qwen 2 Audio in a user study. |
| Wang et al. [BLSP: Bootstrapping Language-Speech Pre-training via Behavior Alignment of Continuation Writing](https://arxiv.org/abs/2309.00916). arXiv, September 2023. | Trains a small adapter so that the model shows "the same generation behavior regardless of the modality of input". On their question set the text path is accepted 94.5% of the time and the speech path 88.5%. |
| Fathullah et al. [AudioChatLlama: Towards General-Purpose Speech Abilities for LLMs](https://arxiv.org/abs/2311.06753). arXiv, November 2023. | Trains only the audio encoder, on a frozen model's replies to transcripts, with no curated paired data. |
| Shao et al. [AzeroS: Extending LLM to Speech with Self-Generated Instruction-Free Tuning](https://arxiv.org/abs/2601.06086). Technical report, December 2025. | The frozen model generates its own targets from a text version of the speech. Self-generated targets score 68.70 on VoiceBench where ordinary instruction tuning scores 22.26, read in the paper's third table. |

## Building requests with known answers

These are the sources the request generator follows; [the data page](../data/README.md#the-generator) says how.
They were checked on 6 December 2026: titles, authors and venues on the arXiv, ACL Anthology or proceedings
pages. The method notes for ToolACE, Hammer, the Schema-Guided Dialogue dataset and When2Call were read in the
papers. The others come from a summary of the abstract and should be read in the paper before the public
writeup quotes them.

| Source | What the generator takes from it |
|---|---|
| Liu et al., Salesforce. [APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets](https://arxiv.org/abs/2406.18518). NeurIPS 2024, Datasets and Benchmarks. | Every generated item passes "format checking, actual function executions, and semantic verification". Our checker keeps the first stage as a schema check. The other two are replaced by building each request from its call, so the label is known before the sentence exists. |
| Liu et al. [ToolACE: Winning the Points of LLM Function Calling](https://arxiv.org/abs/2409.00920). ICLR 2025. | A rule layer checks the tool name, the required parameters and the formats without running anything, and the data covers single, parallel, dependent and non-tool-use dialogs. Our categories cover the same four, under AudioFC's names. |
| Lin et al. ["Hammer: Robust Function-Calling for On-Device Language Models via Function Masking"](https://arxiv.org/abs/2410.04587). ICLR 2025. | Irrelevance examples are made by removing the correct function from the candidates. Half of our no-tool training requests are made this way. The paper also replaces function and parameter names with random strings in training, so the model reads descriptions; we have not done this. |
| Ross et al., NVIDIA. [When2Call: When (not) to Call Tools](https://aclanthology.org/2025.naacl-long.174). NAACL 2025. | Each item with a known call yields a variant with one required parameter dropped, where the right answer is a follow-up question, and a variant the tool cannot answer. Our clarification and no-tool switches are these two variants. |
| Patil et al. [The Berkeley Function Calling Leaderboard (BFCL)](https://proceedings.mlr.press/v267/patil25a.html). ICML 2025. Version 3 is described in a [blog post](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) of 19 September 2024. | Version 3 adds "Missing Parameters" and "Missing Functions" categories, built by removing a detail from the request or withholding a function. |
| Rastogi et al., Google. [Towards Scalable Multi-domain Conversational Agents: The Schema-Guided Dialogue Dataset](https://arxiv.org/abs/1909.05855). AAAI 2020 according to the arXiv record. | A simulator produces outlines from service schemas, templates turn them into sentences, and paraphrasers must repeat each value exactly, so values are found again by string search. The evaluation sets hold services that training never saw. We use the first two steps and the same split by service; a paraphrase pass is the step we have not added. |
| Shah et al., Google. [Building a Conversational Agent Overnight with Dialogue Self-Play](https://arxiv.org/abs/1801.04871). arXiv, 2018. | Outlines come first and natural wording second. |
| Tian et al. [SAP: State-Guided Data Synthesis with Argument Provenance for Multi-Turn Tool Use](https://arxiv.org/abs/2609.06124). EMNLP 2026 according to the arXiv record. | Every argument has a declared source, and a deterministic check confirms that a value the user gave appears in the user's message. Our rows mark which arguments the user said, and the checker looks for each one in the written turns and reads it back from the spoken turns. |
| Mao et al., Salesforce. [BFCL Audio: An Audio Function Calling Evaluation for Large Language Models](https://proceedings.mlr.press/v306/mao26b.html). ICML 2026. | Text queries are rewritten as speech, with fillers and with key entities spelled letter by letter, and the original call stays the label. |
| Gardner et al. [Evaluating Models' Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117). Findings of EMNLP 2020. | Small edits to a test item that change the right answer. Their edits are made by hand. Ours are drawn by program: values that sound alike, and a wrong value with two digits swapped that the user then corrects. |

Peng et al., listed under tool calling from speech above, add spoken features and say formats aloud ("abc at
gmail dot com") in a separate pass after the label is fixed, and keep speakers apart across their splits. The
AudioFC post describes the same order: dates, numbers and email addresses are rewritten to be pronounced, and
the reference arguments stay in written form.

## What we looked for and did not find

- A published measurement of Gemma 4 calling tools from audio, apart from AudioFC and Liquid's internal test.
- Error rates of Gemma 4 on numbers, codes or names in speech.
- A reading-against-listening comparison of any Gemma model on tool calling.

Their absence is the reason the measurements on [How we got here](02-how-we-got-here.md) were needed.
