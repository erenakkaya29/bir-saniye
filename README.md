# Bir Saniye

When should a Turkish voice assistant pay for a second transcription, and when should it ask the caller to repeat a number?

[Listen to the demo](https://erenakkaya29.github.io/bir-saniye/) · [Open the experiment in Google Colab](https://colab.research.google.com/github/erenakkaya29/bir-saniye/blob/main/research/Bir_Saniye.ipynb)

Start the greeting, then press **Araya gir**. The public recording plays while the assistant is speaking. The detector listens to the caller channel and cuts the greeting when it detects sustained speech. Compare what you heard with the two transcripts. The demo plays entirely in the browser.

<!-- FINDINGS:START -->
**Measured starting point.** On the next 30 Turkish FLEURS test clips in the original notebook, increasing Medium's beam width cost an additional 46.66 seconds and produced the same rounded corpus WER.

| Archived policy | Clips | WER after Turkish ITN and suffix normalization | Decode time | Real-time factor |
|---|---:|---:|---:|---:|
| Medium, beam 5 | 30 | 8.08% | 78.42 s | 0.214 |
| Medium, beam 10 | 30 | 8.08% | 125.08 s | 0.342 |

This comparison used a fixed run order. The original notebook did not record per-clip timings or include explicit GPU synchronization. The new validation experiment below measures selective second reads separately.
<!-- FINDINGS:END -->

**Researcher's notes.** After listening and measuring, write three sentences here. In which clip did the second read help? Where did it cost time without fixing the important word? What would you test first on a telephone call?

## Reproduce the routing decision

1. Open the notebook in `research/` in a Colab GPU runtime. Keep its default 80-record selection, or choose the predeclared 40-record short run before inspecting recordings. The loader reads the pinned Turkish validation Parquet file directly.
2. Listen while only the audio and reference are visible. Mark numbers by value and proper names by their reference spans. A reviewed record with no critical field is different from an unreviewed record.
3. Decode the development set. Small and Medium use Turkish transcription with beam 5, temperature zero and the same GPU. Small's mean segment log probability ranks uncertain reads. It is an uncalibrated score. Choose a threshold that sends roughly one in five development recordings to Medium and write down why.
4. Freeze the choice before examining holdout predictions. Each comparison uses all held-out utterances. Small-only pays for Small, Medium-only pays for Medium, and both routing policies pay for Small on every clip plus Medium on each selected clip. The seeded random policy sends exactly as many clips as the threshold rule.
5. Export the report and the three example recordings. Copy the exported `data.js` and `audio/` into `dist/`. The demo will read the frozen decision, the measured GPU times and the selected examples. To replace the archive table above with the holdout results, run `python tools/update_readme.py path/to/results.json`.

The split is by sentence identity. Corpus WER and CER pool edit counts over reference words and characters respectively. Character scoring includes internal spaces. The number check distinguishes Turkish integer values such as “on yedi” and “on sekiz”. Equal values in both transcripts can still be wrong. The name score counts exact normalized spans, so listen before attributing a spelling difference to a different person. Read speech and a clean, isolated playback channel are easier than an overlapping telephone call with noise and echo.

## Run and publish the demo

From the project directory, `python -m http.server 8000 --directory dist` serves the demo at `http://localhost:8000`. For an offline copy, run `python tools/build_offline.py dist Bir_Saniye.html` and open the resulting file. It includes the recordings and both assistant prompts.

To publish to GitHub Pages, push the project to your repository, select **Settings → Pages → Source → GitHub Actions**, then run **Actions → Publish demo → Run workflow** on the default branch. The workflow publishes only `dist/` and returns the live URL in the deployment summary. Replace the first link above with that URL before sharing.

## Audio and models

The caller recordings and reference transcriptions are from Google FLEURS, Turkish `tr_tr`, under CC BY 4.0. The archive demonstration uses test clips. The routing experiment uses validation clips, with disjoint development and evaluation subsets. Bundling and conversion for browser playback are the only intended audio changes. [FLEURS dataset and authors](https://huggingface.co/datasets/google/fleurs) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

The assistant's greeting and confirmation are generated with the Turkish eSpeak NG voice. Its two recorded prompts make the interruption repeatable. Model predictions in the new experiment use the multilingual Small and Medium checkpoints distributed by OpenAI. [eSpeak NG](https://github.com/espeak-ng/espeak-ng) · [Whisper](https://github.com/openai/whisper)
