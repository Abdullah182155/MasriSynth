# SSDP — Synthetic Speech Data Pipeline for Egyptian Arabic STT

> A data pipeline that produces synthetic Egyptian Arabic speech datasets for fine-tuning Speech-to-Text models. Designed around the practical constraints of dialectal Arabic TTS — where off-the-shelf voices sound formal, prosody is often robotic, and dialect coverage is sparse.

---

## Architecture

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   PROMPT     │───▶│    TTS       │───▶│ AUGMENTATION │───▶│   QUALITY    │───▶│   EXPORT     │
│   ENGINE     │    │   ENGINE     │    │   PIPELINE   │    │   ENGINE     │    │   + REVIEW   │
│              │    │              │    │              │    │              │    │              │
│ • Grammar Ctx│    │ • Edge TTS   │    │ • Noise      │    │ • Duration   │    │ • JSONL      │
│ • LLM Refiner│    │ • gTTS       │    │ • Reverb     │    │ • Silence    │    │ • Review UI  │
│ • Diversity  │    │ • Simulation │    │ • Speed      │    │ • Alignment  │    │ • Filtering  │
│ • Dedup      │    │ • Retry      │    │ • Pitch      │    │ • Repetition │    │              │
└──────────────┘    └──────────────┘    │ • Telephone  │    │ • Language   │    └──────────────┘
                                        │ • Clipping   │    │ • SNR        │
                                        └──────────────┘    └──────────────┘
```

The pipeline has 6 stages:

1. **Text Generation** — Grammar-aware Egyptian Arabic prompts with code-switching, fillers, spelling variants
2. **LLM Refinement** *(optional)* — Gemini Flash post-processes templates into more natural phrasing
3. **Speech Synthesis** — Edge-TTS with gTTS and simulation fallbacks, multi-voice rotation
4. **Audio Augmentation** — Noise, reverb, speed/pitch variation, telephone filter, soft clipping
5. **Quality Scoring** — 6-metric weighted scoring with auto-accept/reject thresholds
6. **Human Review + Export** — Web UI for borderline samples, JSONL export with full metadata

---

## Design Decisions

### Why Synthetic Data for Egyptian Arabic?

Egyptian Arabic (Masri) is spoken by ~100M people and dominates Arabic-language media, yet most publicly available ASR training data is in Modern Standard Arabic (MSA). Models trained primarily on MSA consistently underperform on colloquial Egyptian input — particularly on informal speech, code-switched utterances, and regional vocabulary.

Collecting real Egyptian speech data at scale is expensive and slow. Synthetic data offers a practical way to bootstrap coverage of underrepresented scenarios, vocabulary, and speaker profiles — provided we are honest about the quality ceiling it introduces (see "TTS Realism" below).

### Why Imperfections Matter

Real speech is messy. It contains background noise, hesitations ("يعني", "آه"), variable speaking rate, room reverb, and phone-line degradation. If an STT model trains only on clean synthetic audio, it develops a distribution mismatch that causes performance to degrade on real-world recordings.

The augmentation pipeline deliberately injects these imperfections — not randomly, but with configurable probabilities calibrated to approximate typical recording conditions (e.g., 40% background noise at 10–25 dB SNR, 15% telephone filter).

### Quality Over Quantity

Bad synthetic data is worse than no data. It teaches the model incorrect pronunciations, artificial pacing patterns, and phonetic biases that are hard to unlearn. The pipeline uses a 6-metric scoring system with conservative auto-accept thresholds (≥0.80) specifically to avoid polluting downstream training sets.

---

## TTS Realism: An Honest Assessment

This is the most important trade-off in the pipeline, and it deserves direct discussion.

### The Problem

Both Edge-TTS (`ar-EG-ShakirNeural`, `ar-EG-SalmaNeural`) and gTTS are trained primarily on MSA data. Even when they process Egyptian Arabic text, the resulting speech has several observable issues:

- **MSA-leaning pronunciation** — Certain phonemes shift toward formal Arabic. For example, the Egyptian colloquial "ج" (/g/ as in "go") may be rendered as the MSA "ج" (/dʒ/ as in "judge").
- **Overly clean prosody** — Real Egyptian speech has a distinctive rhythmic quality (faster in Cairo, more melodic in Alexandria) that these voices don't fully capture.
- **Missing dialectal intonation** — Question marking, emphasis patterns, and emotional contour in Masri differ significantly from MSA, and TTS engines largely ignore this.

For STT training, this matters because the model learns to associate Egyptian text with MSA-accented speech. When it encounters real Egyptian speakers, the acoustic mismatch degrades recognition accuracy — especially on informal vocabulary and fast conversational speech.

### How the Pipeline Mitigates This

Since we cannot fix the TTS engine itself, we work around it at every other stage:

| Layer | Mitigation Strategy |
|-------|---------------------|
| **Text input** | Templates use colloquial Egyptian phrasing, not MSA — forcing the TTS to encounter dialect-specific vocabulary ("عاوز" not "أريد", "إزيك" not "كيف حالك") |
| **Grammar-aware context** | Verb conjugation and demonstratives match speaker gender automatically (عامل/عاملة, ده/دي) |
| **Filler injection** | Natural hesitation markers (يعني، طب، بص) are inserted at clause boundaries to break up the robotic cadence |
| **Spelling variants** | Multiple common spellings (عايز/عاوز, كده/كدا/كدة) are cycled to expose the model to orthographic diversity |
| **Speed/pitch augmentation** | Randomized speed (0.85–1.25x) and pitch shifts (±2 semitones) create acoustic variation that partially compensates for the single-speaker quality of each TTS voice |
| **Telephone filter** | Bandpass filtering simulates phone-quality audio, a common real-world recording condition |

This does not fully solve the dialect realism gap, but it significantly narrows it. The remaining gap is why human review exists in the pipeline — a reviewer who speaks Masri can catch samples where the pronunciation is clearly wrong for the given text.

---

## Dialect Realism: Text Transformation Examples

The prompt engine transforms formal/generic Arabic into naturalistic Egyptian phrasing. Below are examples of the kind of output the grammar-aware template engine produces versus what a naive MSA-based approach would generate:

| Formal / MSA | Pipeline Output (Egyptian) |
|---|---|
| كيف حالك؟ | إزيك يا باشا، عامل إيه؟ |
| أريد الذهاب إلى المطار | أنا عاوز أروح المطار |
| هل يمكنك إخباري بالطريق؟ | بقولك إيه يا غالي، أروح ميدان التحرير منين؟ |
| أرسل لي التقرير | يا ريت تبعتلي الـ report على الـ email |
| الطعام حار جداً | الأكل ده حراق أوي يا جماعة، مفيش شاي؟ |
| أنا ضائعة | أنا تايهة بقالي ساعة |
| أريد شراء هذا القميص | بكام القميص ده؟ لا يا عم غالي أوي |
| ما هو موعد الاجتماع؟ | الـ meeting بتاع بكرة الساعة كام؟ |

Note the natural code-switching in work contexts (report, email, meeting), the colloquial fillers (يا غالي, يا عم, بقولك إيه), and gender-aware conjugation (تايهة for female speakers).

---

## Egyptian Arabic Challenges

| Challenge | Solution | Implementation |
|-----------|----------|----------------|
| **Dialectal variation** — Cairo vs. Alexandria vs. Upper Egypt differ in vocabulary and phonology | Persona system with 6 regional profiles | `personas.py` |
| **Code-switching** — Arabic-English mixing is natural in educated/urban speech | Code-switch phrases baked into work/shopping templates | `templates.py` |
| **No standard orthography** — عايز, عاوز, عايزة are all correct | Spelling variant engine randomly alternates common forms | `generator.py` |
| **Informal fillers** — يعني, آه, طب are ubiquitous in conversation | Filler injection at clause boundaries (25% probability) | `generator.py` |
| **Gender agreement** — verbs, adjectives, demonstratives must match speaker | `GrammarContext` class adapts ده/دي, عامل/عاملة dynamically | `templates.py` |
| **Logical coherence** — "ربع كيلو ساندوتش" makes no sense | Slot fillers split by type (countable, weight, plate) | `templates.py` |

---

## Quality Strategy

### Score Formula

```
Q = 0.15·Duration + 0.20·Silence + 0.30·Alignment + 0.15·Repetition + 0.10·Language + 0.10·SNR
```

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| Duration | 15% | Audio length in valid range (1s–15s ideal for STT segments) |
| Silence | 20% | Ratio of silent frames (VAD-based, flags TTS hang/padding issues) |
| Alignment | 30% | Text-audio duration match + energy variation (catches empty/corrupt audio) |
| Repetition | 15% | N-gram repetition in text (catches degenerate template output) |
| Language | 10% | Arabic character ratio (validates dialect content, allows code-switching) |
| SNR | 10% | Signal-to-noise ratio estimate (catches over-augmented samples) |

### Decision Thresholds

| Score | Action |
|-------|--------|
| ≥ 0.80 | Auto-accept |
| 0.50–0.79 | Flagged for human review |
| < 0.50 | Auto-reject |

Alignment receives the highest weight (30%) because it is the best proxy for "did the TTS actually produce meaningful speech for this text?" without running a full ASR decode pass.

---

## Human Review: Why Automated Scoring Is Not Enough

The 6-metric scoring system catches most mechanical failures — silent audio, corrupt files, grossly misaligned durations. But it cannot evaluate **dialect authenticity**, which is the dimension that matters most for Egyptian Arabic STT.

Specifically, automated metrics cannot detect:

- **MSA pronunciation on Egyptian text** — The TTS may produce formally correct Arabic speech that simply doesn't sound Egyptian. A reviewer who speaks Masri immediately hears this.
- **Unnatural intonation** — Egyptian questions have a distinctive rising contour that TTS engines often flatten. This affects how the STT model learns to segment questions from statements.
- **Prosodic mismatch** — A sentence like "والنبي يا شيخ ما تعصبنيش" carries emotional weight that requires specific pacing and emphasis. Robotic delivery strips this and confuses the model during training.
- **Code-switching pronunciation** — English words embedded in Arabic sentences (e.g., "الـ meeting", "الـ password") need to be pronounced naturally in a bilingual context, not with a full English accent.

The review UI is designed for efficiency: keyboard shortcuts (A/R/S/Space), audio auto-play on sample selection, and quality score visualization to help reviewers focus attention on borderline cases rather than re-evaluating obviously good samples.

---

## Observed Failure Cases

These failure modes were identified during pipeline testing and informed the design of the quality scoring and augmentation systems:

| Failure Mode | Impact on STT Training | Mitigation |
|---|---|---|
| **MSA-like pronunciation** — TTS renders "ج" as /dʒ/ instead of Egyptian /g/ | Model learns wrong phoneme-to-grapheme mapping for Egyptian | Text uses colloquial vocabulary that forces dialectal context; flagged during human review |
| **Robotic prosody** — flat, evenly-paced output with no natural rhythm | Model overfits to synthetic cadence, degrades on real speech | Speed augmentation (0.85–1.25x) and pitch shifting (±2st) inject variation |
| **Excessive silence / padding** — TTS adds long pauses before or after speech | Inflates duration metrics, teaches model to expect silence | VAD-based silence scoring (20% weight) catches and penalizes this |
| **Unnatural pacing on long sentences** — TTS slows down or rushes multi-clause sentences | Model mislearns phrase boundaries | Templates are designed for 3–25 word length; filler injection adds natural pause points |
| **Pronunciation collapse on rare words** — TTS mispronounces uncommon Egyptian slang | Incorrect acoustic patterns paired with correct text | Vocabulary is curated from common, well-known Egyptian terms rather than obscure slang |
| **Identical voice texture** — Edge-TTS has only 2 Arabic voices (1 male, 1 female) | Model overfits to limited speaker characteristics | 6-voice rotation with speed/pitch variation creates synthetic speaker diversity; augmentation adds acoustic variation |

---

## Project Structure

```
SSDP/
├── config/
│   ├── settings.yaml          # All pipeline configuration (externalized)
│   └── voices.yaml            # Voice profiles and rotation weights
├── src/
│   ├── prompt_engine/         # Egyptian Arabic text generation
│   │   ├── generator.py       # Main generator with diversity + dedup
│   │   ├── templates.py       # Grammar-aware lambda templates + GrammarContext
│   │   ├── personas.py        # Regional Egyptian personas (6 profiles)
│   │   ├── diversity.py       # Scenario distribution tracking
│   │   └── llm_refiner.py     # Optional Gemini Flash post-processor
│   ├── tts_engine/
│   │   ├── synthesizer.py     # Multi-engine TTS (Edge → gTTS → simulation)
│   │   └── voice_manager.py   # Voice rotation and balance
│   ├── augmentation/
│   │   └── pipeline.py        # 7 augmentation types with configurable rates
│   ├── quality/
│   │   └── scorer.py          # 6-metric weighted quality scoring
│   ├── export/
│   │   └── exporter.py        # JSONL manifest + audio packaging
│   ├── pipeline/
│   │   └── orchestrator.py    # End-to-end orchestration with checkpointing
│   └── utils/
│       ├── db.py              # SQLite metadata + state management
│       ├── cache.py           # SHA-256 dedup + Jaccard similarity
│       └── audio.py           # Audio I/O (WAV read/write)
├── scripts/
│   ├── run_pipeline.py        # CLI entry point
│   ├── run_review.py          # Review UI HTTP server
│   └── review_ui.html         # Review dashboard (HTML/CSS/JS)
├── tests/
│   ├── test_grammar.py        # GrammarContext unit tests
│   └── test_quality.py        # Quality scorer unit tests
├── data/                      # Generated data (gitignored)
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline (generates 50 samples end-to-end)
python scripts/run_pipeline.py -n 50

# Launch review UI
python scripts/run_review.py -p 8080
# Open http://127.0.0.1:8080

# Optional: enable LLM refinement
export GEMINI_API_KEY="your-key-here"
# Then set llm_refiner.enabled: true in config/settings.yaml
```

### Review UI Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `A` | Accept sample |
| `R` | Reject sample |
| `S` | Skip to next |
| `Space` | Play/pause audio |

---

## Configuration

All settings are externalized in `config/settings.yaml`:

- **Prompt diversity** — code-switching probability, filler rates, max scenario ratio, dedup threshold
- **TTS engine** — primary/fallback engine selection, sample rate, voice mapping
- **LLM refiner** — Gemini model, batch size, rate limiting
- **Augmentation** — per-effect probability and parameter ranges
- **Quality thresholds** — accept/reject cutoffs, per-metric weights
- **Reliability** — retry count, exponential backoff schedule, checkpoint toggle
- **Storage** — all directory paths configurable

---

## Output Format

Each exported sample is a JSONL record:

```json
{
  "id": "ssdp_a1b2c3d4",
  "audio_path": "audio/ssdp_a1b2c3d4.wav",
  "text": "بكام القميص ده؟ لا يا عم غالي أوي",
  "text_normalized": "بكام القميص ده لا يا عم غالي أوي",
  "duration_sec": 4.2,
  "quality_score": 0.93,
  "quality_breakdown": { "duration": 1.0, "silence": 0.78, "alignment": 0.95, ... },
  "review_status": "accepted",
  "tags": [],
  "tts_engine": "edge",
  "voice_id": "eg_male_young",
  "scenario": "shopping",
  "augmentations": ["noise_snr18", "reverb_medium"],
  "prompt_persona": { "region": "cairo", "gender": "male", "age_group": "18-25" }
}
```

**Format rationale:**
- **JSONL** — streamable, line-by-line processable, directly compatible with HuggingFace `datasets` and NeMo
- **`quality_breakdown`** — enables re-filtering at different thresholds without re-scoring
- **`augmentations`** — enables ablation studies (e.g., "how does the model perform on telephone-filtered vs. clean samples?")
- **`scenario` + `persona`** — enables stratified sampling to ensure training set balance
- **`text_normalized`** — stripped of punctuation, ready for CTC/attention loss computation

---

## Reliability

The pipeline is designed to handle long-running synthesis gracefully:

- **SQLite checkpointing** — Every sample's state (text_generated → synthesized → augmented → quality_scored) is persisted. If the pipeline crashes mid-run, restarting picks up from the last checkpoint.
- **Retry with exponential backoff** — TTS failures are retried up to 3 times with configurable backoff (2s, 5s, 15s). This handles transient network issues with Edge-TTS.
- **Multi-engine fallback** — If Edge-TTS fails (e.g., API rate limit), the pipeline falls back to gTTS, then to a local simulation engine for offline operation.
- **Batch processing** — Synthesis and scoring process in configurable batches (default 10) with progress logging.
- **Dedup caching** — SHA-256 hash + Jaccard similarity prevents generating duplicate or near-duplicate texts across runs.

---

## Known Limitations

1. **TTS dialect gap** — Edge-TTS and gTTS are MSA-optimized. Despite text-level mitigations, the resulting speech has MSA phonetic tendencies that a native Masri speaker would notice. This is the primary quality ceiling of the current pipeline.
2. **No forced alignment** — Alignment scoring uses heuristic proxies (duration ratio + energy variation), not Whisper CER. This means some poorly-transcribed samples may pass quality scoring.
3. **Limited speaker diversity** — Edge-TTS provides only 2 Egyptian Arabic voices. Voice rotation and augmentation create synthetic diversity, but the underlying vocal timbre is limited.
4. **Gaussian noise only** — Noise injection uses white noise and DSP effects rather than real environmental corpora (MUSAN, DNS Challenge). Real-world noise patterns are more varied.
5. **Regional dialect isolation** — The persona system tags regions (Cairo, Alexandria, Upper Egypt) but the TTS voice does not change pronunciation by region. Text-level differences are present; acoustic-level differences are not.

---

## Future Work

These improvements are ordered by expected impact on downstream STT accuracy:

1. **CER-based quality scoring** — Replace heuristic alignment with a WhisperX decode pass. Reject any sample where CER between decoded text and prompt exceeds a threshold (e.g., 15%). This directly measures whether the audio matches the transcript.
2. **STT feedback loop** — After initial model fine-tuning, use the model's own confidence scores to identify which synthetic samples are confusing it. Re-weight or remove those samples in subsequent training rounds.
3. **Active learning for review** — Prioritize human review of samples where the automated quality score disagrees with the STT model's confidence, rather than reviewing uniformly.
4. **Real speaker integration** — Mix synthetic data with even small amounts of real Egyptian speech (e.g., 20% real + 80% synthetic) following curriculum learning schedules. This anchors the model in real acoustic patterns.
5. **Adversarial prompt generation** — Generate intentionally difficult cases: minimal pairs (كلب/قلب), fast speech, digit sequences, Arabizi (3ady keda), and domain-specific terminology (medical, legal) that stress-test model generalization.
6. **Speaker diversity via voice cloning** — Use services like ElevenLabs or XTTS-v2 to clone real Egyptian speakers (with consent), dramatically improving acoustic authenticity.
7. **Inter-annotator agreement** — Deploy the review UI to multiple reviewers and measure agreement. Samples with low agreement are the most informative for understanding pipeline failure modes.

---

## Trade-offs

| Decision | Rationale | What We Give Up |
|---|---|---|
| Edge-TTS over ElevenLabs | Free, no API key required, good-enough quality for bootstrapping | Authentic dialect prosody and intonation |
| Template engine over LLM-only | Deterministic, fast, grammar-guaranteed, no API dependency | Infinite text diversity (partially mitigated by LLM refiner option) |
| Conservative auto-accept (≥0.80) | Protects training set from borderline samples | Some acceptable samples require manual review |
| Augmentation over real noise | Reproducible, configurable, no data licensing concerns | Acoustic realism of real environmental noise |
| SQLite over distributed DB | Simple, zero-config, sufficient for single-machine runs | Horizontal scaling across multiple workers |

---

## License

Internal use — not for public distribution.
