"""LLM-based post-processor for refining Egyptian Arabic prompts using Gemini."""

import os
import time
import logging
from typing import Optional

logger = logging.getLogger("ssdp.llm_refiner")

# System prompt for Gemini
REFINE_SYSTEM_PROMPT = """أنت خبير في اللهجة المصرية العامية. مهمتك هي تحسين الجمل التالية لتكون أكثر طبيعية وواقعية كأنها كلام مصري حقيقي.

القواعد:
1. استخدم اللهجة المصرية العامية فقط (مش الفصحى)
2. خلي الجمل طبيعية كأن حد بيتكلم في الشارع
3. ممكن تضيف كلمات حشو طبيعية زي "يعني"، "طب"، "بص"
4. لو في كلام إنجليزي (code-switching)، خليه زي ما هو
5. متغيرش المعنى الأساسي للجملة
6. الطول يفضل قريب من الأصل
7. رد بالجمل المحسنة فقط، كل جملة في سطر جديد، من غير أرقام أو شرح"""


class LLMRefiner:
    """
    Uses Gemini Flash to post-process template-generated text
    into more natural Egyptian Arabic.

    Features:
    - Batch mode: sends 5 sentences per API call to minimize quota usage
    - Rate limiting: respects free tier (10 RPM)
    - Auto-disable on quota exhaustion (429 errors)
    - Graceful fallback: returns original text on any failure
    """

    def __init__(self, config: dict):
        llm_cfg = config.get("llm_refiner", {})
        self.enabled = llm_cfg.get("enabled", False)
        self.api_key = llm_cfg.get("api_key", "") or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = llm_cfg.get("model", "gemini-2.0-flash")
        self.batch_size = llm_cfg.get("batch_size", 5)
        self.rate_limit_rpm = llm_cfg.get("rate_limit_rpm", 10)
        self._model = None
        self._initialized = False
        self._quota_exhausted = False  # Auto-disable on 429
        self._stats = {"refined": 0, "failed": 0, "skipped": 0, "api_calls": 0}
        self._last_call_time = 0

        # Filter out placeholder API keys
        if self.api_key.startswith("${"):
            self.api_key = ""

        if self.enabled and self.api_key:
            self._init_model()
        elif self.enabled and not self.api_key:
            logger.warning("LLM refiner enabled but no API key found. Set GEMINI_API_KEY env var.")
            self.enabled = False

    def _init_model(self):
        """Initialize the Gemini model."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=REFINE_SYSTEM_PROMPT,
                generation_config={
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_output_tokens": 1000,
                },
            )
            self._initialized = True
            logger.info(f"LLM Refiner initialized with {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            self.enabled = False

    def _rate_limit(self):
        """Enforce rate limiting between API calls."""
        min_interval = 60.0 / self.rate_limit_rpm
        elapsed = time.time() - self._last_call_time
        if elapsed < min_interval:
            sleep_time = min_interval - elapsed
            time.sleep(sleep_time)
        self._last_call_time = time.time()

    def _is_quota_error(self, error: Exception) -> bool:
        """Check if error is a 429 quota exceeded error."""
        error_str = str(error)
        return "429" in error_str or "quota" in error_str.lower()

    def _refine_batch_call(self, texts: list) -> list:
        """
        Send multiple sentences in one API call to minimize quota usage.
        Returns list of refined texts (same order).
        """
        if not self.enabled or not self._initialized or self._quota_exhausted:
            return texts

        try:
            self._rate_limit()

            # Build numbered list
            numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
            prompt = f"""حسّن الجمل دي عشان تبقى مصرية طبيعية أكتر. رد بنفس الترتيب، كل جملة في سطر:

{numbered}

الجمل المحسنة:"""

            response = self._model.generate_content(prompt)
            self._stats["api_calls"] += 1

            if response and response.text:
                lines = response.text.strip().split("\n")
                cleaned = []
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    # Remove "1. " or "1- " prefix
                    for prefix_len in range(1, 4):
                        prefix = line[:prefix_len]
                        if prefix.rstrip(".-)").isdigit():
                            rest = line[prefix_len:].lstrip(".-) ")
                            if rest:
                                line = rest
                                break
                    cleaned.append(line)

                if len(cleaned) == len(texts):
                    valid = []
                    for orig, ref in zip(texts, cleaned):
                        ref = ref.strip('"').strip("'").strip()
                        if ref and 0.3 < len(ref) / max(len(orig), 1) < 3.0:
                            valid.append(ref)
                        else:
                            valid.append(orig)
                    return valid

            return texts
        except Exception as e:
            if self._is_quota_error(e):
                logger.warning("Gemini quota exhausted — disabling LLM refiner for this run.")
                self._quota_exhausted = True
            else:
                logger.warning(f"LLM refinement failed: {e}")
            return texts

    def refine_batch(self, samples: list) -> list:
        """
        Refine a batch of samples using batched API calls.
        Auto-disables on quota exhaustion to avoid spamming errors.
        """
        if not self.enabled:
            return samples

        logger.info(f"Refining {len(samples)} prompts with {self.model_name} (batch_size={self.batch_size})...")

        for start in range(0, len(samples), self.batch_size):
            # Stop if quota exhausted
            if self._quota_exhausted:
                remaining = len(samples) - start
                logger.info(f"  Skipping remaining {remaining} samples (quota exhausted)")
                break

            end = min(start + self.batch_size, len(samples))
            batch = samples[start:end]
            texts = [s["text"] for s in batch]

            refined_texts = self._refine_batch_call(texts)

            for sample, refined in zip(batch, refined_texts):
                if refined != sample["text"]:
                    sample["text_original"] = sample["text"]
                    sample["text"] = refined
                    self._stats["refined"] += 1

            logger.info(f"  Batch {start//self.batch_size + 1}: processed {start+1}-{end}/{len(samples)}")

        logger.info(f"  Done: {self._stats['refined']} refined, "
                     f"{self._stats['failed']} failed, "
                     f"{self._stats['api_calls']} API calls"
                     f"{' (QUOTA EXHAUSTED)' if self._quota_exhausted else ''}")
        return samples

    def get_stats(self) -> dict:
        stats = self._stats.copy()
        stats["quota_exhausted"] = self._quota_exhausted
        return stats
