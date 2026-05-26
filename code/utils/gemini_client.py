#!/usr/bin/env python3
"""Gemini API Client Wrapper.

This module provides the GeminiClient class, which implements rate limiting via
TokenBucket, exponential backoff for retries, and local JSON caching for DEV_MODE.
"""

import asyncio
import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

from google import genai
from google.genai import types
from google.genai.errors import APIError

# Try relative and absolute imports to be resilient to path configurations
try:
    from utils.token_bucket import TokenBucket
except ImportError:
    from .token_bucket import TokenBucket

logger = logging.getLogger("gemini_client")


class GeminiClient:
    """Async wrapper for the Gemini API Client with throttling and caching.

    Attributes:
        dev_mode: True if developing locally to enable rate limits and caching.
        token_bucket: TokenBucket rate limiter.
        cache_path: Path to the local JSON cache.
        cache: Cache database mapping prompt hashes to responses.
        cache_lock: Lock to synchronize read/write cache updates.
        client: Official Google GenAI client instance.
    """

    def __init__(self) -> None:
        """Initializes the GeminiClient with rate limits and caching options."""
        # Detect DEV_MODE (default to True)
        dev_mode_str = os.environ.get("DEV_MODE", "True").strip().lower()
        self.dev_mode = dev_mode_str == "true"

        # Rate limits: 15 RPM (0.25 TPS) in DEV_MODE, 900 RPM (15.0 TPS) in Production
        rate = 0.25 if self.dev_mode else 15.0
        self.token_bucket = TokenBucket(rate)

        # Caching paths (dev_mode only)
        # Using a relative path from the repo root
        self.cache_path = Path("data/dev_cache.json")
        self.cache: Dict[str, Any] = {}
        self.cache_lock = asyncio.Lock()

        if self.dev_mode:
            self._load_cache()

        # Initialize the official GenAI Client (resolves GEMINI_API_KEY from environment)
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            self.client = genai.Client()

        logger.info(
            "GeminiClient initialized: DEV_MODE=%s, Rate=%.2f TPS",
            self.dev_mode,
            rate,
        )

    def _load_cache(self) -> None:
        """Loads dev_cache.json if it exists."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                logger.info(
                    "Loaded %d items from local Gemini cache.", len(self.cache)
                )
            except Exception as e:
                logger.error("Failed to load dev cache: %s", e)
                self.cache = {}
        else:
            self.cache = {}

    async def _save_cache(self) -> None:
        """Atomically saves the local cache to data/dev_cache.json."""
        async with self.cache_lock:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = self.cache_path.with_suffix(".tmp")
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f, indent=2, ensure_ascii=False)
                os.replace(temp_path, self.cache_path)
            except Exception as e:
                logger.error("Failed to save dev cache: %s", e)

    def _get_cache_key(
        self, system_instruction: str, contents: str, response_schema: dict
    ) -> str:
        """Generates a unique SHA-256 hash key for caching.

        Args:
            system_instruction: The system instructions string.
            contents: The main input content string.
            response_schema: The dictionary schema of the output.

        Returns:
            The hex digest cache key.
        """
        schema_str = json.dumps(response_schema, sort_keys=True)
        combined = f"{system_instruction}|||{contents}|||{schema_str}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    async def generate_structured(
        self,
        system_instruction: str,
        contents: str,
        response_schema: dict,
        temperature: float = 0.0,
        model_name: str = "gemini-2.5-flash",
    ) -> dict:
        """Sends an async structured content generation request to Gemini.

        Applies local token bucket rate limiting and exponential backoff retries.

        Args:
            system_instruction: Core behavior constraints for the model.
            contents: The conversation turns or text input.
            response_schema: Dict representation of JSON Schema for parsing.
            temperature: Settings from 0.0 (deterministic) to 1.0 (creative).
            model_name: The target model name. Default: gemini-2.0-flash.

        Returns:
            A python dictionary containing the parsed schema-compliant output.
        """
        cache_key = ""
        if self.dev_mode:
            cache_key = self._get_cache_key(
                system_instruction, contents, response_schema
            )
            # Safe read from lock
            async with self.cache_lock:
                if cache_key in self.cache:
                    logger.debug("Cache hit for key: %s", cache_key)
                    return self.cache[cache_key]

        retries = 4
        for attempt in range(retries):
            # Throttle request using the local token bucket
            await self.token_bucket.acquire()

            try:
                # Prepare generation config (snake_case arguments supported)
                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                )

                # Async API call to gemini-2.0-flash
                response = await self.client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )

                response_text = response.text
                if not response_text:
                    raise ValueError(
                        "Received empty text response from Gemini API."
                    )

                result_dict = json.loads(response_text)

                # Save response to cache (DEV_MODE only)
                if self.dev_mode and cache_key:
                    async with self.cache_lock:
                        self.cache[cache_key] = result_dict
                    await self._save_cache()

                return result_dict

            except APIError as e:
                is_rate_limit = False
                # Inspect for HTTP 429 Rate Limits
                if hasattr(e, "code") and e.code == 429:
                    is_rate_limit = True
                elif hasattr(e, "status_code") and e.status_code == 429:
                    is_rate_limit = True
                elif (
                    "429" in str(e)
                    or "RESOURCE_EXHAUSTED" in str(e).upper()
                ):
                    is_rate_limit = True

                if is_rate_limit and attempt < retries - 1:
                    # Exponential backoff with jitter
                    wait_time = (2**attempt) + random.uniform(0.1, 0.5)
                    logger.warning(
                        "Gemini API rate limited (429). Retrying in %.2f seconds (attempt %d/%d)...",
                        wait_time,
                        attempt + 1,
                        retries,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    logger.error(
                        "Gemini API Error: %s (attempts exhausted)", e
                    )
                    raise e

            except Exception as e:
                logger.error("Unexpected error during Gemini API call: %s", e)
                raise e

        raise RuntimeError("Failed to generate response after all retries.")
