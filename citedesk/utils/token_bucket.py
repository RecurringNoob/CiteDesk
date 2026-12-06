#!/usr/bin/env python3
"""Token Bucket Rate Limiter.

This module provides the async TokenBucket class for throttling concurrent
tasks to conform to API rate limits.
"""

import asyncio
import logging
import time

logger = logging.getLogger("token_bucket")


class TokenBucket:
    """Async Token Bucket Rate Limiter.

    Throttles local coroutines to a specific rate (calls per second) using
    precise monotonic time tracking and locking for safety.

    Attributes:
        rate: Rate of token replenishment per second.
        max_tokens: Maximum capacity of the token bucket.
        tokens: Current number of tokens in the bucket.
        last_update: Monotonic time when the bucket was last updated.
        lock: Lock to synchronize access to the token bucket.
    """

    def __init__(self, rate: float) -> None:
        """Initializes the TokenBucket.

        Args:
            rate: Replenishment rate (calls per second).
        """
        self.rate = float(rate)
        # For very small rates, ensure the capacity is at least 1.0 token
        self.max_tokens = max(1.0, self.rate)
        self.tokens = self.max_tokens
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()
        logger.debug(
            "Initialized TokenBucket: rate=%.3f, max_tokens=%.3f",
            self.rate,
            self.max_tokens,
        )

    async def acquire(self) -> None:
        """Acquires a single token, blocking until one is available."""
        async with self.lock:
            while True:
                now = time.monotonic()
                # Calculate elapsed time and add tokens
                elapsed = now - self.last_update
                self.tokens = min(
                    self.max_tokens, self.tokens + elapsed * self.rate
                )
                self.last_update = now

                # If we have at least 1 token, consume it and return
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    logger.debug(
                        "Token acquired. Remaining tokens: %.3f", self.tokens
                    )
                    return

                # Calculate wait time for the next token to be available
                needed = 1.0 - self.tokens
                wait_time = needed / self.rate
                logger.debug(
                    "Token unavailable. Sleeping for %.4f seconds...",
                    wait_time,
                )
                await asyncio.sleep(wait_time)
