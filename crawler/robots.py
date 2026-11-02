"""
Robots.txt verification and polite rate limiter.
Respects IIIT Bhagalpur web policies and ethical crawling constraints.
"""

import logging
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RobotsChecker:
    """Checks robots.txt permissions and enforces polite crawler delay."""

    def __init__(self, robots_url: str = None, user_agent: str = None):
        self.robots_url = robots_url or f"{config.BASE_URL}/robots.txt"
        self.user_agent = user_agent or config.USER_AGENT
        self.parser = RobotFileParser()
        self.parser.set_url(self.robots_url)
        self.is_loaded = False
        self.last_request_time = 0.0
        self.delay_seconds = config.CRAWL_DELAY_SECONDS

        self._load_robots()

    def _load_robots(self) -> None:
        """Attempts to read and parse robots.txt with network fallback."""
        try:
            logger.info("Fetching robots.txt from: %s", self.robots_url)
            self.parser.read()
            self.is_loaded = True

            # Check if robots.txt specifies a crawl-delay
            custom_delay = self.parser.crawl_delay(self.user_agent)
            if custom_delay:
                self.delay_seconds = max(float(custom_delay), config.CRAWL_DELAY_SECONDS)
                logger.info("robots.txt specified crawl-delay: %.1f seconds", self.delay_seconds)
            else:
                logger.info("Using default polite crawl-delay: %.1f seconds", self.delay_seconds)

        except Exception as err:
            logger.warning(
                "Unable to fetch live robots.txt (%s). Falling back to conservative same-domain policy.",
                err,
            )
            self.is_loaded = False

    def can_fetch(self, url: str) -> bool:
        """
        Determines if the given URL is allowed to be crawled.
        Enforces domain boundary and robots.txt disallow rules.
        """
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()

        # Enforce strict domain boundary
        if not any(netloc == domain or netloc.endswith(f".{domain}") for domain in config.ALLOWED_DOMAINS):
            logger.debug("URL outside allowed domains disallowed: %s", url)
            return False

        # If live robots.txt was parsed, consult it
        if self.is_loaded:
            allowed = self.parser.can_fetch(self.user_agent, url)
            if not allowed:
                logger.info("Disallowed by robots.txt: %s", url)
            return allowed

        # Fallback conservative check: Disallow common sensitive endpoints
        disallowed_prefixes = ["/admin", "/login", "/user", "/cgi-bin", "/internal", "/private"]
        for prefix in disallowed_prefixes:
            if parsed.path.lower().startswith(prefix):
                logger.info("Disallowed by default safety filter: %s", url)
                return False

        return True

    def wait_polite(self) -> None:
        """Enforces rate limiting delay between consecutive network requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.delay_seconds:
            sleep_duration = self.delay_seconds - elapsed
            time.sleep(sleep_duration)
        self.last_request_time = time.time()

