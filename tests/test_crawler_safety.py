# Unit tests for Crawler Domain Boundaries, URL Normalization, and Robots.txt.
from crawler.discover import URLDiscoverer
from crawler.robots import RobotsChecker
from config import config


def test_url_normalization():
    discoverer = URLDiscoverer()

    # Strips fragments
    url_with_frag = "https://www.iiitbh.ac.in/course-curriculum#semester-3"
    norm = discoverer.normalize_url(url_with_frag)
    assert "#" not in norm
    assert norm == "https://www.iiitbh.ac.in/course-curriculum"

    # Lowercases host
    url_mixed_case = "HTTPS://WWW.IIITBH.AC.IN/hostels/"
    norm_case = discoverer.normalize_url(url_mixed_case)
    assert "https://www.iiitbh.ac.in/hostels" == norm_case

    # Resolves relative URLs
    base = "https://www.iiitbh.ac.in/downloads"
    rel = "/forms/leave_form.pdf"
    resolved = discoverer.normalize_url(rel, base_url=base)
    assert resolved == "https://www.iiitbh.ac.in/forms/leave_form.pdf"

    # Strips tracking query parameters
    tracking_url = "https://www.iiitbh.ac.in/notice?utm_source=fb&utm_medium=cpc&id=12"
    clean_url = discoverer.normalize_url(tracking_url)
    assert "utm_source" not in clean_url
    assert "id=12" in clean_url


def test_domain_boundary_enforcement():
    discoverer = URLDiscoverer()

    assert discoverer.is_allowed_domain("https://www.iiitbh.ac.in/curriculum") is True
    assert discoverer.is_allowed_domain("https://iiitbh.ac.in/hostels") is True
    assert discoverer.is_allowed_domain("https://subdomain.iiitbh.ac.in/page") is True

    # Foreign domains must be rejected
    assert discoverer.is_allowed_domain("https://google.com") is False
    assert discoverer.is_allowed_domain("https://iitkgp.ac.in") is False
    assert discoverer.is_allowed_domain("https://malicious-site.com") is False


def test_robots_checker_fallback():
    checker = RobotsChecker()
    # Sensitive endpoints should be blocked by fallback filter
    assert checker.can_fetch("https://www.iiitbh.ac.in/admin/users") is False
    assert checker.can_fetch("https://www.iiitbh.ac.in/login") is False

    # Legitimate academic URLs should be permitted
    assert checker.can_fetch("https://www.iiitbh.ac.in/course-curriculum") is True
