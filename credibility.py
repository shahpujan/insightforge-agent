"""Deterministic web-source rubric; standard library only.

Score = .60 * domain authority + .25 * recency + .15 * byline availability.
Recency = 0.5 ** (age_days / 730): a two-year half-life. Missing, invalid or
future publication dates contribute zero; retrieval dates are never consulted.
An absent/anonymous author contributes zero. Missing components are NOT reweighted.
Domain classes are editable heuristics, not proof of accuracy or peer review.
The score describes a source, not claim confidence. See README for examples.
"""

from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
import re


DOMAIN_SCORES = {"government": 1.0, "academic": .9, "research": .85,
                 "news": .75, "commercial": .4, "unknown": .2, "invalid": 0.0}
# Exact host or dot-boundary subdomain matching; longest matching suffix wins.
# Extend/override these classifications by passing domain_rules to assess_credibility.
DOMAIN_RULES = {"gov.au": "government", "gov": "government",
                "edu.au": "academic", "edu": "academic", "ac.uk": "academic",
                "rand.org": "research", "pewresearch.org": "research",
                "reuters.com": "news", "abc.net.au": "news",
                "com.au": "commercial", "com": "commercial"}


def parse_publication_date(value):
    """Accept explicit ISO dates/timestamps or RFC news dates; never infer a year."""
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return parse_publication_date(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))
    except ValueError:
        try:
            return parse_publication_date(parsedate_to_datetime(value.strip()))
        except (ValueError, TypeError, OverflowError):
            return None


def has_author(value):
    """Only count explicit names/bylines, not arbitrary objects or placeholders."""
    if isinstance(value, dict):
        return has_author(value.get("name"))
    if isinstance(value, list):
        return any(has_author(item) for item in value)
    return isinstance(value, str) and value.strip().lower() not in {
        "", "unknown", "anonymous", "n/a", "none", "null", "not provided", "not available"}


def assess_credibility(url, published_date=None, author=None, *, as_of=None,
                       domain_rules=None) -> dict:
    """Return score plus auditable components. Pass as_of for reproducible tests."""
    assessed_on = parse_publication_date(as_of) if as_of is not None else datetime.now(timezone.utc).date()
    if assessed_on is None:
        raise ValueError("as_of must be an explicit valid date")
    host = None
    try:
        parsed = urlsplit(url) if isinstance(url, str) else None
        if parsed and parsed.scheme in {"http", "https"} and not parsed.username and not parsed.password:
            _ = parsed.port  # Validate malformed ports as well as the hostname.
            candidate = (parsed.hostname or "").rstrip(".").lower()
            if "." in candidate and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                                        for label in candidate.split(".")):
                host = candidate
    except ValueError:
        pass  # Malformed URL is explicitly reported in the breakdown.
    category, matched_rule = ("unknown" if host else "invalid"), None
    rules = {**DOMAIN_RULES, **(domain_rules or {})}
    for domain in sorted(rules, key=len, reverse=True):
        if rules[domain] not in DOMAIN_SCORES:
            raise ValueError(f"Unknown domain classification: {rules[domain]}")
        if host and (host == domain or host.endswith("." + domain)):
            category, matched_rule = rules[domain], domain
            break
    publication = parse_publication_date(published_date)
    age_days = (assessed_on - publication).days if publication else None
    date_status = ("missing" if published_date is None or published_date == "" else "invalid")
    if publication:
        date_status = "future" if age_days < 0 else "valid"
    recency = .5 ** (age_days / 730) if date_status == "valid" else 0.0
    authority, byline = DOMAIN_SCORES[category], float(has_author(author))
    return {
        "credibility_score": round(.60 * authority + .25 * recency + .15 * byline, 6),
        "credibility_breakdown": {
            "version": 1, "assessed_on": assessed_on.isoformat(), "domain": host,
            "domain_class": category, "matched_rule": matched_rule,
            "domain_authority": authority, "publication_recency": round(recency, 6),
            "author_availability": byline, "publication_date_status": date_status,
            "age_days": age_days, "half_life_days": 730,
            "weights": {"domain_authority": .60, "publication_recency": .25, "author_availability": .15},
        },
    }
