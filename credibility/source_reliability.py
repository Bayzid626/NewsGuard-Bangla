from urllib.parse import urlparse


# ==========================================
# KNOWN PUBLISHER REGISTRY
# ==========================================

SOURCE_REGISTRY = {
    "prothomalo.com": {
        "name": "Prothom Alo",
        "aliases": ["prothom alo"],
        "identity_status": "Recognized publisher",
        "reliability_status": "Not independently assessed",
        "evidence_basis": (
            "Publisher appears in the project's collected RSS dataset. "
            "This confirms feed presence, not article accuracy."
        )
    },

    "jagonews24.com": {
        "name": "Jago News",
        "aliases": ["jago news", "jagonews24"],
        "identity_status": "Recognized publisher",
        "reliability_status": "Not independently assessed",
        "evidence_basis": (
            "Publisher appears in the project's collected RSS dataset. "
            "This confirms feed presence, not article accuracy."
        )
    }
}


# ==========================================
# DOMAIN NORMALIZATION
# ==========================================

def extract_domain(url):

    if not url:
        return None

    try:
        parsed = urlparse(url.strip())

        # Accept URLs without an explicit scheme
        if not parsed.netloc:
            parsed = urlparse("https://" + url.strip())

        hostname = parsed.hostname

        if not hostname:
            return None

        hostname = hostname.lower().strip(".")

        if hostname.startswith("www."):
            hostname = hostname[4:]

        return hostname

    except (ValueError, AttributeError):
        return None


# ==========================================
# SOURCE LOOKUP
# ==========================================

def find_registered_source(domain):

    if not domain:
        return None, None

    for registered_domain, details in SOURCE_REGISTRY.items():

        if (
            domain == registered_domain
            or domain.endswith("." + registered_domain)
        ):
            return registered_domain, details

    return None, None


def find_source_by_portal(portal):

    if not portal:
        return None, None

    portal_name = portal.strip().lower()

    for domain, details in SOURCE_REGISTRY.items():

        if portal_name == details["name"].lower():
            return domain, details

        if portal_name in details["aliases"]:
            return domain, details

    return None, None


# ==========================================
# SOURCE RELIABILITY ASSESSMENT
# ==========================================

def assess_source(url=None, portal=None):

    domain = extract_domain(url)

    registered_domain, details = find_registered_source(domain)

    # Domain match has priority over portal-name matching
    if details:

        return {
            "portal": details["name"],
            "domain": domain,
            "registered_domain": registered_domain,
            "identity_status": "Verified domain match",
            "source_known": True,
            "reliability_status": details["reliability_status"],
            "reliability_score": None,
            "evidence_basis": details["evidence_basis"],
            "warning": (
                "A recognized domain does not guarantee that "
                "an individual article is accurate."
            )
        }

    # If a URL was supplied but its domain is not registered,
    # do not trust the separately supplied portal name.
    if url and domain:
        return {
            "portal": portal or "Unknown",
            "domain": domain,
            "registered_domain": None,
            "identity_status": "Unknown or unverified domain",
            "source_known": False,
            "reliability_status": "Not assessed",
            "reliability_score": None,
            "evidence_basis": (
                "The supplied URL domain does not match the "
                "registered publisher domains."
            ),
            "warning": (
                "A portal name cannot override an unverified URL domain."
            )
        }

    # Portal name lookup is allowed when no URL is supplied.
    registered_domain, details = find_source_by_portal(portal)

    if details:

        return {
            "portal": details["name"],
            "domain": domain,
            "registered_domain": registered_domain,
            "identity_status": (
                "Known feed publisher; domain not verified"
            ),
            "source_known": True,
            "reliability_status": details["reliability_status"],
            "reliability_score": None,
            "evidence_basis": details["evidence_basis"],
            "warning": (
                "Portal name alone does not verify the article URL "
                "or establish factual accuracy."
            )
        }

    return {
        "portal": portal or "Unknown",
        "domain": domain,
        "registered_domain": None,
        "identity_status": "Unknown source",
        "source_known": False,
        "reliability_status": "Not assessed",
        "reliability_score": None,
        "evidence_basis": (
            "No matching publisher was found in the current "
            "project source registry."
        ),
        "warning": (
            "Unknown does not automatically mean unreliable or fake."
        )
    }


# ==========================================
# QUICK TEST
# ==========================================

if __name__ == "__main__":

    test_cases = [
        {
            "portal": "Prothom Alo",
            "url": "https://www.prothomalo.com/bangladesh/example"
        },
        {
            "portal": "Jago News",
            "url": "https://www.jagonews24.com/national/example"
        },
        {
            "portal": "Unknown Portal",
            "url": "https://example-news-site.com/article"
        },
        {
            "portal": "Prothom Alo",
            "url": "https://prothomalo.com.example.com/fake"
        }
    ]

    print("\n===== SOURCE RELIABILITY MODULE TEST =====")

    for case in test_cases:

        result = assess_source(
            url=case["url"],
            portal=case["portal"]
        )

        print("\nPortal:", result["portal"])
        print("Domain:", result["domain"])
        print("Identity:", result["identity_status"])
        print("Known source:", result["source_known"])
        print("Reliability:", result["reliability_status"])
        print("Reliability score:", result["reliability_score"])
        print("Warning:", result["warning"])

    print("\nSource module test completed.")
