# ==========================================
# MULTI-LEVEL CREDIBILITY DECISION ENGINE
# ==========================================

NEGATIVE_SIGNAL_THRESHOLD = 0.60
AUTHENTIC_SIGNAL_THRESHOLD = 0.80
E5_CANDIDATE_THRESHOLD = 0.88


def make_decision(classification, similar_news, source):

    negative_prob = classification.get("negative_probability", 0)
    authentic_prob = classification.get("authentic_probability", 0)

    # Find potential cross-portal candidates.
    # These are retrieval candidates, NOT verified evidence.
    candidate_portals = set()

    input_portal = str(source.get("portal") or "").strip().lower()

    for item in similar_news:

        similarity = float(item.get("similarity", 0))
        portal = item.get("portal")

        if (
            similarity >= E5_CANDIDATE_THRESHOLD
            and portal
            and str(portal).strip().lower() != input_portal
        ):
            candidate_portals.add(str(portal).strip().lower())

    candidate_count = len(candidate_portals)

    source_verified = (
        source.get("identity_status") == "Verified domain match"
    )

    source_known = source.get("source_known", False)

    # --------------------------------------
    # DECISION RULES
    # --------------------------------------

    # Strong negative model signal.
    # This is NOT sufficient to declare fabrication.
    if negative_prob >= NEGATIVE_SIGNAL_THRESHOLD:

        category = "Low Credibility Signal"

        explanation = (
            "BanglaBERT indicates an elevated negative-class signal. "
            "However, the model's negative class includes fake, satire "
            "and clickbait examples. This is not proof of fabrication."
        )

        evidence_level = "Limited"

    # Strong authentic prediction with a verified source
    # and at least one candidate from another publisher.
    elif (
        authentic_prob >= AUTHENTIC_SIGNAL_THRESHOLD
        and source_verified
        and candidate_count >= 1
    ):

        category = "Partially Credible"

        explanation = (
            "The model indicates an authentic-class signal, the "
            "publisher domain is recognized, and a similar headline "
            "was retrieved from another publisher. The match is "
            "not independently verified."
        )

        evidence_level = "Moderate"

    # Strong authentic signal, but insufficient external evidence.
    elif authentic_prob >= AUTHENTIC_SIGNAL_THRESHOLD:

        category = "Insufficient Evidence"

        explanation = (
            "BanglaBERT indicates an authentic-class signal, but "
            "independent corroboration and sufficient source "
            "reliability evidence are not available."
        )

        evidence_level = "Limited"

    else:

        category = "Insufficient Evidence"

        explanation = (
            "The available model and retrieval signals are not "
            "sufficient for a confident credibility decision."
        )

        evidence_level = "Insufficient"

    # --------------------------------------
    # RESULT
    # --------------------------------------

    return {
        "credibility_level": category,
        "evidence_level": evidence_level,
        "negative_probability": negative_prob,
        "authentic_probability": authentic_prob,
        "source_identity_verified": source_verified,
        "source_known": source_known,
        "potential_matching_publishers": candidate_count,
        "potential_publishers": sorted(candidate_portals),
        "explanation": explanation,
        "limitations": [
            "BanglaBERT prediction is not factual verification.",
            "E5 similarity indicates semantic similarity, not truth.",
            "Source identity does not guarantee article accuracy.",
            "The current source reliability score is not independently assessed.",
            "Potentially Fabricated and Highly Credible decisions "
            "are disabled until stronger evidence is available."
        ]
    }


# ==========================================
# QUICK TESTS
# ==========================================

if __name__ == "__main__":

    test_source = {
        "source_known": True,
        "identity_status": "Verified domain match"
    }

    unknown_source = {
        "source_known": False,
        "identity_status": "Unknown source"
    }

    test_cases = [

        {
            "name": "Authentic signal + verified source + match",
            "classification": {
                "negative_probability": 0.10,
                "authentic_probability": 0.90
            },
            "similar_news": [
                {"portal": "Jago News", "similarity": 0.91}
            ],
            "source": test_source
        },

        {
            "name": "Authentic signal but no source evidence",
            "classification": {
                "negative_probability": 0.10,
                "authentic_probability": 0.90
            },
            "similar_news": [],
            "source": unknown_source
        },

        {
            "name": "Elevated negative signal",
            "classification": {
                "negative_probability": 0.75,
                "authentic_probability": 0.25
            },
            "similar_news": [],
            "source": unknown_source
        },

        {
            "name": "Uncertain model prediction",
            "classification": {
                "negative_probability": 0.45,
                "authentic_probability": 0.55
            },
            "similar_news": [],
            "source": unknown_source
        }
    ]

    print("\n===== MULTI-LEVEL DECISION ENGINE TEST =====")

    for test in test_cases:

        result = make_decision(
            test["classification"],
            test["similar_news"],
            test["source"]
        )

        print("\nTest:", test["name"])
        print("Credibility:", result["credibility_level"])
        print("Evidence:", result["evidence_level"])
        print("Explanation:", result["explanation"])

    print("\nDecision engine tests completed.")
