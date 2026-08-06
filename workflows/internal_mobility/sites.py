"""The company's Barcelona sites.

A closed list, and a company fact rather than a per-employee one — which is why
it lives in the workflow module and not in `ConversationState.context`. Every
conversation this workflow runs offers the same four places; only which one the
employee already works at changes.

The move is deliberately **within one city**. Cross-border relocation drags in
visas, schooling, tax residency and shipping — a genuinely different
conversation, and one where a five-minute automated call would be the wrong
tool. A frontline worker moving between sites in the same city is the case this
is actually for, and it is also the case where the interesting question is a
practical one: how far are you willing to travel.
"""

from __future__ import annotations

CITY = "Barcelona"

SITES = ["Poblenou", "Zona Franca", "Sants", "La Sagrera"]

SITE_SYNONYMS = {
    # What people say instead of the name on the sign. `one_of` folds accents
    # and punctuation before matching, so "Sagrera" and "la sagrera" are one
    # key, and a transcription that lost the accent on "Sants" still lands.
    "poble nou": "Poblenou",
    "22@": "Poblenou",
    "the tech campus": "Poblenou",
    "franca": "Zona Franca",
    "the port": "Zona Franca",
    "the depot": "Zona Franca",
    "sants estacio": "Sants",
    "the station": "Sants",
    "sagrera": "La Sagrera",
    # Spanish and Catalan for the same descriptive names. Site names are proper
    # nouns and mostly survive either language intact, but what people call a
    # place instead of its name does not.
    "la estacion": "Sants",
    "estacio": "Sants",
    "el puerto": "Zona Franca",
    "la franca": "Zona Franca",
    "el poble nou": "Poblenou",
    "la sagrera": "La Sagrera",
}
