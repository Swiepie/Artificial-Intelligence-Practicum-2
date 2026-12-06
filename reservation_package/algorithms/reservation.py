"""Reservatiestraf: houd de laatste vrije houder van een skill vrij als er
waarschijnlijk dringende vraag naar die skill komt.

Voor kandidaat (incident i, responder r), met de voorspelde kans p[g] dat er in
de komende minuten een High/Critical-incident met skill g binnenkomt:

    straf = gewicht * som over g in (skills van r - skills van i) van p[g]
            als r nu vrij en on duty is en r de enige vrije, dienstdoende
            houder van g is (anders 0).

De straf wordt niet met de prioriteit van het incident vermenigvuldigd: voor
Critical-incidenten (gewicht 1000 per seconde) is ze daardoor verwaarloosbaar,
voor Low-incidenten (gewicht 1) kan ze de keuze van responder bepalen.
Beperking: alleen de laatste vrije houder wordt beschermd; verwachte aantallen
boven 1 worden niet gemodelleerd.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

from input_data.incident import Incident
from input_data.responder import Responder


def build_reservation_cost(
    now: float,
    states: Iterable,
    skills: Sequence[str],
    probabilities: Sequence[float],
    weight: float,
) -> Callable[[Incident, Responder], float]:
    """Bouw ``cost(incident, responder)`` voor het planningsmoment ``now``."""
    probability = dict(zip(skills, (float(p) for p in probabilities)))
    free_ids: set[str] = set()
    holders = {skill: 0 for skill in skills}
    for state in states:
        responder = state.responder
        if state.available_at <= now and responder.on_duty(now):
            free_ids.add(responder.responder_id)
            for skill in responder.capabilities:
                if skill in holders:
                    holders[skill] += 1

    def cost(incident: Incident, responder: Responder) -> float:
        if responder.responder_id not in free_ids:
            return 0.0  # een bezette responder houdt nu geen skill vrij
        extra = responder.capabilities - incident.required_skills
        return weight * sum(
            probability[skill]
            for skill in extra
            if skill in probability and holders[skill] <= 1
        )

    return cost
