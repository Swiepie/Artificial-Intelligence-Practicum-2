# Invoerdata en domeinmodel

Elke scenariomap bevat een volledige invoerdataset.

## Eenheden

- Coördinaten en `distance` van wegen: meter.
- `speed` van wegen: meter per seconde (30 op hoofdwegen en 15 op secundaire
  wegen).
- Alle simulatietijden en tijdsduurwaarden zijn seconden. Dit geldt voor
  incidenttijdstippen, aankomstdeadlines, afhandeltijden, beschikbaarheid van
  responders en starttijden van opdrachten. Kommagetallen zijn toegestaan.

## Interpretatie

- Wegmeldingen zijn beschikbaar op tijdstip 0. Het weer geldt lokaal voor de
  gemelde weg.
- Verkeerswaarnemingen zijn historische gegevens die vóór tijdstip 0 beschikbaar
  zijn. `observation_nr` ordent een aparte reeks voor elke gerichte weg; het is
  geen tijdstip in de simulatie.
- Verkeersniveaus (`Low`, `Medium`, `High`) verschillen van wegtoestanden
  (`Open`, `Congested`, `Blocked`). Beschrijf en verantwoord hoe verkeer de
  planning beïnvloedt; er zijn geen vaste verkeersvermenigvuldigers opgelegd.
- `shifts.csv` bevat optionele diensten met `responder_id`, `shift_start` en
  `shift_end`. Diensten zijn gesorteerd en mogen niet overlappen; de start is
  inbegrepen en het einde uitgesloten. Als `shifts.csv` bestaat, moet elke
  responder minstens één interval hebben; ontbrekende shifts geven een
  `ValueError`. Ontbreekt het bestand volledig, dan is elke responder voor
  Assignment 1 compatibel altijd op dienst.
- `Incident.required_skills` splitst de bestaande CSV-kolom
  `required_capability` op puntkomma's. Alle vereiste vaardigheden zijn nodig.
- `CsvIncidentSource` en `GeneratorIncidentSource` geven incidenten precies
  eenmaal vrij zodra hun timestamp is bereikt.


## Codestructuur

Deze map bevat de klassen en de lader die nodig zijn om de scenario-
invoerbestanden te lezen. Verwante klassen zijn gegroepeerd in thematische
modules:

- `city_graph.py` en `road.py` modelleren de gerichte stadsgraaf en wegen.
- `responder.py` bevat responders, respondertypes en beschikbaarheid.
- `incident.py` bevat incidenten en incidentprioriteiten.
- `road.py` bevat wegen, wegmeldingen, wegtoestanden, weer en weg-CPT's.
- `traffic.py` bevat verkeersniveaus, waarnemingen en verkeers-CPT's.
- `scenario_data.py` bevat het volledige scenario in het geheugen.
- `scenario_loader.py` leest alle CSV- en JSON-bestanden en controleert
  verwijzingen naar knopen en wegen.
