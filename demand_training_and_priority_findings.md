# Vraagvoorspelling en invloed van prioriteitsgewichten

## Kort oordeel

De huidige training is een redelijke, reproduceerbare **proof of concept** voor
de vraag die we stellen. De gegevenssplitsing voorkomt de belangrijkste vorm
van leakage: het model krijgt alleen incidenten te zien die op voorspeltijdstip
al zijn vrijgegeven, en validatiedagen worden niet gebruikt om de gewichten te
trainen.

De resultaten laten echter niet zien dat een deep-learningmodel duidelijk beter
is dan eenvoudigere methoden. Op de validatieset presteert de MLP vrijwel gelijk
aan logistische regressie en het blokgemiddelde. De MLP is dus technisch
bruikbaar, maar de meerwaarde van de extra complexiteit is nog niet aangetoond.
De metingen zijn bovendien op synthetische data van één vaste stad/generator;
ze bewijzen niet hoe goed het model op echte incidenten of een andere stad werkt.

## Wat wordt er getraind?

Dit is geen classificator die één incident in een vaste klasse indeelt. Het is
een **multi-label kansvoorspeller**:

- Elke rij stelt een voorspeltijdstip voor, met een stapgrootte van 60 seconden.
- De invoer heeft 58 kenmerken: tijd-van-de-dag (24 blokken), aantallen recente
  incidenten per skill over 5 en 15 minuten, het aantal urgente incidenten over
  15 minuten en het aantal responders per skill dat op dat tijdstip dienst heeft.
- Er zijn 11 uitvoerwaarden, één per skill. Elke uitvoer schat de kans dat er
  binnen de volgende 900 seconden minstens één High- of Critical-incident met
  die skill aankomt.
- De MLP gebruikt sigmoid-uitvoer en binaire cross-entropy. De onafhankelijke
  sigmoid-uitvoeren zijn passend voor skills die tegelijk bij één incident
  kunnen horen.
- De simulator gebruikt deze kansen als invoer voor de reserveringsstraf; er is
  geen classificatiedrempel die een kans omzet in alleen “ja” of “nee”.

De opgeslagen configuratie (`reservation_package_v2/models/demand_h900/config.json`)
laat zien dat het model is getraind met NumPy, seed 42, init-seed 0, learning
rate 0,1, batchgrootte 256, weight decay 0,0001 en maximaal 80 epochs. De
features worden genormaliseerd met gemiddelden en standaardafwijkingen uit
alleen de fit-dagen. Early stopping gebruikt de dev-set. Van modellen met 16,
32 en 64 verborgen neuronen wordt de MLP met de laagste dev-log-loss gekozen.
In dit geval is `mlp_16` gekozen.

## Waar komt de trainingsdata vandaan?

De training haalt geen echte meldkamerdata of vooraf klaargezette CSV-dataset
op. `train_demand.py` maakt de voorbeelden tijdens het starten zelf aan, in
het geheugen. Per dag roept het `generate_incidents(...)` aan uit
`Assignment_2/Assignment_2_Emergency_Response/incident_generator.py`. Die
generator gebruikt de vaste stadsbestanden, waaronder de responder- en
shiftgegevens, plus een synthetisch vraagproces uit `demand_process.py`. Dat
proces simuleert incidenttijdstippen, prioriteiten en benodigde skills. De
resulterende synthetische incidenten worden omgezet naar features en labels;
er worden voor deze training geen scenario-CSV's eerst op schijf opgeslagen.

Met de gebruikte instellingen (seed 42, 96 trainingsdagen, 16 dev-dagen en
24 validatiedagen) zijn de dagreeksen:

- `training`, dagen 0–79: fitten van de modelgewichten;
- `training`, dagen 80–95: dev-set voor early stopping en keuze van het aantal
  verborgen neuronen;
- `validation`, dagen 0–23: eindmeting, niet gebruikt om gewichten of
  architectuur te kiezen.

De generator leidt voor elke combinatie van seed, split en dag een eigen
deterministische random seed af. Zo zijn de dagen herhaalbaar en zijn de
validation-dagen een andere gegenereerde reeks dan de training-dagen. Het blijft
wel data uit dezelfde synthetische generator en dezelfde vaste stad: de
validatieset is dus geen onafhankelijke echte dataset.

Per gegenereerde dag maakt `build_day(...)` 720 voorbeelden: één rij per minuut
van een 12-uursdag. Op elk tijdstip bouwt het 58 invoerwaarden (24
tijdblokken, 11 skills maal 2 terugblikvensters, één urgent-totaal en 11
dienstbezettingsaantallen). De labels worden rechtstreeks uit de toekomstige
incidenten van die synthetische dag gemaakt: per skill is het label 1 als er in
de volgende 900 seconden een High- of Critical-incident met die skill voorkomt,
anders 0. De volledige dag is nodig om achteraf die trainingslabels te kunnen
maken; voor de feature op tijdstip `t` telt de code uitsluitend incidenten
mee met `timestamp <= t`. De generatorregels zelf worden niet als modelinput
meegegeven.

## Hoe leert het model?

Hieronder betekent `i` een tijdstip/rij, `j` een invoerkenmerk (58 in totaal)
en `k` een skill (11 in totaal). Een label is 0 of 1; een voorspelling is een
kans tussen 0 en 1.

1. **Incidenten omzetten naar trainingsvoorbeelden.** De synthetische generator
   laat incidenten ontstaan met een tijdsproces dat afhangt van de fase en het
   aantal actieve responders. De tussenkomsttijd wordt getrokken als een
   exponentiële wachttijd:

   $$
   \Delta t \sim \operatorname{Exp}(\lambda), \qquad
   \lambda = \frac{\text{demand\_scale}\times\text{target\_load}\times
   \text{active responders}}{1500}.
   $$

   Een hogere `lambda` betekent gemiddeld kortere wachttijden en dus meer
   incidenten. De generator kiest daarnaast onder meer een incidenttype,
   prioriteit en vereiste skills volgens de ingestelde kansen/gewichten.
   Vervolgens wordt voor elk tijdstip `t` en elke skill `k` het doel bepaald:

   $$
   Y_{i,k} =
   \begin{cases}
   1 & \text{als er een High/Critical-incident met skill }k
       \text{ aankomt in }(t_i,t_i+900],\\
   0 & \text{anders.}
   \end{cases}
   $$

   De daggenerator mag de volledige synthetische dag zien om dit toekomstige
   doel achteraf te maken. Dat maakt de toekomst niet beschikbaar als invoer:
   de features op `t` gebruiken alleen gebeurtenissen tot en met `t`.

2. **Features maken.** Voor skill `k` en terugblikvenster `w` is de
   incidententelling:

   $$
   C_{k,w}(t) =
   \sum_a \mathbf{1}\{t-w < t_a \leq t,\ k\in\text{skills}(a)\}.
   $$

   De code gebruikt `w=300` en `w=900` seconden. De 24 tijdsblokken zijn
   one-hot gecodeerd: precies één `B_b(t)` is 1 en de rest 0. De
   dienstbezetting voor skill `k` is:

   $$
   D_k(t) =
   \sum_r \mathbf{1}\{k\in\text{skills}(r)
       \text{ en } r \text{ heeft dienst op }t\}.
   $$

   Samen vormen deze tijdsblokken, tellingen, urgente totaaltelling en
   dienstbezettingen de featurevector `X_i` met 58 getallen.

3. **Features standaardiseren.** Voor elke kolom `j` berekent de training
   uitsluitend over de `N=57.600` fit-rijen:

   $$
   \mu_j = \frac{1}{N}\sum_{i=1}^{N}X_{i,j}, \qquad
   \sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(X_{i,j}-\mu_j)^2}.
   $$

   Dit is de populatiestandaardafwijking (`ddof=0`). Daarna:

   $$
   Z_{i,j} = \frac{X_{i,j}-\mu_j}{\sigma_j}.
   $$

   Dus `Z=0` betekent precies een waarde gelijk aan het fitgemiddelde; `Z=1`
   betekent één fit-standaardafwijking erboven. Als `sigma_j < 10^{-8}`, wordt
   die vervangen door 1. Dezelfde fit-waarden `mu` en `sigma` worden gebruikt
   voor dev, validatie en productievoorspellingen; labels worden niet
   gestandaardiseerd. Ze worden in `config.json` opgeslagen.

4. **Netwerk initialiseert en maakt voorspellingen.** Het geselecteerde model
   heeft vorm `58 -> 16 -> 11`. De gewichten beginnen met He-initialisatie:

   $$
   W_{ab}^{(\ell)} \sim
   \mathcal{N}\left(0,\frac{2}{n_{\text{in}}}\right), \qquad b^{(\ell)}=0,
   $$

   waarbij `n_in` het aantal invoeren van die laag is. Voor de verborgen laag
   berekent het netwerk `h = ReLU(Z W^(1) + b^(1))`, met
   `ReLU(x)=max(0,x)`. De uitvoerlaag maakt per skill een logit
   `q = h W^(2) + b^(2)`. De sigmoid zet die om naar een kans:

   $$
   p_{i,k} = \operatorname{sigmoid}(q_{i,k})
   = \frac{1}{1+\exp(-q_{i,k})}.
   $$

   Elke sigmoid werkt onafhankelijk, zodat er meerdere skills tegelijk
   waarschijnlijk kunnen zijn. De logistieke baseline heeft dezelfde
   uitvoerformule, maar geen verborgen ReLU-laag.

5. **Voorspellingen beoordelen met cross-entropy.** Voor `N` voorbeelden en
   `K=11` skills is de gemiddelde binaire cross-entropy:

   $$
   L_{\mathrm{BCE}} =
   -\frac{1}{NK}\sum_{i=1}^{N}\sum_{k=1}^{K}
   \left[Y_{i,k}\log(p_{i,k})+
   (1-Y_{i,k})\log(1-p_{i,k})\right].
   $$

   Als het label 1 is, wordt dus `-log(p)` bestraft; bij label 0 is de straf
   `-log(1-p)`. Een foute voorspelling met veel zekerheid krijgt een grotere
   straf dan een onzekere foute voorspelling. In de code wordt dit stabiel
   vanuit de logits `q` berekend:

   $$
   \ell(q,y)=\max(q,0)-qy+\log(1+\exp(-|q|)).
   $$

   Voor de gradient-update komt daar weight decay op de gewichten bij:

   $$
   L_{\mathrm{train}} =
   L_{\mathrm{BCE}} + \frac{\lambda}{2}\sum_{\ell}\|W^{(\ell)}\|_2^2,
   \qquad \lambda=0{,}0001.
   $$

   Biases `b` krijgen geen L2-straf. De gerapporteerde train- en dev-log-loss
   is alleen `L_BCE`; de weight-decay-term wordt wel meegenomen in de
   gradient-update, maar niet bij de dev-modelselectie.

6. **Gewichten aanpassen met backpropagation en SGD.** Voor een logit is de
   afgeleide van BCE:

   $$
   \frac{\partial L_{\mathrm{BCE}}}{\partial q_{i,k}}
   = \frac{p_{i,k}-Y_{i,k}}{NK}.
   $$

   Backpropagation gebruikt de kettingregel om deze fout door de uitvoerlaag
   en de ReLU-verborgen laag terug te rekenen. Voor een gewichtsmatrix wordt
   de weight-decay-gradient toegevoegd: `grad_W = grad_BCE + lambda*W`; voor
   biases is het alleen `grad_BCE`. Per batch past SGD vervolgens elke
   parameter `theta` aan met:

   $$
   \theta \leftarrow \theta-\eta\nabla_\theta L,
   \qquad \eta=0{,}1.
   $$

   De fit-rijen worden per epoch in een door elkaar gehusselde volgorde in
   batches van maximaal 256 verwerkt. De init-seed bepaalt de beginwaarden en
   de batchvolgorde, zodat dezelfde run herhaalbaar is.

7. **Overfitting bewaken met early stopping.** Na elke volledige epoch wordt
   `L_BCE` op de dev-set gemeten. De code bewaart de parameters wanneer de
   dev-loss minstens `10^{-6}` verbetert. Als er 8 opeenvolgende epochs geen
   verbetering is, stopt de training en worden de parameters met de laagste
   dev-loss teruggezet. Dev-rijen leveren dus geen gradient-updates, maar
   bepalen wel wanneer te stoppen en welke checkpoint te bewaren.

8. **Model kiezen en eindmeting doen.** De procedure wordt uitgevoerd voor
   logistische regressie en MLP's met 16, 32 en 64 verborgen neuronen. Van de
   MLP's wordt degene met de laagste dev-loss gekozen:

   $$
   m^* = \arg\min_{m\in\{16,32,64\}}
   L_{\mathrm{BCE,dev}}(m).
   $$

   Dat is `mlp_16`. De validation-set wordt pas daarna gebruikt voor de
   eindrapportage; die stuurt geen gewichten of modelkeuze. Ter interpretatie
   rapporteert het script onder meer log-loss, Brier-score
   `mean((p-y)^2)` en AUC. De gekozen gewichten komen in `model.npz`; de
   configuratie en standaardiseringswaarden komen in `config.json`.

De code kan ook met `--backend torch` trainen; die backend gebruikt dezelfde
architectuur, verliesfunctie, optimizerinstellingen en early-stopping-regel.
De genoemde run en resultaten in dit verslag zijn echter de NumPy-run
(`backend: numpy`), tenzij bij een specifieke run anders staat vermeld. In
beide gevallen wordt het uiteindelijke model naar hetzelfde NumPy-modelformaat
omgezet, zodat de simulator het kan gebruiken.

## Dataverdeling en leakage

De 96 trainingsdagen zijn opgesplitst in 80 fit-dagen en 16 dev-dagen; de
validatieset bestaat uit 24 dagen uit een apart `validation`-split. Dat is een
zinnige opzet: er wordt per hele dag gesplitst, niet willekeurig per minuut.
Willekeurig splitsen zou bijna identieke, overlappende tijdvensters in train en
validatie kunnen plaatsen.

Er zijn 57.600 fit-rijen, 11.520 dev-rijen en 17.280 validatierijen. Die aantallen
zijn niet hetzelfde als evenveel onafhankelijke voorbeelden: opeenvolgende
rijen liggen één minuut uit elkaar, terwijl elk label de volgende 15 minuten
bekijkt. Labels en invoervensters overlappen dus sterk. De onafhankelijke
eenheden zijn eerder dagen dan rijen. De 16 dev-dagen en 24 validatiedagen zijn
daardoor belangrijker voor de betrouwbaarheid dan de rijenaantallen doen
vermoeden.

De featurecode filtert incidenten op `timestamp <= t`; de labelcode kijkt juist
naar urgente incidenten in `(t, t + 900]`. Dat is de juiste tijdsrichting voor
een online voorspelling. De gegenereerde volledige incidentdag wordt offline
gebruikt om historische features en labels te bouwen, maar toekomstige rijen
worden niet als input aan het model gegeven.

Er is wel een randgeval om op te letten: elke dag wordt los gegenereerd. Voor
de laatste 15 minuten van een dag bevat de generator geen gebeurtenissen uit
een volgende dag. De labels aan het einde van de dag kunnen daardoor als
negatief worden opgeslagen, terwijl er buiten de gegenereerde dag geen
waarneming is. Dit is een vorm van rechtscensurering. De impact is beperkt tot
ongeveer 15 van de 720 tijdstippen per dag, maar de zuivere oplossing is om
train-/validatierijen zonder volledig labelvenster weg te laten of toekomstige
dagen aaneengesloten te genereren en alleen binnen dezelfde split te labelen.

## Wat zeggen de classifierresultaten?

Resultaten uit `reservation_package_v2/results/demand_classifier.md`:

| Model | Validatie log-loss | Validatie Brier | Validatie AUC |
|---|---:|---:|---:|
| Constante kans | 0,5555 | 0,1874 | 0,500 |
| Blokgemiddelde | 0,4730 | 0,1545 | 0,744 |
| Logistische regressie | 0,4733 | 0,1546 | 0,746 |
| MLP met 16 neuronen | 0,4726 | 0,1543 | 0,747 |
| MLP met 32 neuronen | 0,4741 | 0,1550 | 0,745 |
| MLP met 64 neuronen | 0,4755 | 0,1555 | 0,744 |

De MLP met 16 neuronen is op de validatie minimaal beter dan de twee
informatieve baselines, maar het verschil is klein: AUC 0,747 tegenover 0,746
voor logistische regressie en 0,744 voor het blokgemiddelde. De dev-set koos
overigens `mlp_16` op log-loss, niet omdat het model op alle maten of voor elke
skill het beste was. Dit is bewijs dat de voorspelling informatie bevat ten
opzichte van een constante kans, maar geen sterk bewijs dat de MLP noodzakelijk
is of robuust beter generaliseert.

## Eerdere test met prioriteitsgewichten

Voor de vergelijking is dezelfde getrainde MLP gebruikt met vaste
reserveringsstraf `rho = 1.000.000`; de CSP-gewichten zijn gevarieerd. De
samenvatting staat in
`reservation_package_v2/results/priority_weight_sensitivity.md`. De drie
instellingen naast de oorspronkelijke gewichten zijn elk getest met twee
validatiedagen voor seed 42 en twee dagen voor elk van seeds 1–10 (22
seed-dag-eenheden). De `rho`-lijst bevatte alleen `1.000.000`, dus deze runs
testen prioriteitsgewichten bij die straf; ze zoeken niet opnieuw naar de
beste `rho`.

| CSP-gewichten (Critical/High/Medium/Low) | Beleid | Critical | High | Medium | Low | Toegewezen |
|---|---|---:|---:|---:|---:|---:|
| 1000/100/10/1 | Baseline | 315/1223 (25,8%) | 1324/2442 (54,2%) | 2968/3615 (82,1%) | 1518/1587 (95,7%) | 6125 |
| 1000/100/10/1 | MLP, `rho=1e6` | 333/1223 (27,2%) | 1320/2442 (54,1%) | 2885/3615 (79,8%) | 1509/1587 (95,1%) | 6047 |
| 100/10/2/1 | Baseline | 316/1223 (25,8%) | 1323/2442 (54,2%) | 2968/3615 (82,1%) | 1519/1587 (95,7%) | 6126 |
| 100/10/2/1 | MLP, `rho=1e6` | 333/1223 (27,2%) | 1320/2442 (54,1%) | 2885/3615 (79,8%) | 1509/1587 (95,1%) | 6047 |
| 20/10/5/1 | Baseline | 316/1223 (25,8%) | 1323/2442 (54,2%) | 2968/3615 (82,1%) | 1519/1587 (95,7%) | 6126 |
| 20/10/5/1 | MLP, `rho=1e6` | 333/1223 (27,2%) | 1320/2442 (54,1%) | 2885/3615 (79,8%) | 1509/1587 (95,1%) | 6047 |
| 1/1/1/1 | Baseline | 316/1223 (25,8%) | 1323/2442 (54,2%) | 2968/3615 (82,1%) | 1519/1587 (95,7%) | 6126 |
| 1/1/1/1 | MLP, `rho=1e6` | 333/1223 (27,2%) | 1320/2442 (54,1%) | 2885/3615 (79,8%) | 1509/1587 (95,1%) | 6047 |

De MLP-uitkomsten waren in deze beperkte test gelijk voor alle vier
gewichtensets; de baseline verschilde hoogstens één toewijzing. Dat betekent
niet dat prioriteitsgewichten in het algemeen geen invloed hebben. Het laat
zien dat de gekozen `rho`, de kostenstructuur en deze testdagen samen de
gewichtsverschillen weinig zichtbaar maakten. Bovendien is in de eerdere
vergelijking de `rho`-keuze gebaseerd op gewogen dekking met de vaste maat
1000/100/10/1; daardoor is die vergelijking geen volledig neutrale
heroptimalisatie van alle beleidskeuzes voor elke nieuwe maat.

## Diagnose met perfecte toekomstinformatie (alleen dev)

Om te onderzoeken of beperkte voorspelnauwkeurigheid de reden is dat de MLP
weinig invloed heeft, is een diagnostische oracle toegevoegd. Op elk
planningsmoment geeft die per skill exact 1 als er in de volgende 900 seconden
een High/Critical-incident met die skill in de volledige gegenereerde dag staat,
anders 0. De oracle ziet dus bewust nog niet vrijgegeven incidenten. Dit is
dataleakage met opzet, alleen om de bestaande reservatieregel te diagnosticeren;
de oracle is geen operationeel model en wordt niet door `run.py` gebruikt. Net
als bij de labels van de training bevat de afzonderlijk gegenereerde 12-uursdag
geen rijen van een volgende dag; voor de laatste 15 minuten is de oracle dus
exact ten opzichte van de aanwezige dagdata, niet ten opzichte van mogelijke
incidenten na die daggrens.

De proef vergeleek op alle 16 dev-dagen (seed 42, training-split dagen 80–95)
de CSP-baseline en `mlp`, `ones` en `oracle` bij `rho` 1.000, 20.000 en
300.000. De primaire score voor `rho`-keuze was gewogen dekking met
prioriteitsgewichten 1000/100/10/1. Uitkomsten:

| Beleid | Beste geteste rho | Gewogen dekking | Critical-dekking |
|---|---:|---:|---:|
| CSP-baseline | 0 | 0,3171 | 0,253 |
| MLP | 300.000 | 0,3365 | 0,276 |
| Ones (`p=1` voor elke skill) | 300.000 | 0,3402 | 0,280 |
| Oracle | 20.000 | 0,3331 | 0,271 |

Bij dezelfde `rho=1.000` was oracle praktisch gelijk aan `ones` (gewogen
dekking 0,3215 versus 0,3216; Critical-dekking beide 0,260). Bij `rho=20.000`
was oracle slechts iets hoger op gewogen dekking dan `ones` (0,3331 versus
0,3322), met dezelfde Critical-dekking (0,271). Bij `rho=300.000` presteerde
oracle juist slechter (gewogen dekking 0,3247 versus 0,3402; Critical-dekking
0,261 versus 0,280). De vaste `ones`-regel was op deze dev-set dus niet slechter
dan de oracle. Dat suggereert dat voor deze laatste-vrije-houder-regel de
beperking niet simpelweg de voorspelfout van de MLP is; het effect van
reserveren en de gekozen kostenafweging spelen ook een grote rol. Het bewijst
niet dat voorspellingen nergens kunnen helpen: dit is één simulator, één set
dev-dagen en een begrensd rooster van rho-waarden. De oracle is alleen een
bovengrensdiagnose voor deze specifieke reservatieregel, niet voor alle
mogelijke allocatiebeleid.

Omdat de uitkomst op dev geen duidelijke oracle-winst laat zien, zijn er op
basis van deze diagnose geen extra oracle-runs op validation of seeds gedaan.
Het volledige rapport en de 160 opgeslagen dag-/beleid-combinaties staan in
`reservation_package_v2/results/oracle_diagnostic/report.md` en
`reservation_package_v2/results/oracle_diagnostic/results.jsonl`.

## Conclusie en aanbevolen vervolg

De aanpak is inhoudelijk verdedigbaar voor een eerste experiment: er is een
duidelijk gedefinieerd toekomstlabel, de input is causaal, er is een aparte
dev-set voor modelkeuze en een aparte validatieset voor rapportage. De huidige
resultaten zijn echter te beperkt om te concluderen dat “deep learning” het
reserveringsbeleid aantoonbaar verbetert.

Voor een sterker experiment:

1. Vergelijk logistische regressie, blokgemiddelde en MLP op meerdere
   onafhankelijke generatorseeds en meer volledige dagen. Rapporteer
   betrouwbaarheidsintervallen per seed/dag, niet alleen gemiddelden over
   overlappende minuutrijen.
2. Verwijder of corrigeer de rechtsgecensureerde labels aan het dag-einde.
3. Evalueer de kansvoorspellingen op kalibratie en per skill; de uiteindelijke
   CSP-uitkomst alleen zegt niet of de voorspelde kansen goed gekalibreerd zijn.
4. Stem `rho` uitsluitend op dev-data af voor elke prioriteitsgewichten-set,
   en houd daarna ongebruikte seeds/dagen vast als finale testset. De huidige
   gewichtsgevoeligheidstest hield `rho` vast op `1e6`.
5. Kies vooraf welke operationele maat leidend is (bijvoorbeeld Critical-dekking
   met grenzen voor responstijd en lagere-prioriteitsdekking). Een enkel
   gewogen dekkingscijfer kan trade-offs verbergen.

Kortom: de training is **correct opgezet als eerste supervised
kansvoorspeller**, maar de MLP-winst is klein en het bewijs voor operationele
meerwaarde is nog voorlopig.
