# EEG Age Group Classification

Clasificare binară a grupei de vârstă (adult tânăr vs. vârstnic) din semnale EEG de repaus, folosind un encoder Transformer aplicat pe caracteristici spectrale extrase per electrod, cu fuziune finală între condițiile Eyes-Closed (EC) și Eyes-Open (EO).

Proiectul acoperă un pipeline complet pentru semnale EEG: curățare de metadate, preprocesare cu MNE-Python, extragere de caracteristici din biomarkeri neurologici, un model Transformer în PyTorch și un protocol de evaluare prin validare încrucișată repetată.

## Cuprins

- [Rezumat](#rezumat)
- [Setul de date](#setul-de-date)
- [Structura repository-ului](#structura-repository-ului)
- [Arhitectura pipeline-ului](#arhitectura-pipeline-ului)
- [Preprocesarea EEG](#preprocesarea-eeg)
- [Extragerea caracteristicilor](#extragerea-caracteristicilor)
- [Arhitectura modelului](#arhitectura-modelului)
- [Protocolul de antrenare și validare](#protocolul-de-antrenare-și-validare)
- [Fuziunea EC/EO](#fuziunea-eceo)
- [Metrici de evaluare](#metrici-de-evaluare)
- [Rezultate](#rezultate)
- [Instalare](#instalare)
- [Utilizare](#utilizare)
- [Limitări și direcții viitoare](#limitări-și-direcții-viitoare)
- [Stack tehnologic](#stack-tehnologic)
- [Referințe](#referințe)
- [Autor](#autor)

## Rezumat

Îmbătrânirea creierului lasă urme măsurabile în cadrul unui semnal EEG: ritmul alfa dominant se încetinește, frecvența sa de vârf scade, iar raportul dintre puterea theta și puterea alfa crește. Pornind de la aceste observații din literatura de neuroștiințe, proiectul construiește un pipeline complet care:

1. Curăță și asociază metadatele demografice ale participanților cu înregistrările lor EEG.
2. Preprocesează semnalul brut (montaj, referențiere, interpolarea canalelor lipsă, segmentare în epoci pe baza marcajelor de eveniment).
3. Extrage, per canal și per epocă, un vector de 7 caracteristici spectrale: 5 puteri relative de bandă (delta, theta, alfa, beta, gamma), frecvența de vârf alfa (PAF) și raportul theta/alfa (TAR).
4. Antrenează două rețele Transformer independente, una pe condiția EC și una pe condiția EO.
5. Combină cele două seturi de predicții printr-o fuziune ponderată, ale cărei ponderi sunt alese ca să maximizeze AUC-ul de validare.
6. Evaluează totul printr-o validare încrucișată stratificată în 5 fold-uri, repetată pe 3 seed-uri (15 fold-uri în total).

## Setul de date

Datele provin din subsetul de EEG de repaus al studiului **LEMON** (*Leipzig Study for Mind-Body-Emotion Interactions*, Babayan et al., 2019), care conține înregistrări Eyes-Closed și Eyes-Open pentru adulți tineri și adulți în vârstă. Studiul a recrutat două cohorte disjuncte, tineri de 20-35 de ani și vârstnici de 55-80 de ani, fără participanți de vârstă mijlocie. Acest decalaj de aproximativ 20 de ani există deja în datele brute și este motivul pentru care sarcina este formulată ca o clasificare binară (tânăr vs. vârstnic) și nu ca o regresie continuă a vârstei: nu există eșantioane în intervalul 40-55 de ani față de care o regresie ar putea fi evaluată corect, pe lângă prezența datelor numeroase.

### De la CSV-ul brut la eticheta binară

Fișierul original `src/data/participants.csv` conține 228 de participanți, cu genul codificat numeric (1/2) și vârsta grupată în intervale de 5 ani. Modulul `src/demographics/` aduce acest fișier la forma folosită de model prin trei pași, fiecare motivat de o problemă concretă găsită în date:

1. **Normalizarea coloanelor** (`clean.py`): genul este remapat din cod numeric în etichete text (Female/Male), iar vârsta este convertită într-un tip categorial ordonat, ca să poată fi sortată și grupată consistent în pașii următori.
2. **Intersecția cu subiecții EEG disponibili** (`participants.py::associate_participants_with_eeg_data`): din cei 228 de participanți din CSV, doar 198 au și un director de înregistrare EEG local (`src/data/sub-*`). Ceilalți 30 sunt eliminați, pentru că nu există semnal pe care modelul să îl poată folosi, indiferent de eticheta lor demografică. Acest pas fixează dimensiunea reală a setului de lucru la **198 de subiecți**.
3. **Comprimarea intervalelor marginale de vârstă** (`participants.py::cap_age_bins`, mapare definită în `AGE_CAP_MAP`): la nivelul celor 198 de subiecți, distribuția pe binele originale este puternic inegală:

   | Bandă originală | N (din 198) | Acțiune |
   |---|---|---|
   | 20-25 | 70 | păstrată, grup tânăr |
   | 25-30 | 54 | păstrată, grup tânăr |
   | 30-35 | 11 | păstrată, grup tânăr |
   | 35-40 | 1 | comprimată în 30-35 |
   | 55-60 | 3 | comprimată în 60-65 |
   | 60-65 | 16 | păstrată, grup vârstnic |
   | 65-70 | 23 | păstrată, grup vârstnic |
   | 70-75 | 17 | păstrată, grup vârstnic |
   | 75-80 | 3 | comprimată în 70-75 |

   Cele trei intervale marginale (35-40, 55-60, 75-80) au 1, respectiv 3 subiecți fiecare, prea puțini pentru a forma un grup separat relevant statistic și prea puțini pentru ca `StratifiedKFold` (5 fold-uri) să îi poată repartiza uniform fără fold-uri lipsite de reprezentanți din acel interval. Comprimarea fiecăruia în grupul vecin cel mai apropiat, din același grup de vârstă, păstrează granularitatea informației fără să introducă subgrupuri artificial de mici în validarea încrucișată. Eticheta finală (`Label`) rezultă direct din apartenența la grupul tânăr (`YOUNG_AGE_BINS`, `Label=0`) sau vârstnic (`Label=1`).

Rezultatul celor trei pași este setul folosit la antrenare:

| Grupă | Etichetă | Interval de vârstă (după comprimare) | N |
|---|---|---|---|
| Adulți tineri | 0 | 20-35 ani | 136 |
| Adulți vârstnici | 1 | 60-75 ani | 62 |

Raportul între clase este de aproximativ 2.2:1 (tineri : vârstnici), un dezechilibru tratat explicit prin `pos_weight` în funcția de cost (a se vedea [Protocolul de antrenare](#protocolul-de-antrenare-și-validare)), nu prin subeșantionare, pentru a nu arunca date deja puține pentru grupul vârstnic.

### De ce sunt generate graficele demografice

Modulul `src/eda` generează același set de 4 grafice de două ori: o dată pe setul intersectat, dar necomprimat (`src/initial_visuals/`), și o dată pe setul final, comprimat și etichetat (`src/final_visuals/`). Scopul nu este ilustrativ, ci de verificare a două riscuri concrete înainte de a trece la semnalul EEG propriu-zis:

- **Distribuția pe vârstă** arată vizual exact distribuția intervalelor marginale din tabelul de mai sus și justifică direct decizia de comprimare.
- **Distribuția grup de vârstă pe gen** verifică dacă genul este repartizat similar în cele două etichete. Verificarea a scos la iveală o asimetrie reală: grupul tânăr este 70% masculin (95 M / 41 F), în timp ce grupul vârstnic este echilibrat (31 M / 31 F). Genul nu este folosit ca trăsătură de intrare a modelului, dar această asimetrie rămâne o limitare cunoscută a setului de date (a se vedea [Limitări](#limitări-și-direcții-viitoare)).

<p align="center">
  <img src="src/final_visuals/02_age_distribution.png" width="48%" alt="Distribuția pe binele de vârstă">
  <img src="src/final_visuals/04_age_group_by_gender.png" width="48%" alt="Distribuția grup de vârstă pe gen">
</p>

Odată ce eticheta este fixată și compoziția demografică verificată, pipeline-ul trece la nivelul de semnal: secțiunea următoare pregătește înregistrările EEG brute ale acelorași 198 de subiecți pentru extragerea biomarkerilor spectrali.

## Structura repository-ului

```
src/
├── data/                  # CSV-uri de metadate + directoare .set/.fdt per subiect (sub-XXXXXX)
├── demographics/          # Curățarea CSV-ului de participanți, asociere cu EEG, comprimare intervale + etichete
│   ├── clean.py           # normalizează participants.csv → clean_data.csv
│   ├── participants.py    # intersectează cu subiecții EEG disponibili, comprimă vârstele, atribuie Label
│   └── constants.py
├── eeg/                   # Încărcare și preprocesare semnal brut (MNE-Python)
│   ├── io.py              # citire fișiere EEGLAB .set (EC/EO)
│   ├── montage.py         # montaj standard_1005 + referință medie comună
│   ├── channels.py        # detectarea numărului maxim de canale + interpolarea celor lipsă
│   ├── epochs.py          # detectarea marcajelor, segmentare, egalizarea numărului de epoci
│   └── participants.py    # cache-ul listei de subiecți cu date EEG
├── features/               # Extragerea caracteristicilor spectrale
│   ├── psd.py              # Densitatea spectrală de putere, puteri de bandă, PAF, TAR
│   ├── dataset.py          # asamblarea matricelor X_EC, X_EO, y + normalizare z-score
│   └── main.py
├── eda/                    # Generarea graficelor exploratorii (demografie, senzori, serii temporale, topomap)
│   ├── eda_orchestrator.py
│   └── main.py
├── training/                # Model, antrenare, fuziune, evaluare, grafice
│   ├── model.py             # EEGTransformer
│   ├── trainer.py           # bucla de antrenare pe un fold
│   ├── fusion.py            # fuziunea ponderată EC/EO
│   ├── evaluate.py          # metrici + agregare
│   ├── plot.py              # curbe de antrenare, tabele de overfitting/performanță
│   ├── prerequisites.py     # foldurile de CV, device, tensori, pos_weight, acuratețe echilibrată
│   ├── constants.py         # toți hiperparametrii
│   └── main.py              # orchestrează întregul experiment
├── initial_visuals/        # Grafice demografice pe setul brut (înainte de comprimarea binelor)
├── general_visuals/        # Senzori, serii temporale, topomap-uri
├── final_visuals/          # Grafice demografice pe setul final de antrenare
└── training_visuals/       # training_curves.png, overfit_summary.png, performance_summary.png
```

Fiecare modul expune o funcție `run()`, iar `src/training/main.py` este punctul de intrare care leagă toate etapele: apelează `src/features/main.py`, care la rândul lui apelează `src/eeg/main.py` (deci preprocesarea EEG rulează implicit la antrenare).

## Arhitectura pipeline-ului

```mermaid
flowchart TD
    RAW["Date brute LEMON<br/>fișiere EEGLAB .set / .fdt"]
    CSV["participants.csv"]

    CSV --> CLEAN["demographics.clean<br/>redenumire coloane, mapare gen"]
    CLEAN --> ASSOC["demographics.participants<br/>intersecție cu subiecții EEG disponibili"]
    RAW --> ASSOC
    ASSOC --> CAP["Comprimarea intervalelor de vârstă<br/>+ binarizare (0=tânăr, 1=vârstnic)"]

    RAW --> LOAD["eeg.io<br/>încărcare EC + EO per subiect"]
    LOAD --> MONT["eeg.montage<br/>standard_1005 + referință medie"]
    MONT --> FIX["eeg.channels<br/>interpolarea canalelor lipsă"]
    FIX --> EPOCH["eeg.epochs<br/>detectare marcaje + segmentare (1.99s)"]
    EPOCH --> EQ["Egalizarea numărului de epoci<br/>la minimul comun per condiție"]

    EQ --> PSD["features.psd<br/>PSD Welch per canal, per epocă"]
    PSD --> FEAT["Vector 7D: 5 puteri relative<br/>+ PAF + TAR"]
    FEAT --> AVG["Mediere pe epoci<br/>matrice (N_canale × 7) per subiect"]

    CAP --> DS["features.dataset<br/>asamblare X_EC, X_EO, y"]
    AVG --> DS

    DS --> CV["training: 5-fold CV × 3 seed-uri<br/>= 15 fold-uri"]
    CV --> NORM["Normalizare z-score<br/>(statistici din fold-ul de antrenare)"]
    NORM --> TRAINEC["Antrenare EEGTransformer (EC)"]
    NORM --> TRAINEO["Antrenare EEGTransformer (EO)"]
    TRAINEC --> FUSE["Fuziune ponderată logits<br/>9 combinații"]
    TRAINEO --> FUSE
    FUSE --> EVAL["Metrici: AUC, F1,<br/>Balanced Accuracy, recall pe clase"]
    EVAL --> PLOTS["Grafice: curbe de antrenare,<br/>overfitting, performanță finală"]
```

## Preprocesarea EEG

Implementată în `src/eeg/`, cu MNE-Python peste fișiere EEGLAB `.set`. Fișierele brute nu sunt direct comparabile între subiecți. Numărul de electrozi activi diferă de la o înregistrare la alta. Referința electrică nu este standardizată. Codurile de eveniment nu urmează aceeași convenție la fiecare subiect. Segmentele relevante trebuie izolate din înregistrarea continuă. Pașii de mai jos rezolvă aceste probleme, în această ordine, astfel încât fiecare subiect ajungă la aceeași reprezentare: același set de canale, aceeași durată de epocă. Abia apoi urmează extragerea caracteristicilor spectrale.

### Lazy-loading și determinarea setului de canale de referință

`src/eeg/io.py` încarcă fiecare fișier `.set` cu `preload=False`. La 198 de subiecți × 2 condiții, semnalul complet al tuturor în memorie deodată ar fi costisitor. Datele efective sunt citite doar când chiar sunt necesare. Acest lucru permite o primă trecere ieftină peste tot setul de date: `channels.get_max_channel_count` deschide fiecare înregistrare doar pentru antet și numărul de canale (`raw.info['nchan']`), fără să încarce semnalul. Scopul e să găsească subiectul cu cel mai mare număr de electrozi activi (61 în acest set de date) și să îl folosească drept șablon de canale (`get_full_channel_names`). Abia a doua trecere apelează `load_data()` și procesează efectiv semnalul fiecărui subiect.

### Cei patru pași de standardizare

1. **Montaj**: poziția electrozilor vine din montajul extins 10-20 (`standard_1005`), ales pentru că montajul clasic (21 de electrozi) nu acoperă toate cele 61 de etichete de canal din acest set de date (ex. `AF7`, `PO3`). Atribuirea folosește `match_case=False` (numele de canal diferă uneori ca literă mare/mică între fișiere) și `on_missing='ignore'` (nu orice canal are o poziție standard). Poziția 3D rezultată e necesară pentru interpolare și pentru reprezentarea topografică.
2. **Referențiere**: toate canalele sunt re-referențiate la media comună (`set_eeg_reference('average')`), ca puterea de bandă calculată ulterior să reflecte activitatea neurală, nu electrodul de referință ales la înregistrare. Rulează înaintea reconstrucției canalelor lipsă (pasul următor), ca media să se calculeze doar din canale reale, nu și din placeholder-ele adăugate ulterior, care i-ar deplasa artificial valoarea spre zero.
3. **Standardizarea canalelor**: subiectul cu cel mai mare număr de canale devine referința. La ceilalți, fiecare canal lipsă e completat cu semnal temporar de zero (doar pentru forma și frecvența de eșantionare corecte), montajul e reaplicat pentru ca noul canal să primească o poziție 3D, apoi e marcat „bad” și interpolat din senzorii vecini (`raw.interpolate_bads`), care recalculează valoarea reală și ignoră complet conținutul de zero. Necesar pentru că modelul (a se vedea [Arhitectura modelului](#arhitectura-modelului)) primește un număr fix de canale per fold: fără interpolare, subiecții cu montaje incomplete ar da matrici de intrare de dimensiuni diferite, incompatibile cu același model.
4. **Segmentare**: segmentele sunt extrase pe baza marcajelor de eveniment. Codurile nu sunt garantat identice între subiecți, așa că fiecare condiție încearcă coduri candidate în ordine (EC: `4`, apoi `3`; EO: `3`, apoi `2`) și acceptă primul cu cel puțin 2 apariții (`_resolve_event_id`), o toleranță pentru variațiile de codificare din exportul EEGLAB al setului LEMON. Marcajele duplicate la mai puțin de 1.5 secunde distanță (glitch-uri de trigger, nu evenimente reale) sunt eliminate. Fiecare epocă are 1.99 secunde, ușor sub pragul de 2 secunde ca să nu se suprapună peste următorul marcaj, fără corecție de linie de bază (`baseline=None`). Sunt păstrați doar subiecții cu minimum 2 epoci valide per condiție, iar numărul de epoci e egalizat la minimul comun între subiecți: altfel, un subiect cu mai multe epoci ar avea o medie mai stabilă statistic decât unul cu puține, introducând zgomot independent de vârstă.

<p align="center">
  <img src="src/general_visuals/05_sensor_locations.png" width="48%" alt="Poziții ale senzorilor EEG">
  <img src="src/general_visuals/06_time_series_EC_Fp1.png" width="48%" alt="Serie temporală, canal Fp1, condiția Eyes-Closed">
</p>

## Extragerea caracteristicilor

Implementată în `src/features/psd.py`. Rețeaua nu primește semnalul brut (amplitudine în timp), ci mai multe informații numerice per canal, per epocă, construit din spectrul de frecvență al semnalului. Secțiunea de mai jos explică fiecare concept folosit, de la semnalul brut până la cele 7 caracteristici finale.

### De la semnal în timp la spectru de frecvență: FFT și PSD

Un canal EEG înregistrat este o secvență de valori de amplitudine (µV) eșantionate în timp, de exemplu 250 de valori pe secundă (`sfreq = 250 Hz` în acest set de date). Această formă, „amplitudine în funcție de timp”, nu arată direct ritmurile cerebrale care ne interesează (alfa, beta etc.), pentru că un ritm este o proprietate de frecvență.

**FFT (Fast Fourier Transform)** este algoritmul care rezolvă exact această conversie: ia o fereastră finită din semnalul în timp și o rescrie ca sumă de sinusoide de frecvențe diferite, fiecare cu propria amplitudine. Practic, răspunde la întrebarea „din ce oscilații pure este compus acest fragment de semnal?”.

**PSD (Power Spectral Density, densitatea spectrală de putere)** descrie cât de multă putere (proporțională cu amplitudinea la pătrat) are semnalul la fiecare frecvență, exprimată în µV²/Hz. Se obține ridicând la pătrat magnitudinea fiecărei componente date de FFT. Un grafic PSD al unui canal occipital, la o persoană relaxată cu ochii închiși, arată de obicei un vârf clar în jurul a 10 Hz: acel vârf *este* ritmul alfa, iar el stă la baza tuturor celor 7 caracteristici de mai jos.

### Metoda Welch

Un singur FFT aplicat pe tot semnalul dă o estimare de PSD foarte zgomotoasă (variație mare de la o frecvență vecină la alta). **Metoda Welch** rezolvă asta astfel: împarte segmentul de semnal în ferestre mai scurte și suprapuse, calculează PSD (FFT) separat pentru fiecare fereastră, apoi mediază rezultatele. Se pierde puțină rezoluție în frecvență, dar estimarea devine mult mai stabilă statistic, motiv pentru care este metoda standard folosită în analiza spectrală EEG.

Parametrii folosiți (`compute_psd`, `src/features/constants.py`):

| Parametru | Valoare | Rol |
|---|---|---|
| `N_FFT` | 256 eșantioane | lungimea unei ferestre Welch |
| `N_OVERLAP` | 128 eșantioane | suprapunere de 50% între ferestre consecutive |
| `FMIN` / `FMAX` | 0.5 / 44.5 Hz | intervalul de frecvență păstrat |

La `sfreq = 250 Hz` și `N_FFT = 256`, rezoluția în frecvență este `250 / 256 ≈ 0.98 Hz` per bin de frecvență. O epocă de 1.99 secunde are aproximativ 499 eșantioane, deci Welch mediază deja 2 ferestre suprapuse în interiorul fiecărei epoci; stabilitatea reală vine însă din pasul următor, media pe toate epocile valide ale unui subiect (a se vedea [Preprocesarea EEG](#preprocesarea-eeg)).

Limitele `FMIN = 0.5 Hz` și `FMAX = 44.5 Hz` nu sunt arbitrare: sub 0.5 Hz semnalul dewvine incert, nu oscilații neurale, iar 44.5 Hz stă sub pragul de 50 Hz al rețelei electrice din Europa (setul LEMON a fost înregistrat la Leipzig, Germania), evitând astfel zgomotul de rețea.

### Benzile de frecvență canonice

PSD-ul continuu este apoi rezumat în cinci benzi standard din literatura EEG, fiecare cu o semnificație neurofiziologică distinctă:

| Bandă | Interval | Semnificație |
|---|---|---|
| Delta | 1–4 Hz | dominantă în somnul profund; într-o înregistrare de repaus în stare de veghe, o putere delta ridicată poate indica somnolență |
| Theta | 4–8 Hz | asociată cu somnolența și procesele de memorie; componentă directă a raportului TAR de mai jos |
| Alfa | 8–12 Hz | ritmul dominant al stării de veghe relaxată, cel mai puternic pe canalele occipitale/parietale cu ochii închiși, și puternic suprimat („desincronizat”) când ochii se deschid; exact contrastul EC vs. EO exploatat de fuziunea modelului |
| Beta | 12–30 Hz | asociată cu concentrarea activă și activitatea motorie |
| Gamma | 30–44.5 Hz | banda de frecvență cea mai înaltă folosită aici, legată de procese cognitive de nivel înalt, dar și cea mai expusă la artefacte musculare |

### De la PSD la cele 7 caracteristici per canal

Pentru fiecare epocă și fiecare canal, `build_feature_matrix` combină patru cantități derivate din PSD:

1. **Puterea absolută de bandă** (`extract_band_powers`): pentru fiecare bandă, se mediază valorile PSD peste toate capetele de frecvență din acel interval, aproximând puterea totală din bandă.
2. **Puterea relativă de bandă** (`compute_relative_powers`): fiecare putere absolută este împărțită la suma celor 5 puteri absolute ale canalului respectiv, astfel încât cele 5 valori relative însumează 1. Normalizarea este necesară pentru că puterea absolută (µV²) variază enorm între subiecți din motive fără legătură cu vârsta, precum grosimea craniului, conductivitatea scalpului sau impedanța electrozilor. Puterea relativă elimină această diferență de scală și lasă la vedere doar *forma* spectrului, adică exact ce diferă sistematic cu vârsta.
3. **Frecvența de vârf alfa, PAF** (`compute_paf`): în interiorul benzii alfa (8–12 Hz), se caută frecvența la care PSD este maxim (`argmax`). Nu este o putere, ci o poziție: frecvența exactă la care oscilează ritmul alfa dominant al persoanei. La adulți tineri sănătoși, PAF se situează de regulă în jur de 10 Hz; cu vârsta, acest vârf tinde să coboare spre 8–9 Hz, un biomarker consacrat al încetinirii neurale.
4. **Raportul theta/alfa, TAR** (`compute_theta_alpha_ratio`): puterea absolută theta împărțită la puterea absolută alfa. Pe măsură ce ritmul alfa slăbește relativ la theta odată cu vârsta, acest raport crește, un alt biomarker consacrat al îmbătrânirii cognitive.

Cele 5 puteri relative, PAF și TAR formează un **vector de 7 caracteristici**, calculat separat pentru fiecare canal, nu mediat pe toate canalele deodată. Granularitatea per canal contează: suprimarea alfa la deschiderea ochilor este cea mai puternică pe canalele posterioare, iar acest tipar spațial trebuie păstrat pentru ca modelul, care tratează fiecare canal ca un token separat (a se vedea [Arhitectura modelului](#arhitectura-modelului)), să îl poată folosi.

### De la epocă la subiect

Vectorul de 7 caracteristici, calculat per epocă, este apoi mediat pe toate epocile valide ale unei condiții, rezultând o matrice `(N_canale × 7)` per subiect, per condiție (EC și EO separat, `src/features/dataset.py`). Normalizarea finală (z-score) se calculează pe setul de antrenare al fiecărui fold și se aplică identic pe cel de validare, ca să evite scurgerea de informație.

## Arhitectura modelului

Modelul, `EEGTransformer` (`src/training/model.py`), tratează fiecare canal EEG ca pe un „token” într-o secvență, urmând o schemă similară cu BERT (token de clasificare + poziții învățabile):

```mermaid
flowchart TD
    IN["Intrare: (N_canale, 7)<br/>7 caracteristici spectrale per canal"]
    LIN["Linear 7 → 32<br/>(input_proj)"]
    CLS["Token [CLS] învățabil<br/>(1, 1, 32)"]
    CAT["Concatenare<br/>[CLS] + N_canale token-uri"]
    POS["+ Embedding pozițional învățabil<br/>(N_canale + 1 poziții)"]
    ENC["TransformerEncoder<br/>2 straturi × 4 capete de atenție<br/>feedforward 128, dropout 0.3<br/>norm_first=True (pre-LN)"]
    SEL["Selectarea token-ului [CLS]<br/>x[:, 0, :]"]
    DRP["Dropout 0.3"]
    OUT["Linear 32 → 1<br/>(logit binar)"]

    IN --> LIN --> CAT
    CLS --> CAT
    CAT --> POS --> ENC --> SEL --> DRP --> OUT
```

Se antrenează **două instanțe independente** ale acestui model: una pe caracteristicile EC, una pe caracteristicile EO. Ele nu partajează ponderi.

| Hiperparametru | Valoare |
|---|---|
| Număr de caracteristici de intrare | 7 |
| Dimensiune model (`d_model`) | 32 |
| Capete de atenție | 4 |
| Straturi encoder | 2 |
| Dimensiune feedforward | 128 (`4 × d_model`) |
| Dropout | 0.3 |
| Normalizare | pre-layer norm (`norm_first=True`) |

## Protocolul de antrenare și validare

Implementat în `src/training/trainer.py`, `prerequisites.py` și orchestrat de `src/training/main.py`:

```mermaid
flowchart TD
    DS["X_EC, X_EO, y<br/>198 subiecți"]
    SEED{"Pentru fiecare seed<br/>42, 123, 456"}
    KFOLD["StratifiedKFold, k = 5"]
    FOLD{"Pentru fiecare fold"}
    NORM["Normalizare z-score<br/>calculată pe antrenare, aplicată pe validare"]
    TREC["Antrenare model EC<br/>AdamW, lr 5e-4, weight decay 1e-2<br/>BCE + label smoothing 0.05<br/>early stopping, răbdare 10"]
    TREO["Antrenare model EO<br/>aceeași rețetă de antrenare"]
    LOGEC["Logits validare EC"]
    LOGEO["Logits validare EO"]
    SWEEP["Sweep de fuziune<br/>9 combinații (w_EC, w_EO)"]
    METR["Metrici per combinație<br/>AUC, F1, Balanced Acc, recall"]
    AGG["Agregare pe 15 fold-uri<br/>medie ± deviație standard"]
    BEST["Selectarea ponderii optime<br/>după AUC mediu"]
    PLOTS["Grafice finale"]

    DS --> SEED --> KFOLD --> FOLD
    FOLD --> NORM --> TREC --> LOGEC
    NORM --> TREO --> LOGEO
    LOGEC --> SWEEP
    LOGEO --> SWEEP
    SWEEP --> METR --> FOLD
    FOLD -->|toate fold-urile parcurse| AGG --> BEST --> PLOTS
```

Detalii ale rețetei de antrenare pentru fiecare model (`src/training/constants.py`, `trainer.py`):

- **Optimizator**: AdamW, `lr = 5e-4`, `weight_decay = 1e-2`.
- **Funcție de cost**: `BCEWithLogitsLoss`, cu `pos_weight` calculat din raportul claselor din fold-ul de antrenare (tratează dezechilibrul de 2.2:1) și label smoothing de 0.05.
- **Scheduler**: `ReduceLROnPlateau`, factor 0.5, răbdare 7 epoci, urmărind funcția de cost de validare.
- **Regularizare**: dropout 0.3 în encoder și în capul de clasificare, `clip_grad_norm_` cu normă maximă 1.0.
- **Early stopping**: maximum 200 de epoci, cu răbdare de 10 epoci pe funcția de cost de validare; se păstrează cea mai bună stare a modelului (`best_state`), nu ultima.
- **Validare încrucișată**: 5 fold-uri stratificate (`StratifiedKFold`) repetate pe 3 seed-uri diferite (42, 123, 456) → 15 fold-uri independente în total.

## Fuziunea EC/EO

Cele două modele independente produc fiecare un logit per subiect. Predicția finală combină cei doi logits printr-o sumă ponderată trecută prin funcția sigmoid (`src/training/fusion.py`):

```
p = sigmoid(w_EC · z_EC + w_EO · z_EO),   w_EC + w_EO = 1
```

Ponderea optimă este aleasă printr-o căutare exhaustivă pe 9 combinații (`(0.1, 0.9)` … `(0.9, 0.1)`, cu pas de 0.1), selectând combinația care maximizează AUC-ul de validare pe fiecare fold. La final, combinația cu cea mai bună medie de AUC pe toate cele 15 fold-uri este raportată ca pondere finală.

## Metrici de evaluare

Implementate în `src/training/evaluate.py`, cu clasa pozitivă = *vârstnic* (Label 1):

| Metrică | Formulă |
|---|---|
| Recall vârstnici (sensibilitate) | TP / (TP + FN) |
| Recall tineri (specificitate) | TN / (TN + FP) |
| Acuratețe echilibrată | media aritmetică a celor două recall-uri de mai sus |
| AUC | aria de sub curba ROC |

Acuratețea echilibrată este preferată în locul acurateței brute din cauza dezechilibrului de clase; AUC oferă o măsură independentă de prag a puterii discriminative a modelului. Toate metricile sunt agregate (medie ± deviație standard) pe cele 15 fold-uri (`aggregate`).

## Rezultate

Rezultatele de mai jos provin din experimentele documentate în `paper.tex`/`paper.pdf` și au fost verificate ca fiind coerente cu configurația curentă a codului (198 de subiecți, 136 tineri / 62 vârstnici, 5 fold-uri × 3 seed-uri, sweep de fuziune pe 9 combinații):

Ponderea de fuziune optimă selectată a fost **w_EC = 0.2, w_EO = 0.8**. Condiția Eyes-Open contribuie de patru ori mai mult decât Eyes-Closed la decizia finală.

| Metrică | Medie ± deviație standard |
|---|---|
| Recall vârstnici (y=1) | 0.845 ± 0.103 |
| Recall tineri (y=0) | 0.868 ± 0.040 |
| Acuratețe echilibrată | 0.856 ± 0.064 |
| AUC | 0.932 ± 0.037 |

Grafice generate automat de pipeline:

- `src/training_visuals/training_curves.png`: curbele de funcție de cost și acuratețe echilibrată (antrenare vs. validare) pentru toate cele 15 fold-uri, separat pentru EC și EO.
- `src/training_visuals/overfit_summary.png`: tabel cu diferența dintre funcția de cost de antrenare și de validare la ultima epocă, per fold; diferențele peste 0.15 sunt marcate ca supraînvățare moderată.
- `src/training_visuals/performance_summary.png`: tabelul final de performanță pentru ponderea de fuziune optimă.
- `src/final_visuals/`, `src/general_visuals/`, `src/initial_visuals/`: grafice exploratorii (demografie, poziții ale senzorilor, serii temporale, topomap-uri de putere pe bandă EC vs. EO).

<p align="center">
  <img src="src/training_visuals/training_curves.png" width="90%" alt="Curbe de antrenare pe cele 15 fold-uri">
</p>
<p align="center">
  <img src="src/training_visuals/performance_summary.png" width="48%" alt="Tabel de performanță finală">
  <img src="src/general_visuals/07_topomap_single_sub-032301.png" width="48%" alt="Topomap de putere pe bandă, EC vs. EO">
</p>

Preferința puternică pentru condiția Eyes-Open este consistentă cu desincronizarea evenimențială a ritmului alfa (alpha-ERD) la deschiderea ochilor, un fenomen a cărui amplitudine scade odată cu vârsta. Condiția EC, deși informativă, este mai susceptibilă la artefacte de somnolență care maschează efectele legate de vârstă.

## Instalare

Proiectul folosește Python 3.13 și este gestionat cu [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Aceasta instalează toate dependențele fixate în `uv.lock`: `torch 2.11`, `mne 1.11`, `scikit-learn 1.8`, `pandas 3.0`, `matplotlib 3.10`, `seaborn 0.13`.

## Utilizare

Fiecare etapă a pipeline-ului expune o funcție `run()` și poate fi rulată individual ca modul:

```bash
# 1. Curățarea metadatelor demografice și atribuirea etichetelor de vârstă
uv run python -m src.demographics.main

# 2. (opțional) Generarea graficelor exploratorii
uv run python -m src.eda.main

# 3. Rularea completă a antrenării (apelează implicit preprocesarea EEG
#    (src.eeg) și extragerea caracteristicilor (src.features), apoi
#    antrenează, evaluează și salvează graficele de rezultate)
uv run python -m src.training.main
```

Pasul 3 rulează integral pipeline-ul de mai sus: preprocesare EEG → extragere caracteristici → 15 fold-uri de antrenare/validare → sweep de fuziune → agregare metrici → salvarea celor trei grafice de rezultate în `src/training_visuals/` (`training_curves.png`, `overfit_summary.png`, `performance_summary.png`).

Rularea de antrenare foloseşte automat accelerarea **Metal Performance Shaders (MPS)** pe Apple Silicon, dacă este disponibilă (`src/training/prerequisites.py::get_device`), altfel revine la CPU.

## Limitări

- **Dezechilibru de clase**: grupul vârstnic (n=62) este considerabil mai mic decât cel tânăr (n=136), ceea ce crește varianța metricilor specifice clasei vârstnice (deviație standard de 0.103 pentru recall) și limitează capacitatea modelului de a generaliza pe tot intervalul 60–75 de ani.
- **Asimetrie de gen între grupele de vârstă**: grupul tânăr este 70% masculin (95 M / 41 F), în timp ce grupul vârstnic este echilibrat (31 M / 31 F) (a se vedea [Setul de date](#setul-de-date)). Genul nu intră ca trăsătură în model, dar o corelație reziduală vârstă-gen în semnalul EEG nu poate fi exclusă complet.

## Stack tehnologic

| Componentă | Tehnologie |
|---|---|
| Limbaj | Python 3.13 |
| I/O și preprocesare EEG | MNE-Python 1.11 |
| Model și antrenare | PyTorch 2.11 |
| Validare și metrici | scikit-learn 1.8 |
| Manipulare de date | pandas 3.0 |
| Vizualizare | matplotlib 3.10, seaborn 0.13 |
| Management de dependențe | uv |