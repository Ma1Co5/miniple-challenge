# Proposta di esperimento — Traccia E (instruction tuning)

> **Bozza.** Le parti **[DA COMPLETARE]** richiedono informazioni che ancora non abbiamo (nomi, budget del docente, misure dal pilota). Le scelte segnate con *(proposta)* sono suggerimenti da confermare o cambiare insieme.

- **Team / autori:** [DA COMPLETARE: nomi]

- **Traccia principale:** E — instruction tuning del modello base da 50B token.

- **Domanda di ricerca (una frase):** A parità di dati, ordine, iperparametri e numero di aggiornamenti, calcolare la loss solo sulle risposte dell'assistente (invece che su tutti i token della conversazione) migliora la capacità del modello MiniPLE 50B di seguire istruzioni verificabili?

- **Ipotesi e meccanismo:**
  Con la loss su tutti i token, parte dell'apprendimento va a imitare il testo dell'utente: domande, testi da riassumere, messaggi di sistema che si ripetono uguali in molti esempi. Con la loss solo sulle risposte, tutto il segnale va al comportamento che vogliamo: rispondere e fermarsi con `<|assistant_end|>`.
  - **Previsione principale:** il modello addestrato solo sulle risposte ottiene un'accuratezza IFEval (prompt-level, strict) più alta.
  - **Previsione secondaria:** il modello addestrato su tutti i token dimentica meno le capacità di base (CE sul testo inglese L2 e i 4 benchmark), perché il suo obiettivo è più simile a quello del pretraining.
  - **Perché la domanda è aperta:** in letteratura il risultato non è scontato. Alcuni lavori riportano che includere la loss sulle istruzioni può aiutare, soprattutto con risposte brevi o pochi dati (Shi et al., 2024, *Instruction Tuning With Loss Over Instructions*, da verificare).

- **Metrica principale e criterio di successo:**
  - **Metrica:** accuratezza IFEval *prompt-level strict* sui 541 prompt completi, con decodifica greedy, un template chat fisso e un massimo di [DA COMPLETARE, *(proposta)* 512] token generati.
  - **Successo:** il braccio "solo risposte" supera il braccio "tutti i token" con un intervallo di confidenza al 95% (bootstrap appaiato sui prompt) che non contiene lo zero.
  - **Ipotesi rifiutata:** l'intervallo contiene lo zero (differenza non distinguibile dal rumore), oppure il braccio "tutti i token" è migliore. Un risultato nullo verrà riportato come tale.
  - **Metriche secondarie:**
    - IFEval instruction-level (strict e loose), riportate separatamente dal prompt-level;
    - CE sui token delle risposte del test interno, misurata sugli stessi token per entrambi i bracci;
    - mantenimento delle capacità: CE L2 congelata (base 50B: 2,799718) e i 4 benchmark (base 50B: HellaSwag acc_norm 39,23; PIQA acc 67,95; ARC-Easy acc 58,38; ARC-Challenge acc_norm 27,65; valori forniti, da rimisurare);
    - un set fisso di [DA COMPLETARE, *(proposta)* 30] prompt con griglia di valutazione scritta prima di vedere i risultati.

- **Controllo e trattamento:**

  | Braccio | Descrizione |
  |---|---|
  | **Base** | Il modello 50B senza SFT, valutato con lo stesso template e la stessa decodifica: misura quanto la SFT migliora rispetto al punto di partenza |
  | **SFT-risposte** (trattamento) | Loss solo sui token delle risposte e su `<|assistant_end|>` |
  | **SFT-tutto** (ablation) | Loss su tutti i token tranne il primo `<|bos|>` |

  - **Cosa resta fisso:** conversazioni, ordine (seed 1337), template, tokenizer, ottimizzatore, schedule, numero di aggiornamenti, sequenze per aggiornamento.
  - **Cosa cambia:** solo la maschera della loss.
  - **Nota:** il braccio "tutto" ha circa il 23% di token-target in più per aggiornamento (dal pilota: 81% dei token sono risposte). In entrambi la loss è la media sui token-target del batch. Il calcolo per aggiornamento (forward/backward sulle stesse sequenze) è identico.

- **Parametri** (totali / allenabili / attivi / ausiliari) **e VRAM attesa:**
  - Fine-tuning completo, nessun adapter: 146.496.016 totali, 146.496.016 allenabili, 146.496.016 attivi per token, 0 ausiliari.
  - VRAM: [DA COMPLETARE nel pilota]. Riferimento: il pretraining usava circa 19,2 GiB con micro-batch 20 × 2048 token; la SFT dovrebbe stare sotto i 24 GiB regolando il micro-batch.

- **Checkpoint di partenza e budget ereditato:**
  - `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
  - Pretraining ereditato: 49.999.872.000 token, riportati separatamente dai token e dalle ore GPU della SFT.
  - Si caricano solo i **pesi del modello**: ottimizzatore e schedule sono nuovi.
  - Seed: 1337.

- **Dati, tokenizer, split, mix, esposizioni ripetute:**
  - **Fonte:** `HuggingFaceTB/smol-smoltalk`, revisione `[DA COMPLETARE: codice in revisione_dataset.txt]`, licenza Apache-2.0.
  - **Tokenizer:** quello congelato del progetto (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`), con i token speciali chat già presenti (`<|user_start|>` … `<|assistant_end|>`, id 32760–32763). Il base model non li ha mai visti durante il pretraining: li impara nella SFT.
  - **Template:**
    ```
    <|bos|> + per ogni turno: <|user_start|>testo<|user_end|> / <|assistant_start|>testo<|assistant_end|>
    ```
    I messaggi di sistema vengono uniti al primo messaggio utente, separati da una riga vuota.
  - **Split** (per conversazione, prima di qualsiasi packing):
    - train = split train del dataset;
    - dev e test = split test del dataset, diviso 50/50 con un hash stabile;
    - dal train si rimuovono le conversazioni o i primi prompt identici a dev/test (dopo normalizzazione di maiuscole e punteggiatura).
  - **Esclusioni:** conversazioni non alternate, senza risposta finale, con testo di token speciali, oppure più lunghe di 2048 token (circa 1,4% nel pilota, scartate e non troncate). Vengono escluse anche le conversazioni che condividono 13 parole consecutive con un prompt IFEval.
  - **Pilota dei dati** (5.000 righe per split di origine):
    - train 4.799 conversazioni, 3,78M token, 3,08M token-target;
    - dev 2.471 conversazioni;
    - test 2.403 conversazioni;
    - 130 conversazioni di train (2,6%) rimosse perché il loro prompt compariva anche nella parte test del dataset originale.
  - **Mix:** proporzioni naturali delle fonti del dataset, riportate per numero di token.
  - **Esposizioni ripetute:** nessuna, 1 epoca *(proposta)*.

- **Budget di token, griglia di valutazione, learning rate:**
  - **Token:** *(proposta)* tutto il train pulito, 1 epoca (stima circa 440.000 conversazioni, circa 350M token). Alternativa più economica: un sottoinsieme fisso di [DA COMPLETARE] conversazioni.
  - **Valutazione durante il training:** CE delle risposte sul dev ogni 10% dell'allenamento, più alla fine.
  - **Ottimizzatore e LR:** MuonAdamW come nel pretraining (Muon per le matrici nascoste, AdamW per embedding e norme). I picchi di LR sono quelli del pretraining (AdamW 6e-4, Muon 8e-4) moltiplicati per un fattore scelto nel pilota tra 0,03, 0,1 e 0,3. Warmup sul 3% degli aggiornamenti, poi decadimento lineare. Stessa griglia per entrambi i bracci; ciascun braccio usa il suo migliore sul dev, così il budget di tuning è uguale.
  - **Batch:** 32 righe da 2048 token per aggiornamento (micro-batch 16 × accumulo 2 = 65.536 posizioni). Conversazioni intere impacchettate nelle righe (mai spezzate), ognuna con il proprio `<|bos|>` come nel pretraining; efficienza di riempimento attesa circa 97%. La loss è la media su tutti i token-target dell'aggiornamento.

- **GPU, ore stimate per run e totali:**
  - 1 × RTX 3090 24 GB su Vast.ai, on-demand.
  - Stima *(da confermare nel pilota)*:

    | Attività | Ore GPU stimate |
    |---|---|
    | Preparazione dati completa | circa 1 ora (soprattutto CPU) |
    | Valutazione del modello base | circa 1 ora |
    | Pilota del LR (3 valori × 2 bracci su un sottoinsieme) | circa 1–2 ore |
    | Due run principali | circa 1,5 ore ciascuno |
    | Valutazioni finali | circa 1 ora per modello |
    | **Totale** | **circa 10–12 ore** |

  - Budget assegnato dal docente: [DA COMPLETARE].

- **Pilota, controllo di correttezza, ablation:**
  - **Correttezza:**
    1. test automatici del formato e della maschera (11 test, superati);
    2. ispezione manuale di token e maschera con il tokenizer reale (fatta: `[LOSS]` solo su risposta e `<|assistant_end|>`);
    3. test dello shift tra input e target;
    4. *overfit* di un mini-batch di 8 conversazioni: la loss deve scendere quasi a zero;
    5. stessa loss media con il backend GPU e con quello CPU sulla stessa maschera (il backend CPU di `model.py` divide per tutti i token e non solo per quelli mascherati: va corretto);
    6. una prova di generazione in chat che si fermi su `<|assistant_end|>`.
  - **Pilota:** sottoinsieme di [DA COMPLETARE, *(proposta)* 20.000] conversazioni per scegliere il LR e misurare velocità e VRAM.
  - **Ablation:** il braccio SFT-tutto.

- **Condizioni di arresto e salvataggio dei checkpoint:**
  - Durata fissa (1 epoca), senza arresto anticipato basato sul test.
  - Il run si interrompe in caso di loss NaN o divergenza.
  - Si salvano il checkpoint finale e quelli ai punti di valutazione sul dev, con SHA256.
  - Il checkpoint finale riportato è l'ultimo, non il migliore sul test.

- **Valutazione finale e test intatto:**
  - Le decisioni (LR, batch, eventuali correzioni) si prendono **solo** sul dev.
  - Lo split di test interno e IFEval si usano **solo alla fine**, una volta per modello, con template, decodifica e numero massimo di token fissati in anticipo.
  - I 4 benchmark e la CE L2 vengono misurati per il modello base e per entrambi i bracci.
  - Se si usa un modello giudice esterno, va dichiarato e calibrato su esempi valutati da noi [DA COMPLETARE: chiedere al docente se è permesso].

- **Riferimenti principali e revisioni del codice:**
  - Codice: `spindro/miniple-challenge` v1.1.0 (commit `9d61d15`), nostro ramo `mio-esperimento`.
  - Dataset: HuggingFaceTB/smol-smoltalk; SmolLM2 (Allal et al., 2025, arXiv 2502.02737).
  - Zhou et al., 2023, *Instruction-Following Evaluation for Large Language Models* (IFEval, arXiv 2311.07911) e codice ufficiale google-research `instruction_following_eval`.
  - Documentazione TRL SFTTrainer (serializzazione chat, maschere), come riferimento concettuale.
  - Shi et al., 2024, *Instruction Tuning With Loss Over Instructions* (da verificare).

- **Rischi e incertezze noti:**
  1. **Effetto pavimento:** un modello da 146M parametri potrebbe ottenere punteggi IFEval bassi in entrambi i bracci, rendendo la differenza difficile da misurare. Con 541 prompt l'errore standard è di circa 1,5–2 punti percentuali.
  2. **Un solo seed:** il risultato sarà preliminare. Se il budget lo permette, si ripete con i seed 1338 e 1339.
  3. **Valutazione da costruire:** il codice del progetto non supporta generazione né IFEval; va scritto e verificato.
  4. **Maschera e media della loss:** il backend CPU della loss divide per tutti i token; senza correzione le loss non sono confrontabili tra CPU e GPU.
  5. **Duplicati non esatti:** prompt quasi identici tra train e test non vengono rilevati (rimozione solo esatta dopo normalizzazione). È un limite da dichiarare.
  6. **Scelte di formato:** unire i messaggi di sistema alla domanda e scartare le conversazioni lunghe influenzano cosa impara il modello.
  7. **Lingua:** solo inglese.

## Domande per il docente

1. Quante ore GPU abbiamo e qual è la scadenza?
2. Possiamo usare dataset esterni (Smol-SmolTalk) e IFEval?
3. È permesso un modello giudice esterno per il set di prompt qualitativi?
4. Sono richiesti più seed?

## Registro degli esperimenti

| Run | Modifica / ipotesi | Seed | Token | Ore GPU | Risultato / stato | Prossima decisione |
|---|---|---:|---:|---:|---|---|
| dati-pilota | Preparazione su 5.000 righe per split, verifica della maschera | 1337 | 3,78M (train) | 0 (Mac) | ✅ Maschera corretta; 2,6% di overlap train/test rimosso | Preparazione completa su Vast con `--revision` e `--exclude-prompts` |
| base | Modello 50B senza SFT | — | 0 | | da fare | Valori di riferimento |
| pilota-LR | 3 LR × 2 bracci su un sottoinsieme | 1337 | | | da fare | Scelta del LR per braccio |
| SFT-risposte | Loss solo sulle risposte | 1337 | | | da fare | |
| SFT-tutto (ablation) | Loss su tutti i token | 1337 | | | da fare | |
