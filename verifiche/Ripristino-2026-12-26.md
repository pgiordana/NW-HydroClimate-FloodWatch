# Ripristino NW FloodWatch del 26 dicembre 2026

Alle 11:54, ora italiana, GitHub ha completato [l’esecuzione 476](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/actions/runs/51935148549). Alle 11:56 la verifica indipendente ha confermato il [bollettino del 26 dicembre](https://nwfloodwatch.it/downloads/NW_FloodWatch_Bollettino_20261226T00Z.pdf) e 60 probabilità valide sul [sito](https://nwfloodwatch.it/). Il risultato è sperimentale e non costituisce un’allerta ufficiale.

## Versioni del ripristino

| Componente | Ramo | Versione verificata |
| --- | --- | --- |
| Workflow di produzione | `main` | [2dc1905](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/blob/2dc1905ae56ebd3ef031d17574fbad2bd5a6f44e/.github/workflows/nw-floodwatch-daily.yml) |
| Recupero dei dati, produzione web e test | `web-runtime-v1` | [8274139](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/tree/827413913865a33088cfae559f7f3185df1d03f3/web_runtime) |
| Worker Cloudflare, orari e test | `cloudflare-scheduler-v1` | [6b466cb](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/tree/6b466cb3de5a0d019d968b2754dcc1323aefb8bd/cloudflare_scheduler) |

I collegamenti puntano alle versioni usate il 26 dicembre 2026 e restano validi anche dopo ulteriori modifiche ai rami.

## Recupero

Dopo la sospensione del workflow, l’esecuzione 474 aveva recuperato il 25 dicembre ma rilevato 180 valori mancanti inattesi. L’esecuzione 475 si è fermata senza pubblicare perché il primo controllo considerava 21 poligoni. Il registro della release include 20 bacini nel modello e classifica l’Entella come sola geometria.

Il [programma di recupero](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/blob/827413913865a33088cfae559f7f3185df1d03f3/web_runtime/repair_history.py) controlla i 14 giorni precedenti entro i confini della stagione settembre–dicembre. La ricostruzione ha impiegato i cicli IFS 00 UTC di ECMWF e i campi giornalieri Copernicus Marine, mantenendo le formule e i controlli scientifici della release v1.0-rc1. Ha recuperato 20 bacini per ciascuna data dal 20 al 24 dicembre, senza interpolazioni né riempimenti a zero.

- La cache GitHub salvata con la chiave `nwfloodwatch-antecedent-Linux-51935148549` conteneva 2.480 righe. Le cache GitHub hanno durata limitata.
- Il controllo scientifico del 26 dicembre ha rilevato zero valori mancanti inattesi. La modalità è `EXPERIMENTAL_PROSPECTIVE_BETA`.
- I due domini servivano lo stesso JSON e lo stesso PDF. SHA-256 del PDF verificato alle 11:56 del 26 dicembre 2026, ora di Roma, `d5b3b8d210f14c63e3504868551bd53061c111706121d427aa1809c73d6b1024`.

## Avvii giornalieri

Il [Worker](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/tree/6b466cb3de5a0d019d968b2754dcc1323aefb8bd/cloudflare_scheduler) è stato distribuito come versione `7e8c0ada`. Cloudflare verifica alle 10:17, 11:00, 12:30 e 14:00, ora di Roma. Salta le esecuzioni duplicate e ritenta se mancano le previsioni nella stagione scientifica. Fuori stagione è prevista solo la pubblicazione tecnica.

Il [workflow di produzione](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/blob/2dc1905ae56ebd3ef031d17574fbad2bd5a6f44e/.github/workflows/nw-floodwatch-daily.yml) usa `workflow_dispatch` e conserva il comando esplicito via file di attivazione. Evitare di reintrodurre `on.schedule`, soggetto alla [regola dei 60 giorni di inattività](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule). L’esecuzione 476 è partita su richiesta durante la migrazione. I quattro orari e i cambi d’ora sono stati testati, con verifica delle configurazioni attive su entrambi i servizi.

Prima della scadenza del token GitHub, rinnovarlo e aggiornare il segreto di produzione `GITHUB_ACTIONS_TOKEN` su Cloudflare. Se il Worker è indisponibile, controllare che non ci siano elaborazioni in corso e avviare manualmente [NW FloodWatch daily production](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/actions/workflows/nw-floodwatch-daily.yml) da GitHub Actions sul ramo `main`.

## Verifica ripetibile

Dalla radice del ramo `main`, con Python 3.9 o successivo e i dati del fuso orario `Europe/Rome` disponibili, eseguire

```sh
python3 verifiche/verifica_floodwatch.py
```

Lo [script](verifica_floodwatch.py) controlla il bollettino della giornata corrente in Italia. Confronta il JSON e il PDF dei due siti e controlla i bacini rispetto al [registro](../metadata/receptor_static_model_scope_registry_v1_1.csv), copiato senza modifiche da `NW_FloodWatch_Mac_Windows.zip` della [release v1.0-rc1](https://github.com/pgiordana/NW-HydroClimate-FloodWatch/releases/tag/v1.0-rc1). Da settembre a dicembre verifica anche la presenza delle 60 probabilità a 24, 48 e 72 ore. Se un controllo fallisce, lo script termina con codice diverso da zero.

Per verificare anche l’autenticazione GitHub, i quattro orari e lo stato del sito rilevato dal Worker, impostare `NWF_WORKER_HEALTH_URL` con l’indirizzo HTTPS del Worker seguito da `/?check=1`. Senza questa variabile lo script segnala che ha omesso il controllo del Worker. Entrambe le modalità sono di sola lettura e non richiedono credenziali locali.
