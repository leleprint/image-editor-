# Coda di pubblicazione (Image editing system -> Site Manager)

Ogni cartella `<data>-<cliente>/` e' un post approvato da Filippo, pronto da pubblicare:
immagini numerate nell'ordine del carosello, `didascalia.txt`, `info.txt` (tipo, cliente, tag, note).

Site Manager, dopo `git pull`:
1. pubblica il post come indicato in `info.txt` (immagini e testo senza modifiche);
2. scrive nella cartella `PUBBLICATO.txt` (data, ora, link del post, eventuali problemi);
3. sposta la cartella in `archivio/pubblicati/`, fa commit e push.
Se non puo' pubblicare, scrive `PROBLEMA.txt` nella cartella con il motivo e la lascia qui.
