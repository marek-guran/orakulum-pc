# Orákulum pre počítač

Natrénuje sieť na grafickej karte alebo procesore a pošle ju do telefónu. Vie všetkých šesť hier z appky: LOTO 5 z 35, LOTO, Extra výplata, Všetko alebo nič, Euromilióny a Eurojackpot.

Pri novej verzii vymeň celý priečinok `pc`. Spárovanie aj rozrobená práca ostanú, sú uložené inde.

## Spustenie vo Windows 11
1. Skopíruj celý priečinok `pc` do počítača a otvor `Spusti.bat`. Prvý raz si stiahne Python, PyTorch a CUDA (asi 3 GB), nič netreba inštalovať ručne. Stačí mať bežný ovládač NVIDIA, najlepšie aktuálny.
2. Keď sa Windows opýta na sieť, povoľ **súkromné siete**.
3. Otvorí sa stránka s kódom z ôsmich znakov. V telefóne otvor AI, Učiť na počítači, a kód opíš. Obe zariadenia musia byť na tej istej domácej sieti.
4. V telefóne si na stránke AI hore zvoľ hru, vyber veľkosť siete a čas. Čierne okno nechaj otvorené.

Naraz sa učí jedna hra. Euromilióny a Eurojackpot majú dve siete, druhú pre powerball a euročísla; každá sa posiela zvlášť.

## Čo sa stane, keď…
- **vypadne spojenie:** počítač sa učí ďalej, sieť si nechá na disku a telefón si ju vyzdvihne, keď sa ozve. Tlačidlom **Poslať znova** ju ponúkneš ešte raz, aj keď už raz prišla.
- **počítač sa vypne:** po spustení pokračuje v rozrobenej práci od poslednej hotovej siete.
- **telefón počítač nenájde:** zadaj adresu z okna programu. Pomáha aj skontrolovať, že sieť je vo Windows označená ako súkromná a telefón nie je vo Wi-Fi pre hostí.

## Čo počítač dostane
Len ťahy na učenie a na zastavenie a doterajšieho šampióna. Posledné ťahy (pri LOTO 5 z 35 asi 700, pri mladších hrách menej) ostávajú v telefóne, lebo na nich sa rozhoduje, či je nová sieť naozaj lepšia. Žrebovanie je náhodné a ani obrovská sieť nezvyšuje šancu na výhru.

## Veľkosti
| | Šírka a vrstvy | Kam ide |
|---|---|---|
| Svižná | do 96 × 3 | rovno do telefónu |
| Veľká | do 256 × 8, asi 4 milióny váh | rovno do telefónu |
| Obrovská | do 768 × 16, desiatky miliónov váh | menšia sieť sa naučí jej odpovede a ide do telefónu |

Hry s krátkou históriou (Extra výplata, Všetko alebo nič, Eurojackpot) by si veľká sieť zapamätala naspamäť. Pri nich sa skúšajú len malé siete a hodina učenia bohato stačí.

Na grafickej karte sa učí niekoľko sietí naraz: do 16 svižných, do 12 veľkých a do 4 obrovských, podľa voľnej pamäte karty. Jedna sieť by kartu nezamestnala, väčšinu času by čakala na procesor. Siete sa navzájom neovplyvňujú.

## Bezpečnosť
Program počúva na porte 35535 v domácej sieti, okno vidí len tento počítač. Spojenie šifruje AES-256, kód sa sieťou neposiela, platí desať minút a najviac päť pokusov. Dáta a kľúče sú v `%LOCALAPPDATA%\Orakulum`; zmazaním priečinka program úplne odstrániš.

## Pre vývoj
`uv run pytest` spustí testy. `:core` má v `PcTest` skúšku s týmto programom: `ORAKULUM_PC=<python> ./gradlew :core:test --tests '*PcTest*'`.
