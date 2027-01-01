# Orákulum pre počítač

Natrénuje sieť na grafickej karte alebo procesore a pošle ju do telefónu. Funguje na Windows aj na Linuxe, s kartou NVIDIA, AMD aj Intel. Vie všetkých šesť hier z appky: LOTO 5 z 35, LOTO, Extra výplata, Všetko alebo nič, Euromilióny a Eurojackpot.

## Je to na zábavu
Žrebovanie je náhodné a nezávislé. Žiadna sieť, ani tá najväčšia, nezvyšuje šancu na výhru a skóre siete nie je pravdepodobnosť. Orákulum je na zábavu a na spoznávanie neurónových sietí. Neprijíma stávky, nepredáva tikety, nevypláca výhry a na stávkové stránky neodkazuje.

Program nie je spojený so spoločnosťou TIPOS ani s inou lotériovou spoločnosťou a nie je nimi schválený. Názvy hier patria ich vlastníkom. Výsledky sú bez záruky, rozhodujúce sú vždy oficiálne výsledky. Určené dospelým od 18 rokov.

## Podpora autora
Orákulum je zadarmo. Ak chceš, môžeš ma podporiť na [ko-fi.com/marekguran](https://ko-fi.com/marekguran). Je to čisto dobrovoľné, nič sa tým neodomkne a šancu na výhru to nemení.

Ko-fi je na malé sumy. Ak by si chcel poslať väčšiu sumu ako dar, najskôr ma kontaktuj na [mail@marek-guran.sk](mailto:mail@marek-guran.sk).

## Grafické karty
Program si kartu zistí sám a stiahne pre ňu správne balíky. Treba mať len bežný aktuálny ovládač.

| Karta | Čo funguje | Stiahne sa |
|---|---|---|
| NVIDIA | GeForce RTX, vyskúšané na RTX 5070 | asi 2,5 GB |
| AMD | Radeon RX 9000 a RX 7000, Ryzen AI (840M až 890M, 8040S až 8060S), Radeon 740M až 780M; RX 6000 len skúšobne | asi 2 GB |
| Intel | Arc A a B, grafika Arc v procesoroch Core Ultra | asi 1,6 GB |
| žiadna alebo iná | učí sa na procesore, pomalšie | asi 0,2 GB |

Na Linuxe je sťahovanie väčšie, rátaj aj s 10 GB miesta na disku.

**Karty AMD a Intel sú nové a na skutočnej karte zatiaľ neboli vyskúšané.** Program preto kartu pred prvým učením sám preverí: to isté spočíta na nej aj na procesore. Keď sa výsledky nezhodnú alebo ovládač spadne, učí sa na procesore a napíše to.

Keď sa karta zistí zle, vyber ju ručne premennou `ORAKULUM_KARTA`. Hodnoty sú `nvidia`, `amd-rx9000`, `amd-rx7000`, `amd-ryzenai`, `amd-rx6000`, `intel` a `cpu`. Vo Windows napíš v príkazovom riadku `set ORAKULUM_KARTA=intel` a potom `Spusti.bat`, na Linuxe `ORAKULUM_KARTA=intel ./Spusti.sh`.

## Spustenie vo Windows 11
1. Stiahni celý repozitár do počítača a otvor `Spusti.bat`. Prvý raz si stiahne Python a PyTorch, nič netreba inštalovať ručne.
2. Keď sa Windows opýta na sieť, povoľ **súkromné siete**.
3. Otvorí sa stránka s kódom z ôsmich znakov. V telefóne otvor AI, Učiť na počítači, a kód opíš. Obe zariadenia musia byť na tej istej domácej sieti.
4. V telefóne si na stránke AI hore zvoľ hru, vyber veľkosť siete a čas. Čierne okno nechaj otvorené.

Pri novej verzii vymeň celý priečinok `pc`. Spárovanie aj rozrobená práca ostanú, sú uložené inde.

## Spustenie na Linuxe
V stiahnutom priečinku repozitára spusti `./Spusti.sh` (alebo `sh Spusti.sh`) a pokračuj od tretieho kroku vyššie. Do systému sa nič neinštaluje a netreba práva správcu.

- **Distribúcie:** každá s glibc 2.28 alebo novším, teda Debian 10, Ubuntu 20.04, Fedora, Arch, openSUSE a ich odvodeniny ako Mint, Pop!_OS, Manjaro či EndeavourOS. Alpine a iné systémy s musl nie, PyTorch pre ne neexistuje. NixOS potrebuje `nix-ld`.
- **Procesor ARM (aarch64):** len s kartou NVIDIA alebo na procesore, nevyskúšané.
- **NVIDIA:** oficiálny ovládač z balíkov distribúcie, nie nouveau.
- **AMD:** ovládač `amdgpu` je v jadre. Používateľ musí byť v skupinách `render` a `video`: `sudo usermod -aG render,video $USER`, potom sa odhlás a prihlás.
- **Intel:** novšie jadro a balík `intel-compute-runtime` (v Debiane a Ubuntu `intel-opencl-icd` a `libze-intel-gpu1`), rovnaké skupiny ako pri AMD.
- **Firewall:** keď telefón počítač nenájde, povoľ port 35535 pre TCP aj UDP, napríklad `sudo ufw allow 35535` alebo `sudo firewall-cmd --add-port=35535/tcp --add-port=35535/udp`.

Naraz sa učí jedna hra. Euromilióny a Eurojackpot majú dve siete, druhú pre powerball a euročísla; každá sa posiela zvlášť.

## Čo sa stane, keď…
- **vypadne spojenie:** počítač sa učí ďalej, sieť si nechá na disku a telefón si ju vyzdvihne, keď sa ozve. Tlačidlom **Poslať znova** ju ponúkneš ešte raz, aj keď už raz prišla.
- **počítač sa vypne:** po spustení pokračuje v rozrobenej práci od poslednej hotovej siete.
- **telefón počítač nenájde:** zadaj adresu z okna programu. Pomáha aj skontrolovať, že sieť je vo Windows označená ako súkromná a telefón nie je vo Wi-Fi pre hostí.

## Čo počítač dostane
Len ťahy na učenie a na zastavenie a doterajšieho šampióna. Posledné ťahy (pri LOTO 5 z 35 asi 700, pri mladších hrách menej) ostávajú v telefóne, lebo na nich sa rozhoduje, či je nová sieť naozaj lepšia. Žrebovanie je náhodné a ani obrovská sieť nezvyšuje šancu na výhru.

## Okno programu
Okno má dizajn appky prispôsobený monitoru: vľavo sklenená guľa s guľôčkami, pod ňou kód na spárovanie alebo čas do konca učenia, hore lišta so stránkami Domov, Siete, Práce a Telefóny (aj klávesmi 1 až 4), nastavenia pod ikonou vpravo hore. Vľavo dole je tlačidlo Podpor ma na Ko-fi. Svetlý alebo tmavý motív sa riadi nastavením systému; v Nastaveniach, Vzhľad, sa dá zvoliť natrvalo. Pohyb gule je len ozdoba a dá sa tam vypnúť.

## Import / Export modelov
Stránka Siete v okne programu je Import / Export modelov. Každá naučená sieť sa odkladá do knižnice v priečinku `modely` pri dátach programu a tabuľka ukazuje pre každú hru, odkiaľ sieť je, kedy sa učila a akú má chybu na overení oproti náhode.

- **Exportovať siete** stiahne jeden súbor `orakulum-modely.zip`. Ten istý súbor berie appka v Nastaveniach, Import / Export modelov.
- **Importovať siete** prijme taký súbor z appky alebo z iného počítača. Pred prepísaním sa overí obsah, verzia a odtlačky SHA-256; keď niečo nesedí, ostanú pôvodné siete.
- **Odstrániť** vráti časť hry do stavu bez siete.

Telefóny, práce ani nastavenie programu sa pri tom nemenia. Sieť z knižnice sa pri ďalšej práci pre tú istú hru použije ako ďalší štart učenia.

Učenie sa bráni učeniu naspamäť: každá sieť skončí, keď sa prestane zlepšovať na ťahoch, ktoré pri učení nevidela, a platí jej najlepšia epocha. Okno pri bežiacej práci ukazuje rozdiel medzi učením a overením.

## Veľkosti
| | Šírka a vrstvy | Kam ide |
|---|---|---|
| Svižná | do 96 × 3 | rovno do telefónu |
| Veľká | do 256 × 8, asi 4 milióny váh | rovno do telefónu |
| Obrovská | do 768 × 16, desiatky miliónov váh | menšia sieť sa naučí jej odpovede a ide do telefónu |

Hry s krátkou históriou (Extra výplata, Všetko alebo nič, Eurojackpot) by si veľká sieť zapamätala naspamäť. Pri nich sa skúšajú len malé siete a hodina učenia bohato stačí.

Na grafickej karte sa učí niekoľko sietí naraz: do 16 svižných, do 12 veľkých a do 4 obrovských, podľa voľnej pamäte karty. Jedna sieť by kartu nezamestnala, väčšinu času by čakala na procesor. Siete sa navzájom neovplyvňujú.

## Bezpečnosť
Program počúva na porte 35535 v domácej sieti, okno vidí len tento počítač. Spojenie šifruje AES-256, kód sa sieťou neposiela, platí desať minút a najviac päť pokusov. Dáta a kľúče sú v `%LOCALAPPDATA%\Orakulum`, na Linuxe v `~/.orakulum`; zmazaním priečinka program úplne odstrániš.

## Pre vývoj
`uv run --extra cpu pytest` spustí testy. `:core` má v `PcTest` skúšku s týmto programom: `ORAKULUM_PC=<python> ./gradlew :core:test --tests '*PcTest*'`.
