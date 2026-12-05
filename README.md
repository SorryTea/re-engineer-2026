# Reality or Illusion: wykrywanie zmian na PCB

Dla każdej pary zdjęć tej samej płytki (`reference.jpg`, `query.jpg`) system odróżnia
**rzeczywiste zmiany fizyczne** (brakujący lub dodany element, przewód) od **pozornych**
(inny kąt kamery, oświetlenie, przesłonięcie). Wynikiem jest maska zmian, maska obszaru
porównywalnego, decyzja i status pewności. Python 3.13, uv, OpenCV, Ruff i pytest;
całość działa lokalnie na CPU.

## Instalacja i uruchomienie

Zainstaluj Git i [uv](https://docs.astral.sh/uv/getting-started/installation/).
W CI używamy uv `0.13.8`. W katalogu pobranego projektu uruchom:

```sh
uv python install
uv sync --locked
uv run --locked python main.py
```

Python jest wybierany na podstawie `.python-version`. `uv sync` tworzy lokalne
`.venv`; ręczna aktywacja środowiska nie jest potrzebna.

## Dane

Zbiór danych nie jest w repozytorium (`.gitignore`). Rozpakuj go do katalogu
`REalityOrIlusion/` w głównym katalogu projektu, tak aby istniał plik
`REalityOrIlusion/inputs.json`. **To jest standard zespołu:** lokalizacja jest zdefiniowana
raz, jako `DATA_DIR` w `roi/io.py`, a skrypty i testy importują tę stałą zamiast wpisywać
własne ścieżki. Ścieżki obrazów w `inputs.json` są liczone względem
tego pliku, więc dowolny inny zbiór (np. pary jury) wystarczy wskazać opcją `--inputs`.

## Dodatkowe dane: MPI-PCB z Zenodo

16 par z hackathonu to za mało, żeby dobierać progi i uczciwie oceniać wynik. Osobna
komenda `python -m roi.datasets` przygotowuje dodatkowe pary z pełnego zbioru
[MPI-PCB](https://zenodo.org/records/8213098) (źródło naszych par) i zapisuje je jako zwykłe
`inputs.json` + `ground_truth.json`. **`main.py` zostaje w pełni offline**: ten sam potok i ta
sama galeria działają na przygotowanych parach, na naszych 16 parach i na danych jury.
Nic nie jest trenowane, to wyłącznie dane do kalibracji i walidacji.

```sh
uv run python -m roi.datasets probe                     # czy Zenodo zwraca 206 na Range? rozmiar, próbka
uv run python -m roi.datasets manifest                  # plan par -> datasets/mpi_pcb_manifest.json
uv run python -m roi.datasets build --limit 1           # pobiera tylko pliki 1 pary na podział
uv run python -m roi.datasets build --limit 1 --offline # to samo z cache, bez sieci: ten sam digest
uv run python -m roi.datasets build                     # wszystkie pary z manifestu
```

- **Bez pobierania całego archiwum.** `original_aligned.zip` ma 5,5 GB. Komenda czyta katalog
  zipa i tylko potrzebne pliki zapytaniami HTTP Range; działa to wyłącznie wtedy, gdy serwer
  odpowiada `206 Partial Content`, co sprawdza `probe`. Pełne pobranie jest możliwe tylko
  jawnie: `download --full` (potem `--archive <ścieżka>`).
- **Cache.** Pobrane pliki i wygenerowane pary są w `ROI_DATA_CACHE` (domyślnie
  `%LOCALAPPDATA%\roi-datasets` na Windows, `~/.cache/roi-datasets` gdzie indziej), poza
  repozytorium i OneDrive. Pliki z cache są sprawdzane sumą CRC-32 z manifestu.
- **Manifest** (`datasets/mpi_pcb_manifest.json`, mały, trzymany w repozytorium): dla każdej
  pary id, ścieżki reference, query i maski wewnątrz archiwum, podział, scenariusz i seed.
  To samo zdjęcie źródłowe nigdy nie trafia do dwóch podziałów, nawet w różnych parach.
  Zdjęcia podobne do naszych 16 par są wykluczane.
- **Powtarzalność.** `build` zapisuje `digest.txt` (SHA-256 wszystkich plików). Ten sam manifest
  zbudowany online i potem `--offline` musi dać ten sam digest.

| Podział | Źródło | Do czego |
|---|---|---|
| `calibration` | MPI-PCB, ~70% zdjęć | dobór progów |
| `validation` | MPI-PCB, ~30% zdjęć | jeden przebieg zamrożonej konfiguracji |
| `test` | 16 par z `REalityOrIlusion/` | tylko raport końcowy, bez strojenia |

**Co dokładnie sprawdzamy.** Zdjęcia w `original_aligned.zip` są już wyrównane przez autorów.
`build --geometry aligned` nie zmienia geometrii, więc mierzy samą detekcję na tych samych
fragmentach (np. OpenCV kontra OpenCV + MobileNet). `--geometry warped` (domyślnie) dodaje
losową homografię jak u organizatorów i mierzy cały potok razem z wyrównaniem, ale to
syntetyczne zniekształcenia, a nie prawdziwe niewyrównane zdjęcia. Do oceny wyrównania na
prawdziwych zdjęciach potrzebny byłby `original.zip` (7,7 GB) z niewyrównanymi kadrami.

Na `query` nakładane są zmiany pozorne jak w danych organizatorów: jasność, gamma, odcień,
gradient oświetlenia, odblaski, rozmycie, szum i szare przesłonięcia (wykluczone z
`valid_mask`). Scenariusze `mild`, `apparent`, `occluded` dają kategorie
`physical_change`, `apparent_change`, `physical_and_apparent`, `limited_visibility`.
Podział uruchamia się zwykłym potokiem (PowerShell):

```sh
uv run python main.py --inputs "$env:LOCALAPPDATA\roi-datasets\pairs\warped\calibration\inputs.json" --out outputs-cal
```

## Uruchomienie potoku

```sh
uv run --locked python main.py                                  # wszystkie pary -> outputs/
uv run --locked python main.py --ids roi_p_001 roi_p_005        # wybrane pary
uv run --locked python main.py --inputs inne/inputs.json --out wyniki/
```

Dla każdej pary potok wykonuje: wyrównanie referencji do układu `query.jpg`
(`roi/align.py`), wykrycie zmian w obszarze porównywalnym (`roi/detect.py`), zapis masek
oraz nakładek i galerii. Błąd jednej pary nie przerywa przebiegu: para dostaje status
`failed` i puste maski. Na końcu w terminalu pojawia się podsumowanie, po jednej linii
na parę.

Zamiana etapów (przydatna przy rozwoju i debugowaniu):

| Opcja | Wartości | Znaczenie |
|---|---|---|
| `--aligner` | `real` (domyślnie), `stub`, `oracle` | `stub` = brak wyrównania, `oracle` = maska porównywalności z ground truth |
| `--detector` | `real` (domyślnie), `empty`, `oracle` | `empty` = zawsze brak zmian (baseline), `oracle` = maska zmian z ground truth |
| `--ground-truth` | ścieżka | plik dla etapów `oracle` (domyślnie `ground_truth.json` obok `inputs.json`) |

Etapy `oracle` działają tylko tam, gdzie jest ground truth; służą do budowania wizualizacji
i sprawdzania integracji, nie do oceny.

## Wyniki

```
outputs/
├── results.json            # decyzje dla wszystkich par
├── index.html              # galeria do demo: otwórz w przeglądarce (działa offline)
└── roi_p_001/
    ├── change_mask.png     # 255 = zmiana fizyczna
    ├── valid_mask.png      # 255 = obszar porównywalny
    └── overlay.jpg         # nakładka dla człowieka
```

Uzgodniony format masek (sprawdzany przy każdym zapisie, `roi/contracts.py`):

- rozmiar identyczny z oryginalnym `query.jpg`, współrzędne `query`;
- PNG, jeden kanał `uint8`, wyłącznie wartości 0 i 255;
- `change_mask` ma 0 wszędzie tam, gdzie `valid_mask` ma 0;
- gdy `has_change` = `false`, `change_mask` jest w całości zerowa (maska zawsze zgadza się z decyzją);
- `valid_mask` wyklucza obszar poza wyrównaną referencją, czarne brzegi i przesłonięcia.

Pola wpisu w `results.json` (nazwy wspólne z `ground_truth.json` są takie same):

| Pole | Opis |
|---|---|
| `id` | identyfikator pary |
| `has_change` | czy w parze jest zmiana fizyczna |
| `status` | `ok`, `uncertain` (słabe dopasowanie) lub `failed` (wyrównanie nieudane albo błąd) |
| `score` | udział obszaru porównywalnego oznaczonego jako zmiana |
| `change_mask`, `valid_mask` | ścieżki masek względem katalogu wyników |
| `reason` | krótkie uzasadnienie, np. dlaczego status nie jest `ok` |
| `runtime_s` | czas przetwarzania pary w sekundach |

Na `overlay.jpg` zmiany są zaznaczone na czerwono, obszar wykluczony jest przyciemniony,
a nagłówek pokazuje decyzję i status.

## Struktura kodu

| Plik | Odpowiedzialność |
|---|---|
| `roi/contracts.py` | wspólny format: typy wyników etapów, walidacja masek |
| `roi/align.py` | wyrównanie referencji do `query` i maska porównywalności (rola 1) |
| `roi/detect.py` | wykrywanie zmian fizycznych (rola 2) |
| `align.py`, `detect.py` | samodzielne narzędzia CLI do debugowania etapów 1 i 2; logika jest w `roi/` |
| `roi/io.py` | wczytywanie `inputs.json` i obrazów, zapis masek i `results.json` |
| `roi/pipeline.py` | przebieg po parach, obsługa błędów |
| `roi/visualize.py`, `roi/gallery.py` | nakładki i galeria HTML |
| `roi/oracle.py`, `roi/stubs.py` | zastępcze etapy do rozwoju i testów |
| `roi/datasets/` | dodatkowe pary z MPI-PCB: Zenodo API, odczyt Range, manifest, generator |
| `main.py` | jedno polecenie uruchamiające cały potok |

Nowy etap podłącza się przez sygnatury z `roi/contracts.py`:
`align(reference, query) -> AlignmentResult` oraz
`detect(aligned_reference, query, valid_mask) -> DetectionResult`; obrazy to tablice BGR
`uint8` z `cv2.imread`.

## Sprawdzanie zmian

Zainstaluj lokalny hook formatujący pliki Python przed commitem:

```sh
uv run --locked pre-commit install --config .github/pre-commit.yaml
```

Pełne kontrole uruchom ręcznie:

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Ruff sprawdza wybrane reguły stylu, błędy statyczne, importy i formatowanie.
Testy działają na małych, generowanych obrazach, więc nie wymagają zbioru danych;
test `tests/test_smoke.py` uruchamia `main.py` od początku do końca. CI wykonuje
`uv sync --locked` i powyższe kontrole dla PR do `main` oraz zmian w `main`.

Formatowanie poprawisz poleceniem `uv run --locked ruff format .`.
Zależności dodawaj przez `uv add NAZWA` lub `uv add --dev NAZWA`.
Zapisuj razem `pyproject.toml` i `uv.lock`; po pobraniu zmian wykonuj
`uv sync --locked`. `.python-version` również należy do repozytorium.
`.venv`, pamięci podręczne i pliki `.env*` są ignorowane przez Git;
ewentualny `.env.example` powinien zawierać wyłącznie przykładowe wartości.

## Praca zespołowa

Jedno zadanie → gałąź → PR → review → merge do `main`.
Zacznij z czystym katalogiem roboczym:

```sh
git switch main
git pull --ff-only
uv sync --locked
git switch -c feat/nazwa-zadania
```

Po zmianach uruchom kontrole, sprawdź `git diff` i zapisz wybrane pliki w commicie.
Wyślij gałąź przez `git push -u origin HEAD`, otwórz PR do `main` i poproś
drugą osobę o review. Po akceptacji i zielonym CI scal PR do `main`.
Kolejne zadanie zaczynaj od aktualnego `main`.
