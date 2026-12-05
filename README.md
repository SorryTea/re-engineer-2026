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
