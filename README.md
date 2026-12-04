# Hackathon: Python + uv

Minimalny projekt zespołowy: Python 3.13, uv, Ruff i pytest.

## Instalacja i uruchomienie

Zainstaluj Git i [uv](https://docs.astral.sh/uv/getting-started/installation/).
W CI używamy uv `0.13.8`. W katalogu pobranego projektu uruchom:

```sh
uv python install
uv sync --locked
uv run --locked python main.py
```

Python jest wybierany na podstawie `.python-version`. `uv sync` tworzy lokalne
`.venv`; ręczna aktywacja środowiska nie jest potrzebna. Obecny `main.py`
wyświetla tylko komunikat o gotowości środowiska.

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
Jedyny test uruchamia `main.py` i sprawdza kod wyjścia 0; nie sprawdza treści
komunikatu ani funkcjonalności aplikacji. CI wykonuje `uv sync --locked`
i powyższe kontrole dla PR do `main` oraz zmian w `main`.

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
